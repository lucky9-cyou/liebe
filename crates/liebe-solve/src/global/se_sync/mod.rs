//! SE-Sync for three-dimensional pose graphs.
//!
//! See [Rosen et al., IJRR 2019](https://david-m-rosen.github.io/publication/sesync-ijrr/SESync-IJRR.pdf),
//! equations (20)–(24), (39) and algorithms 2–3.

use core::fmt;

use liebe::linalg::compensated_dot;
use liebe::{Mat3, Se3, So3, Vec3, Vector};

use super::{Edge, Level, RotationGraph, ShonanOptions, compensated_sum};
use crate::{ReusableLinearSolver, SparseLdlt};

mod centered;
mod certificate;
mod reduced;
#[cfg(test)]
mod tests;

use centered::Centered;
use certificate::Dual;
use reduced::Reduced;

/// A graph of relative measurements `T̃ ≈ Tᵢ⁻¹ Tⱼ` in `SE(3)`.
///
/// [`SeSync`] estimates world poses `Tᵢ = (Rᵢ, tᵢ)` with the gauge `T₀ = I`.
/// Each edge contributes `κ ‖Rᵢ R̃ − Rⱼ‖²_F + τ ‖tᵢ + Rᵢ t̃ − tⱼ‖²`.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct PoseGraph {
    rotations: RotationGraph,
    translations: Vec<Translation>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Translation {
    offset: Vec3<f64>,
    weight: f64,
}

impl PoseGraph {
    /// A graph over `len` poses, initially without edges.
    pub const fn new(len: usize) -> Self {
        Self { rotations: RotationGraph::new(len), translations: Vec::new() }
    }

    /// Number of poses.
    pub const fn len(&self) -> usize {
        self.rotations.len()
    }

    /// Whether there are zero poses.
    pub const fn is_empty(&self) -> bool {
        self.rotations.is_empty()
    }

    /// Adds `measured ≈ T_from⁻¹ T_to`, with weights `κ` and `τ` on the squared residuals.
    ///
    /// # Panics
    /// If an endpoint is out of range, the edge is a self-loop, a measurement
    /// is non-finite, or either weight is non-positive or non-finite.
    pub fn add(
        &mut self,
        from: usize,
        to: usize,
        measured: Se3<f64>,
        rotation_weight: f64,
        translation_weight: f64,
    ) {
        let offset = measured.translation();
        assert!(measured.to_matrix().max_abs().is_finite(), "non-finite pose measurement");
        assert!(
            translation_weight > 0.0 && translation_weight.is_finite(),
            "expected a finite positive translation weight"
        );
        self.rotations.add(from, to, measured.rotation(), rotation_weight);
        self.translations.push(Translation { offset, weight: translation_weight });
    }

    /// The rotation measurements, used for chordal initialization.
    pub const fn rotation_graph(&self) -> &RotationGraph {
        &self.rotations
    }

    /// `Σ κ ‖Rᵢ R̃ − Rⱼ‖²_F + τ ‖tᵢ + Rᵢ t̃ − tⱼ‖²` for the supplied poses.
    ///
    /// # Panics
    /// If `poses.len() != self.len()`.
    pub fn cost(&self, poses: &[Se3<f64>]) -> f64 {
        assert_eq!(poses.len(), self.len(), "one pose per node");
        compensated_sum(self.edges().flat_map(|(edge, translation)| {
            let (a, b) = (poses[edge.from], poses[edge.to]);
            let residual = position_residual(
                a.rotation(),
                translation.offset,
                a.translation(),
                b.translation(),
            );
            let position = residual.0.into_iter().map(|d| d * (translation.weight * d));
            edge.cost_terms(a.rotation(), b.rotation()).chain(position)
        }))
    }

    fn edges(&self) -> impl ExactSizeIterator<Item = (&Edge, &Translation)> {
        self.rotations.edges().iter().zip(&self.translations)
    }
}

/// `Rᵢ t̃ + tᵢ − tⱼ`. Sum all five terms together so the rotation and the
/// choice of world origin cannot round a small residual away separately.
fn position_residual(
    rotation: So3<f64>,
    offset: Vec3<f64>,
    from: Vec3<f64>,
    to: Vec3<f64>,
) -> Vec3<f64> {
    let matrix = rotation.to_matrix();
    let [x, y, z] = offset.0;
    Vec3::from_fn(|i| {
        let [a, b, c] = matrix[i];
        let row = Vector([1.0, -1.0, a, b, c]);
        let coordinates = Vector([from[i], to[i], x, y, z]);
        let residual = compensated_dot(row, coordinates);
        if residual.is_finite() {
            residual
        } else {
            // Five finite terms of either sign fit after dividing by eight.
            compensated_dot(row, coordinates * 0.125) * 8.0
        }
    })
}

/// An invalid SE-Sync problem or a numerical failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SeSyncError {
    /// A reference pose requires at least one node.
    Empty,
    /// A single gauge cannot fix all components.
    Disconnected,
    /// The supplied initial rotations or candidate poses have the wrong length.
    WrongLength,
    /// An invalid rank or tolerance prevents a meaningful optimality test.
    InvalidOptions,
    /// The anchored translation Laplacian failed its positive-pivot test.
    Singular,
    /// A pose, cost or matrix product was non-finite.
    NonFinite,
    /// Rounding made the computed dual bound larger than the feasible cost.
    InconsistentBound,
}

impl fmt::Display for SeSyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "SE-Sync requires a reference pose",
            Self::Disconnected => "pose graph is disconnected",
            Self::WrongLength => "expected one estimate per node",
            Self::InvalidOptions => "invalid SE-Sync rank or tolerance",
            Self::Singular => "singular anchored translation Laplacian",
            Self::NonFinite => "non-finite pose or objective in SE-Sync",
            Self::InconsistentBound => "SE-Sync dual bound exceeds the feasible pose cost",
        })
    }
}

impl core::error::Error for SeSyncError {}

/// A feasible pose cost and a numerical bound from the shifted semidefinite dual.
///
/// [`Self::gap`] bounds the possible improvement of these poses. Each certificate
/// checks the actual positions too, including when supplied by another solver.
/// The factorization and the bound are subject to floating-point roundoff.
/// A large baseline or cost can exhaust the verification budget even when
/// the computed residuals vanish. Always check [`Self::certified`].
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct PoseCertificate {
    cost: f64,
    lower_bound: f64,
    tolerance: f64,
    certified: bool,
    witness: Option<Witness>,
}

#[derive(Clone, Debug, PartialEq)]
struct Witness {
    multipliers: Vec<Mat3<f64>>,
    shift: f64,
}

impl PoseCertificate {
    /// Whether the returned poses passed the dual test within [`Self::tolerance`].
    pub const fn certified(&self) -> bool {
        self.certified
    }

    /// The full pose objective at the supplied estimate.
    pub const fn cost(&self) -> f64 {
        self.cost
    }

    /// A dual lower bound, or zero when no positive lower bound was certified.
    pub const fn lower_bound(&self) -> f64 {
        self.lower_bound
    }

    /// The best dual witness `(Λ, s)` that passed a positive-pivot test, if any.
    ///
    /// For independent verification, assemble the joint normal matrix of the
    /// edge costs with `t₀` fixed. Add `s I − Λᵢ` on each rotation diagonal only.
    /// Positive definiteness proves `F* ≥ Σ tr Λᵢ − 3ns`. The nonnegative
    /// objective also gives the trivial bound zero.
    pub fn witness(&self) -> Option<(&[Mat3<f64>], f64)> {
        self.witness.as_ref().map(|w| (w.multipliers.as_slice(), w.shift))
    }

    /// `cost − lower_bound`, an upper bound on suboptimality in objective units.
    pub const fn gap(&self) -> f64 {
        self.cost - self.lower_bound
    }

    /// Absolute cost budget `3n η`, where `η = certificate_tolerance × κ_max`.
    pub const fn tolerance(&self) -> f64 {
        self.tolerance
    }
}

/// Poses and optimality diagnostics from [`SeSync::solve`].
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct SeSyncSolution {
    poses: Vec<Se3<f64>>,
    certificate: PoseCertificate,
    levels: Vec<Level>,
}

impl SeSyncSolution {
    /// World poses in node order with `T₀ = I`.
    pub fn poses(&self) -> &[Se3<f64>] {
        &self.poses
    }

    /// Cost of the returned poses including the translation residuals.
    pub const fn cost(&self) -> f64 {
        self.certificate.cost()
    }

    /// Whether the returned poses passed the final rank-three test.
    pub const fn certified(&self) -> bool {
        self.certificate.certified()
    }

    /// The final test, retaining any stronger lower bound from a lifted level.
    pub const fn certificate(&self) -> &PoseCertificate {
        &self.certificate
    }

    /// Every relaxation rank visited, with costs before rounding.
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }
}

/// Synchronization over `SE(3)` with a numerical global optimality certificate.
///
/// The [SE-Sync algorithm](https://david-m-rosen.github.io/publication/sesync-ijrr/SESync-IJRR.pdf)
/// factors the anchored translation Laplacian once per solve and uses triangular
/// solves to eliminate positions at every rotation iterate. The staircase starts
/// at rank three and uses the same trust region and rounding as [`super::Shonan`].
/// High noise can make the relaxation inexact. Check [`SeSyncSolution::certified`]
/// and [`PoseCertificate::gap`] before relying on global optimality.
///
/// ```
/// use liebe::{LieGroup, Se3, Vec3};
/// use liebe_solve::global::{PoseGraph, SeSync};
///
/// let mut graph = PoseGraph::new(3);
/// let step = Se3::from_translation(Vec3::unit(0));
/// graph.add(0, 1, step, 2.0, 1.0);
/// graph.add(1, 2, step, 2.0, 1.0);
/// graph.add(2, 0, (step * step).inverse(), 2.0, 1.0);
///
/// let mut solver = SeSync::default();
/// let solution = solver.solve(&graph)?;
/// assert!(solution.certified());
/// assert!((solution.poses()[2].translation()[0] - 2.0).abs() < 1e-14);
/// assert!(solver.certify(&graph, solution.poses())?.certified());
/// # Ok::<(), liebe_solve::global::SeSyncError>(())
/// ```
#[derive(Clone, Debug)]
pub struct SeSync<L = SparseLdlt<f64>> {
    options: ShonanOptions,
    translations: L,
    verification: L,
}

impl Default for SeSync<SparseLdlt<f64>> {
    fn default() -> Self {
        Self::new(ShonanOptions::default())
    }
}

impl SeSync<SparseLdlt<f64>> {
    /// Uses [`SparseLdlt`] for both translation elimination and verification.
    pub const fn new(options: ShonanOptions) -> Self {
        Self::with_solvers(options, SparseLdlt::new(), SparseLdlt::new())
    }
}

impl<L: ReusableLinearSolver<f64>> SeSync<L> {
    /// A solver with separate translation and verification workspaces.
    ///
    /// Each certificate check preserves the translation factorization.
    /// Both workspaces can use `FaerCholesky` with feature `faer`.
    pub const fn with_solvers(options: ShonanOptions, translations: L, verification: L) -> Self {
        Self { options, translations, verification }
    }

    /// Solves a connected pose graph from its chordal rotation estimate.
    ///
    /// # Errors
    /// Returns [`SeSyncError`] for an empty or disconnected graph, invalid
    /// options, a singular translation system or numerical failure.
    pub fn solve(&mut self, graph: &PoseGraph) -> Result<SeSyncSolution, SeSyncError> {
        self.validate(graph, graph.len())?;
        self.solve_inner(graph, &graph.rotations.chordal())
    }

    /// Starts the staircase at `initial`. Positions are solved for at every rank.
    ///
    /// # Errors
    /// As [`Self::solve`], or [`SeSyncError::WrongLength`] unless there is one
    /// rotation per pose.
    pub fn solve_from(
        &mut self,
        graph: &PoseGraph,
        initial: &[So3<f64>],
    ) -> Result<SeSyncSolution, SeSyncError> {
        self.validate(graph, initial.len())?;
        self.solve_inner(graph, initial)
    }

    fn solve_inner(
        &mut self,
        graph: &PoseGraph,
        initial: &[So3<f64>],
    ) -> Result<SeSyncSolution, SeSyncError> {
        if initial.iter().any(|r| !r.to_matrix().max_abs().is_finite()) {
            return Err(SeSyncError::NonFinite);
        }
        let centered = Centered::new(graph);
        let reduced = Reduced::new(&centered, &mut self.translations)?;
        let mut dual = Dual::new(&centered, &mut self.verification);
        let (rotations, levels) =
            self.options.staircase(&graph.rotations, &reduced, initial, |lambda, shift| {
                dual.positive(lambda, shift)
            });
        if levels.iter().any(|level| {
            !level.cost().is_finite()
                || !level.gradient_norm().is_finite()
                || !level.certificate().min_eigenvalue().is_finite()
        }) {
            return Err(SeSyncError::NonFinite);
        }
        let poses = reduced.recover(&rotations);
        let certificate = dual.certify(&reduced, &poses, self.options.certificate_tolerance)?;
        Ok(SeSyncSolution { poses, certificate, levels })
    }

    /// Tests the supplied poses in any common frame, without optimizing them.
    ///
    /// # Errors
    /// As [`Self::solve`], or [`SeSyncError::WrongLength`] unless there is one
    /// pose per node.
    pub fn certify(
        &mut self,
        graph: &PoseGraph,
        poses: &[Se3<f64>],
    ) -> Result<PoseCertificate, SeSyncError> {
        self.validate(graph, poses.len())?;
        let centered = Centered::new(graph);
        let reduced = Reduced::new(&centered, &mut self.translations)?;
        let dual = Dual::new(&centered, &mut self.verification);
        dual.certify(&reduced, poses, self.options.certificate_tolerance)
    }

    fn validate(&self, graph: &PoseGraph, count: usize) -> Result<(), SeSyncError> {
        let options = self.options;
        if graph.is_empty() {
            return Err(SeSyncError::Empty);
        }
        if count != graph.len() {
            return Err(SeSyncError::WrongLength);
        }
        if !graph.rotations.is_connected() {
            return Err(SeSyncError::Disconnected);
        }
        if options.max_rank < 3
            || !options.gradient_tolerance.is_finite()
            || options.gradient_tolerance < 0.0
            || !options.certificate_tolerance.is_finite()
            || options.certificate_tolerance <= 0.0
        {
            return Err(SeSyncError::InvalidOptions);
        }
        Ok(())
    }
}
