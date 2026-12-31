//! Shonan rotation averaging (Dellaert et al. 2020) on the Riemannian staircase of
//! SE-Sync (Rosen et al. 2019).

use liebe::{Mat3, So3};

use super::eigen::{Eigenpair, smallest_eigenpair, symmetric_eigen};
use super::graph::{RotationGraph, anchored, block_transpose, nearest_rotation};
use super::lifted::{Connection, Lifted, Quadratic};
use super::preconditioner::Preconditioner;
use super::trust_region::{self, Stopping};
use crate::{Block, LinearSolver, NormalMatrix, Pattern, SparseLdlt};

/// Tuning of [`Shonan`] and [`SeSync`](super::SeSync).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShonanOptions {
    /// Largest relaxation rank `p` tried before giving up on a certificate.
    pub max_rank: usize,
    /// `‖grad f‖_F`, relative to `κ_max √n`, at which a level has converged.
    pub gradient_tolerance: f64,
    /// Relative shift. Each level tests `S + η I ≻ 0` with `η = certificate_tolerance × κ_max`.
    pub certificate_tolerance: f64,
    /// Trust-region iterations per level.
    pub iterations: usize,
    /// Truncated-CG iterations per trust-region subproblem.
    pub inner_iterations: usize,
    /// Use an incomplete factorization of the weighted graph Laplacian in
    /// truncated CG (default `true`). Set to `false` for ordinary truncated CG.
    pub precondition: bool,
    /// Lanczos basis size for the minimum-eigenvalue estimate.
    pub lanczos_basis: usize,
}

impl Default for ShonanOptions {
    fn default() -> Self {
        Self {
            max_rank: 10,
            gradient_tolerance: 1e-10,
            certificate_tolerance: 1e-6,
            iterations: 1000,
            inner_iterations: 1000,
            precondition: true,
            lanczos_basis: 64,
        }
    }
}

impl ShonanOptions {
    pub(super) fn stopping(&self, graph: &RotationGraph) -> Stopping {
        self.stopping_with(graph, self.precondition.then(|| Preconditioner::new(graph)))
    }

    fn stopping_with(
        &self,
        graph: &RotationGraph,
        preconditioner: Option<Preconditioner>,
    ) -> Stopping {
        Stopping {
            weight_scale: graph.weight_scale(),
            gradient: self.gradient_tolerance * (graph.len() as f64).sqrt(),
            iterations: self.iterations,
            inner_iterations: self.inner_iterations,
            preconditioner,
        }
    }
}

/// Numerical optimality test for a lifted rotation objective.
///
/// `S = Q − Λ` uses the connection Laplacian plus any translation Schur
/// complement and the block-diagonal multipliers `Λ`. Positive pivots for
/// `S + ηI` establish the dual bound `tr Λ − 3nη` in exact arithmetic.
/// The floating-point test is subject to roundoff. A lifted certificate
/// applies to the relaxation. The final solution reports its own test after
/// rounding to rotations and, for pose graphs, recovering the positions.
///
/// Only the numerical test can set the certification flag.
///
/// ```compile_fail,E0616
/// use liebe_solve::global::Certificate;
///
/// fn force_success(certificate: &mut Certificate) {
///     certificate.certified = true;
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Certificate {
    certified: bool,
    min_eigenvalue: f64,
    tolerance: f64,
}

impl Certificate {
    /// Whether the positive-pivot test succeeded with a shift no greater than `η`.
    pub const fn certified(&self) -> bool {
        self.certified
    }

    /// Lanczos estimate of `λ_min(S)`. A negative Ritz value reveals a direction
    /// of negative curvature at the next rank. Positive estimates cannot certify optimality.
    pub const fn min_eigenvalue(&self) -> f64 {
        self.min_eigenvalue
    }

    /// The shift budget `η`, in cost units (`certificate_tolerance × κ_max`).
    pub const fn tolerance(&self) -> f64 {
        self.tolerance
    }
}

/// One rung of the staircase.
///
/// Each level retains the certificate computed for its own rank.
///
/// ```compile_fail,E0616
/// use liebe_solve::global::{Certificate, Level};
///
/// fn replace_test(level: &mut Level, other: Certificate) {
///     level.certificate = other;
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Level {
    rank: usize,
    cost: f64,
    gradient_norm: f64,
    iterations: usize,
    inner_iterations: usize,
    certificate: Certificate,
}

impl Level {
    /// Relaxation rank `p` (`Zᵢ ∈ St(3, p)`).
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Lifted objective at this rank, including any translation residuals.
    pub const fn cost(&self) -> f64 {
        self.cost
    }

    /// Riemannian gradient norm `‖grad f‖_F` at this rank.
    pub const fn gradient_norm(&self) -> f64 {
        self.gradient_norm
    }

    /// Trust-region iterations spent at this rank.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Total truncated-CG iterations across the trust-region steps at this rank.
    pub const fn inner_iterations(&self) -> usize {
        self.inner_iterations
    }

    /// Certificate at this rank, using the projected and anchored rotations at rank three.
    pub const fn certificate(&self) -> Certificate {
        self.certificate
    }
}

/// The result of [`Shonan::solve`].
///
/// The cost and certificate describe the returned rotations.
///
/// ```compile_fail,E0616
/// use liebe_solve::global::ShonanSolution;
///
/// fn discard_rotations(solution: &mut ShonanSolution) {
///     solution.rotations.clear();
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct ShonanSolution {
    rotations: Vec<So3<f64>>,
    cost: f64,
    certificate: Certificate,
    levels: Vec<Level>,
}

impl ShonanSolution {
    /// Rotations in node order with `R₀ = I`.
    pub const fn rotations(&self) -> &[So3<f64>] {
        self.rotations.as_slice()
    }

    /// Chordal cost of the returned rotations.
    pub const fn cost(&self) -> f64 {
        self.cost
    }

    /// Rank-three certificate of the returned rotations after rounding and any refinement.
    pub const fn certificate(&self) -> Certificate {
        self.certificate
    }

    /// Every rank visited, in order.
    pub const fn levels(&self) -> &[Level] {
        self.levels.as_slice()
    }

    /// Whether the returned rotations passed the numerical dual test.
    ///
    /// In exact arithmetic their cost is then within `3nη` of the global
    /// minimum, where `η` is [`Certificate::tolerance`].
    pub const fn certified(&self) -> bool {
        self.certificate.certified()
    }
}

/// Rotation averaging with a numerical certificate of suboptimality.
///
/// Starting from the chordal initialization at rank 3, each level minimizes the chordal cost
/// over `St(3, p)ⁿ` with a Riemannian trust region and checks the certificate.
/// If the test fails and Lanczos finds negative curvature, the next level
/// starts along that direction at rank `p + 1`, up to [`ShonanOptions::max_rank`].
/// After rounding to `SO(3)ⁿ` and local refinement of any lifted result, the
/// returned rotations undergo their own rank-three certificate test.
///
/// Trust-region tests use `κ_max` as the unit of cost so that changing every
/// weight by the same factor preserves their meaning. Level costs, gradients
/// and certificates are reported in the original weight units.
///
/// By default the trust region reuses one incomplete LDLᵀ factor of the scalar
/// graph across all levels. Its storage is linear in the nodes and edges.
/// [Disabling preconditioning](ShonanOptions::precondition) leaves the objective,
/// trust-region norm, gradient tolerance and certificate test unchanged.
///
/// The positive-definiteness test runs on a [`LinearSolver`]: [`SparseLdlt`] by default,
/// `FaerCholesky` (feature `faer`) for large unstructured graphs.
///
/// Both modes can be run from the same initial rotations to compare CG counts.
///
/// ```
/// use liebe::{LieGroup, So3, Vec3};
/// use liebe_solve::global::{RotationGraph, Shonan, ShonanOptions};
///
/// let mut graph = RotationGraph::new(3);
/// graph.add(0, 1, So3::IDENTITY, 1.0);
/// graph.add(1, 2, So3::IDENTITY, 2.0);
/// let initial = [So3::IDENTITY, So3::exp(Vec3::unit(2) * 0.1), So3::IDENTITY];
/// for precondition in [false, true] {
///     let options = ShonanOptions { precondition, ..ShonanOptions::default() };
///     let solution = Shonan::new(options).solve_from(&graph, &initial);
///     assert!(solution.certified());
///     assert!(solution.levels()[0].inner_iterations() > 0);
/// }
/// ```
#[derive(Clone, Debug)]
pub struct Shonan<L = SparseLdlt<f64>> {
    options: ShonanOptions,
    solver: L,
}

impl Default for Shonan<SparseLdlt<f64>> {
    fn default() -> Self {
        Self::new(ShonanOptions::default())
    }
}

impl Shonan<SparseLdlt<f64>> {
    /// Shonan with the given options and the dependency-free sparse solver.
    pub const fn new(options: ShonanOptions) -> Self {
        Self { options, solver: SparseLdlt::new() }
    }
}

impl<L: LinearSolver<f64>> Shonan<L> {
    /// Shonan certifying with `solver`.
    pub const fn with_solver(options: ShonanOptions, solver: L) -> Self {
        Self { options, solver }
    }

    /// Runs the staircase from the chordal initialization of `graph`.
    ///
    /// # Panics
    /// If the graph is not connected.
    pub fn solve(&mut self, graph: &RotationGraph) -> ShonanSolution {
        let initial = graph.chordal();
        self.solve_from(graph, &initial)
    }

    /// Runs the staircase from `initial` and tests the returned rotations.
    ///
    /// # Panics
    /// If `initial.len() != graph.len()`.
    pub fn solve_from(&mut self, graph: &RotationGraph, initial: &[So3<f64>]) -> ShonanSolution {
        assert_eq!(initial.len(), graph.len(), "one rotation per node");
        let laplacian = graph.laplacian();
        let options = self.options;
        let (rotations, levels) = options.staircase(graph, &laplacian, initial, |lambda, shift| {
            self.factorizes_shifted(graph, &laplacian, lambda, shift)
        });
        let last = levels[levels.len() - 1];
        let certificate =
            if last.rank == 3 { last.certificate } else { self.certify(graph, &rotations) };
        ShonanSolution { cost: graph.cost(&rotations), rotations, certificate, levels }
    }

    /// Tests a numerical bound on the chordal cost of `rotations`.
    ///
    /// For any rotations, `Λᵢ = sym((LZ)ᵢ Zᵢᵀ)` gives `tr Λ = tr(ZᵀLZ)`.
    /// A positive-definite `L − Λ + ηI` therefore bounds suboptimality by
    /// `3nη`. This test can succeed away from a stationary point.
    ///
    /// # Panics
    /// If `rotations.len() != graph.len()`.
    pub fn certify(&mut self, graph: &RotationGraph, rotations: &[So3<f64>]) -> Certificate {
        assert_eq!(rotations.len(), graph.len(), "one rotation per node");
        let z = Lifted::from_rotations(rotations);
        let laplacian = graph.laplacian();
        let options = self.options;
        options
            .certify_lifted(graph, &laplacian, &z, |lambda, shift| {
                self.factorizes_shifted(graph, &laplacian, lambda, shift)
            })
            .0
    }

    /// Whether `S + η I = L − Λ + η I` has an `LDLᵀ` factorization with positive pivots.
    fn factorizes_shifted(
        &mut self,
        graph: &RotationGraph,
        laplacian: &Connection,
        multipliers: &[Mat3<f64>],
        shift: f64,
    ) -> bool {
        let n = laplacian.len();
        let pattern =
            Pattern::new(core::iter::repeat_n(3, n), graph.edges().iter().map(|e| (e.from, e.to)));
        let mut s = self.solver.allocate(&pattern);
        for i in 0..n {
            let block = Mat3::identity() * laplacian.degree[i] - multipliers[i];
            s.add(Block { row: 3 * i, col: 3 * i, cols: 3, values: block.as_flattened() });
        }
        for e in graph.edges() {
            // L_from,to = −κ R̃; keep the block at or above the diagonal.
            let block = e.rotation.to_matrix() * -e.weight;
            let (row, col, block) = if e.from < e.to {
                (e.from, e.to, block)
            } else {
                (e.to, e.from, block.transpose())
            };
            s.add(Block { row: 3 * row, col: 3 * col, cols: 3, values: block.as_flattened() });
        }
        let ones = vec![1.0; 3 * n];
        let mut x = vec![0.0; 3 * n];
        self.solver.solve(&s, &vec![shift; 3 * n], &ones, &mut x).is_ok()
    }
}

impl ShonanOptions {
    /// Minimizes `tr(Zᵀ Q Z)` at successive ranks, then rounds and refines in three dimensions.
    ///
    /// Each problem supplies its sparse test for `Q − Λ + ηI ≻ 0`. All other operations
    /// need only products with `Q`, even when the Schur complement is dense.
    pub(super) fn staircase(
        &self,
        graph: &RotationGraph,
        laplacian: &impl Quadratic,
        initial: &[So3<f64>],
        mut factorizes: impl FnMut(&[Mat3<f64>], f64) -> bool,
    ) -> (Vec<So3<f64>>, Vec<Level>) {
        let stop = self.stopping(graph);
        let mut z = Lifted::from_rotations(initial);
        let mut levels = Vec::new();
        loop {
            let minimum = trust_region::minimize(laplacian, z, &stop);
            // Even at rank three, projection and anchoring change the last
            // bits. Test the actual rotations before reusing their certificate.
            let rotations = (minimum.z.p == 3).then(|| round(&minimum.z));
            let projected = rotations.as_deref().map(Lifted::from_rotations);
            let candidate = projected.as_ref().unwrap_or(&minimum.z);
            let (certificate, negative_pair) =
                self.certify_lifted(graph, laplacian, candidate, &mut factorizes);
            levels.push(Level {
                rank: minimum.z.p,
                cost: minimum.cost,
                gradient_norm: minimum.gradient_norm,
                iterations: minimum.iterations,
                inner_iterations: minimum.inner_iterations,
                certificate,
            });
            let escape =
                negative_pair.filter(|_| !certificate.certified && minimum.z.p < self.max_rank);
            if let Some(pair) = escape {
                z = escape_saddle(laplacian, candidate, pair.vector());
                continue;
            }
            if let Some(rotations) = rotations {
                return (rotations, levels);
            }
            // Reuse the graph factor at the standalone refinement tolerances.
            let refine = Self::default().stopping_with(graph, stop.preconditioner);
            let rotations = graph.refine_with(&round(candidate), laplacian, &refine);
            return (rotations, levels);
        }
    }

    /// Certificate of `z` and the Ritz pair if Lanczos found negative curvature.
    fn certify_lifted(
        &self,
        graph: &RotationGraph,
        laplacian: &impl Quadratic,
        z: &Lifted,
        mut factorizes: impl FnMut(&[Mat3<f64>], f64) -> bool,
    ) -> (Certificate, Option<Eigenpair>) {
        let multipliers = laplacian.apply(z).symmetric_products(z);
        let tolerance = self.certificate_tolerance * graph.max_weight();
        let certified = factorizes(&multipliers, tolerance);
        // Use the trust region's cost unit. Otherwise tiny edge weights alone
        // can trigger the Lanczos breakdown test after the first product.
        let scale = graph.weight_scale();
        let apply = |x: &[f64]| {
            let x = Lifted { p: 1, data: x.to_vec() };
            let mut sx = laplacian.certificate_apply(&multipliers, &x);
            for entry in &mut sx.data {
                *entry /= scale;
            }
            sx.data
        };
        // At most nine passes, targeting roughly √ε in normalized cost units.
        // Lanczos only needs a descent direction. The factorization decides certification.
        const RESTARTS: usize = 8;
        const RITZ_TOLERANCE: f64 = 1e-8;
        let start = start_vector(3 * graph.len());
        let pair = smallest_eigenpair(apply, &start, self.lanczos_basis, RESTARTS, RITZ_TOLERANCE);
        let theta = pair.value();
        let certificate = Certificate { certified, min_eigenvalue: theta * scale, tolerance };
        (certificate, (theta < 0.0).then_some(pair))
    }
}

/// Starts rank `p + 1` from `[Z | 0]` moved along the negative-curvature direction `[0 | v]`.
///
/// `[Z | 0]` is a critical point at rank `p + 1` too, with the same cost; along `[0 | v]`
/// the cost falls like `α² vᵀ S v < 0`, so a backtracking search on `α` finds a strict decrease.
fn escape_saddle(laplacian: &impl Quadratic, z: &Lifted, v: &[f64]) -> Lifted {
    let base = z.widened();
    let p = base.p;
    let mut direction = Lifted::zeros(base.blocks(), p);
    for (row, vi) in direction.data.chunks_exact_mut(p).zip(v) {
        row[p - 1] = *vi;
    }
    let cost = |x: &Lifted| x.dot(&laplacian.apply(x));
    let f0 = cost(&base);
    let mut alpha = (base.blocks() as f64).sqrt();
    for _ in 0..60 {
        let candidate = base.retract(&direction.scaled(alpha));
        if cost(&candidate) < f0 {
            return candidate;
        }
        alpha *= 0.5;
    }
    base
}

/// Rounds a lifted estimate to rotations: the best rank-3 approximation `Y = Z B₃` (top
/// right singular vectors of `Z`), the reflection that makes most blocks proper, then the
/// nearest rotation of each block.
fn round(z: &Lifted) -> Vec<So3<f64>> {
    let (n, p) = (z.blocks(), z.p);
    let rows = z.data.chunks_exact(p);
    let mut gram = vec![0.0; p * p];
    for row in rows.clone() {
        for a in 0..p {
            for b in 0..p {
                gram[a * p + b] += row[a] * row[b];
            }
        }
    }
    let (_, vectors) = symmetric_eigen(&gram, p);
    // Columns p−1, p−2, p−3 hold the three largest eigenvalues.
    let top = |r: usize, k: usize| vectors[r * p + (p - 1 - k)];
    let mut y: Vec<f64> = rows
        .flat_map(|row| (0..3).map(move |k| (0..p).map(|r| row[r] * top(r, k)).sum::<f64>()))
        .collect();
    let improper =
        (0..n).filter(|&i| block_transpose(&y[9 * i..9 * i + 9]).determinant() < 0.0).count();
    if 2 * improper > n {
        y.as_chunks_mut::<3>().0.iter_mut().for_each(|row| row[2] = -row[2]);
    }
    anchored(
        &(0..n)
            .map(|i| nearest_rotation(&block_transpose(&y[9 * i..9 * i + 9])))
            .collect::<Vec<_>>(),
    )
}

/// A fixed, generic start for Lanczos (no symmetry with the graph's structure).
fn start_vector(dim: usize) -> Vec<f64> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}
