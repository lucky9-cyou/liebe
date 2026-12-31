//! Weighted means of group elements.

use super::registration::best_rotation;
use super::{AlignError, normalized_weights};
use crate::{LieGroup, Mat3, Scalar, So3, Vector};

/// Iteration controls for [`mean`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanOptions<S: Scalar> {
    /// Upper bound on fixed-point iterations.
    pub max_iterations: usize,
    /// Stop once the update `‖δ‖ ≤ tolerance · (1 + max ‖xᵢ ⊟ x‖)`.
    pub tolerance: S,
}

impl<S: Scalar> Default for MeanOptions<S> {
    /// 100 iterations, tolerance `64ε` (about `1.4e-14` for `f64`, `7.6e-6` for `f32`).
    fn default() -> Self {
        Self { max_iterations: 100, tolerance: S::lit(64.0) * S::EPSILON }
    }
}

/// The estimate and convergence status from a single call to [`mean`].
///
/// ```
/// use liebe_core::{Se3, Vec3, align::{mean, MeanOptions}};
///
/// let target = Se3::from_translation(Vec3::new(2.0, 0.0, 0.0));
/// let report = mean(&[Se3::IDENTITY, target], None, Se3::IDENTITY, &MeanOptions::default())?;
/// assert!(report.converged());
/// assert_eq!(report.mean().translation(), Vec3::new(1.0, 0.0, 0.0));
/// assert_eq!(report.iterations(), 2);
/// assert_eq!(report.step(), 0.0);
/// # Ok::<(), liebe_core::align::AlignError>(())
/// ```
///
/// ```compile_fail,E0616
/// # use liebe_core::{So3, align::MeanReport};
/// # fn replace_estimate(mut report: MeanReport<So3<f64>, 3>) {
/// report.mean = So3::IDENTITY;
/// # }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanReport<G: LieGroup<DOF>, const DOF: usize> {
    mean: G,
    iterations: usize,
    step: G::Scalar,
    converged: bool,
}

impl<G: LieGroup<DOF>, const DOF: usize> MeanReport<G, DOF> {
    /// The final estimate, or the initial value if no update was applied.
    pub const fn mean(&self) -> G {
        self.mean
    }

    /// Number of iterations attempted.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Norm of the last attempted update `δ`, or positive infinity if no iteration ran.
    pub const fn step(&self) -> G::Scalar {
        self.step
    }

    /// Whether the update reached the tolerance or the round-off floor.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// The weighted exponential barycenter of `points`: the `x` with `Σ wᵢ log(x⁻¹ xᵢ) = 0`,
/// reached by the fixed-point iteration `x ← x ⊞ Σ wᵢ (xᵢ ⊟ x) / W` from `initial`.
///
/// On `SO(3)` this is the Karcher (Fréchet) mean of the bi-invariant metric. On `SE(3)` and
/// `Sim(3)`, which have no bi-invariant metric, it is the group barycenter of Pennec and
/// Arsigny. Both satisfy `mean(g · xᵢ) = g · mean(xᵢ)` exactly.
///
/// The iteration is Gauss–Newton with the Jacobian `J_l⁻¹(xᵢ ⊟ x)` replaced by `I`; it converges
/// linearly at a rate set by the spread of the data, so start close: [`chordal_mean`] for
/// rotations, or any one element otherwise. Every `xᵢ` must lie within the injectivity radius
/// of `x` (rotation angle below `π`), or its logarithm wraps.
///
/// A non-finite residual norm, step or tolerance stops the iteration before the update.
/// The report retains the previous estimate and indicates non-convergence.
///
/// # Errors
///
/// [`LengthMismatch`](AlignError::LengthMismatch), [`InvalidWeight`](AlignError::InvalidWeight)
/// or [`NoWeight`](AlignError::NoWeight) for bad weights. Non-convergence is not an error: check
/// [`MeanReport::converged`].
pub fn mean<G: LieGroup<DOF>, const DOF: usize>(
    points: &[G],
    weights: Option<&[G::Scalar]>,
    initial: G,
    options: &MeanOptions<G::Scalar>,
) -> Result<MeanReport<G, DOF>, AlignError> {
    let weight = normalized_weights(points.len(), weights)?;
    let mut x = initial;
    let mut previous = G::Scalar::INFINITY;
    for iteration in 1..=options.max_iterations {
        let (delta, spread) = points.iter().enumerate().fold(
            (Vector::zeros(), G::Scalar::ZERO),
            |(delta, spread), (i, xi)| {
                let r = xi.boxminus(&x);
                (delta + r * weight(i), Vector([spread, r.scaled_norm()]).max_abs())
            },
        );
        let step = delta.scaled_norm();
        if !step.is_finite() || !spread.is_finite() || !options.tolerance.is_finite() {
            return Ok(MeanReport { mean: x, iterations: iteration, step, converged: false });
        }
        x = x.boxplus(delta);

        let scale = G::Scalar::ONE + spread;
        // Below √ε a step that no longer shrinks is round-off, not progress.
        let stalled = step >= previous && step <= G::Scalar::EPSILON.sqrt() * scale;
        if step <= options.tolerance * scale || stalled {
            return Ok(MeanReport { mean: x, iterations: iteration, step, converged: true });
        }
        previous = step;
    }
    Ok(MeanReport { mean: x, iterations: options.max_iterations, step: previous, converged: false })
}

/// The chordal mean of rotations: the projection of `Σ wᵢ Rᵢ` onto `SO(3)`.
///
/// It minimizes `Σ wᵢ ‖R − Rᵢ‖²_F` in closed form and lies within `O(spread³)` of the Karcher
/// mean, which makes it the natural starting point for [`mean`].
///
/// # Errors
///
/// [`Degenerate`](AlignError::Degenerate) if `Σ wᵢ Rᵢ` has rank below 2 (for example two
/// antipodal half-turns), plus the weight errors of [`mean`].
pub fn chordal_mean<S: Scalar>(
    rotations: &[So3<S>],
    weights: Option<&[S]>,
) -> Result<So3<S>, AlignError> {
    let weight = normalized_weights(rotations.len(), weights)?;
    let sum = rotations
        .iter()
        .enumerate()
        .fold(Mat3::zeros(), |acc, (i, r)| acc + r.to_matrix() * weight(i));
    best_rotation(&sum).map(|(rotation, _)| rotation)
}
