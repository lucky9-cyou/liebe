//! Closed-form registration of paired points: Kabsch and Umeyama.

use super::{AlignError, total_weight, weight};
use crate::rot::Svd3;
use crate::{Mat3, Scalar, Se3, Sim3, So3, Vec3, Vector};

/// The weighted second moments of point pairs `pₖ ↦ qₖ`, from which the best rotation, rigid
/// motion and similarity follow in closed form.
///
/// With weights `wₖ ≥ 0` and `W = Σ wₖ`, it keeps the centroids `p̄ = Σ wₖ pₖ / W` and `q̄`,
/// the cross-covariance `C = Σ wₖ (qₖ − q̄)(pₖ − p̄)ᵀ / W` and the source variance
/// `Σ wₖ ‖pₖ − p̄‖² / W`. The moments are centred in a second pass, so points far from the
/// origin lose no precision.
///
/// ```
/// use liebe_core::align::Alignment;
/// use liebe_core::{Se3, So3, Vec3};
///
/// let truth = Se3::from_rotation_translation(
///     So3::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 2.0),
///     Vec3::new(1.0, -2.0, 0.5),
/// );
/// let source = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 1.0)];
/// let target = source.map(|p| truth * p);
///
/// let estimate = Alignment::new(&source, &target, None)?.rigid()?;
/// assert!((estimate.translation() - truth.translation()).norm() < 1e-12);
/// # Ok::<(), liebe_core::align::AlignError>(())
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment<S: Scalar> {
    source_centroid: Vec3<S>,
    target_centroid: Vec3<S>,
    covariance: Mat3<S>,
    source_variance: S,
}

impl<S: Scalar> Alignment<S> {
    /// The moments of `source[k] ↦ target[k]`, weighted by `weights[k]` (all 1 when `None`).
    ///
    /// # Errors
    ///
    /// [`LengthMismatch`](AlignError::LengthMismatch) if the slices differ in length,
    /// [`InvalidWeight`](AlignError::InvalidWeight) for a negative or non-finite weight, and
    /// [`NoWeight`](AlignError::NoWeight) if there are no pairs or every weight is zero.
    pub fn new(
        source: &[Vec3<S>],
        target: &[Vec3<S>],
        weights: Option<&[S]>,
    ) -> Result<Self, AlignError> {
        if source.len() != target.len() {
            return Err(AlignError::LengthMismatch);
        }
        let n = source.len();
        let inverse_total = S::ONE / total_weight(n, weights)?;
        let weighted_sum = |f: &dyn Fn(usize) -> Vec3<S>| {
            (0..n).fold(Vec3::zeros(), |acc, k| acc + f(k) * weight(weights, k)) * inverse_total
        };
        let source_centroid = weighted_sum(&|k| source[k]);
        let target_centroid = weighted_sum(&|k| target[k]);

        let (covariance, variance) = (0..n).fold((Mat3::zeros(), S::ZERO), |(c, v), k| {
            let (p, q) = (source[k] - source_centroid, target[k] - target_centroid);
            let w = weight(weights, k);
            (c + q.outer(&p) * w, v + p.norm_squared() * w)
        });
        Ok(Self {
            source_centroid,
            target_centroid,
            covariance: covariance * inverse_total,
            source_variance: variance * inverse_total,
        })
    }

    /// The rotation `R` minimizing `Σ wₖ ‖R pₖ − qₖ‖²`, with no translation (Kabsch).
    ///
    /// # Errors
    ///
    /// [`Degenerate`](AlignError::Degenerate) if the points and the origin are collinear.
    pub fn rotation(&self) -> Result<So3<S>, AlignError> {
        // Σ wₖ qₖ pₖᵀ / W = C + q̄ p̄ᵀ: the uncentred moment, built without cancellation.
        let moment = self.covariance + self.target_centroid.outer(&self.source_centroid);
        best_rotation(&moment).map(|(rotation, _)| rotation)
    }

    /// The rigid motion `g` minimizing `Σ wₖ ‖g pₖ − qₖ‖²`: `R` from Kabsch on `C`, then
    /// `t = q̄ − R p̄`.
    ///
    /// # Errors
    ///
    /// [`Degenerate`](AlignError::Degenerate) if the source points are coincident or collinear.
    pub fn rigid(&self) -> Result<Se3<S>, AlignError> {
        let (rotation, _) = best_rotation(&self.covariance)?;
        let translation = self.target_centroid - rotation * self.source_centroid;
        Ok(Se3::from_rotation_translation(rotation, translation))
    }

    /// The similarity `g` minimizing `Σ wₖ ‖g pₖ − qₖ‖²` (Umeyama): the same `R`, scale
    /// `s = (σ₁ + σ₂ + d σ₃) / Var(p)` and `t = q̄ − s R p̄`.
    ///
    /// # Errors
    ///
    /// [`Degenerate`](AlignError::Degenerate) if the source points are coincident or collinear,
    /// or the targets are, so the best scale is not positive.
    pub fn similarity(&self) -> Result<Sim3<S>, AlignError> {
        let (rotation, trace) = best_rotation(&self.covariance)?;
        let scale = trace / self.source_variance;
        if !(scale > S::ZERO && scale.is_finite()) {
            return Err(AlignError::Degenerate);
        }
        let translation = self.target_centroid - (rotation * self.source_centroid) * scale;
        Ok(Sim3::new(rotation, translation, scale))
    }
}

/// The rotation `R = U diag(1, 1, d) Vᵀ` maximizing `tr(Rᵀ H)` over `SO(3)`, and that maximum
/// `σ₁ + σ₂ + d σ₃`, where `d = det(U Vᵀ)` keeps reflections out.
///
/// With `σ₂ ≤ √ε σ₁` the rotation about the dominant direction is determined to worse than
/// `√ε`, so it is reported as [`Degenerate`](AlignError::Degenerate) rather than guessed.
pub(super) fn best_rotation<S: Scalar>(h: &Mat3<S>) -> Result<(So3<S>, S), AlignError> {
    let Svd3 { u, sigma, v } = h.svd();
    // Written as a positive test so NaN singular values also count as degenerate.
    let determined = sigma[1] > S::EPSILON.sqrt() * sigma[0];
    if !determined {
        return Err(AlignError::Degenerate);
    }
    let d = S::ONE.copysign((u * v.transpose()).determinant());
    let rotation = u * Mat3::diagonal(&Vector([S::ONE, S::ONE, d])) * v.transpose();
    Ok((So3::from_matrix(&rotation), sigma[0] + sigma[1] + d * sigma[2]))
}
