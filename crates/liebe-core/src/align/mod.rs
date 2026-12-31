//! Point-set registration and means on Lie groups (roadmap: `liebe_core::align`).
//!
//! - [`Alignment`]: the weighted second moments of paired points, solved in closed form for the
//!   best rotation (Kabsch), rigid motion or similarity (Umeyama, 1991).
//! - [`mean`]: the weighted exponential barycenter of group elements, `Σ wᵢ log(x⁻¹ xᵢ) = 0`,
//!   which is the Karcher (Fréchet) mean on `SO(3)`; [`chordal_mean`] is its closed-form
//!   initializer for rotations.
//!
//! Everything works on slices and allocates nothing.

mod mean;
mod registration;

use core::fmt;

pub use mean::{MeanOptions, MeanReport, chordal_mean, mean};
pub use registration::Alignment;

use crate::Scalar;
use crate::linalg::max_abs;

/// Why an alignment or mean could not be computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignError {
    /// The point, element or weight slices have different lengths.
    LengthMismatch,
    /// A weight is negative or not finite.
    InvalidWeight,
    /// There are no points, or every weight is zero.
    NoWeight,
    /// The data leave the answer undetermined: the points are coincident or collinear, or the
    /// rotations average to a rank-deficient matrix.
    Degenerate,
}

impl fmt::Display for AlignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::LengthMismatch => "inputs have different lengths",
            Self::InvalidWeight => "a weight is negative or not finite",
            Self::NoWeight => "no points, or every weight is zero",
            Self::Degenerate => "the data do not determine a unique answer",
        })
    }
}

impl core::error::Error for AlignError {}

/// `wₖ / Σ wᵢ`, or `1/n` when unweighted. Dividing by the largest weight first
/// keeps the sum in `[1, n]` even when the original sum or its reciprocal would overflow.
fn normalized_weights<S: Scalar>(
    len: usize,
    weights: Option<&[S]>,
) -> Result<impl Fn(usize) -> S, AlignError> {
    let scale = if let Some(w) = weights {
        if w.len() != len {
            return Err(AlignError::LengthMismatch);
        }
        if w.iter().any(|&x| !(x >= S::ZERO && x.is_finite())) {
            return Err(AlignError::InvalidWeight);
        }
        max_abs(w.iter().copied())
    } else {
        S::ONE
    };
    if len == 0 || scale == S::ZERO {
        return Err(AlignError::NoWeight);
    }
    let scaled = move |k| weights.map_or(S::ONE, |w| w[k] / scale);
    let total = (0..len).fold(S::ZERO, |sum, k| sum + scaled(k));
    let inverse_total = S::ONE / total;
    Ok(move |k| scaled(k) * inverse_total)
}
