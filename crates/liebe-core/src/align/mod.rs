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

/// The weight of item `k`: `weights[k]`, or 1 when unweighted.
#[inline(always)]
fn weight<S: Scalar>(weights: Option<&[S]>, k: usize) -> S {
    weights.map_or(S::ONE, |w| w[k])
}

/// Validates `weights` against `len` items and returns their sum `W > 0`.
fn total_weight<S: Scalar>(len: usize, weights: Option<&[S]>) -> Result<S, AlignError> {
    if let Some(w) = weights {
        if w.len() != len {
            return Err(AlignError::LengthMismatch);
        }
        if w.iter().any(|&x| !(x >= S::ZERO && x.is_finite())) {
            return Err(AlignError::InvalidWeight);
        }
    }
    let total = (0..len).fold(S::ZERO, |acc, k| acc + weight(weights, k));
    if total > S::ZERO { Ok(total) } else { Err(AlignError::NoWeight) }
}
