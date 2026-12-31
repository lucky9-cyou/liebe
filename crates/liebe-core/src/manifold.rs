//! Manifolds with a local retraction `⊞` and its inverse `⊟` (§6.1).
//!
//! Every manifold has fixed-size tangent coordinates `Vector<S, D>`, so Jacobian blocks are
//! `Matrix<S, R, D>` and their shapes are checked at compile time.
//!
//! Lie groups use right perturbation, `x ⊞ δ = x · exp(δ)` (`docs/decisions.md`).
//! Vectors use addition and subtraction in Euclidean space.

use crate::{LieGroup, Scalar, Se3, Se23, Sim3, So3, Vector};

/// A fixed-size tangent vector.
pub trait Tangent: Copy {
    /// Scalar type.
    type Scalar: Scalar;
    /// The untagged `Vector<S, D>` whose dimension `D` equals [`Self::DIM`].
    type Coordinates: Tangent<Scalar = Self::Scalar>;
    /// Dimension of the tangent space.
    const DIM: usize;

    /// The fixed-size coordinates, dropping any frame tags.
    fn coordinates(&self) -> Self::Coordinates;

    /// Restores the tangent type and its frame without changing coordinates.
    fn from_coordinates(coordinates: Self::Coordinates) -> Self;

    /// The vector stored in the first `DIM` entries of `slice`.
    ///
    /// # Panics
    ///
    /// If `slice` has fewer than `DIM` entries.
    fn from_slice(slice: &[Self::Scalar]) -> Self;

    /// The entries as a slice.
    fn as_slice(&self) -> &[Self::Scalar];
}

impl<S: Scalar, const N: usize> Tangent for Vector<S, N> {
    type Scalar = S;
    type Coordinates = Self;
    const DIM: usize = N;

    #[inline(always)]
    fn coordinates(&self) -> Self {
        *self
    }

    #[inline(always)]
    fn from_coordinates(coordinates: Self) -> Self {
        coordinates
    }

    #[inline(always)]
    fn from_slice(slice: &[S]) -> Self {
        Vector::from_fn(|i| slice[i])
    }

    #[inline(always)]
    fn as_slice(&self) -> &[S] {
        &self.0
    }
}

/// A smooth manifold with retraction `x ⊞ δ` and local inverse `x ⊟ y`,
/// such that `y ⊞ (x ⊟ y) = x`.
///
/// ```
/// use liebe_core::{Manifold, So3, Vector};
///
/// fn halfway<M: Manifold<Scalar = f64, Tangent = Vector<f64, 3>>>(a: M, b: M) -> M {
///     a.boxplus(b.boxminus(&a) * 0.5)
/// }
///
/// let delta = Vector([0.0, 0.0, 0.4]);
/// assert_eq!(halfway(Vector::zeros(), delta), delta * 0.5);
/// let base = So3::IDENTITY;
/// let middle = halfway(base, base.boxplus(delta));
/// // A few ulps at unit scale for the two short exp/log round trips.
/// assert!((middle.boxminus(&base) - delta * 0.5).norm() < 4.0 * f64::EPSILON);
/// ```
pub trait Manifold: Copy + 'static {
    /// Scalar type.
    type Scalar: Scalar;
    /// Tangent vector, possibly tagged with its coordinate frame.
    type Tangent: Tangent<Scalar = Self::Scalar>;

    /// The retraction `self ⊞ δ`.
    fn boxplus(&self, delta: Self::Tangent) -> Self;

    /// The local inverse `self ⊟ other`, expressed in the chart at `other`.
    fn boxminus(&self, other: &Self) -> Self::Tangent;
}

/// Right perturbations `x ⊞ δ = x · exp(δ)` and `x ⊟ y = log(y⁻¹ · x)`.
macro_rules! lie_group_manifolds {
    ($($group:ident: $dof:literal),* $(,)?) => {$(
        impl<S: Scalar> Manifold for $group<S> {
            type Scalar = S;
            type Tangent = Vector<S, $dof>;

            #[inline]
            fn boxplus(&self, delta: Vector<S, $dof>) -> Self {
                *self * Self::exp(delta)
            }

            #[inline]
            fn boxminus(&self, other: &Self) -> Vector<S, $dof> {
                (other.inverse() * *self).log()
            }
        }
    )*};
}

lie_group_manifolds!(So3: 3, Se3: 6, Sim3: 7, Se23: 9);

/// Euclidean space `ℝᴺ`: `x ⊞ δ = x + δ`.
impl<S: Scalar, const N: usize> Manifold for Vector<S, N> {
    type Scalar = S;
    type Tangent = Self;

    #[inline(always)]
    fn boxplus(&self, delta: Self) -> Self {
        *self + delta
    }

    #[inline(always)]
    fn boxminus(&self, other: &Self) -> Self {
        *self - *other
    }
}
