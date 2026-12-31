//! Manifolds with a local retraction `⊞` and its inverse `⊟` (§6.1).
//!
//! Every manifold has a fixed-size tangent `Vector<S, D>`, so Jacobian blocks are
//! `Matrix<S, R, D>` and their shapes are checked at compile time.
//!
//! Lie groups use right perturbation, `x ⊞ δ = x · exp(δ)` (`docs/decisions.md`).
//! They are listed explicitly rather than through a blanket impl over `LieGroup`:
//! a blanket impl would collide with the Euclidean impl for [`Vector`], since
//! coherence cannot rule out `liebe-core` making `Vector` a `LieGroup` later.

use liebe_core::series::{atan2_over_y, sinc};
use liebe_core::{LieGroup, Matrix, Scalar, Se3, Sim3, So3, Vec3, Vector};

/// A fixed-size tangent vector.
pub trait Tangent: Copy {
    /// Scalar type.
    type Scalar: Scalar;
    /// Dimension of the tangent space.
    const DIM: usize;

    /// The vector stored in the first `DIM` entries of `slice`.
    fn from_slice(slice: &[Self::Scalar]) -> Self;

    /// The entries as a slice.
    fn as_slice(&self) -> &[Self::Scalar];
}

impl<S: Scalar, const N: usize> Tangent for Vector<S, N> {
    type Scalar = S;
    const DIM: usize = N;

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
pub trait Manifold: Copy + 'static {
    /// Scalar type.
    type Scalar: Scalar;
    /// Tangent vector, `Vector<S, D>` for a `D`-dimensional manifold.
    type Tangent: Tangent<Scalar = Self::Scalar>;

    /// The retraction `self ⊞ δ`.
    fn boxplus(&self, delta: Self::Tangent) -> Self;

    /// The local inverse `self ⊟ other`, expressed in the chart at `other`.
    fn boxminus(&self, other: &Self) -> Self::Tangent;
}

/// Lie groups delegate to their right retraction `x · exp(δ)`.
macro_rules! lie_group_manifolds {
    ($($group:ident: $dof:literal),* $(,)?) => {$(
        impl<S: Scalar> Manifold for $group<S> {
            type Scalar = S;
            type Tangent = Vector<S, $dof>;

            #[inline]
            fn boxplus(&self, delta: Vector<S, $dof>) -> Self {
                LieGroup::boxplus(self, delta)
            }

            #[inline]
            fn boxminus(&self, other: &Self) -> Vector<S, $dof> {
                LieGroup::boxminus(self, other)
            }
        }
    )*};
}

lie_group_manifolds!(So3: 3, Se3: 6, Sim3: 7);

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

/// A strictly positive scalar with the multiplicative chart `ρ ⊞ δ = ρ eᵟ`.
///
/// Positivity holds for every step, so no constraint is needed in the solver.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct PositiveScalar<S>(S);

impl<S: Scalar> PositiveScalar<S> {
    /// `ρ`, which must be positive and finite.
    ///
    /// # Panics
    /// If `rho` is not positive and finite.
    #[inline]
    pub fn new(rho: S) -> Self {
        Self::try_new(rho).expect("PositiveScalar requires 0 < ρ < ∞")
    }

    /// `ρ` if it is positive and finite.
    #[inline]
    pub fn try_new(rho: S) -> Option<Self> {
        (rho > S::ZERO && rho.is_finite()).then_some(Self(rho))
    }

    /// The value `ρ`.
    #[inline(always)]
    pub const fn get(self) -> S {
        self.0
    }
}

impl<S: Scalar> Manifold for PositiveScalar<S> {
    type Scalar = S;
    type Tangent = Vector<S, 1>;

    /// `ρ eᵟ`, kept inside the normal range of `S` so that a huge step cannot
    /// underflow to `0` or overflow to `∞`. A NaN step stays NaN, so the solver
    /// sees a non-finite trial and rejects it rather than a silently valid value.
    #[inline]
    fn boxplus(&self, delta: Vector<S, 1>) -> Self {
        let rho = self.0 * delta[0].exp();
        // Comparisons are false for NaN, which therefore falls through unchanged.
        Self(if rho < S::MIN_POSITIVE {
            S::MIN_POSITIVE
        } else if rho > S::MAX {
            S::MAX
        } else {
            rho
        })
    }

    #[inline]
    fn boxminus(&self, other: &Self) -> Vector<S, 1> {
        Vector([(self.0 / other.0).ln()])
    }
}

/// A unit vector `x ∈ S²`, with chart `x ⊞ δ = exp_x(B(x) δ)`.
///
/// `B(x)` is the orthonormal tangent basis of Duff et al. (2017): it is defined
/// for every `x`, including `−e₃`, and `⊞`/`⊟` always use the basis at the same
/// base point, so its seam at `z = 0` never shows up in a step.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct S2<S: Scalar>(Vec3<S>);

impl<S: Scalar> S2<S> {
    /// The direction of `v`, which must be nonzero and finite.
    ///
    /// # Panics
    /// If `v` is zero or not finite.
    #[inline]
    pub fn new(v: Vec3<S>) -> Self {
        Self::try_new(v).expect("S2 requires a nonzero finite vector")
    }

    /// The direction of `v` if it is nonzero and finite.
    #[inline]
    pub fn try_new(v: Vec3<S>) -> Option<Self> {
        let norm = v.norm();
        (norm > S::ZERO && norm.is_finite()).then(|| Self(v * (S::ONE / norm)))
    }

    /// The unit vector.
    #[inline(always)]
    pub const fn get(self) -> Vec3<S> {
        self.0
    }

    /// The orthonormal tangent basis `B(x) = [b₁ b₂]`, with `b₁ × b₂ = x`.
    #[inline]
    pub fn basis(&self) -> Matrix<S, 3, 2> {
        let [x, y, z] = self.0.0;
        let sign = S::ONE.copysign(z);
        let a = -S::ONE / (sign + z);
        let b = x * y * a;
        Matrix([[S::ONE + sign * x * x * a, b], [sign * b, sign + y * y * a], [-sign * x, -y]])
    }
}

impl<S: Scalar> Manifold for S2<S> {
    type Scalar = S;
    type Tangent = Vector<S, 2>;

    /// `exp_x(v) = cos‖v‖ x + (sin‖v‖/‖v‖) v` with `v = B(x) δ`.
    ///
    /// The result is unit up to rounding and is renormalized without a check: a
    /// non-finite step yields NaN (as for [`Vector`]) instead of panicking, so the
    /// solver rejects that trial through its gain ratio.
    #[inline]
    fn boxplus(&self, delta: Vector<S, 2>) -> Self {
        let v = self.basis() * delta;
        let theta = v.norm();
        let w = self.0 * theta.cos() + v * sinc(theta);
        Self(w * (S::ONE / w.norm()))
    }

    /// `B(y)ᵀ log_y(x)` with `log_y(x) = θ u/‖u‖`, `u = x − (y·x) y`, `θ = atan2(‖u‖, y·x)`.
    #[inline]
    fn boxminus(&self, other: &Self) -> Vector<S, 2> {
        let (x, y) = (self.0, other.0);
        let cos = y.dot(&x);
        let u = x - y * cos;
        let sin = u.norm();
        let log = if cos >= S::ZERO {
            u * atan2_over_y(sin, cos)
        } else if sin > S::EPSILON {
            u * (sin.atan2(cos) / sin)
        } else {
            // Antipodal: every direction is a shortest geodesic; take the first basis vector.
            return Vector([S::PI, S::ZERO]);
        };
        other.basis().transpose() * log
    }
}

/// A point as a unit bearing and a positive inverse distance `ρ` along it,
/// `p = bearing / ρ` (§6.1). Far points stay well conditioned as `ρ → 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseDepth<S: Scalar> {
    /// Unit direction from the anchor.
    pub bearing: S2<S>,
    /// Inverse distance along `bearing`.
    pub rho: PositiveScalar<S>,
}

impl<S: Scalar> InverseDepth<S> {
    /// The landmark at Euclidean position `p ≠ 0` relative to the anchor.
    #[inline]
    pub fn from_point(p: Vec3<S>) -> Self {
        Self { bearing: S2::new(p), rho: PositiveScalar::new(S::ONE / p.norm()) }
    }

    /// The Euclidean position `bearing / ρ`.
    #[inline]
    pub fn point(&self) -> Vec3<S> {
        self.bearing.get() * (S::ONE / self.rho.get())
    }
}

/// Tangent `[δ_bearing; δ_ρ]`.
impl<S: Scalar> Manifold for InverseDepth<S> {
    type Scalar = S;
    type Tangent = Vector<S, 3>;

    #[inline]
    fn boxplus(&self, delta: Vector<S, 3>) -> Self {
        Self {
            bearing: self.bearing.boxplus(delta.segment(0)),
            rho: self.rho.boxplus(delta.segment(2)),
        }
    }

    #[inline]
    fn boxminus(&self, other: &Self) -> Vector<S, 3> {
        let [b0, b1] = self.bearing.boxminus(&other.bearing).0;
        let [r] = self.rho.boxminus(&other.rho).0;
        Vector([b0, b1, r])
    }
}
