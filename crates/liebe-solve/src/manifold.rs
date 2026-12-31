//! Manifolds for directions, positive scalars and inverse-depth landmarks.

use liebe::series::sinc;
use liebe::{Manifold, Matrix, Scalar, Vec3, Vector};

/// A strictly positive scalar with the multiplicative chart `ρ ⊞ δ = ρ eᵟ`.
///
/// Positivity holds for every step, so no constraint is needed in the solver.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
#[repr(transparent)]
#[must_use]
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
    pub const fn value(self) -> S {
        self.0
    }
}

impl<S: Scalar> Manifold for PositiveScalar<S> {
    type Scalar = S;
    type Tangent = Vector<S, 1>;

    /// `ρ eᵟ`, saturated to the normal range of `S`. A subnormal starting value
    /// permits positive subnormal results, so a zero step always preserves `ρ`.
    /// A NaN step stays NaN and the solver rejects the trial.
    #[inline]
    fn boxplus(&self, delta: Vector<S, 1>) -> Self {
        let factor = delta[0].exp();
        let rho = if factor < S::MIN_POSITIVE || factor > S::MAX {
            // Even a step between the smallest subnormal and MAX has a normal
            // fourth root. Apply each factor to ρ before forming the next product.
            let quarter = (delta[0] * S::lit(0.25)).exp();
            self.0 * quarter * quarter * quarter * quarter
        } else {
            self.0 * factor
        };
        let lower =
            if self.0 < S::MIN_POSITIVE { S::MIN_POSITIVE * S::EPSILON } else { S::MIN_POSITIVE };
        // Comparisons are false for NaN, which therefore falls through unchanged.
        Self(if rho < lower {
            lower
        } else if rho > S::MAX {
            S::MAX
        } else {
            rho
        })
    }

    #[inline]
    fn boxminus(&self, other: &Self) -> Vector<S, 1> {
        let ratio = self.0 / other.0;
        // Keep the ratio near unity, where subtracting logarithms loses digits.
        Vector([if ratio < S::MIN_POSITIVE || ratio > S::MAX {
            self.0.ln() - other.0.ln()
        } else {
            ratio.ln()
        }])
    }
}

/// A unit vector `x ∈ S²`, with chart `x ⊞ δ = exp_x(B(x) δ)`.
///
/// `B(x)` is the orthonormal tangent basis of Duff et al. (2017): it is defined
/// for every `x`, including `−e₃`, and `⊞`/`⊟` always use the basis at the same
/// base point, so its seam at `z = 0` never shows up in a step.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
#[must_use]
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
    pub const fn direction(self) -> Vec3<S> {
        self.0
    }

    /// The orthonormal tangent basis `B(x) = [b₁ b₂]`, with `b₁ × b₂ = x`.
    #[inline]
    pub fn basis(&self) -> Matrix<S, 3, 2> {
        self.0.tangent_basis()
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

    /// `B(y)ᵀ log_y(x) = θ u/‖u‖`, where `u = B(y)ᵀ x` and `θ = atan2(‖u‖, y·x)`.
    /// At the antipode the first basis vector selects a shortest geodesic.
    #[inline]
    fn boxminus(&self, other: &Self) -> Vector<S, 2> {
        let (x, y) = (self.0, other.0);
        let cos = y.dot(&x);
        // Bᵀy = 0. Project the shorter chord so x = ±y cancels exactly even when
        // rounding the unit vectors has moved their squared norms away from one.
        let chord = x - y * S::ONE.copysign(cos);
        let u = other.basis().transpose() * chord;
        if u == Vector::zeros() {
            return if cos < S::ZERO { Vector([S::PI, S::ZERO]) } else { Vector::zeros() };
        }
        // Scale before squaring. Near the cut θ/‖u‖ can overflow even for a finite log.
        let scale = u.max_abs();
        let scaled = u.map(|v| v / scale);
        let length = scaled.norm();
        let theta = (length * scale).atan2(cos);
        scaled * (theta / length)
    }
}

/// A point as a unit bearing and a positive inverse distance `ρ` along it,
/// `p = bearing / ρ` (§6.1). Far points stay well conditioned as `ρ → 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct InverseDepth<S: Scalar> {
    /// Unit direction from the anchor.
    pub bearing: S2<S>,
    /// Inverse distance along `bearing`.
    pub rho: PositiveScalar<S>,
}

impl<S: Scalar> InverseDepth<S> {
    /// The landmark at Euclidean position `p ≠ 0` relative to the anchor.
    ///
    /// # Panics
    /// If the norm of `p` or its reciprocal is zero or non-finite.
    #[inline]
    pub fn from_point(p: Vec3<S>) -> Self {
        Self { bearing: S2::new(p), rho: PositiveScalar::new(S::ONE / p.norm()) }
    }

    /// The Euclidean position `bearing / ρ`.
    #[inline]
    pub fn point(&self) -> Vec3<S> {
        self.bearing.direction() * (S::ONE / self.rho.value())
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
