//! `Sim(3)` similarity transforms (§3.3).
//!
//! Storage `(R, t, s)` with `s > 0`, acting as `p ↦ sRp + t`: scale first, then the rigid motion.
//! The tangent is `ζ = [v; ω; σ]` with `σ = ln s`, i.e. `ζ^ = [[[ω]× + σI, v], [0, 0]]` in the
//! homogeneous `4 × 4` representation `[[sR, t], [0, 1]]`.
//!
//! M1 scope: group operations, exp/log, adjoint, ⊞/⊟. Analytic `7 × 7` Jacobians are deferred.

use core::ops::Mul;

use crate::Scalar;
use crate::lie::{LieAlgebra, LieGroup};
use crate::linalg::{Mat3, Matrix, Vec3, Vector};
use crate::se3::Se3;
use crate::series::sim3_w;
use crate::so3::So3;

/// A similarity transform. Invariant: `scale > 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sim3<S: Scalar> {
    rotation: So3<S>,
    translation: Vec3<S>,
    scale: S,
}

impl<S: Scalar> Sim3<S> {
    /// The identity transform.
    pub const IDENTITY: Self =
        Self { rotation: So3::IDENTITY, translation: Vector([S::ZERO; 3]), scale: S::ONE };

    /// The transform `p ↦ scale · rotation · p + translation`. `scale` must be positive.
    #[inline]
    pub fn new(rotation: So3<S>, translation: Vec3<S>, scale: S) -> Self {
        debug_assert!(scale > S::ZERO && scale.is_finite(), "scale must be positive: {scale:?}");
        Self { rotation, translation, scale }
    }

    /// The rotation `R`.
    #[inline(always)]
    pub const fn rotation(&self) -> So3<S> {
        self.rotation
    }

    /// The translation `t`.
    #[inline(always)]
    pub const fn translation(&self) -> Vec3<S> {
        self.translation
    }

    /// The scale `s > 0`.
    #[inline(always)]
    pub const fn scale(&self) -> S {
        self.scale
    }

    /// The rigid part `p ↦ Rp + t`, dropping the scale.
    #[inline]
    pub fn project_se3(&self) -> Se3<S> {
        Se3::from_rotation_translation(self.rotation, self.translation)
    }
}

impl<S: Scalar> LieGroup<7> for Sim3<S> {
    type Scalar = S;

    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    /// `(R, t, s)⁻¹ = (Rᵀ, −Rᵀt/s, 1/s)`.
    #[inline]
    fn inverse(&self) -> Self {
        let rotation = self.rotation.inverse();
        let scale = S::ONE / self.scale;
        Self { rotation, translation: -(rotation * self.translation) * scale, scale }
    }

    /// `exp(ζ) = (exp(ω), W(σ, ω) v, eᶠ)` with `W v = A v + B ω × v + C ω × (ω × v)`.
    #[inline]
    fn exp(zeta: Vector<S, 7>) -> Self {
        let (v, omega, sigma) = split(zeta);
        let (a, b, c) = sim3_w(sigma, omega.norm());
        let omega_v = omega.cross(&v);
        let translation = v * a + omega_v * b + omega.cross(&omega_v) * c;
        Self { rotation: So3::exp(omega), translation, scale: sigma.exp() }
    }

    /// `log(R, t, s) = [W(σ, ω)⁻¹ t; log R; ln s]`.
    #[inline]
    fn log(&self) -> Vector<S, 7> {
        let omega = self.rotation.log();
        let sigma = self.scale.ln();
        let v = solve(&w(sigma, omega), self.translation);
        join(v, omega, sigma)
    }

    /// `Ad = [[sR, [t]×R, −t], [0, R, 0], [0, 0, 1]]`.
    #[inline]
    fn adjoint(&self) -> Matrix<S, 7, 7> {
        let r = self.rotation.matrix();
        let t = self.translation;
        let mut ad = Matrix::zeros();
        ad.set_block(0, 0, &(r * self.scale));
        ad.set_block(0, 3, &(t.skew() * r));
        ad.set_block(0, 6, &Matrix::<S, 3, 1>::from_fn(|i, _| -t[i]));
        ad.set_block(3, 3, &r);
        ad[6][6] = S::ONE;
        ad
    }
}

impl<S: Scalar> LieAlgebra<7> for Sim3<S> {
    /// `ad_ζ = [[[ω]× + σI, [v]×, −v], [0, [ω]×, 0], [0, 0, 0]]`, the derivative of `Ad` at the
    /// identity: `[ζ₁, ζ₂] = [([ω₁]× + σ₁)v₂ − ([ω₂]× + σ₂)v₁; ω₁ × ω₂; 0]`.
    #[inline]
    fn ad(zeta: Vector<S, 7>) -> Matrix<S, 7, 7> {
        let (v, omega, sigma) = split(zeta);
        let w = omega.skew();
        let mut ad = Matrix::zeros();
        ad.set_block(0, 0, &(w + Mat3::identity() * sigma));
        ad.set_block(0, 3, &v.skew());
        ad.set_block(0, 6, &Matrix::<S, 3, 1>::from_fn(|i, _| -v[i]));
        ad.set_block(3, 3, &w);
        ad
    }
}

/// `(R₁, t₁, s₁)(R₂, t₂, s₂) = (R₁R₂, s₁R₁t₂ + t₁, s₁s₂)`.
impl<S: Scalar> Mul for Sim3<S> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            rotation: self.rotation * rhs.rotation,
            translation: self * rhs.translation,
            scale: self.scale * rhs.scale,
        }
    }
}

/// `p ↦ sRp + t`.
impl<S: Scalar> Mul<Vec3<S>> for Sim3<S> {
    type Output = Vec3<S>;

    #[inline]
    fn mul(self, p: Vec3<S>) -> Vec3<S> {
        self.rotation * p * self.scale + self.translation
    }
}

/// `ζ ↦ (v, ω, σ)`.
#[inline(always)]
const fn split<S: Scalar>(zeta: Vector<S, 7>) -> (Vec3<S>, Vec3<S>, S) {
    let [vx, vy, vz, wx, wy, wz, sigma] = zeta.0;
    (Vector([vx, vy, vz]), Vector([wx, wy, wz]), sigma)
}

/// `(v, ω, σ) ↦ ζ`.
#[inline(always)]
const fn join<S: Scalar>(v: Vec3<S>, omega: Vec3<S>, sigma: S) -> Vector<S, 7> {
    let ([vx, vy, vz], [wx, wy, wz]) = (v.0, omega.0);
    Vector([vx, vy, vz, wx, wy, wz, sigma])
}

/// `W(σ, ω) = A I + B [ω]× + C [ω]×²`.
#[inline(always)]
fn w<S: Scalar>(sigma: S, omega: Vec3<S>) -> Mat3<S> {
    let (a, b, c) = sim3_w(sigma, omega.norm());
    let k = omega.skew();
    Mat3::identity() * a + k * b + (k * k) * c
}

/// `W⁻¹ t` by Cramer's rule: the rows of `W⁻¹` are `(c₁ × c₂, c₂ × c₀, c₀ × c₁)/det W` for the
/// columns `cᵢ` of `W`.
///
/// The structured inverse `W⁻¹ = a I + b [ω]× + c [ω]×²` would add another removable singularity
/// at `θ = 0`; Cramer needs no branch and is well conditioned here, since
/// `det W = A |φ(σ + iθ)|² > 0` for `θ ≤ π` (see [`sim3_w`]).
#[inline(always)]
fn solve<S: Scalar>(w: &Mat3<S>, t: Vec3<S>) -> Vec3<S> {
    let [c0, c1, c2] = w.transpose().0.map(Vector);
    let (r0, r1, r2) = (c1.cross(&c2), c2.cross(&c0), c0.cross(&c1));
    Vector([r0.dot(&t), r1.dot(&t), r2.dot(&t)]) * (S::ONE / c0.dot(&r0))
}
