//! Lie group traits (§3.4).
//!
//! Conventions, fixed in `docs/decisions.md`:
//! - Tangent order is translation, rotation, log-scale: `so3: ω`, `se3: [v; ω]`, `sim3: [v; ω; σ]`.
//! - Perturbation is on the right: `x ⊞ δ = x · exp(δ)` and `x ⊟ y = log(y⁻¹ · x)`.
//! - Adjoint: `g · exp(ξ) · g⁻¹ = exp(Ad_g ξ)`.
//! - `J_r(ξ) = J_l(−ξ)` and `exp(ξ + δ) ≈ exp(ξ) · exp(J_r(ξ) δ)`.
//!
//! The group product is `*`, and acting on a geometric object is `g * x`.

use core::ops::Mul;

use crate::Scalar;
use crate::linalg::{Matrix, Vector};

/// A matrix Lie group of dimension `DOF`.
pub trait LieGroup<const DOF: usize>: Copy + Mul<Output = Self> {
    /// Scalar type.
    type Scalar: Scalar;

    /// The identity element.
    fn identity() -> Self;

    /// The group inverse.
    fn inverse(&self) -> Self;

    /// The exponential map at the identity.
    fn exp(xi: Vector<Self::Scalar, DOF>) -> Self;

    /// The logarithm map, principal branch (rotation angle in `[0, π]`).
    fn log(&self) -> Vector<Self::Scalar, DOF>;

    /// The adjoint matrix `Ad_g`.
    fn adjoint(&self) -> Matrix<Self::Scalar, DOF, DOF>;

    /// Right retraction `self · exp(δ)`.
    #[inline]
    fn boxplus(&self, delta: Vector<Self::Scalar, DOF>) -> Self {
        *self * Self::exp(delta)
    }

    /// Inverse retraction `log(other⁻¹ · self)`, so `other ⊞ (self ⊟ other) = self`.
    #[inline]
    fn boxminus(&self, other: &Self) -> Vector<Self::Scalar, DOF> {
        (other.inverse() * *self).log()
    }
}

/// Closed-form Jacobians of the exponential map.
pub trait LieJacobian<const DOF: usize>: LieGroup<DOF> {
    /// Left Jacobian `J_l(ξ)`.
    fn left_jacobian(xi: Vector<Self::Scalar, DOF>) -> Matrix<Self::Scalar, DOF, DOF>;

    /// Inverse left Jacobian `J_l⁻¹(ξ)`, defined for rotation angle `< 2π`.
    fn left_jacobian_inv(xi: Vector<Self::Scalar, DOF>) -> Matrix<Self::Scalar, DOF, DOF>;

    /// Right Jacobian `J_r(ξ) = J_l(−ξ)`.
    #[inline]
    fn right_jacobian(xi: Vector<Self::Scalar, DOF>) -> Matrix<Self::Scalar, DOF, DOF> {
        Self::left_jacobian(-xi)
    }

    /// Inverse right Jacobian `J_r⁻¹(ξ) = J_l⁻¹(−ξ)`.
    #[inline]
    fn right_jacobian_inv(xi: Vector<Self::Scalar, DOF>) -> Matrix<Self::Scalar, DOF, DOF> {
        Self::left_jacobian_inv(-xi)
    }
}

/// The Lie bracket on the tangent space, as a matrix.
pub trait LieAlgebra<const DOF: usize>: LieGroup<DOF> {
    /// The small adjoint `ad_ξ`, with `ad_ξ η = [ξ, η]`.
    fn ad(xi: Vector<Self::Scalar, DOF>) -> Matrix<Self::Scalar, DOF, DOF>;
}
