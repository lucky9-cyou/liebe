//! Extended poses `SE₂(3)` for inertial navigation.
//!
//! The homogeneous matrix has two vector columns, velocity and position, acted on
//! by the same rotation. Tangents follow the same order, `ξ = [v; p; ω]`. Each of
//! `(R, v)` and `(R, p)` projects homomorphically to `SE(3)`, so they share the
//! rotation Jacobian and use independent copies of its translation coupling.

use core::ops::Mul;

use crate::se3::coupling;
use crate::{LieAlgebra, LieGroup, LieJacobian, Mat3, Matrix, Scalar, So3, Vec3, Vector};

/// An attitude `R` with velocity `v` and position `p`, both in the reference frame.
///
/// ```
/// use liebe_core::{LieGroup, Se23, So3, Vec3, Vector};
///
/// let world = Se23::new(So3::IDENTITY, Vec3::new(1., 0., 0.), Vec3::new(0., 0., 2.));
/// let delta = Vector([0., 0., 0., 0.1, 0., 0., 0., 0., 0.]);
/// let next = world * Se23::exp(delta);
/// assert_eq!(next.velocity(), world.velocity());
/// assert_eq!(next.position(), Vec3::new(0.1, 0., 2.));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Se23<S: Scalar> {
    rotation: So3<S>,
    velocity: Vec3<S>,
    position: Vec3<S>,
}

impl<S: Scalar> Se23<S> {
    /// The identity `(I, 0, 0)`.
    pub const IDENTITY: Self = Self::new(So3::IDENTITY, Vector::zeros(), Vector::zeros());

    /// The extended pose `(R, v, p)`.
    #[inline(always)]
    pub const fn new(rotation: So3<S>, velocity: Vec3<S>, position: Vec3<S>) -> Self {
        Self { rotation, velocity, position }
    }

    /// The attitude `R`.
    #[inline(always)]
    pub const fn rotation(&self) -> So3<S> {
        self.rotation
    }

    /// The velocity `v`.
    #[inline(always)]
    pub const fn velocity(&self) -> Vec3<S> {
        self.velocity
    }

    /// The position `p`.
    #[inline(always)]
    pub const fn position(&self) -> Vec3<S> {
        self.position
    }

    /// The homogeneous matrix `[[R, v, p], [0, 1, 0], [0, 0, 1]]`.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<S, 5, 5> {
        let r = self.rotation.to_matrix();
        Matrix::from_fn(|i, j| match (i, j) {
            (3, 3) | (4, 4) => S::ONE,
            (3 | 4, _) => S::ZERO,
            (_, 3) => self.velocity[i],
            (_, 4) => self.position[i],
            _ => r[i][j],
        })
    }

    /// Reads `(R, v, p)` from a valid homogeneous matrix, ignoring the bottom two rows.
    ///
    /// The leading block must be a rotation matrix up to rounding.
    ///
    /// # Panics
    ///
    /// A non-finite rotation block can trigger a debug assertion in [`So3::from_matrix`].
    /// Release builds skip this check.
    #[inline]
    pub fn from_matrix(m: &Matrix<S, 5, 5>) -> Self {
        Self::new(So3::from_matrix(&m.block(0, 0)), m.column(3).segment(0), m.column(4).segment(0))
    }

    /// Removes quaternion norm drift accumulated over a long chain of products.
    #[inline]
    pub fn normalized(&self) -> Self {
        let q = Vector(self.rotation.quaternion()).normalized();
        Self::new(So3::from_unit_quaternion(q.0), self.velocity, self.position)
    }
}

impl<S: Scalar> LieGroup<9> for Se23<S> {
    const IDENTITY: Self = Self::IDENTITY;

    /// `(R, v, p)⁻¹ = (Rᵀ, −Rᵀv, −Rᵀp)`.
    #[inline]
    fn inverse(&self) -> Self {
        let r = self.rotation.inverse();
        Self::new(r, -(r * self.velocity), -(r * self.position))
    }

    /// `exp([v; p; ω]) = (exp ω, J v, J p)` with `J = J_l^{SO(3)}(ω)`.
    #[inline]
    fn exp(xi: Vector<S, 9>) -> Self {
        let (v, p, omega) = split(xi);
        let j = So3::left_jacobian(omega);
        Self::new(So3::exp(omega), j * v, j * p)
    }

    /// `log(R, v, p) = [J⁻¹v; J⁻¹p; ω]` on the principal branch `ω = log R`.
    #[inline]
    fn log(&self) -> Vector<S, 9> {
        let omega = self.rotation.log();
        let j_inv = So3::left_jacobian_inv(omega);
        let mut xi = Vector::zeros();
        xi.set_segment(0, &(j_inv * self.velocity));
        xi.set_segment(3, &(j_inv * self.position));
        xi.set_segment(6, &omega);
        xi
    }

    /// `Ad = [[R, 0, [v]×R], [0, R, [p]×R], [0, 0, R]]`.
    #[inline]
    fn adjoint(&self) -> Matrix<S, 9, 9> {
        let r = self.rotation.to_matrix();
        blocks(r, self.velocity.skew() * r, self.position.skew() * r)
    }
}

impl<S: Scalar> LieAlgebra<9> for Se23<S> {
    /// `ad_ξ = [[W, 0, [v]×], [0, W, [p]×], [0, 0, W]]` with `W = [ω]×`.
    #[inline]
    fn ad(xi: Vector<S, 9>) -> Matrix<S, 9, 9> {
        let (v, p, omega) = split(xi);
        blocks(omega.skew(), v.skew(), p.skew())
    }
}

impl<S: Scalar> LieJacobian<9> for Se23<S> {
    /// `J_l(ξ) = [[J, 0, Q(v, ω)], [0, J, Q(p, ω)], [0, 0, J]]`.
    #[inline]
    fn left_jacobian(xi: Vector<S, 9>) -> Matrix<S, 9, 9> {
        let (v, p, omega) = split(xi);
        let q = coupling(omega);
        blocks(So3::left_jacobian(omega), q(v), q(p))
    }

    /// `J_l⁻¹` replaces `J` by `J⁻¹` and each `Q` by `−J⁻¹ Q J⁻¹`, for `‖ω‖ < 2π`.
    #[inline]
    fn left_jacobian_inv(xi: Vector<S, 9>) -> Matrix<S, 9, 9> {
        let (v, p, omega) = split(xi);
        let j_inv = So3::left_jacobian_inv(omega);
        let q = coupling(omega);
        let corner = |u| -(j_inv * q(u) * j_inv);
        blocks(j_inv, corner(v), corner(p))
    }
}

/// `(R₁, v₁, p₁)(R₂, v₂, p₂) = (R₁R₂, v₁ + R₁v₂, p₁ + R₁p₂)`.
impl<S: Scalar> Mul for Se23<S> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.rotation * rhs.rotation,
            self.velocity + self.rotation * rhs.velocity,
            self.position + self.rotation * rhs.position,
        )
    }
}

/// `[[D, 0, V], [0, D, P], [0, 0, D]]`.
#[inline(always)]
fn blocks<S: Scalar>(d: Mat3<S>, v: Mat3<S>, p: Mat3<S>) -> Matrix<S, 9, 9> {
    let mut m = Matrix::zeros();
    m.set_block(0, 0, &d);
    m.set_block(3, 3, &d);
    m.set_block(6, 6, &d);
    m.set_block(0, 6, &v);
    m.set_block(3, 6, &p);
    m
}

/// `ξ ↦ (v, p, ω)`.
#[inline(always)]
fn split<S: Scalar>(xi: Vector<S, 9>) -> (Vec3<S>, Vec3<S>, Vec3<S>) {
    (xi.segment(0), xi.segment(3), xi.segment(6))
}
