//! `SO(3)` as unit quaternions (§3.4).
//!
//! Storage: Hamilton quaternion `[w, x, y, z]`, active rotation `v ↦ q v q*`.
//! The PGA rotor lane is `[w, −x, −y, −z]`.

use core::ops::Mul;

use crate::Scalar;
use crate::lie::{LieGroup, LieJacobian};
use crate::linalg::{Mat3, Vec3};

/// A rotation, stored as a unit quaternion `[w, x, y, z]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct So3<S: Scalar> {
    q: [S; 4],
}

impl<S: Scalar> So3<S> {
    /// The quaternion `[w, x, y, z]`.
    #[inline(always)]
    pub const fn quaternion(&self) -> [S; 4] {
        self.q
    }
}

impl<S: Scalar> LieGroup<3> for So3<S> {
    type Scalar = S;

    fn identity() -> Self {
        todo!()
    }

    fn inverse(&self) -> Self {
        todo!()
    }

    fn exp(_omega: Vec3<S>) -> Self {
        todo!()
    }

    fn log(&self) -> Vec3<S> {
        todo!()
    }

    fn adjoint(&self) -> Mat3<S> {
        todo!()
    }
}

impl<S: Scalar> LieJacobian<3> for So3<S> {
    fn left_jacobian(_omega: Vec3<S>) -> Mat3<S> {
        todo!()
    }

    fn left_jacobian_inv(_omega: Vec3<S>) -> Mat3<S> {
        todo!()
    }
}

impl<S: Scalar> Mul for So3<S> {
    type Output = Self;

    fn mul(self, _rhs: Self) -> Self {
        todo!()
    }
}

impl<S: Scalar> Mul<Vec3<S>> for So3<S> {
    type Output = Vec3<S>;

    fn mul(self, _v: Vec3<S>) -> Vec3<S> {
        todo!()
    }
}
