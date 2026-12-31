//! `SE(3)` backed by a normalized PGA [`Motor`] (§3.2, §3.4).
//!
//! The tangent `ξ = [v; ω]` maps to the bivector
//! `B = −½ (v_x e01 + v_y e02 + v_z e03 + ω_x e23 + ω_y e31 + ω_z e12)`, and `M = exp(B)`.

use core::ops::Mul;

use crate::Scalar;
use crate::lie::{LieGroup, LieJacobian};
use crate::linalg::{Matrix, Vec3, Vector};
use crate::pga::{Line, Motor, Plane, Point};

/// A rigid motion. Invariant: the motor satisfies the Study condition.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Se3<S: Scalar>(Motor<S>);

impl<S: Scalar> Se3<S> {
    /// The underlying motor.
    #[inline(always)]
    pub const fn motor(&self) -> Motor<S> {
        self.0
    }
}

impl<S: Scalar> LieGroup<6> for Se3<S> {
    type Scalar = S;

    fn identity() -> Self {
        Self(Motor::identity())
    }

    fn inverse(&self) -> Self {
        todo!()
    }

    fn exp(_xi: Vector<S, 6>) -> Self {
        todo!()
    }

    fn log(&self) -> Vector<S, 6> {
        todo!()
    }

    fn adjoint(&self) -> Matrix<S, 6, 6> {
        todo!()
    }
}

impl<S: Scalar> LieJacobian<6> for Se3<S> {
    fn left_jacobian(_xi: Vector<S, 6>) -> Matrix<S, 6, 6> {
        todo!()
    }

    fn left_jacobian_inv(_xi: Vector<S, 6>) -> Matrix<S, 6, 6> {
        todo!()
    }
}

impl<S: Scalar> Mul for Se3<S> {
    type Output = Self;

    fn mul(self, _rhs: Self) -> Self {
        todo!()
    }
}

macro_rules! act {
    ($($x:ty),*) => {$(
        impl<S: Scalar> Mul<$x> for Se3<S> {
            type Output = $x;

            fn mul(self, _x: $x) -> $x {
                todo!()
            }
        }
    )*};
}

act!(Point<S>, Plane<S>, Line<S>, Vec3<S>);
