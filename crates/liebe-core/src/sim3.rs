//! `Sim(3)` similarity transforms (§3.3).
//!
//! Action `p ↦ s R p + t`: scale first, then the rigid motion. Tangent `ζ = [v; ω; σ]`, `σ = ln s`.
//! M1 scope: group operations, exp/log, adjoint, ⊞/⊟. Analytic 7 × 7 Jacobians are deferred.

use core::ops::Mul;

use crate::Scalar;
use crate::lie::LieGroup;
use crate::linalg::{Matrix, Vec3, Vector};
use crate::so3::So3;

/// A similarity transform. Invariant: `scale > 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sim3<S: Scalar> {
    rotation: So3<S>,
    translation: Vec3<S>,
    scale: S,
}

impl<S: Scalar> LieGroup<7> for Sim3<S> {
    type Scalar = S;

    fn identity() -> Self {
        todo!()
    }

    fn inverse(&self) -> Self {
        todo!()
    }

    fn exp(_zeta: Vector<S, 7>) -> Self {
        todo!()
    }

    fn log(&self) -> Vector<S, 7> {
        todo!()
    }

    fn adjoint(&self) -> Matrix<S, 7, 7> {
        todo!()
    }
}

impl<S: Scalar> Mul for Sim3<S> {
    type Output = Self;

    fn mul(self, _rhs: Self) -> Self {
        todo!()
    }
}

impl<S: Scalar> Mul<Vec3<S>> for Sim3<S> {
    type Output = Vec3<S>;

    fn mul(self, _p: Vec3<S>) -> Vec3<S> {
        todo!()
    }
}
