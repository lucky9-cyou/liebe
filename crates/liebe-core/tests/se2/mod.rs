//! A test-only `SE(2)`: small, non-commutative, and exact, so frame bookkeeping bugs show.
#![allow(dead_code)]
// A group action `R p + t` is affine, so `+` inside `Mul` is the formula, not a typo.
#![allow(clippy::suspicious_arithmetic_impl)]

use core::ops::Mul;

use liebe_core::{LieGroup, Manifold, Matrix, Vector};
use proptest::prelude::*;

/// Planar rigid motion `p ↦ R(θ) p + t`. Tangent `[v_x, v_y, ω]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Se2 {
    pub theta: f64,
    pub t: Vector<f64, 2>,
}

impl Se2 {
    fn rotate(theta: f64, v: Vector<f64, 2>) -> Vector<f64, 2> {
        let (s, c) = theta.sin_cos();
        let [x, y] = *v;
        Vector([c * x - s * y, s * x + c * y])
    }

    /// `V(ω)` columns: `sin ω / ω` and `(1 − cos ω) / ω`.
    fn v_coefficients(omega: f64) -> (f64, f64) {
        if omega.abs() < 1e-9 {
            (1.0, 0.5 * omega)
        } else {
            (omega.sin() / omega, (1.0 - omega.cos()) / omega)
        }
    }
}

fn wrap(theta: f64) -> f64 {
    let pi = core::f64::consts::PI;
    (theta + pi).rem_euclid(2.0 * pi) - pi
}

impl Mul for Se2 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Se2 { theta: wrap(self.theta + rhs.theta), t: Se2::rotate(self.theta, rhs.t) + self.t }
    }
}

impl Mul<Vector<f64, 2>> for Se2 {
    type Output = Vector<f64, 2>;

    fn mul(self, p: Vector<f64, 2>) -> Vector<f64, 2> {
        Se2::rotate(self.theta, p) + self.t
    }
}

impl Manifold for Se2 {
    type Scalar = f64;
    type Tangent = Vector<f64, 3>;

    fn boxplus(&self, delta: Self::Tangent) -> Self {
        *self * Self::exp(delta)
    }

    fn boxminus(&self, other: &Self) -> Self::Tangent {
        (other.inverse() * *self).log()
    }
}

impl LieGroup<3> for Se2 {
    fn identity() -> Self {
        Se2 { theta: 0.0, t: Vector::zeros() }
    }

    fn inverse(&self) -> Self {
        Se2 { theta: -self.theta, t: -Se2::rotate(-self.theta, self.t) }
    }

    fn exp(xi: Vector<f64, 3>) -> Self {
        let [vx, vy, omega] = *xi;
        let (a, b) = Se2::v_coefficients(omega);
        Se2 { theta: wrap(omega), t: Vector([a * vx - b * vy, b * vx + a * vy]) }
    }

    fn log(&self) -> Vector<f64, 3> {
        let (a, b) = Se2::v_coefficients(self.theta);
        let [x, y] = *self.t;
        let k = 1.0 / (a * a + b * b);
        Vector([k * (a * x + b * y), k * (a * y - b * x), self.theta])
    }

    fn adjoint(&self) -> Matrix<f64, 3, 3> {
        let (s, c) = self.theta.sin_cos();
        let [x, y] = *self.t;
        Matrix([[c, -s, y], [s, c, -x], [0.0, 0.0, 1.0]])
    }
}

/// An arbitrary element with `|θ| < π`.
pub fn any_se2() -> impl Strategy<Value = Se2> {
    (-3.0..3.0f64, -5.0..5.0f64, -5.0..5.0f64)
        .prop_map(|(theta, x, y)| Se2 { theta, t: Vector([x, y]) })
}

/// A tangent vector with rotation `|ω| < π`.
pub fn any_tangent() -> impl Strategy<Value = Vector<f64, 3>> {
    (-2.0..2.0f64, -2.0..2.0f64, -3.0..3.0f64).prop_map(|(x, y, w)| Vector([x, y, w]))
}

/// `‖a ⊟ b‖∞` on the group.
pub fn distance(a: Se2, b: Se2) -> f64 {
    let d = (b.inverse() * a).log();
    d.iter().fold(0.0, |m, x| m.max(x.abs()))
}
