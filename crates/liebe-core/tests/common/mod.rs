//! Shared test helpers. Include with `mod common;` from an integration test.
#![allow(dead_code, unused_imports, unused_macros)]

use liebe_core::{Matrix, Scalar, Vector};
use proptest::prelude::*;

pub mod oracle;

/// Asserts `‖a − b‖∞ ≤ tol` for scalars, [`Vector`]s or [`Matrix`]es.
macro_rules! assert_close {
    ($a:expr, $b:expr, $tol:expr $(,)?) => {{
        let (a, b, tol) = ($a, $b, $tol);
        let err = $crate::common::Distance::distance(&a, &b);
        assert!(err <= tol, "‖a − b‖∞ = {err:e} > {tol:e}\n  a = {a:?}\n  b = {b:?}");
    }};
}
pub(crate) use assert_close;

/// Max-norm distance between two values of the same shape.
pub trait Distance {
    /// `‖self − other‖∞`.
    fn distance(&self, other: &Self) -> f64;
}

impl Distance for f64 {
    fn distance(&self, other: &Self) -> f64 {
        (self - other).abs()
    }
}

impl Distance for f32 {
    fn distance(&self, other: &Self) -> f64 {
        f64::from((self - other).abs())
    }
}

impl<S: Scalar, const N: usize> Distance for Vector<S, N> {
    fn distance(&self, other: &Self) -> f64 {
        (0..N).map(|i| (self[i] - other[i]).abs().to_f64()).fold(0.0, nan_max)
    }
}

impl<S: Scalar, const R: usize, const C: usize> Distance for Matrix<S, R, C> {
    fn distance(&self, other: &Self) -> f64 {
        (*self - *other).max_abs().to_f64()
    }
}

/// `max(m, x)` that keeps NaN: `f64::max` ignores it, which would let a NaN error pass a check.
pub fn nan_max(m: f64, x: f64) -> f64 {
    if x.is_nan() || x > m { x } else { m }
}

/// A vector with entries in `[-r, r]`.
pub fn any_vector<const N: usize>(r: f64) -> impl Strategy<Value = Vector<f64, N>> {
    proptest::array::uniform(-r..=r).prop_map(Vector)
}

/// A unit 3-vector (normalized from a cube, so not uniform on the sphere).
pub fn unit_axis() -> impl Strategy<Value = Vector<f64, 3>> {
    any_vector::<3>(1.0).prop_filter("nonzero", |v| v.norm() > 1e-3).prop_map(|v| v.normalized())
}

/// A unit quaternion `[w, x, y, z]` (normalized from a cube, so not uniform on `S³`).
pub fn unit_quaternion() -> impl Strategy<Value = [f64; 4]> {
    any_vector::<4>(1.0).prop_filter("nonzero", |q| q.norm() > 1e-3).prop_map(|q| q.normalized().0)
}

/// A rotation vector `θ·axis` with `θ` drawn from `angles`.
pub fn rotation_vector(
    angles: impl Strategy<Value = f64>,
) -> impl Strategy<Value = Vector<f64, 3>> {
    (unit_axis(), angles).prop_map(|(axis, theta)| axis * theta)
}

/// Angles that stress the branches: zero, tiny, around both series switches, near `π`.
pub fn stress_angle() -> impl Strategy<Value = f64> {
    use core::f64::consts::PI;
    prop_oneof![
        Just(0.0),
        1e-12..1e-7,
        9e-5..1.1e-4,
        9e-2..1.1e-1,
        0.0..PI,
        (PI - 1e-6)..PI,
        Just(PI),
    ]
}

/// Central finite-difference Jacobian of `f` at `x` under `x ⊞ δ` (callers pass the retraction).
pub fn numeric_jacobian<const N: usize, const M: usize>(
    f: impl Fn(Vector<f64, N>) -> Vector<f64, M>,
    h: f64,
) -> Matrix<f64, M, N> {
    let mut j = Matrix::zeros();
    for k in 0..N {
        let e = Vector::unit(k) * h;
        let column = (f(e) - f(-e)) * (0.5 / h);
        for i in 0..M {
            j[i][k] = column[i];
        }
    }
    j
}
