//! Conversions between liebe and the reference libraries, input strategies and tolerances.
#![allow(dead_code)]

use core::f64::consts::PI;

use liebe_core::{Mat3, Matrix, Vec3, Vector};
use nalgebra as na;
use proptest::prelude::*;

/// `k` units in the last place at magnitude 1, the unit every tolerance here is stated in.
pub const fn ulps(k: f64) -> f64 {
    k * f64::EPSILON
}

/// Asserts `|a − b|∞ ≤ tol`, printing both sides on failure.
#[track_caller]
pub fn assert_close<const N: usize>(a: [f64; N], b: [f64; N], tol: f64) {
    let err = (0..N).map(|i| (a[i] - b[i]).abs()).fold(0.0, nan_max);
    assert!(err <= tol, "|a − b|∞ = {err:e} > {tol:e}\n  a = {a:?}\n  b = {b:?}");
}

/// Asserts that two quaternions `[w, x, y, z]` are the same rotation: equal up to `q ≡ −q`.
#[track_caller]
pub fn assert_same_rotation(a: [f64; 4], b: [f64; 4], tol: f64) {
    let dot: f64 = (0..4).map(|i| a[i] * b[i]).sum();
    let b = if dot < 0.0 { b.map(|x| -x) } else { b };
    assert_close(a, b, tol);
}

// ---- liebe ↔ nalgebra ----------------------------------------------------------------------

/// liebe `[w, x, y, z]` from a nalgebra unit quaternion.
pub fn wxyz(q: &na::UnitQuaternion<f64>) -> [f64; 4] {
    [q.w, q.i, q.j, q.k]
}

/// nalgebra unit quaternion from liebe `[w, x, y, z]`.
pub fn unit_quaternion([w, x, y, z]: [f64; 4]) -> na::UnitQuaternion<f64> {
    na::UnitQuaternion::new_normalize(na::Quaternion::new(w, x, y, z))
}

/// nalgebra vector from a liebe vector.
pub fn na_vec(v: Vec3<f64>) -> na::Vector3<f64> {
    na::Vector3::new(v[0], v[1], v[2])
}

/// liebe vector from a nalgebra vector.
pub fn vec(v: &na::Vector3<f64>) -> Vec3<f64> {
    Vector([v.x, v.y, v.z])
}

/// nalgebra matrix from a liebe (row-major) matrix.
pub fn na_mat(m: &Mat3<f64>) -> na::Matrix3<f64> {
    na::Matrix3::from_fn(|i, j| m[i][j])
}

/// liebe matrix from a nalgebra matrix.
pub fn mat(m: &na::Matrix3<f64>) -> Mat3<f64> {
    Matrix::from_fn(|i, j| m[(i, j)])
}

/// Flattens a 3 × 3 matrix row by row, for [`assert_close`].
pub fn flat(m: &Mat3<f64>) -> [f64; 9] {
    core::array::from_fn(|k| m[k / 3][k % 3])
}

/// `[ω]×` as a nalgebra matrix.
pub fn hat(omega: &na::Vector3<f64>) -> na::Matrix3<f64> {
    omega.cross_matrix()
}

/// `J_l(ω) = Σₙ [ω]×ⁿ / (n + 1)!`, summed directly: shares no coefficient function with liebe.
///
/// For `θ ≤ 2π` the terms fall below `θⁿ/(n+1)! < 1e-20` well before `n = 40`.
pub fn left_jacobian_series(omega: &na::Vector3<f64>) -> na::Matrix3<f64> {
    let k = hat(omega);
    let mut term = na::Matrix3::identity();
    let mut sum = term;
    for n in 1..40 {
        term = term * k / (n as f64 + 1.0);
        sum += term;
    }
    sum
}

// ---- Strategies ----------------------------------------------------------------------------

/// A unit 3-vector (normalized from a cube).
pub fn unit_axis() -> impl Strategy<Value = Vec3<f64>> {
    proptest::array::uniform3(-1.0..=1.0f64)
        .prop_map(Vector)
        .prop_filter("nonzero", |v| v.norm() > 1e-3)
        .prop_map(|v| v.normalized())
}

/// Angles that stress every branch: zero, tiny, both series switches of `liebe_core::series`
/// (1e-4 and 0.1 in f64), the generic range, and the approach to `π`.
pub fn stress_angle() -> impl Strategy<Value = f64> {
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

/// A rotation vector `θ · axis` with `θ` from [`stress_angle`].
pub fn rotation_vector() -> impl Strategy<Value = Vec3<f64>> {
    (unit_axis(), stress_angle()).prop_map(|(axis, theta)| axis * theta)
}

/// Shrinks `ω` onto `θ ≤ π − 1e-9`, where `log` is single-valued, keeping its direction.
pub fn principal(omega: Vec3<f64>) -> Vec3<f64> {
    let (theta, limit) = (omega.norm(), PI - 1e-9);
    if theta > limit { omega * (limit / theta) } else { omega }
}

/// A unit quaternion `[w, x, y, z]`, including exact half turns (`w = 0`) and near-identity.
pub fn quaternion() -> impl Strategy<Value = [f64; 4]> {
    prop_oneof![
        proptest::array::uniform4(-1.0..=1.0f64),
        proptest::array::uniform3(-1.0..=1.0f64).prop_map(|[x, y, z]| [0.0, x, y, z]),
        proptest::array::uniform3(-1e-9..=1e-9f64).prop_map(|[x, y, z]| [1.0, x, y, z]),
    ]
    .prop_filter("nonzero", |q| Vector(*q).norm() > 1e-3)
    .prop_map(|q| Vector(q).normalized().0)
}

/// A unit quaternion at or within rounding of a half turn: `|w| ≤ 1e-9`.
pub fn half_turn_quaternion() -> impl Strategy<Value = [f64; 4]> {
    let w = prop_oneof![Just(0.0), Just(-0.0), -1e-9..=1e-9f64];
    (unit_axis(), w).prop_map(|(axis, w)| {
        let [x, y, z] = (axis * (1.0 - w * w).sqrt()).0;
        [w, x, y, z]
    })
}

/// A magnitude spanning twelve decades, `10^[-6, 6]`.
pub fn magnitude() -> impl Strategy<Value = f64> {
    (-6.0..=6.0f64).prop_map(|e| 10f64.powf(e))
}

/// A vector with direction uniform-ish and length from [`magnitude`].
pub fn wide_vector() -> impl Strategy<Value = Vec3<f64>> {
    (unit_axis(), magnitude()).prop_map(|(axis, r)| axis * r)
}

/// `max(m, x)` that keeps NaN: `f64::max` ignores it, which would let a NaN error pass a check.
pub fn nan_max(m: f64, x: f64) -> f64 {
    if x.is_nan() || x > m { x } else { m }
}
