//! Shared test helpers. Include with `mod common;` from an integration test.
#![allow(dead_code, unused_imports)]

pub use liebe_core::assert_close;
pub use liebe_core::numeric::Distance;
use liebe_core::{Scalar, Vec3, Vector};
use proptest::prelude::*;

pub mod oracle;

/// A vector with entries in `[-r, r]`.
pub fn any_vector<const N: usize>(r: f64) -> impl Strategy<Value = Vector<f64, N>> {
    proptest::array::uniform(-r..=r).prop_map(Vector)
}

/// Similarity tangent coordinates `[v; ω; σ]`.
pub const fn sim3_tangent<S: Scalar>(v: Vec3<S>, omega: Vec3<S>, sigma: S) -> Vector<S, 7> {
    Vector::concat(Vector::<S, 6>::concat(v, omega), Vector([sigma]))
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
