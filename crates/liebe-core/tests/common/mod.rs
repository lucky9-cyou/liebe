//! Shared test helpers. Include with `mod common;` from an integration test.
#![allow(dead_code, unused_imports)]

pub use liebe_core::assert_close;
pub use liebe_core::numeric::Distance;
use liebe_core::numeric::central_difference;
use liebe_core::{LieAlgebra, Matrix, Scalar, Vec3, Vector};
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

/// `k` spacings at one. Multiply by the scale of the terms before cancellation.
pub const fn ulps(k: f64) -> f64 {
    k * f64::EPSILON
}

/// Perturbation used for double-precision Lie group derivatives.
pub const H: f64 = 1e-6;

/// Unit-scale central difference error from the two rounded samples and cubic remainder.
pub const DIFFERENCE_ERROR: f64 = f64::EPSILON / H + H * H;

/// `ad_ξ eₖ = d/dt (Ad(exp(t ξ)) eₖ)|₀`, checked on the entire basis.
pub fn check_adjoint_derivative<G: LieAlgebra<D, Scalar = f64>, const D: usize>(
    xi: Vector<f64, D>,
) {
    let ad = G::ad(xi);
    for k in 0..D {
        let column = |Vector([t])| G::exp(xi * t).adjoint().column(k);
        // Near identity, each column needs one exponential and a short product.
        assert_close!(
            ad.column(k),
            central_difference(column, H).column(0),
            32.0 * DIFFERENCE_ERROR
        );
    }
}
