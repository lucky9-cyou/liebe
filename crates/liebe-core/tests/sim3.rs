//! `Sim3` invariants (design doc §8.2).

mod common;

use core::f64::consts::PI;

use common::{any_vector, assert_close, rotation_vector, stress_angle, unit_quaternion};
use liebe_core::{LieGroup, LieJacobian, Matrix, Sim3, So3, Vec3, Vector};
use proptest::prelude::*;

type Mat4 = Matrix<f64, 4, 4>;

/// The homogeneous matrix `[[sR, t], [0, 1]]`.
fn homogeneous(g: Sim3<f64>) -> Mat4 {
    let r = g.rotation().matrix() * g.scale();
    let t = g.translation();
    Matrix::from_fn(|i, j| match (i, j) {
        (3, 3) => 1.0,
        (3, _) => 0.0,
        (_, 3) => t[i],
        _ => r[i][j],
    })
}

/// `ζ^ = [[[ω]× + σI, v], [0, 0]]`.
fn hat(zeta: Vector<f64, 7>) -> Mat4 {
    let omega = zeta.segment::<3>(3).skew();
    Matrix::from_fn(|i, j| match (i, j) {
        (3, _) => 0.0,
        (_, 3) => zeta[i],
        _ if i == j => zeta[6],
        _ => omega[i][j],
    })
}

/// Reference `exp` of a `4 × 4` matrix by scaling and squaring a Taylor series.
fn expm(m: Mat4) -> Mat4 {
    let squarings = m.max_abs().max(1.0).log2().ceil() as i32 + 4;
    let m = m * 0.5f64.powi(squarings);
    let (mut term, mut sum) = (Mat4::identity(), Mat4::identity());
    for k in 1..30 {
        term = term * m * (1.0 / k as f64);
        sum += term;
    }
    (0..squarings).fold(sum, |e, _| e * e)
}

/// `‖A − B‖∞ / max(1, ‖A‖∞)`: relative where the transform is large (scales up to `10⁶`).
fn distance(a: Sim3<f64>, b: Sim3<f64>) -> f64 {
    let (ma, mb) = (homogeneous(a), homogeneous(b));
    (ma - mb).max_abs() / ma.max_abs().max(1.0)
}

/// `σ = ln s` for the scales the design doc stresses: `10⁻⁶`, `1 ± 10⁻⁹`, `1`, `10⁶`, and between.
fn log_scale() -> impl Strategy<Value = f64> {
    prop_oneof![
        Just(0.0),
        Just(1e-6f64.ln()),
        Just(1e6f64.ln()),
        Just((1.0 + 1e-9f64).ln()),
        Just((1.0 - 1e-9f64).ln()),
        -1e-9..1e-9,
        -1.5..1.5,
        -13.9..13.9,
    ]
}

fn tangent(angles: impl Strategy<Value = f64>) -> impl Strategy<Value = Vector<f64, 7>> {
    (any_vector::<3>(2.0), rotation_vector(angles), log_scale()).prop_map(|(v, omega, sigma)| {
        let mut zeta = Vector::zeros();
        zeta.set_segment(0, &v);
        zeta.set_segment(3, &omega);
        zeta[6] = sigma;
        zeta
    })
}

fn any_sim3() -> impl Strategy<Value = Sim3<f64>> {
    (unit_quaternion(), any_vector::<3>(10.0), log_scale())
        .prop_map(|(q, t, sigma)| Sim3::new(So3::from_quaternion(q), t, sigma.exp()))
}

fn any_point() -> impl Strategy<Value = Vec3<f64>> {
    any_vector::<3>(10.0)
}

proptest! {
    #[test]
    fn exp_matches_the_matrix_exponential(zeta in tangent(stress_angle())) {
        let expected = expm(hat(zeta));
        let actual = homogeneous(Sim3::exp(zeta));
        let error = (actual - expected).max_abs() / expected.max_abs().max(1.0);
        prop_assert!(error < 1e-12, "relative error {error:e}");
    }

    #[test]
    fn log_exp_roundtrip(zeta in tangent(stress_angle())) {
        let theta = zeta.segment::<3>(3).norm();
        let g = Sim3::exp(zeta);
        let back = g.log();
        if theta < PI - 1e-9 {
            assert_close!(back, zeta, 1e-10);
        } else {
            // At θ = π, ω and −ω are the same rotation but give different v.
            prop_assert!(distance(Sim3::exp(back), g) < 1e-12);
        }
    }

    #[test]
    fn exp_log_roundtrip(g in any_sim3()) {
        prop_assert!(distance(Sim3::exp(g.log()), g) < 1e-12);
    }

    #[test]
    fn zero_log_scale_translation_is_the_so3_left_jacobian(
        v in any_vector::<3>(2.0),
        omega in rotation_vector(stress_angle()),
    ) {
        let mut zeta = Vector::zeros();
        zeta.set_segment(0, &v);
        zeta.set_segment(3, &omega);
        assert_close!(Sim3::exp(zeta).translation(), So3::left_jacobian(omega) * v, 1e-14);
    }

    #[test]
    fn adjoint_conjugates_the_exponential(g in any_sim3(), zeta in tangent(0.0..3.0)) {
        let conjugated = g * Sim3::exp(zeta) * g.inverse();
        prop_assert!(distance(conjugated, Sim3::exp(g.adjoint() * zeta)) < 1e-10);
    }

    #[test]
    fn adjoint_is_a_homomorphism(a in any_sim3(), b in any_sim3()) {
        let (ab, a_b) = ((a * b).adjoint(), a.adjoint() * b.adjoint());
        let scale = ab.max_abs().max(1.0);
        prop_assert!((ab - a_b).max_abs() / scale < 1e-12);
    }

    #[test]
    fn inverse_and_identity(g in any_sim3()) {
        prop_assert!(distance(g * g.inverse(), Sim3::identity()) < 1e-12);
        prop_assert!(distance(g.inverse() * g, Sim3::identity()) < 1e-12);
        prop_assert!(distance(g * Sim3::identity(), g) < 1e-15);
    }

    #[test]
    fn product_is_associative(a in any_sim3(), b in any_sim3(), c in any_sim3()) {
        let (left, right) = ((a * b) * c, a * (b * c));
        let scale = homogeneous(left).max_abs().max(1.0);
        prop_assert!((homogeneous(left) - homogeneous(right)).max_abs() / scale < 1e-12);
    }

    #[test]
    fn action_is_scale_then_rigid_motion(g in any_sim3(), p in any_point()) {
        let expected = g.rotation() * p * g.scale() + g.translation();
        assert_close!(g * p, expected, 0.0);
        let m = homogeneous(g);
        let via_matrix = Vector::from_fn(|i| (0..3).map(|j| m[i][j] * p[j]).sum::<f64>() + m[i][3]);
        assert_close!(g * p, via_matrix, 1e-9 * m.max_abs().max(1.0));
    }

    #[test]
    fn action_is_a_homomorphism(a in any_sim3(), b in any_sim3(), p in any_point()) {
        let (composed, chained) = ((a * b) * p, a * (b * p));
        assert_close!(composed, chained, 1e-12 * composed.norm().max(1.0));
    }

    #[test]
    fn boxplus_inverts_boxminus(g in any_sim3(), other in any_sim3()) {
        prop_assert!(distance(other.boxplus(g.boxminus(&other)), g) < 1e-10);
    }
}

#[test]
fn identity_has_zero_log() {
    assert_close!(Sim3::<f64>::identity().log(), Vector::zeros(), 0.0);
    assert_eq!(Sim3::exp(Vector::<f64, 7>::zeros()), Sim3::identity());
}

#[test]
fn pure_scaling_fixes_the_origin() {
    let g = Sim3::exp(Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0f64.ln()]));
    assert_close!(g.scale(), 2.0, 1e-15);
    assert_close!(g * Vec3::new(1.0, 2.0, 3.0), Vec3::new(2.0, 4.0, 6.0), 1e-15);
}

#[test]
fn f32_roundtrips_over_its_scale_range() {
    for sigma in [1e-3f32.ln(), -1.0, -1e-4, 0.0, 1e-4, 0.5, 2.0, 1e3f32.ln()] {
        for theta in [0.0f32, 1e-3, 0.5, 2.0, 3.0] {
            let zeta = Vector([0.3, -0.7, 1.1, theta * 0.6, -theta * 0.8, 0.0, sigma]);
            let back = Sim3::exp(zeta).log();
            let error = (0..7).map(|i| (back[i] - zeta[i]).abs()).fold(0.0, f32::max);
            assert!(error < 2e-4, "σ = {sigma}, θ = {theta}: error {error:e}");
        }
    }
}
