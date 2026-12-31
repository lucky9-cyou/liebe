//! `Sim3` invariants (design doc §8.2).

mod common;

use core::f64::consts::PI;

use common::{
    DIFFERENCE_ERROR, H, any_vector, assert_close, rotation_vector, sim3_tangent, stress_angle,
    ulps, unit_quaternion,
};
use liebe_core::linalg::max_abs;
use liebe_core::numeric::central_difference;
use liebe_core::{
    LieAlgebra, LieGroup, LieJacobian, Manifold, Matrix, Se3, Sim3, So3, Vec3, Vector,
};
use proptest::prelude::*;

type Mat4 = Matrix<f64, 4, 4>;

// Component bounds of ten put ‖p‖ and ‖t‖ below 18. A product or a
// chart round trip costs a few dozen ulps before scaling the columns.
const RADIUS: f64 = 18.0;
const MOTION: f64 = ulps(64.0) * RADIUS;
// On |σ| ≤ 14, ‖ω‖ ≤ π the Jacobian uses at most five doublings.
// A block product costs several dot products, each with up to seven terms.
const JACOBIAN: f64 = ulps(32.0) * 32.0;
const DIFFERENCE_TOLERANCE: f64 = 64.0 * DIFFERENCE_ERROR * 6.0;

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
    let squarings = max_abs([1.0, m.max_abs()]).log2().ceil() as i32 + 4;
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
    let (ma, mb) = (a.to_matrix(), b.to_matrix());
    (ma - mb).max_abs() / max_abs([1.0, ma.max_abs()])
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
    (any_vector::<3>(2.0), rotation_vector(angles), log_scale())
        .prop_map(|(v, omega, sigma)| sim3_tangent(v, omega, sigma))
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
    fn to_matrix_keeps_translation_unscaled(g in any_sim3()) {
        let m = g.to_matrix();
        prop_assert_eq!(m.column(3).segment::<3>(0), g.translation());
        prop_assert_eq!(m[3], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn exp_matches_the_matrix_exponential(zeta in tangent(stress_angle())) {
        let expected = expm(hat(zeta));
        let actual = Sim3::exp(zeta).to_matrix();
        let error = (actual - expected).max_abs() / max_abs([1.0, expected.max_abs()]);
        // Eight squarings amplify the initial 4 × 4 product error up to 256-fold.
        prop_assert!(error < ulps(16.0) * 256.0, "relative error {error:e}");
    }

    #[test]
    fn log_exp_roundtrip(zeta in tangent(stress_angle())) {
        let theta = zeta.segment::<3>(3).norm();
        let g = Sim3::exp(zeta);
        let back = g.log();
        if theta < PI - 1e-9 {
            // The scale dominates the tangent norm on the largest samples.
            assert_close!(back, zeta, ulps(64.0) * (1.0 + zeta.norm()));
        } else {
            // At θ = π, ω and −ω are the same rotation but give different v.
            prop_assert!(distance(Sim3::exp(back), g) < MOTION);
        }
    }

    #[test]
    fn exp_log_roundtrip(g in any_sim3()) {
        prop_assert!(distance(Sim3::exp(g.log()), g) < MOTION);
    }

    #[test]
    fn zero_log_scale_translation_is_the_so3_left_jacobian(
        v in any_vector::<3>(2.0),
        omega in rotation_vector(stress_angle()),
    ) {
        let zeta = sim3_tangent(v, omega, 0.0);
        assert_close!(Sim3::exp(zeta).translation(), So3::left_jacobian(omega) * v, ulps(16.0) * 2.0);
    }

    #[test]
    fn adjoint_conjugates_the_exponential(g in any_sim3(), zeta in tangent(0.0..3.0)) {
        let conjugated = g * Sim3::exp(zeta) * g.inverse();
        // The inner adjoint can cancel terms of size |σ| ‖t‖ and ‖ω‖ ‖t‖.
        let tolerance = 2.0 * MOTION * (1.0 + PI + zeta[6].abs());
        prop_assert!(distance(conjugated, Sim3::exp(g.adjoint() * zeta)) < tolerance);
    }

    #[test]
    fn adjoint_is_a_homomorphism(a in any_sim3(), b in any_sim3()) {
        let (ab, a_b) = ((a * b).adjoint(), a.adjoint() * b.adjoint());
        let scale = max_abs([1.0, ab.max_abs()]);
        prop_assert!((ab - a_b).max_abs() / scale < 3.0 * MOTION);
    }

    #[test]
    fn inverse_cancels_the_similarity_on_both_sides(g in any_sim3()) {
        prop_assert!(distance(g * g.inverse(), Sim3::IDENTITY) < MOTION);
        prop_assert!(distance(g.inverse() * g, Sim3::IDENTITY) < MOTION);
    }

    #[test]
    fn right_identity_preserves_the_similarity(g in any_sim3()) {
        prop_assert!(distance(g * Sim3::IDENTITY, g) < ulps(4.0));
    }

    #[test]
    fn product_is_associative(a in any_sim3(), b in any_sim3(), c in any_sim3()) {
        let (left, right) = ((a * b) * c, a * (b * c));
        let scale = max_abs([1.0, left.to_matrix().max_abs()]);
        prop_assert!((left.to_matrix() - right.to_matrix()).max_abs() / scale < 3.0 * MOTION);
    }

    #[test]
    fn action_is_scale_then_rigid_motion(g in any_sim3(), p in any_point()) {
        let expected = g.rotation() * p * g.scale() + g.translation();
        assert_close!(g * p, expected, 0.0);
        let m = g.to_matrix();
        let via_matrix = Vector::from_fn(|i| (0..3).map(|j| m[i][j] * p[j]).sum::<f64>() + m[i][3]);
        assert_close!(g * p, via_matrix, MOTION * max_abs([1.0, m.max_abs()]));
    }

    #[test]
    fn action_is_a_homomorphism(a in any_sim3(), b in any_sim3(), p in any_point()) {
        let (composed, chained) = ((a * b) * p, a * (b * p));
        assert_close!(composed, chained, 3.0 * MOTION * max_abs([1.0, composed.norm()]));
    }

    #[test]
    fn boxplus_inverts_boxminus(g in any_sim3(), other in any_sim3()) {
        // The relative logarithm spans twice the generated |σ| range.
        prop_assert!(distance(other.boxplus(g.boxminus(&other)), g) < 2.0 * MOTION * 28.0);
    }
}

#[test]
fn identity_has_zero_log() {
    assert_close!(Sim3::<f64>::IDENTITY.log(), Vector::zeros(), 0.0);
    assert_eq!(Sim3::exp(Vector::<f64, 7>::zeros()), Sim3::IDENTITY);
}

#[test]
fn adjoint_preserves_the_scale_of_a_half_turn_just_below_maximum() {
    let r = So3::from_quaternion([0., 3., 3., 0.]);
    let s = f64::MAX.next_down();
    let g = Sim3::new(r, Vec3::zeros(), s);
    let linear = g.adjoint().block::<3, 3>(0, 0);
    assert_eq!(linear[0][1], s);
    assert_eq!(linear[2][2], -s);
    assert_eq!(linear, g.to_matrix().block(0, 0));
}

#[test]
fn pure_scaling_fixes_the_origin() {
    let g = Sim3::exp(Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0f64.ln()]));
    // A single log/exp round trip at scale two.
    assert_close!(g.scale(), 2.0, ulps(4.0));
    assert_close!(g * Vec3::new(1.0, 2.0, 3.0), Vec3::new(2.0, 4.0, 6.0), ulps(4.0));
}

#[test]
fn f32_roundtrips_over_its_scale_range() {
    for sigma in [1e-3f32.ln(), -1.0, -1e-4, 0.0, 1e-4, 0.5, 2.0, 1e3f32.ln()] {
        for theta in [0.0f32, 1e-3, 0.5, 2.0, 3.0] {
            let zeta = Vector([0.3, -0.7, 1.1, theta * 0.6, -theta * 0.8, 0.0, sigma]);
            let back = Sim3::exp(zeta).log();
            let error = (back - zeta).max_abs();
            // Solving Wv = t follows exp and log at |σ| < 7.
            assert!(error < 64.0 * f32::EPSILON * 7.0, "σ = {sigma}, θ = {theta}: error {error:e}");
        }
    }
}

// ---- Jacobians ------------------------------------------------------------------------------

type Mat7 = Matrix<f64, 7, 7>;

/// `Σ ad_ζⁿ/(n + 1)!`, summed far past convergence: an independent reference for `J_l` on
/// moderate tangents, where the terms stay far above rounding.
fn left_jacobian_series(zeta: Vector<f64, 7>) -> Mat7 {
    let ad = <Sim3<f64> as LieAlgebra<7>>::ad(zeta);
    let (mut term, mut sum) = (Mat7::identity(), Mat7::identity());
    for n in 1..80 {
        term = term * ad * (1.0 / (n + 1) as f64);
        sum += term;
    }
    sum
}

/// `‖A − B‖∞ / max(1, ‖B‖∞)`.
fn relative(a: Mat7, b: Mat7) -> f64 {
    (a - b).max_abs() / max_abs([1.0, b.max_abs()])
}

proptest! {
    #[test]
    fn left_jacobian_times_its_inverse_is_identity(zeta in tangent(stress_angle())) {
        let j = Sim3::left_jacobian(zeta);
        let j_inv = Sim3::left_jacobian_inv(zeta);
        // After scaling by both factors, budget for the seven-term dot
        // and the block solves used to form the inverse.
        let scale = j.max_abs() * j_inv.max_abs();
        prop_assert!((j * j_inv - Mat7::identity()).max_abs() < ulps(32.0) * 7.0 * scale);
        prop_assert!((j_inv * j - Mat7::identity()).max_abs() < ulps(32.0) * 7.0 * scale);
    }

    #[test]
    fn left_jacobian_matches_central_differences(zeta in tangent(0.0..3.0)) {
        let base = Sim3::exp(zeta).inverse();
        let numeric = central_difference(|delta| (Sim3::exp(zeta + delta) * base).log(), H);
        prop_assert!(relative(Sim3::left_jacobian(zeta), numeric) < DIFFERENCE_TOLERANCE);
    }

    #[test]
    fn right_jacobian_matches_central_differences(zeta in tangent(0.0..3.0)) {
        let base = Sim3::exp(zeta).inverse();
        let numeric = central_difference(|delta| (base * Sim3::exp(zeta + delta)).log(), H);
        prop_assert!(relative(Sim3::right_jacobian(zeta), numeric) < DIFFERENCE_TOLERANCE);
    }

    #[test]
    fn left_jacobian_is_the_adjoint_times_the_right_jacobian(zeta in tangent(stress_angle())) {
        let left = Sim3::left_jacobian(zeta);
        let right = Sim3::exp(zeta).adjoint() * Sim3::right_jacobian(zeta);
        prop_assert!(relative(right, left) < JACOBIAN);
    }

    #[test]
    fn left_jacobian_matches_the_ad_power_series(
        v in any_vector::<3>(2.0),
        omega in rotation_vector(0.0..2.5),
        sigma in -1.5..1.5f64,
    ) {
        let zeta = sim3_tangent(v, omega, sigma);
        // At most three doublings for this smaller range of ζ.
        prop_assert!(relative(Sim3::left_jacobian(zeta), left_jacobian_series(zeta)) < ulps(32.0) * 8.0);
    }

    #[test]
    fn zero_log_scale_jacobians_are_the_se3_ones(
        v in any_vector::<3>(2.0),
        omega in rotation_vector(stress_angle()),
    ) {
        let xi = Vector::concat(v, omega);
        let zeta = Vector::concat(xi, Vector([0.0]));
        let se3 = Se3::left_jacobian(xi);
        let sim3 = Sim3::left_jacobian(zeta).block::<6, 6>(0, 0);
        prop_assert!((sim3 - se3).max_abs() < ulps(32.0) * 8.0 * max_abs([1.0, se3.max_abs()]));
        let se3_inv = Se3::left_jacobian_inv(xi);
        let sim3_inv = Sim3::left_jacobian_inv(zeta).block::<6, 6>(0, 0);
        prop_assert!((sim3_inv - se3_inv).max_abs() < JACOBIAN * max_abs([1.0, se3_inv.max_abs()]));
    }
}

#[test]
fn normalization_only_changes_the_rotation() {
    let quarter = So3::from_quaternion([1.0_f64, -1.0, 0.0, 0.0]);
    let translation = Vec3::new(4.0, -2.0, 1.0);
    let g = Sim3::new(quarter * quarter, translation, 3.0);
    let half = So3::from_quaternion([0.0, -1.0, 0.0, 0.0]);
    assert_eq!(g.normalized(), Sim3::new(half, translation, 3.0));
}

#[test]
fn left_jacobian_is_continuous_where_the_halving_count_changes() {
    let (v, axis) = (Vec3::new(0.7, -1.3, 0.4), Vec3::new(0.48, -0.6, 0.64));
    for modulus in [0.5, 1.0, 2.0, 4.0, 8.0] {
        for angle in [0.0f64, 0.3, 0.9, 1.5] {
            let at = |m: f64| {
                Sim3::left_jacobian(sim3_tangent(v, axis * (m * angle.sin()), m * angle.cos()))
            };
            let jump = relative(at(modulus * (1.0 - 1e-15)), at(modulus * (1.0 + 1e-15)));
            assert!(jump < JACOBIAN, "|z| = {modulus}, arg = {angle}: jump {jump:e}");
        }
    }
}

#[test]
fn f32_left_jacobian_tracks_f64_over_its_scale_range() {
    let widen = |m: Matrix<f32, 7, 7>| Mat7::from_fn(|i, j| f64::from(m[i][j]));
    for sigma in [1e-3f64.ln(), -1.0, -1e-4, 0.0, 1e-4, 0.5, 2.0, 1e3f64.ln()] {
        for theta in [0.0f64, 1e-3, 0.5, 2.0, 3.0] {
            let zeta = Vector([0.3, -0.7, 1.1, theta * 0.6, -theta * 0.8, 0.0, sigma]);
            let narrow = Vector(zeta.0.map(|x| x as f32));
            let j = Sim3::<f32>::left_jacobian(narrow);
            let error = relative(widen(j), Sim3::left_jacobian(zeta));
            // On this grid |σ| ≤ ln(10³). Four doublings amplify the
            // input rounding, and the inverse check adds seven-term dots.
            let tolerance = 4.0 * f64::from(f32::EPSILON) * 16.0;
            assert!(error < tolerance, "σ = {sigma}, θ = {theta}: relative error {error:e}");
            let defect =
                (widen(j * Sim3::<f32>::left_jacobian_inv(narrow)) - Mat7::identity()).max_abs();
            assert!(defect < 7.0 * tolerance, "σ = {sigma}, θ = {theta}: J J⁻¹ − I = {defect:e}");
        }
    }
}

/// A non-finite twist used to spin forever in the halving loop; it must return, non-finite.
#[test]
fn left_jacobian_of_a_non_finite_twist_returns_non_finite() {
    for bad in [f64::INFINITY, f64::NAN] {
        let zeta = Vector([0.1, 0.2, 0.3, 0.1, -0.2, 0.3, bad]);
        assert!(Sim3::left_jacobian(zeta).iter().flatten().any(|x| !x.is_finite()));
        assert!(Sim3::left_jacobian_inv(zeta).iter().flatten().any(|x| !x.is_finite()));
    }
    let zeta = Vector([0.1f32, 0.2, 0.3, f32::INFINITY, -0.2, 0.3, 0.5]);
    assert!(Sim3::left_jacobian(zeta).iter().flatten().any(|x| !x.is_finite()));
}

/// `det W ~ e^{3σ}/σ³` overflowed in Cramer's rule (`σ ≈ 30` in `f32`, `≈ 236` in `f64`) and
/// `log` silently returned a zero translation.
#[test]
fn log_recovers_the_translation_at_large_log_scales() {
    let (v, omega) = (Vector([0.7, -0.4, 0.25]), Vector([0.3, -0.5, 0.2]));
    for sigma in [240.0, 500.0, 700.0] {
        let zeta = sim3_tangent(v, omega, sigma);
        let back = Sim3::exp(zeta).log();
        // The logarithm undoes a scale-σ exponential and a scaled 3 × 3 solve.
        assert_close!(back, zeta, ulps(64.0) * sigma);
        let product = Sim3::left_jacobian_inv(zeta) * Sim3::left_jacobian(zeta);
        // Up to eleven doublings for |σ| ≤ 700, each using short block products.
        assert_close!(product, Matrix::identity(), ulps(32.0) * 2048.0);
    }
}

#[test]
fn f32_log_recovers_the_translation_at_large_log_scales() {
    for sigma in [30.0f32, 60.0, 85.0] {
        let zeta = Vector([0.7f32, -0.4, 0.25, 0.3, -0.5, 0.2, sigma]);
        let back = Sim3::exp(zeta).log();
        let err = f64::from((back - zeta).max_abs());
        assert!(err < 64.0 * f64::from(f32::EPSILON) * f64::from(sigma), "σ = {sigma}: {back:?}");
    }
}

#[test]
fn inverse_translation_block_tracks_so3_near_a_full_turn() {
    fn check<S: liebe_core::Scalar>() {
        for gap in [S::EPSILON.sqrt(), S::lit(8.) * S::EPSILON.sqrt()] {
            let omega = Vec3::new(S::ONE, S::ONE, S::ONE).normalized() * (S::TWO * S::PI - gap);
            let mut zeta = Vector::zeros();
            zeta.set_segment(3, &omega);
            let reference = So3::left_jacobian_inv(omega);
            let inverse = Sim3::left_jacobian_inv(zeta).block::<3, 3>(0, 0);
            // At σ = 0 the two Jacobians agree. Their condition grows as 2π/gap.
            let relative = (inverse - reference).max_abs() / reference.max_abs();
            let bound = S::lit(16.) * S::EPSILON * S::TWO * S::PI / gap;
            assert!(relative <= bound, "relative error {relative:?}, bound {bound:?}");
        }
    }
    check::<f64>();
    check::<f32>();
}
