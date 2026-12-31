//! `So3` invariants (design doc §8.2).

mod common;

use core::f64::consts::PI;

use common::{
    DIFFERENCE_ERROR, Distance, H, assert_close, rotation_vector, stress_angle, ulps,
    unit_quaternion,
};
use liebe_core::numeric::central_difference;
use liebe_core::{LieGroup, LieJacobian, Manifold, Mat3, Scalar, So3, Vec3, Vector};
use proptest::prelude::*;

// A normalized quaternion has unit scale. Allow for two Hamilton products
// or two matrix expansions and a three-term dot product.
const ROTATION: f64 = ulps(32.0);
// A principal logarithm also scales the unit axis by an angle up to π.
const ANGLE: f64 = ROTATION * PI;

/// `min ‖q₁ ∓ q₂‖∞`: zero iff both are the same rotation.
fn rotation_distance(a: So3<f64>, b: So3<f64>) -> f64 {
    let (qa, qb) = (Vector(a.quaternion()), Vector(b.quaternion()));
    qa.distance(&qb).min(qa.distance(&-qb))
}

fn any_rotation() -> impl Strategy<Value = So3<f64>> {
    unit_quaternion().prop_map(So3::from_quaternion)
}

/// Rotations by exactly `π` and just short of it, about random and coordinate axes.
fn near_pi_rotation() -> impl Strategy<Value = Vec3<f64>> {
    let angle = prop_oneof![Just(PI), Just(PI - 1e-12), Just(PI - 1e-7)];
    let axis = prop_oneof![
        common::unit_axis(),
        Just(Vec3::new(1.0, 0.0, 0.0)),
        Just(Vec3::new(0.0, 1.0, 0.0)),
        Just(Vec3::new(0.0, 0.0, 1.0)),
    ];
    (axis, angle).prop_map(|(axis, theta)| axis * theta)
}

proptest! {
    #[test]
    fn log_exp_roundtrip(omega in rotation_vector(stress_angle())) {
        let theta = omega.norm();
        let back = So3::exp(omega).log();
        if theta < PI - 1e-9 {
            assert_close!(back, omega, ANGLE);
        } else {
            // At θ = π, ω and −ω are the same rotation.
            assert_close!(back.norm(), theta, ANGLE);
            assert!(rotation_distance(So3::exp(back), So3::exp(omega)) < ANGLE);
        }
    }

    #[test]
    fn exp_log_roundtrip(r in any_rotation()) {
        assert!(rotation_distance(So3::exp(r.log()), r) < ANGLE);
    }

    #[test]
    fn exp_log_roundtrip_near_pi(omega in near_pi_rotation()) {
        let r = So3::exp(omega);
        let back = r.log();
        assert_close!(back.norm(), omega.norm(), ANGLE);
        assert!(rotation_distance(So3::exp(back), r) < ANGLE);
    }

    #[test]
    fn log_is_on_the_principal_branch(r in any_rotation()) {
        let omega = r.log();
        assert!(omega.norm() <= PI + ANGLE);
        assert_close!(omega, So3::from_quaternion(r.quaternion().map(|c| -c)).log(), ANGLE);
    }

    #[test]
    fn right_inverse_cancels_the_rotation(r in any_rotation()) {
        assert!(rotation_distance(r * r.inverse(), So3::IDENTITY) < ROTATION);
    }

    #[test]
    fn right_identity_preserves_the_rotation(r in any_rotation()) {
        assert!(rotation_distance(r * So3::IDENTITY, r) < ROTATION);
    }

    #[test]
    fn product_is_associative(a in any_rotation(), b in any_rotation(), c in any_rotation()) {
        assert!(rotation_distance((a * b) * c, a * (b * c)) < ROTATION);
    }

    #[test]
    fn action_matches_matrix(r in any_rotation(), v in common::any_vector::<3>(10.0)) {
        // Two cross products versus a three-term dot, with |vᵢ| ≤ 10.
        assert_close!(r * v, r.to_matrix() * v, ROTATION * 10.0);
    }

    #[test]
    fn product_matches_matrix_product(a in any_rotation(), b in any_rotation()) {
        assert_close!((a * b).to_matrix(), a.to_matrix() * b.to_matrix(), ROTATION);
    }

    #[test]
    fn matrix_is_a_rotation(r in any_rotation()) {
        let m = r.to_matrix();
        assert_close!(m.transpose() * m, Mat3::identity(), ROTATION);
        assert_close!(m.determinant(), 1.0, ROTATION);
    }

    #[test]
    fn from_matrix_inverts_matrix(r in any_rotation()) {
        assert!(rotation_distance(So3::from_matrix(&r.to_matrix()), r) < ROTATION);
    }

    #[test]
    fn from_matrix_inverts_matrix_near_pi(omega in near_pi_rotation()) {
        let r = So3::exp(omega);
        assert!(rotation_distance(So3::from_matrix(&r.to_matrix()), r) < ROTATION);
    }

    #[test]
    fn adjoint_conjugates_exp(g in any_rotation(), xi in rotation_vector(0.0..PI)) {
        let lhs = g * So3::exp(xi) * g.inverse();
        assert!(rotation_distance(lhs, So3::exp(g.adjoint() * xi)) < ROTATION);
    }

    #[test]
    fn left_jacobian_inverse_is_inverse(omega in rotation_vector(stress_angle())) {
        let product = So3::left_jacobian(omega) * So3::left_jacobian_inv(omega);
        assert_close!(product, Mat3::identity(), ROTATION);
    }

    #[test]
    fn left_jacobian_inverse_holds_beyond_pi(omega in rotation_vector(PI..(2.0 * PI - 0.1))) {
        let product = So3::left_jacobian(omega) * So3::left_jacobian_inv(omega);
        // θ/(2 sin(θ/2)) < 64 through 2π − 0.1.
        assert_close!(product, Mat3::identity(), ROTATION * 64.0);
    }

    #[test]
    fn left_jacobian_is_rotated_right_jacobian(omega in rotation_vector(stress_angle())) {
        let r = So3::exp(omega).to_matrix();
        assert_close!(So3::left_jacobian(omega), r * So3::right_jacobian(omega), ROTATION);
    }

    #[test]
    fn right_jacobian_matches_finite_differences(omega in rotation_vector(stress_angle())) {
        // exp(ω + δ) ≈ exp(ω) · exp(J_r(ω) δ)
        let base = So3::exp(omega);
        let numeric = central_difference(|d| (base.inverse() * So3::exp(omega + d)).log(), H);
        assert_close!(So3::right_jacobian(omega), numeric, 32.0 * DIFFERENCE_ERROR);
    }

    #[test]
    fn left_jacobian_matches_finite_differences(omega in rotation_vector(stress_angle())) {
        // exp(ω + δ) ≈ exp(J_l(ω) δ) · exp(ω)
        let base = So3::exp(omega);
        let numeric = central_difference(|d| (So3::exp(omega + d) * base.inverse()).log(), H);
        assert_close!(So3::left_jacobian(omega), numeric, 32.0 * DIFFERENCE_ERROR);
    }

    #[test]
    fn right_jacobian_inverse_is_derivative_of_log(omega in rotation_vector(0.0..(PI - 1e-2))) {
        // log(exp(ω) · exp(δ)) ≈ ω + J_r⁻¹(ω) δ
        let base = So3::exp(omega);
        let numeric = central_difference(|d| (base * So3::exp(d)).log(), H);
        assert_close!(So3::right_jacobian_inv(omega), numeric, 32.0 * DIFFERENCE_ERROR * PI);
    }

    #[test]
    fn boxplus_boxminus_roundtrip(x in any_rotation(), delta in rotation_vector(0.0..(PI - 1e-3))) {
        assert_close!(x.boxplus(delta).boxminus(&x), delta, ANGLE);
    }
}

#[test]
fn log_at_exactly_pi_picks_positive_leading_component() {
    // At the coordinate half and quarter turns only the axis normalization
    // and angle arithmetic round, at most two spacings at π.
    for q in [[0.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]] {
        assert_close!(So3::from_quaternion(q).log(), Vec3::new(PI, 0.0, 0.0), ulps(4.0));
    }
    let s = core::f64::consts::FRAC_1_SQRT_2;
    for q in [[0.0, 0.0, -s, s], [0.0, 0.0, s, -s]] {
        assert_close!(So3::from_quaternion(q).log(), Vec3::new(0.0, PI * s, -PI * s), ulps(4.0));
    }
}

#[test]
fn normalization_removes_drift_without_flipping_a_half_turn() {
    fn check<S: Scalar>() {
        // Rounding 1/√2 makes the length of the product slightly less than one.
        let quarter = So3::from_quaternion([S::ONE, -S::ONE, S::ZERO, S::ZERO]);
        let half = quarter * quarter;
        let normalized = half.normalized();
        assert_ne!(half, normalized);
        assert_eq!(normalized.quaternion(), [S::ZERO, -S::ONE, S::ZERO, S::ZERO]);
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn exp_of_zero_is_identity() {
    assert_eq!(So3::<f64>::exp(Vector::zeros()), So3::IDENTITY);
    assert_eq!(So3::<f64>::IDENTITY.log(), Vector::zeros());
    assert_eq!(So3::<f64>::left_jacobian(Vector::zeros()), Mat3::identity());
}

#[test]
fn a_zero_axis_produces_nan_even_at_zero_angle() {
    for angle in [0.0, PI] {
        let rotation = So3::from_axis_angle(Vec3::zeros(), angle);
        assert!(rotation.quaternion().iter().any(|x| x.is_nan()));
    }
}

#[test]
fn angle_preserves_tiny_turns_on_both_hemispheres() {
    fn check<S: Scalar>(half: S) {
        // For these angles atan(half) rounds to half.
        for w in [S::ONE, -S::ONE] {
            let rotation = So3::from_quaternion([w, S::ZERO, half, S::ZERO]);
            assert_eq!(rotation.angle(), S::TWO * half);
        }
    }
    check(1e-200_f64);
    check(1e-30_f32);
    check(f64::from_bits(1));
    check(f32::from_bits(1));
}

#[test]
fn from_axis_angle_rotates_x_into_y() {
    let r = So3::from_axis_angle(Vec3::new(0.0, 0.0, 2.0), PI / 2.0);
    assert_close!(r * Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), ulps(4.0));
    assert_close!(r.angle(), PI / 2.0, ulps(4.0));
}

#[test]
fn f32_log_jacobian_and_matrix_roundtrips_preserve_rotations() {
    for omega in
        [Vec3::new(0.3f32, -0.2, 0.9), Vec3::new(1e-4, 0.0, -2e-4), Vec3::new(0.0, 3.1, 0.0)]
    {
        let r = So3::exp(omega);
        // Two f32 normalizations or short matrix products at unit scale.
        let eps = f64::from(f32::EPSILON);
        assert_close!(r.log(), omega, 32.0 * eps);
        assert_close!(
            So3::left_jacobian(omega) * So3::left_jacobian_inv(omega),
            Mat3::identity(),
            32.0 * eps
        );
        let m = r.to_matrix();
        assert_close!(So3::from_matrix(&m).to_matrix(), m, 8.0 * eps);
    }
}

#[test]
fn axis_angle_preserves_the_phase_of_large_finite_angles() {
    // The full-angle reference avoids both the half-angle formula and squaring.
    // Allow the two rounded half-angle products in the quaternion action.
    for angle in [1e100, -1e155, 1e300, f64::MAX] {
        let rotation = So3::from_axis_angle(Vec3::unit(2), angle);
        let reference = Vec3::new(angle.cos(), angle.sin(), 0.0);
        assert_close!(rotation * Vec3::unit(0), reference, 8.0 * f64::EPSILON);
    }
    for angle in [1e20, -1e30, f32::MAX] {
        let rotation = So3::from_axis_angle(Vec3::unit(2), angle);
        let reference = Vec3::new(angle.cos(), angle.sin(), 0.0);
        assert_close!(rotation * Vec3::unit(0), reference, 8.0 * f64::from(f32::EPSILON));
    }
}

#[test]
fn axis_angle_normalizes_axes_whose_squared_length_overflows_or_underflows() {
    for scale in [f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX] {
        let axis = Vec3::new(scale, scale, 0.0);
        let rotation = So3::from_axis_angle(axis, PI);
        // A half-turn around the bisector exchanges x and y.
        assert_close!(rotation * Vec3::unit(0), Vec3::unit(1), 8.0 * f64::EPSILON);
    }
}
