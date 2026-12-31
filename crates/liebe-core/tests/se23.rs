//! Extended pose invariants, independent Padé exponential and chart derivatives.

mod common;

use core::f64::consts::{PI, TAU};

use common::{
    DIFFERENCE_ERROR, H, any_vector, assert_close, rotation_vector, stress_angle, ulps,
    unit_quaternion,
};
use liebe_core::numeric::central_difference;
use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Manifold, Matrix, Se3, Se23, So3, Vector};
use proptest::prelude::*;

type Xi = Vector<f64, 9>;

fn tangent(angles: impl Strategy<Value = f64>) -> impl Strategy<Value = Xi> {
    (any_vector::<6>(3.0), rotation_vector(angles))
        .prop_map(|(columns, omega)| Vector::concat(columns, omega))
}

fn any_pose() -> impl Strategy<Value = Se23<f64>> {
    (unit_quaternion(), any_vector::<3>(10.0), any_vector::<3>(10.0))
        .prop_map(|(q, v, p)| Se23::new(So3::from_quaternion(q), v, p))
}

/// `ξ^ = [[[ω]×, v, p], [0, 0, 0], [0, 0, 0]]`.
fn hat(xi: Xi) -> Matrix<f64, 5, 5> {
    let [vx, vy, vz, px, py, pz, x, y, z] = xi.0;
    Matrix([[0.0, -z, y, vx, px], [z, 0.0, -x, vy, py], [-y, x, 0.0, vz, pz], [0.0; 5], [0.0; 5]])
}

// Each three-vector has norm ≤ √3 times the component limit in the generator.
const TANGENT_COLUMN: f64 = 6.0;
const POSE_COLUMN: f64 = 18.0;
// On the principal chart ‖J⁻¹_SO(3)‖ ≤ π/2. Two Jacobian products and
// a rotation round trip cost a few dozen ulps per unit of column length.
const ROUNDTRIP: f64 = ulps(64.0);
const DIFFERENCE_TOLERANCE: f64 = 64.0 * DIFFERENCE_ERROR * TANGENT_COLUMN;

proptest! {
    #[test]
    fn exp_matches_the_pade_matrix_exponential(xi in tangent(stress_angle())) {
        let generator = hat(xi);
        let reference = nalgebra::Matrix5::from_fn(|i, j| generator[i][j]).exp();
        let expected = Matrix::from_fn(|i, j| reference[(i, j)]);
        // Scaling and squaring loses O(‖ξ^‖ ε) relative accuracy.
        let tolerance = 32.0 * f64::EPSILON * (1.0 + xi.norm()) * expected.max_abs();
        assert_close!(Se23::exp(xi).to_matrix(), expected, tolerance);
    }

    #[test]
    fn each_column_projects_to_the_se3_exponential(xi in tangent(stress_angle())) {
        let g = Se23::exp(xi);
        for (offset, column) in [(0, g.velocity()), (3, g.position())] {
            let twist = Vector::concat(xi.segment::<3>(offset), xi.segment::<3>(6));
            let projected = Se3::exp(twist);
            // SE(3) decodes its translation from a motor after forming the rotor.
            assert_close!(g.rotation().to_matrix(), projected.rotation().to_matrix(), ulps(16.0));
            assert_close!(column, projected.translation(), ulps(32.0) * TANGENT_COLUMN);
        }
    }

    #[test]
    fn log_exp_roundtrips_inside_the_principal_chart(xi in tangent(0.0..(PI - 1e-9))) {
        assert_close!(Se23::exp(xi).log(), xi, ROUNDTRIP * TANGENT_COLUMN);
    }

    #[test]
    fn exp_log_roundtrips_on_the_cut(xi in tangent(stress_angle())) {
        let g = Se23::exp(xi);
        assert_close!(Se23::exp(g.log()).to_matrix(), g.to_matrix(), ROUNDTRIP * TANGENT_COLUMN);
    }

    #[test]
    fn exp_log_roundtrips_on_arbitrary_poses(g in any_pose()) {
        assert_close!(Se23::exp(g.log()).to_matrix(), g.to_matrix(), ROUNDTRIP * POSE_COLUMN);
    }

    #[test]
    fn homogeneous_matrix_roundtrips(g in any_pose()) {
        let m = g.to_matrix();
        // Only the rotation is recomputed, via Shepperd normalization and expansion.
        assert_close!(Se23::from_matrix(&m).to_matrix(), m, ulps(9.0));
    }

    #[test]
    fn composition_matches_matrix_multiplication(a in any_pose(), b in any_pose()) {
        // One rotation and one addition per column, by cross products or row dots.
        assert_close!((a * b).to_matrix(), a.to_matrix() * b.to_matrix(), ulps(12.0) * 2.0 * POSE_COLUMN);
    }

    #[test]
    fn product_is_associative(a in any_pose(), b in any_pose(), c in any_pose()) {
        let tolerance = ulps(32.0) * 3.0 * POSE_COLUMN;
        assert_close!(((a * b) * c).to_matrix(), (a * (b * c)).to_matrix(), tolerance);
    }

    #[test]
    fn right_inverse_cancels_the_pose(g in any_pose()) {
        // The two quaternion rotations of each column cancel in exact arithmetic.
        assert_close!((g * g.inverse()).to_matrix(), Matrix::identity(), ulps(24.0) * POSE_COLUMN);
    }

    #[test]
    fn left_inverse_cancels_the_pose(g in any_pose()) {
        assert_close!((g.inverse() * g).to_matrix(), Matrix::identity(), ulps(24.0) * POSE_COLUMN);
    }

    #[test]
    fn right_identity_preserves_the_pose_exactly(g in any_pose()) {
        assert_eq!(g * Se23::IDENTITY, g);
    }

    #[test]
    fn left_identity_preserves_the_pose_exactly(g in any_pose()) {
        assert_eq!(Se23::IDENTITY * g, g);
    }

    #[test]
    fn right_retraction_inverts_boxminus(a in any_pose(), b in any_pose()) {
        assert_close!(b.boxplus(a.boxminus(&b)).to_matrix(), a.to_matrix(), ROUNDTRIP * 2.0 * POSE_COLUMN);
    }

    #[test]
    fn adjoint_conjugates_the_exponential(g in any_pose(), xi in tangent(stress_angle())) {
        let conjugated = g * Se23::exp(xi) * g.inverse();
        // Ad adds a cross product of a pose column with the rotation vector.
        let scale = TANGENT_COLUMN + PI * POSE_COLUMN;
        assert_close!(conjugated.to_matrix(), Se23::exp(g.adjoint() * xi).to_matrix(), ulps(64.0) * scale);
    }

    #[test]
    fn adjoint_is_a_homomorphism(a in any_pose(), b in any_pose()) {
        assert_close!((a * b).adjoint(), a.adjoint() * b.adjoint(), ulps(32.0) * 2.0 * POSE_COLUMN);
    }

    #[test]
    fn ad_is_the_matrix_commutator(a in tangent(stress_angle()), b in tangent(stress_angle())) {
        // The commutator subtracts two dot products, each bounded by π times a column norm.
        let tolerance = ulps(8.0) * 2.0 * PI * TANGENT_COLUMN;
        assert_close!(hat(Se23::ad(a) * b), hat(a) * hat(b) - hat(b) * hat(a), tolerance);
    }

    #[test]
    fn ad_is_the_derivative_of_the_adjoint(xi in tangent(stress_angle())) {
        common::check_adjoint_derivative::<Se23<f64>, 9>(xi);
    }

    #[test]
    fn left_jacobian_times_its_inverse_is_identity(xi in tangent(stress_angle())) {
        let product = Se23::left_jacobian(xi) * Se23::left_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), ROUNDTRIP * TANGENT_COLUMN);
    }

    #[test]
    fn right_jacobian_times_its_inverse_is_identity(xi in tangent(stress_angle())) {
        let product = Se23::right_jacobian(xi) * Se23::right_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), ROUNDTRIP * TANGENT_COLUMN);
    }

    #[test]
    fn adjoint_maps_the_right_jacobian_to_the_left(xi in tangent(stress_angle())) {
        let right = Se23::right_jacobian(xi);
        assert_close!(Se23::left_jacobian(xi), Se23::exp(xi).adjoint() * right, ROUNDTRIP * TANGENT_COLUMN);
    }

    #[test]
    fn left_jacobian_inverts_up_to_two_pi(xi in tangent(PI..(TAU - 0.1))) {
        // Each inverse corner has two J⁻¹ factors, each ≤ θ/(2 sin(θ/2)) < 64 here.
        let product = Se23::left_jacobian(xi) * Se23::left_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), ulps(16.0) * TANGENT_COLUMN * 64.0 * 64.0);
    }

    #[test]
    fn left_jacobian_linearizes_exp(xi in tangent(stress_angle())) {
        let inverse = Se23::exp(xi).inverse();
        let numeric = central_difference(|delta| (Se23::exp(xi + delta) * inverse).log(), H);
        assert_close!(Se23::left_jacobian(xi), numeric, DIFFERENCE_TOLERANCE);
    }

    #[test]
    fn right_jacobian_linearizes_exp(xi in tangent(stress_angle())) {
        let g = Se23::exp(xi);
        let numeric = central_difference(|delta| Se23::exp(xi + delta).boxminus(&g), H);
        assert_close!(Se23::right_jacobian(xi), numeric, DIFFERENCE_TOLERANCE);
    }

    #[test]
    fn left_jacobian_inverse_linearizes_log(xi in tangent(0.0..3.0)) {
        let g = Se23::exp(xi);
        let numeric = central_difference(|delta| (Se23::exp(delta) * g).log(), H);
        assert_close!(Se23::left_jacobian_inv(xi), numeric, DIFFERENCE_TOLERANCE);
    }

    #[test]
    fn right_jacobian_inverse_linearizes_log(xi in tangent(0.0..3.0)) {
        let g = Se23::exp(xi);
        let numeric = central_difference(|delta| g.boxplus(delta).log(), H);
        assert_close!(Se23::right_jacobian_inv(xi), numeric, DIFFERENCE_TOLERANCE);
    }
}

#[test]
fn identity_has_zero_log() {
    assert_eq!(Se23::<f64>::IDENTITY.log(), Xi::zeros());
}

#[test]
fn zero_tangent_maps_to_identity() {
    assert_eq!(Se23::exp(Xi::zeros()), Se23::IDENTITY);
}

const NO_ROTATION: Xi = Vector([1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 0.0, 0.0, 0.0]);

#[test]
fn without_rotation_exp_preserves_velocity_exactly() {
    assert_eq!(Se23::exp(NO_ROTATION).velocity(), NO_ROTATION.segment(0));
}

#[test]
fn without_rotation_exp_preserves_position_exactly() {
    assert_eq!(Se23::exp(NO_ROTATION).position(), NO_ROTATION.segment(3));
}

#[test]
fn without_rotation_log_undoes_exp_exactly() {
    assert_eq!(Se23::exp(NO_ROTATION).log(), NO_ROTATION);
}

#[test]
fn without_rotation_the_left_jacobian_stops_at_half_ad() {
    // ad² = 0 when the rotation block vanishes.
    let expected = Matrix::identity() + Se23::ad(NO_ROTATION) * 0.5;
    assert_eq!(Se23::left_jacobian(NO_ROTATION), expected);
}

fn half_turn(sign: f64) -> Se23<f64> {
    Se23::new(
        So3::from_quaternion([0.0, 0.0, sign, 0.0]),
        Vector([1.0, 2.0, 3.0]),
        Vector([-4.0, 5.0, 6.0]),
    )
}

#[test]
fn exact_half_turn_has_one_log_for_both_quaternion_signs() {
    assert_eq!(half_turn(-1.0).log(), half_turn(1.0).log());
}

#[test]
fn exact_half_turn_log_chooses_the_positive_axis() {
    assert_eq!(half_turn(-1.0).log().segment(6), Vector([0.0, PI, 0.0]));
}

#[test]
fn exact_half_turn_roundtrips_across_quaternion_signs() {
    // The axis is exact. The two planar rotations act on coordinates up to six.
    let recovered = Se23::exp(half_turn(-1.0).log());
    assert_close!(recovered.to_matrix(), half_turn(1.0).to_matrix(), ulps(6.0) * 6.0);
}

fn repeated_product() -> Se23<f64> {
    let step = Se23::exp(Vector([0.1, 0.2, 0.3, -0.4, 0.5, 0.6, 0.7, -0.8, 0.9]));
    (0..10_000).fold(Se23::IDENTITY, |g, _| g * step)
}

#[test]
fn normalization_after_repeated_products_keeps_both_columns() {
    let g = repeated_product();
    let normalized = g.normalized();
    assert_eq!(normalized.velocity(), g.velocity());
    assert_eq!(normalized.position(), g.position());
}

#[test]
fn normalization_after_repeated_products_restores_a_unit_quaternion() {
    // One quaternion normalization followed by an independent norm.
    let normalized = repeated_product().normalized();
    assert_close!(Vector(normalized.rotation().quaternion()).norm(), 1.0_f64, ulps(2.0));
}

fn switch_tangents() -> impl Iterator<Item = Vector<f32, 9>> {
    [0.0_f32, 1e-3, 0.01, 0.3, 0.5, 1.0, 2.0, 3.1]
        .into_iter()
        .map(|theta| Vector([0.3, -0.7, 1.1, -1.2, 0.0, 0.5, theta * 0.6, -theta * 0.8, 0.0]))
}

// The two columns here are near unit length. Each round trip involves
// two short products and one evaluation on either side of the series switch.
const F32_ROUNDTRIP: f32 = 32.0 * f32::EPSILON;

#[test]
fn f32_log_inverts_exp_at_both_series_switches() {
    for xi in switch_tangents() {
        assert_close!(Se23::exp(xi).log(), xi, f64::from(F32_ROUNDTRIP));
    }
}

#[test]
fn f32_left_jacobian_inverts_at_both_series_switches() {
    for xi in switch_tangents() {
        let product = Se23::left_jacobian(xi) * Se23::left_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), f64::from(F32_ROUNDTRIP));
    }
}
