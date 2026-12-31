//! Extended pose invariants, independent Padé exponential and chart derivatives.

mod common;

use core::f64::consts::{PI, TAU};

use common::{any_vector, assert_close, rotation_vector, stress_angle, unit_quaternion};
use liebe_core::numeric::central_difference;
use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Manifold, Matrix, Se3, Se23, So3, Vector};
use proptest::prelude::*;

type Tangent = Vector<f64, 9>;

fn tangent(angles: impl Strategy<Value = f64>) -> impl Strategy<Value = Tangent> {
    (any_vector::<6>(3.0), rotation_vector(angles)).prop_map(|(columns, omega)| {
        let mut xi = Vector::zeros();
        xi.set_segment(0, &columns);
        xi.set_segment(6, &omega);
        xi
    })
}

fn any_pose() -> impl Strategy<Value = Se23<f64>> {
    (unit_quaternion(), any_vector::<3>(10.0), any_vector::<3>(10.0))
        .prop_map(|(q, v, p)| Se23::new(So3::from_quaternion(q), v, p))
}

/// `ξ^ = [[[ω]×, v, p], [0, 0, 0], [0, 0, 0]]`.
fn hat(xi: Tangent) -> Matrix<f64, 5, 5> {
    let [vx, vy, vz, px, py, pz, x, y, z] = xi.0;
    Matrix([[0.0, -z, y, vx, px], [z, 0.0, -x, vy, py], [-y, x, 0.0, vz, pz], [0.0; 5], [0.0; 5]])
}

// With h = 10⁻⁶ and both tangent columns bounded by 3, the ε/h term dominates
// the central-difference truncation error. The 1e-7 budget is the SE(3) test's.
const H: f64 = 1e-6;
const DIFFERENCE_TOLERANCE: f64 = 1e-7;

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
            let mut twist = Vector::zeros();
            twist.set_segment(0, &xi.segment::<3>(offset));
            twist.set_segment(3, &xi.segment::<3>(6));
            let projected = Se3::exp(twist);
            assert_close!(g.rotation().to_matrix(), projected.rotation().to_matrix(), 1e-14);
            assert_close!(column, projected.translation(), 1e-13);
        }
    }

    #[test]
    fn log_exp_roundtrips_inside_the_principal_chart(xi in tangent(0.0..(PI - 1e-9))) {
        assert_close!(Se23::exp(xi).log(), xi, 1e-12);
    }

    #[test]
    fn exp_log_roundtrips_on_the_cut(xi in tangent(stress_angle())) {
        let g = Se23::exp(xi);
        assert_close!(Se23::exp(g.log()).to_matrix(), g.to_matrix(), 1e-12);
    }

    #[test]
    fn exp_log_roundtrips_on_arbitrary_poses(g in any_pose()) {
        assert_close!(Se23::exp(g.log()).to_matrix(), g.to_matrix(), 1e-12);
    }

    #[test]
    fn homogeneous_matrix_roundtrips(g in any_pose()) {
        let m = g.to_matrix();
        assert_close!(Se23::from_matrix(&m).to_matrix(), m, 2e-15);
    }

    #[test]
    fn composition_matches_matrix_multiplication(a in any_pose(), b in any_pose()) {
        assert_close!((a * b).to_matrix(), a.to_matrix() * b.to_matrix(), 1e-13);
    }

    #[test]
    fn product_is_associative(a in any_pose(), b in any_pose(), c in any_pose()) {
        assert_close!(((a * b) * c).to_matrix(), (a * (b * c)).to_matrix(), 1e-12);
    }

    #[test]
    fn inverse_and_identity(g in any_pose()) {
        assert_close!((g * g.inverse()).to_matrix(), Matrix::identity(), 1e-13);
        assert_close!((g.inverse() * g).to_matrix(), Matrix::identity(), 1e-13);
        assert_eq!(g * Se23::IDENTITY, g);
        assert_eq!(Se23::IDENTITY * g, g);
    }

    #[test]
    fn right_retraction_inverts_boxminus(a in any_pose(), b in any_pose()) {
        assert_close!(b.boxplus(a.boxminus(&b)).to_matrix(), a.to_matrix(), 1e-12);
    }

    #[test]
    fn adjoint_conjugates_the_exponential(g in any_pose(), xi in tangent(stress_angle())) {
        let conjugated = g * Se23::exp(xi) * g.inverse();
        assert_close!(conjugated.to_matrix(), Se23::exp(g.adjoint() * xi).to_matrix(), 1e-12);
    }

    #[test]
    fn adjoint_is_a_homomorphism(a in any_pose(), b in any_pose()) {
        assert_close!((a * b).adjoint(), a.adjoint() * b.adjoint(), 1e-12);
    }

    #[test]
    fn ad_is_the_matrix_commutator(a in tangent(stress_angle()), b in tangent(stress_angle())) {
        assert_close!(hat(Se23::ad(a) * b), hat(a) * hat(b) - hat(b) * hat(a), 1e-13);
    }

    #[test]
    fn ad_is_the_derivative_of_the_adjoint(xi in tangent(stress_angle())) {
        let numeric = (Se23::exp(xi * H).adjoint() - Se23::exp(xi * -H).adjoint()) * (0.5 / H);
        assert_close!(Se23::ad(xi), numeric, DIFFERENCE_TOLERANCE);
    }

    #[test]
    fn left_and_right_jacobians_invert(xi in tangent(stress_angle())) {
        let jl = Se23::left_jacobian(xi);
        let jr = Se23::right_jacobian(xi);
        assert_close!(jl * Se23::left_jacobian_inv(xi), Matrix::identity(), 1e-12);
        assert_close!(jr * Se23::right_jacobian_inv(xi), Matrix::identity(), 1e-12);
        assert_close!(jl, Se23::exp(xi).adjoint() * jr, 1e-12);
    }

    #[test]
    fn left_jacobian_inverts_up_to_two_pi(xi in tangent(PI..(TAU - 0.1))) {
        // Near 2π each inverse corner contains two factors of J⁻¹.
        let product = Se23::left_jacobian(xi) * Se23::left_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), 1e-10);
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
    assert_eq!(Se23::<f64>::IDENTITY.log(), Tangent::zeros());
    assert_eq!(Se23::exp(Tangent::zeros()), Se23::IDENTITY);
}

#[test]
fn pure_velocity_and_position_are_independent() {
    let xi = Vector([1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 0.0, 0.0, 0.0]);
    let g = Se23::exp(xi);
    assert_eq!(g.velocity(), xi.segment(0));
    assert_eq!(g.position(), xi.segment(3));
    assert_eq!(g.log(), xi);
    assert_eq!(Se23::left_jacobian(xi), Matrix::identity() + Se23::ad(xi) * 0.5);
}

#[test]
fn exact_half_turn_has_one_log_for_both_quaternion_signs() {
    let pose = |sign| {
        Se23::new(
            So3::from_quaternion([0.0, 0.0, sign, 0.0]),
            Vector([1.0, 2.0, 3.0]),
            Vector([-4.0, 5.0, 6.0]),
        )
    };
    let xi = pose(-1.0).log();
    assert_eq!(xi, pose(1.0).log());
    assert_eq!(xi.segment(6), Vector([0.0, PI, 0.0]));
    assert_close!(Se23::exp(xi).to_matrix(), pose(1.0).to_matrix(), 1e-14);
}

#[test]
fn normalization_after_repeated_products_keeps_both_columns() {
    let step = Se23::exp(Vector([0.1, 0.2, 0.3, -0.4, 0.5, 0.6, 0.7, -0.8, 0.9]));
    let g = (0..10_000).fold(Se23::IDENTITY, |g, _| g * step);
    let normalized = g.normalized();
    assert_eq!(normalized.velocity(), g.velocity());
    assert_eq!(normalized.position(), g.position());
    assert_close!(Vector(normalized.rotation().quaternion()).norm(), 1.0_f64, 2.0 * f64::EPSILON);
}

#[test]
fn f32_roundtrips_at_both_series_switches() {
    for theta in [0.0_f32, 1e-3, 0.01, 0.3, 0.5, 1.0, 2.0, 3.1] {
        let xi = Vector([0.3, -0.7, 1.1, -1.2, 0.0, 0.5, theta * 0.6, -theta * 0.8, 0.0]);
        let tolerance = 32.0 * f64::from(f32::EPSILON);
        assert_close!(Se23::exp(xi).log(), xi, tolerance);
        let product = Se23::left_jacobian(xi) * Se23::left_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), tolerance);
    }
}
