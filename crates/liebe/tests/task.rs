//! Geometric residuals for a right perturbation `[v; ω]` of the link.

#[path = "../../liebe-core/tests/common/mod.rs"]
mod common;

use common::assert_close;
use liebe::kinematics::task;
use liebe::numeric::central_difference;
use liebe::{LieGroup, Manifold, Matrix, Scalar, Se3, So3, Vec3, Vector};

#[test]
fn at_identity_position_and_orientation_select_complementary_twist_blocks() {
    fn check<S: Scalar>() {
        let t = Se3::<S>::IDENTITY;
        let identity = Matrix::<S, 6, 6>::identity();
        assert_eq!(task::pose(&t, &t), (Vector::zeros(), identity));
        assert_eq!(task::position(&t, Vec3::zeros()), (Vec3::zeros(), identity.block(0, 0)));
        assert_eq!(task::orientation(&t, &So3::IDENTITY), (Vec3::zeros(), identity.block(3, 0)));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn residuals_and_body_jacobians_match_right_increments_on_both_sides_of_the_cut() {
    fn check<S: Scalar>(h: S) {
        let target = Se3::new(So3::exp(Vec3::unit(1) * S::HALF), Vec3::unit(0));
        let axis = Vec3::new(S::ONE, -S::TWO, S::HALF).normalized();
        // Keep each two-sided stencil on its own branch of the logarithm.
        let gap = S::lit(4.0) * h;
        for angle in [S::ZERO, S::HALF, S::PI - gap, -S::PI + gap] {
            let omega = axis * angle;
            let [x, y, z] = omega.0;
            let xi = Vector([S::HALF, -S::ONE, S::TWO, x, y, z]);
            let current = target * Se3::exp(xi);
            let pose = |delta| task::pose(&current.boxplus(delta), &target);
            let orientation =
                |delta| task::orientation(&current.boxplus(delta), &target.rotation());
            let position = |delta| task::position(&current.boxplus(delta), target.translation());
            let (r, j) = pose(Vector::zeros());
            let (angular, j_angular) = orientation(Vector::zeros());
            let (offset, j_position) = position(Vector::zeros());

            // A few dozen ulps for exp, composition and log at unit scale.
            let roundoff = 32.0 * S::EPSILON.to_f64();
            assert_close!(r, xi, roundoff);
            assert_close!(angular, omega, roundoff);
            assert_close!(offset, current.translation() - target.translation(), roundoff);

            // Central differences balance O(h²) truncation and O(ε/h) roundoff.
            let tolerance = 8.0 * (h.squared() + S::EPSILON / h).to_f64();
            assert_close!(j, central_difference(|d| pose(d).0, h), tolerance);
            assert_close!(j_angular, central_difference(|d| orientation(d).0, h), tolerance);
            assert_close!(j_position, central_difference(|d| position(d).0, h), tolerance);
        }
    }
    check::<f32>(0.004);
    check::<f64>(1e-5);
}

#[test]
fn exact_half_turn_uses_the_canonical_logarithm_and_its_branch_jacobian() {
    fn check<S: Scalar>() {
        let (zero, half_pi) = (S::ZERO, S::HALF * S::PI);
        // At π about z the inverse right Jacobian maps x to (π/2)y.
        let tolerance = 8.0 * S::EPSILON.to_f64();
        for sign in [-S::ONE, S::ONE] {
            let rotation = So3::from_quaternion([zero, zero, zero, sign]);
            let current = Se3::new(rotation, Vec3::unit(0));
            let (r, j) = task::pose(&current, &Se3::IDENTITY);
            let (angular, j_angular) = task::orientation(&current, &So3::IDENTITY);
            assert_close!(r, Vector([zero, -half_pi, zero, zero, zero, S::PI]), tolerance);
            assert_close!(angular, Vec3::unit(2) * S::PI, tolerance);
            assert_close!(j_angular.column(3), Vec3::unit(1) * half_pi, tolerance);
            assert_close!(j.block(3, 0), j_angular, tolerance);
            assert!(j.max_abs().is_finite());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn a_large_plane_offset_can_have_a_finite_signed_distance() {
    let normal = Vector([0.75; 3]);
    let plane = liebe::Plane::from_normal(normal, f64::MAX);
    let (Vector([distance]), _) = task::on_plane(&Se3::IDENTITY, Vec3::zeros(), plane);
    // Three equal components give ‖n‖ = ¾√3. Compare after scaling to
    // avoid overflow, allowing rounding in the square root and division.
    assert_close!(distance / f64::MAX, 1.0 / (0.75 * 3.0_f64.sqrt()), 4.0 * f64::EPSILON);
}

#[test]
fn a_subnormal_bearing_keeps_the_inverse_length_scale() {
    let jacobian = |x| task::look_at(&Se3::IDENTITY, Vec3::unit(0), Vector([x; 3])).1;
    let length = 5.0e-309_f64;
    // Only translation columns scale with inverse range. Eight roundings
    // cover normalization, angular differentiation and rescaling.
    let expected = jacobian(1.0).block::<2, 3>(0, 0);
    let actual = jacobian(length).block::<2, 3>(0, 0) * length;
    assert_close!(actual, expected, 8.0 * f64::EPSILON);
}
