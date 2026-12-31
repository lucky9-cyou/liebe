//! Global bounds against analytic minima and independent forward kinematics.

#![cfg(feature = "clarabel")]

#[path = "../../robots.rs"]
pub mod robots;

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Se3, So3, Vec3, Vector};
use liebe_solve::ik::global::GlobalIk;

const X: Vec3<f64> = Vector([1.0, 0.0, 0.0]);
const Y: Vec3<f64> = Vector([0.0, 1.0, 0.0]);
const Z: Vec3<f64> = Vector([0.0, 0.0, 1.0]);

fn planar() -> Chain<f64, 2> {
    Chain::new(
        [Screw::revolute(Z, Vec3::zeros()), Screw::revolute(Z, X)],
        Se3::from_translation(X * 2.0),
    )
    .with_limits(Vector([-PI; 2]), Vector([PI; 2]))
}

#[test]
fn root_socp_certifies_a_box_projection_with_one_active_stop() {
    let slides = Chain::new([Screw::prismatic(X), Screw::prismatic(Y)], Se3::IDENTITY)
        .with_limits(Vector([-1.0; 2]), Vector([1.0; 2]));
    let target = Se3::from_translation(X * 2.0 + Y * 0.375 + Z);
    let problem = GlobalIk::try_new(&slides, &target, 0.0).unwrap();
    // A coordinate sweep solves orthogonal slides exactly up to the outward
    // rounding of the affine evaluation, support function and norms.
    let solution = problem.solve(64.0 * f64::EPSILON, 0).unwrap();
    assert!(solution.converged(), "gap {}", solution.gap());
    assert_eq!(solution.splits(), 0);
    assert!(problem.verify(&solution));
    assert!(solution.lower_bound() <= 2_f64.sqrt());
    assert!(solution.upper_bound() >= 2_f64.sqrt());
    assert!(solution.joints()[0] <= 1.0);
}

#[test]
fn bisection_escapes_a_stationary_straight_arm_and_certifies_reachability() {
    let chain = planar();
    let goal = Se3::from_translation(X);
    let problem = GlobalIk::try_new(&chain, &goal, 0.0).unwrap();
    let root = problem.solve(1e-7, 0).unwrap();
    assert!(problem.verify(&root));
    assert!(!root.converged());
    assert!(root.upper_bound() >= 1.0);

    // Two unit links reach radius one at an elbow angle of ±2π/3.
    let solution = problem.solve(1e-7, 512).unwrap();
    assert!(solution.converged(), "gap {}", solution.gap());
    assert!(problem.verify(&solution));
    assert_eq!(solution.lower_bound(), 0.0);
    let q = solution.joints();
    assert!(q.iter().all(|x| (-PI..=PI).contains(x)));
    assert!((chain.forward(&q).translation() - X).norm() <= 1e-7);
    assert!((q[1].abs() - TAU / 3.0).abs() < 2e-7);
}

#[test]
fn two_rotations_cannot_extend_past_the_sum_of_the_link_lengths() {
    let chain = planar();
    let goal = Se3::from_translation(X * 3.0);
    let problem = GlobalIk::try_new(&chain, &goal, 0.3).unwrap();
    // The fully extended arm has the desired orientation and the largest possible radius.
    let solution = problem.solve(1e-6, 2048).unwrap();
    assert!(solution.converged(), "gap {}", solution.gap());
    assert!(problem.verify(&solution));
    assert!(solution.lower_bound() <= 1.0 && 1.0 <= solution.upper_bound());
    assert!(solution.lower_bound() > 0.0);
}

#[test]
fn rotation_and_translation_weights_select_the_best_admissible_angle() {
    let arm = Chain::new([Screw::revolute(Z, Vec3::zeros())], Se3::from_translation(X))
        .with_limits(Vector([-0.5]), Vector([0.4]));
    let goal = Se3::new(So3::exp(Z * FRAC_PI_2), X);
    for weight in [0.25_f64, 1.0] {
        // f² = 2(1 − cos q) + 4w²(1 − sin q).
        let free = (2.0 * weight * weight).atan();
        let angle = if free > 0.4 { 0.4 } else { free };
        let optimum =
            (2.0 * (1.0 - angle.cos()) + 4.0 * weight * weight * (1.0 - angle.sin())).sqrt();
        let problem = GlobalIk::try_new(&arm, &goal, weight).unwrap();
        let solution = problem.solve(1e-8, 128).unwrap();
        assert!(solution.converged(), "gap {}", solution.gap());
        assert!(problem.verify(&solution));
        assert!(solution.lower_bound() <= optimum && optimum <= solution.upper_bound());
        assert!((-0.5..=0.4).contains(&solution.joints()[0]));
    }
}

#[test]
fn a_rotating_slide_matches_the_projection_onto_a_sector() {
    let arm = Chain::new(
        [Screw::revolute(Z, Vec3::zeros()), Screw::prismatic(X)],
        Se3::from_translation(X),
    )
    .with_limits(Vector([-0.5, 0.0]), Vector([0.5, 1.0]));
    let goal = Se3::from_translation(Y * 3.0);
    let problem = GlobalIk::try_new(&arm, &goal, 0.0).unwrap();
    // The radial projection 3 sin(0.5) lies strictly inside [1,2].
    let optimum = 3.0 * 0.5_f64.cos();
    let solution = problem.solve(1e-7, 256).unwrap();
    assert!(solution.converged(), "gap {}", solution.gap());
    assert!(problem.verify(&solution));
    assert!(solution.lower_bound() <= optimum && optimum <= solution.upper_bound());
    assert!((-0.5..=0.5).contains(&solution.joints()[0]));
    assert!((0.0..=1.0).contains(&solution.joints()[1]));
}

#[test]
fn a_fixed_joint_beyond_one_turn_keeps_its_actual_coordinate() {
    let q = TAU + 0.5;
    let arm = Chain::new([Screw::revolute(Z, Vec3::zeros())], Se3::from_translation(X))
        .with_limits(Vector([q]), Vector([q]));
    let target = Se3::from_translation(X);
    let problem = GlobalIk::try_new(&arm, &target, 1.0).unwrap();
    let optimum = 2.0 * 3_f64.sqrt() * (0.5 * q).sin().abs();
    let solution = problem.solve(1e-10, 0).unwrap();
    assert!(solution.converged(), "gap {}", solution.gap());
    assert!(problem.verify(&solution));
    assert_eq!(solution.joints()[0], q);
    assert!(solution.lower_bound() <= optimum && optimum <= solution.upper_bound());
}

#[test]
fn ur5_pose_solution_has_an_independent_forward_kinematics_check() {
    let q = Vector([0.3, -0.7, 0.65, -0.2, 0.8, 0.25]);
    let arm = robots::ur5().with_limits(q - Vector([0.15; 6]), q + Vector([0.25; 6]));
    let pose = arm.forward(&q);
    let problem = GlobalIk::try_new(&arm, &pose, 1.0).unwrap();
    let solution = problem.solve(1e-9, 16).unwrap();
    assert!(solution.converged(), "gap {}", solution.gap());
    assert!(problem.verify(&solution));
    assert!((arm.forward(&solution.joints()).to_matrix() - pose.to_matrix()).max_abs() < 1e-9);
}

#[test]
fn perpendicular_axes_match_the_distance_to_a_spherical_patch() {
    // Rx(a) Ry(b) X = (cos b, sin a sin b, −cos a sin b).
    let arm = Chain::new(
        [Screw::revolute(X, Vec3::zeros()), Screw::revolute(Y, Vec3::zeros())],
        Se3::from_translation(X),
    )
    .with_limits(Vector([-0.25, 0.5]), Vector([1.5, 2.5]));
    let goal = Se3::from_translation(Y * 1.5 - Z * 2.0);
    let problem = GlobalIk::try_new(&arm, &goal, 0.0).unwrap();
    // At b = π/2 and a = atan(3/4) the radial projection has distance 2.5 − 1.
    let solution = problem.solve(1e-7, 1024).unwrap();
    assert!(problem.verify(&solution));
    assert!(solution.converged(), "gap {}", solution.gap());
    assert!(solution.lower_bound() <= 1.5 && 1.5 <= solution.upper_bound());
}

#[test]
fn no_representable_midpoint_returns_the_unresolved_gap() {
    let arm = Chain::new([Screw::prismatic(X)], Se3::IDENTITY)
        .with_limits(Vector([1.0]), Vector([1.0_f64.next_up()]));
    let problem = GlobalIk::try_new(&arm, &Se3::IDENTITY, 0.0).unwrap();
    let solution = problem.solve(0.0, 32).unwrap();
    assert_eq!(solution.splits(), 0);
    assert!(!solution.converged());
    assert!(problem.verify(&solution));
    assert!(solution.lower_bound() <= 1.0 && 1.0 <= solution.upper_bound());
}

#[test]
fn finite_slides_do_not_need_a_representable_square_or_cube() {
    for length in [1e-300, 1e-200, 1e105, 1e152, 1e200, 1e300] {
        let arm = Chain::new([Screw::prismatic(X)], Se3::IDENTITY)
            .with_limits(Vector([0.0]), Vector([length]));
        let goal = Se3::from_translation(X * (2.0 * length));
        let problem = GlobalIk::try_new(&arm, &goal, 0.0).unwrap();
        // The same affine projection at either scale needs only rounding slack.
        let solution = problem.solve(64.0 * f64::EPSILON * length, 0).unwrap();
        assert!(solution.converged(), "gap {}", solution.gap());
        assert!(problem.verify(&solution));
        assert!(solution.lower_bound() <= length && length <= solution.upper_bound());
        assert_eq!(solution.joints()[0], length);
    }
    let bounded =
        Chain::new([Screw::prismatic(X)], Se3::IDENTITY).with_limits(Vector([-1.0]), Vector([1.0]));
    let goal = Se3::from_translation(X * 1e200);
    let problem = GlobalIk::try_new(&bounded, &goal, 0.0).unwrap();
    let solution = problem.solve(64.0 * f64::EPSILON * 1e200, 0).unwrap();
    assert!(solution.converged() && problem.verify(&solution));
    assert!(solution.lower_bound() <= 1e200 && 1e200 <= solution.upper_bound());
}

#[test]
fn nonorthogonal_slides_recover_a_coupled_solution_without_bisection() {
    let arm = Chain::new([Screw::prismatic(X), Screw::prismatic(X + Y)], Se3::IDENTITY)
        .with_limits(Vector([-1.0; 2]), Vector([1.0; 2]));
    let goal = Se3::from_translation(X * 0.2 + Y * 0.3);
    let problem = GlobalIk::try_new(&arm, &goal, 0.0).unwrap();
    let solution = problem.solve(1e-8, 0).unwrap();
    assert!(solution.converged(), "gap {}", solution.gap());
    assert!(problem.verify(&solution));
    assert_eq!(solution.lower_bound(), 0.0);
    let expected = Vector([-0.1, 0.3 * 2_f64.sqrt()]);
    assert!((solution.joints() - expected).norm() < 2e-8);
}

#[test]
fn nonunit_helical_twist_matches_the_closed_form_across_half_turns() {
    // The screw follows a unit-radius circle with angle 2q and rises by q/2.
    let screw = Screw::from_parts(Y * -2.0 + Z * 0.5, Z * 2.0);
    for q in [-PI, -FRAC_PI_2, -1e-12, 0.0, 1e-12, FRAC_PI_2, PI] {
        let arm = Chain::new([screw], Se3::IDENTITY).with_limits(Vector([q]), Vector([q]));
        let problem = GlobalIk::try_new(&arm, &Se3::IDENTITY, 0.5).unwrap();
        // ‖t‖² = 4 sin² q + q²/4,  w² ‖R − I‖² = 2 sin² q.
        let optimum = (6.0 * q.sin().powi(2) + 0.25 * q * q).sqrt();
        let solution = problem.solve(1e-10, 0).unwrap();
        assert!(solution.converged(), "gap {}", solution.gap());
        assert!(problem.verify(&solution));
        assert!(solution.lower_bound() <= optimum && optimum <= solution.upper_bound());
    }
}

#[test]
fn tiny_joint_ranges_scale_the_twist_before_the_moment_arm() {
    let screw = Screw::from_parts(Vec3::zeros(), Z * 1e300);
    let radius = 1e20;
    for h in [0.0, 1e-300] {
        let arm = Chain::new([screw], Se3::from_translation(X * radius))
            .with_limits(Vector([-h]), Vector([h]));
        let problem = GlobalIk::try_new(&arm, &Se3::IDENTITY, 0.0).unwrap();
        // ω × p overflows, but the scaled derivative (h ω) × p is finite.
        let solution = problem.solve(0.0, 0).unwrap();
        assert!(problem.verify(&solution));
        assert!(solution.lower_bound() <= radius && radius <= solution.upper_bound());
    }
}

#[test]
fn finite_distance_survives_a_large_unnormalized_support_product() {
    let arm =
        Chain::new([Screw::prismatic(X)], Se3::IDENTITY).with_limits(Vector([0.0]), Vector([0.0]));
    let target = Se3::from_translation((X + Z) * 1e308);
    let problem = GlobalIk::try_new(&arm, &target, 0.0).unwrap();
    let optimum = 2_f64.sqrt() * 1e308;
    let solution = problem.solve(64.0 * f64::EPSILON * optimum, 0).unwrap();
    assert!(solution.converged() && problem.verify(&solution));
    assert!(solution.lower_bound() <= optimum && optimum <= solution.upper_bound());
}

#[test]
fn nearly_opposite_slides_reach_a_target_across_the_short_side_of_the_box() {
    for width in [1e-7, 6e-8, 3e-8] {
        let chain =
            Chain::new([Screw::prismatic(X), Screw::prismatic(-X + Y * width)], Se3::IDENTITY)
                .with_limits(Vector([-1.0; 2]), Vector([1.0; 2]));
        // Both slides must travel O(1) to move sideways by O(10⁻⁷).
        for travel in [1.0, 0.75, 0.5] {
            let target = Se3::from_translation(Y * (travel * width));
            let problem = GlobalIk::try_new(&chain, &target, 0.0).unwrap();
            let solution = problem.solve(1e-8, 0).unwrap();
            assert!(problem.verify(&solution));
            assert!(solution.converged(), "gap {}", solution.gap());
        }
    }
}
