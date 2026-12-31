//! Partial pose goals constrain the requested degrees of freedom on a redundant arm.

#[path = "../../robots.rs"]
pub mod robots;

use core::f64::consts::PI;

use liebe::kinematics::{Chain, Screw, task};
use liebe::{LieGroup, Line, Plane, Se3, So3, Vec3, Vector};
use liebe_solve::ik::{Goal, IkProblem};
use liebe_solve::{LmOptions, LmTermination};
use robots::arm7;

const START: [f64; 7] = [0.2, -0.6, 0.4, 1.2, -0.4, 0.5, 0.2];
const TOLERANCE: f64 = 1e-9;

#[test]
fn weighted_pose_and_partial_goals_distinguish_log_translation_from_world_displacement() {
    let arm = Chain::new([Screw::revolute(Vec3::unit(2), Vec3::zeros())], Se3::IDENTITY);
    let tip = arm.end_effector();
    let target = Se3::new(So3::from_quaternion([0.0, 0.0, 0.0, 1.0]), Vec3::unit(0));
    // At rest, r_pose = [0, −π/2, 0, 0, 0, π] while r_position = [−1, 0, 0].
    let options = LmOptions { max_iterations: 0, ..LmOptions::default() };
    for (goal, expected) in [
        (Goal::pose(tip, target), 5.0 * PI * PI),
        (Goal::position(tip, target.translation()), 2.0),
        (Goal::orientation(tip, target.rotation()), 4.5 * PI * PI),
    ] {
        let problem = IkProblem::from(&arm).goal(goal.weights(2.0, 3.0));
        let cost = problem.solve(&[0.0], &options).summary().initial_cost();
        // A few ulps for the logarithm, weighting and squared norm.
        assert!((cost - expected).abs() <= 8.0 * f64::EPSILON * expected);
    }
}

#[test]
fn partial_goals_report_lengths_even_when_their_squares_are_out_of_range() {
    let z = Vec3::unit(2);
    let arm = Chain::new([Screw::revolute(z, Vec3::zeros())], Se3::IDENTITY);
    let tip = arm.end_effector();
    // A 3–4–5 triangle scaled by powers of two keeps every length exact.
    for length in [2.0_f64.powi(-700), 2.0_f64.powi(700)] {
        let target = Vec3::new(3.0, 4.0, 0.0) * length;
        let weight = 1.0 / length;
        let solution = IkProblem::from(&arm)
            .position(tip, target, weight)
            .axis(tip, target, z, weight)
            .on_line(tip, Vec3::zeros(), Line::through(target, z), weight)
            .solve(&[0.0], &LmOptions::default());
        assert!(solution.summary().converged(), "{solution:?}");
        for r in solution.residuals() {
            assert_eq!(r.translation(), Some(5.0 * length));
        }
    }
}

#[test]
fn angular_goals_report_tiny_turns_in_radians() {
    let z = Vec3::unit(2);
    let arm = Chain::new([Screw::revolute(z, Vec3::zeros())], Se3::IDENTITY);
    let tip = arm.end_effector();
    let angle = 1e-200;
    let rotation = So3::exp(Vec3::unit(1) * angle);
    let solution = IkProblem::from(&arm)
        .orientation(tip, rotation, 1.0)
        .axis(tip, Vec3::zeros(), rotation * z, 1.0)
        .look_at(tip, z, rotation * z, 1.0)
        .solve(&[0.0], &LmOptions::default());
    assert!(solution.summary().converged(), "{solution:?}");
    for r in solution.residuals() {
        assert_eq!(r.rotation(), Some(angle));
    }
}

#[test]
fn axis_locks_position_and_direction_but_leaves_roll_free() {
    let arm = arm7();
    let target = arm.forward(&Vector([0.2, -0.6, 0.4, 1.2, 0.0, 0.0, 0.0]));
    let axis = target.rotation() * Vec3::unit(2);
    let problem =
        IkProblem::from(&arm).axis(arm.end_effector(), target.translation(), axis * 2.0, 1.0);
    let [a, b] = [-0.8, 0.8].map(|roll| {
        let start = [0.2, -0.6, 0.4, 1.2, roll, 0.12, -0.07];
        let solution = problem.solve(&start, &LmOptions::default());
        assert!(solution.summary().converged());
        let pose = arm.forward(&solution.joints());
        assert!((pose.translation() - target.translation()).norm() < TOLERANCE);
        assert!((pose.rotation() * Vec3::unit(2) - axis).norm() < TOLERANCE);
        assert!(solution.residuals()[0].rotation().unwrap() < TOLERANCE);
        pose.rotation()
    });
    assert!((a.inverse() * b).angle() > 1.0);
}

#[test]
fn axis_can_align_an_arbitrary_tool_direction() {
    let arm = arm7();
    let target = arm.forward(&Vector(START));
    let local = Vec3::new(1.0, -2.0, 0.7);
    let axis = target.rotation() * local;
    let goal = Goal::axis_with(arm.end_effector(), local, target.translation(), axis);
    let solution = IkProblem::from(&arm)
        .goal(goal.weights(2.0, 0.7))
        .solve(&[0.3, -0.7, 0.3, 1.3, -0.5, 0.3, 0.3], &LmOptions::default());
    let pose = arm.forward(&solution.joints());
    assert!(solution.summary().converged());
    assert!((pose.translation() - target.translation()).norm() < TOLERANCE);
    assert!((pose.rotation() * local - axis).norm() < TOLERANCE);
}

#[test]
fn look_at_tracks_the_bearing_from_the_moving_origin() {
    let arm = arm7();
    let point = Vec3::new(1.1, -0.5, 0.4);
    let local = Vec3::new(1.0, 0.3, 0.2);
    let solution = IkProblem::from(&arm)
        .look_at(arm.end_effector(), local, point, 1.0)
        .solve(&START, &LmOptions::default());
    let pose = arm.forward(&solution.joints());
    let bearing = (point - pose.translation()).normalized();
    assert!(solution.summary().converged());
    assert!((pose.rotation() * local.normalized() - bearing).norm() < TOLERANCE);
    assert!(solution.residuals()[0].rotation().unwrap() < TOLERANCE);
    assert_eq!(solution.residuals()[0].translation(), None);
}

#[test]
fn displaced_tool_point_reaches_a_world_line() {
    let arm = arm7();
    let local = Vec3::new(-0.1, 0.0, 0.2);
    let point = Vec3::new(0.1, 0.0, 0.9);
    let axis = Vec3::new(0.3, -0.1, 1.5);
    let solution = IkProblem::from(&arm)
        .on_line(arm.end_effector(), local, Line::through(point, axis), 1.0)
        .solve(&START, &LmOptions::default());
    let placed = arm.forward(&solution.joints()) * local;
    assert!(solution.summary().converged());
    assert!((placed - point).cross(&axis.normalized()).norm() < TOLERANCE);
    assert!(solution.residuals()[0].translation().unwrap() < TOLERANCE);
    assert_eq!(solution.residuals()[0].rotation(), None);
}

#[test]
fn displaced_tool_point_reaches_a_world_plane() {
    let arm = arm7();
    let local = Vec3::new(0.0, -0.3, 0.1);
    let plane = Plane::new(0.0, 0.0, -2.0, 1.4);
    let solution = IkProblem::from(&arm)
        .on_plane(arm.end_effector(), local, plane, 1.0)
        .solve(&START, &LmOptions::default());
    let placed = arm.forward(&solution.joints()) * local;
    assert!(solution.summary().converged());
    assert!((placed[2] - 0.7).abs() < TOLERANCE);
    assert!(solution.residuals()[0].translation().unwrap() < TOLERANCE);
    assert_eq!(solution.residuals()[0].rotation(), None);
}

#[test]
fn reversed_directions_cost_a_half_turn_and_can_turn_around() {
    let joint = Screw::revolute(Vec3::unit(0), Vec3::zeros());
    let arm = Chain::<f64, 1>::new([joint], Se3::IDENTITY);
    let tip = arm.end_effector();
    let z = Vec3::unit(2);
    for goal in [Goal::axis(tip, Vec3::zeros(), -z), Goal::look_at(tip, z, -z)] {
        let solution = IkProblem::from(&arm).goal(goal).solve(&[0.0], &LmOptions::default());
        assert_eq!(solution.summary().initial_cost(), 0.5 * PI * PI);
        assert!(solution.summary().converged());
        assert!((solution.q()[0].abs() - PI).abs() < TOLERANCE);
    }
}

#[test]
fn undefined_geometric_targets_do_not_report_success() {
    let arm = Chain::<f64, 1>::new([Screw::revolute(Vec3::unit(0), Vec3::zeros())], Se3::IDENTITY);
    let tip = arm.end_effector();
    let ideal = Plane::new(1.0, 0.0, 0.0, 0.0) ^ Plane::new(1.0, 0.0, 0.0, 1.0);
    let goals = [
        Goal::axis(tip, Vec3::zeros(), Vec3::zeros()),
        Goal::look_at(tip, Vec3::unit(2), Vec3::zeros()),
        Goal::on_line(tip, Vec3::zeros(), ideal),
        Goal::on_plane(tip, Vec3::zeros(), Plane::new(0.0, 0.0, 0.0, 1.0)),
    ];
    for goal in goals {
        let solution = IkProblem::from(&arm).goal(goal).solve(&[0.0], &LmOptions::default());
        assert_eq!(solution.summary().termination(), LmTermination::NonFinite);
        let (t, r) = solution.worst_residual();
        assert!(t.is_nan() || r.is_nan());
    }
}

#[test]
fn homogeneous_scale_does_not_change_the_distance_in_f32() {
    let pose = Se3::<f32>::IDENTITY;
    let local = Vec3::new(3.0, 0.0, 1.0);
    for scale in [f32::from_bits(1), 1e-35, 1.0, 1e35] {
        let line = Line::through(Vec3::unit(0), Vec3::unit(2) * scale);
        let plane = Plane::new(scale, 0.0, 0.0, -scale);
        assert_eq!(task::on_line(&pose, local, line).0.norm(), 2.0);
        assert_eq!(task::on_plane(&pose, local, plane).0[0], 2.0);
    }
}

#[test]
fn projected_turn_has_the_geodesic_length_through_a_quarter_turn() {
    let pose = Se3::<f64>::IDENTITY;
    for angle in [0.0_f64, 1e-13, 0.5 * PI, PI - 1e-12, PI] {
        let bearing = Vec3::new(angle.sin(), 0.0, angle.cos());
        let (pointing, jacobian) = task::look_at(&pose, Vec3::unit(2), bearing);
        let (axis, _) = task::axis(&pose, Vec3::zeros(), bearing);
        // The only rotation is about y. Its derivative stays one even at 90°.
        assert!((pointing.norm() - angle).abs() <= 4.0 * f64::EPSILON);
        assert!((axis.segment::<2>(3).norm() - angle).abs() <= 4.0 * f64::EPSILON);
        assert!((jacobian[1][4] + 1.0).abs() <= 4.0 * f64::EPSILON);
    }
}

#[test]
fn nearly_coincident_nonaxial_directions_keep_an_isometric_angular_jacobian() {
    // After normalization these inputs differ by one ulp. The tiny cross product no
    // longer lies in the target plane to good relative precision.
    let local = Vec3::new(6.0_f64, 7.0, 9.0);
    let (_, jacobian) = task::axis_with(&Se3::IDENTITY, local, Vec3::zeros(), local * 0.1);
    let angular = jacobian.block::<2, 3>(3, 3);
    // At alignment the two rows are an orthonormal basis up to normalization error.
    let gram = angular * angular.transpose();
    assert!((gram - liebe::Matrix::identity()).max_abs() < 32.0 * f64::EPSILON, "{gram:?}");
}

#[test]
fn undefined_directions_propagate_to_residuals_and_jacobians() {
    let pose = Se3::<f64>::IDENTITY;
    let origin = Vec3::zeros();
    for x in [0.0, f64::INFINITY, f64::NAN] {
        let axis = Vec3::new(x, 0.0, 0.0);
        let (residual, jacobian) = task::axis(&pose, origin, axis);
        assert!(!residual.segment::<2>(3).is_finite());
        assert!(jacobian.block::<2, 3>(3, 3).max_abs().is_nan());
        for (residual, jacobian) in [
            task::look_at(&pose, axis, Vec3::unit(2)),
            task::look_at(&pose, Vec3::unit(2), axis),
            task::on_line(&pose, origin, Line::through(origin, axis)),
        ] {
            assert!(!residual.is_finite());
            assert!(jacobian.max_abs().is_nan());
        }
    }
}
