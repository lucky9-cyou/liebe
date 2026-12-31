//! Strict priorities for redundant arms with hard safety bounds.

#[path = "../../robots.rs"]
pub mod robots;

use liebe::kinematics::differential::qp::Halfspace;
use liebe::kinematics::differential::{DifferentialIk, Level, TaskLinearization};
use liebe::kinematics::{Chain, Screw, task};
use liebe::{Matrix, Se3, Vec3, Vector};
use proptest::prelude::*;
use robots::arm7;

#[test]
fn dual_arms_keep_grasp_then_transport_then_adjust_posture() {
    // Two telescoping arms on parallel x rails. A chain from left tip to right tip
    // traverses the left joints backwards. Its pose is the box closure constraint.
    let x = Vec3::unit(0);
    let left = Screw::prismatic(-x);
    let right = Screw::prismatic(x);
    let pair = Chain::new([left, left, right, right], Se3::IDENTITY);
    let q = Vector([0.3, 0.1, 0.1, 0.3]);
    let center = Vector([0.5, 0.5, 0.5, 0.5]);
    let safety = [Halfspace::new(center, 0.4)];
    let step = DifferentialIk::new(&pair, &q, 0.002_f64)
        .velocity_limits(Vector([-0.5; 4]), Vector([0.5; 4]))
        .inequalities(&safety)
        .damping(0.0);
    let grasp = step.linearize(&Se3::IDENTITY);
    let transport = TaskLinearization::new(Vector([center.dot(&q) - 1.4]), Matrix([center.0]));
    let comfort = step.linearize(&Vector::zeros());
    let levels: [Level<f64, 4>; 3] =
        [&[grasp.objective()], &[transport.objective()], &[comfort.objective()]];

    let [hold_grasp, carry, _] = levels;
    let (hold, _) = step.solve_hierarchy(&[hold_grasp]).unwrap();
    let (move_box, _) = step.solve_hierarchy(&[hold_grasp, carry]).unwrap();
    let (v, _) = step.solve_hierarchy(&levels).unwrap();

    let closure = *grasp.jacobian();
    assert!((closure * (move_box - hold)).norm() < 1e-14);
    assert!((closure * (v - hold)).norm() < 1e-14);
    assert!(center.dot(&(v - move_box)).abs() < 1e-14);
    assert!((center.dot(&v) - 0.4).abs() < 1e-14);
    // With v₁ + v₂ = v₃ + v₄ = 0.4 the closest speeds to −q are analytic.
    assert!((v - Vector([0.1, 0.3, 0.3, 0.1])).norm() < 1e-14);
}

#[test]
fn contradictory_tasks_lock_the_achieved_velocity_even_under_saturation() {
    let joint = Screw::prismatic(Vec3::unit(0));
    let arm = Chain::new([joint, joint], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64)
        .velocity_limits(Vector([-0.2; 2]), Vector([0.2; 2]))
        .damping(0.0);
    let reach = TaskLinearization::new(Vector([-1.0]), Matrix([[1.0, 0.0]]));
    let opposite = TaskLinearization::new(Vector([1.0]), Matrix([[1.0, 0.0]]));
    let disabled = TaskLinearization::new(Vector([-1.0]), Matrix([[0.0, 1.0]]));
    let posture = step.linearize(&Vector([-1.0, -0.1]));
    let high =
        [reach.objective().weight(3.0), opposite.objective(), disabled.objective().weight(0.0)];
    let (alone, _) = step.solve(&high).unwrap();
    let (v, _) = step.solve_hierarchy(&[&high, &[posture.objective()]]).unwrap();
    assert_eq!(v[0], alone[0]);
    assert!((v - Vector([0.2, -0.1])).norm() < 1e-14);
}

#[test]
fn empty_hierarchy_still_applies_hard_constraints() {
    let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64)
        .velocity_limits(Vector([0.3]), Vector([0.7]));
    let (v, report) = step.solve_hierarchy(&[]).unwrap();
    assert_eq!(v, Vector([0.3]));
    assert_eq!((v, report), step.solve(&[]).unwrap());
}

fn check_arm_priorities(delta: Vector<f64, 7>, preferred: Vector<f64, 7>) {
    let arm = arm7();
    let q = Vector([0.2, 0.5, -0.3, 1.0, 0.4, -0.2, 0.3]);
    let target = arm.forward(&(q + delta));
    let gaze = target * Vec3::unit(2);
    let step =
        DifferentialIk::new(&arm, &q, 0.002).velocity_limits(Vector([-0.3; 7]), Vector([0.3; 7]));
    let pointing = step.at_tip(|pose| task::look_at(pose, Vec3::unit(2), gaze));
    let height = step.at_tip(|pose| {
        let plane = liebe::Plane::new(0.0, 0.0, 1.0, -target.translation()[2]);
        task::on_plane(pose, Vec3::zeros(), plane)
    });
    let posture = step.linearize(&preferred);
    let high = [pointing.objective().gain(10.0)];
    let middle = [height.objective().gain(10.0)];
    let low = [posture.objective()];
    let (gaze_only, _) = step.solve(&high).unwrap();
    let (both, _) = step.solve_hierarchy(&[&high, &middle]).unwrap();
    let (v, _) = step.solve_hierarchy(&[&high, &middle, &low]).unwrap();
    // The active set checks the projected rows at O(N ε), then each
    // dot product in the original coordinates costs another N operations.
    assert!((*pointing.jacobian() * (both - gaze_only)).norm() < 1e-12);
    assert!((*pointing.jacobian() * (v - gaze_only)).norm() < 1e-12);
    assert!((*height.jacobian() * (v - both)).norm() < 1e-12);
    assert!(v.iter().all(|x| x.abs() <= 0.3));
}

proptest! {
    #[test]
    fn arm_posture_preserves_the_optimal_pointing_and_translation(
        delta in proptest::array::uniform7(-0.05..0.05_f64),
        preferred in proptest::array::uniform7(-1.0..1.0_f64),
    ) {
        check_arm_priorities(Vector(delta), Vector(preferred));
    }
}

/// With six active bounds, projecting the origin onto the optimal face
/// lost feasibility. Start the next level at its known feasible point.
#[test]
fn a_saturated_wrist_still_has_a_feasible_lower_level() {
    let delta = Vector([
        0.04192375937335207,
        0.03492507540457257,
        0.03351522511817394,
        0.048085245004810886,
        0.03950874221675837,
        0.0,
        0.028533390134533893,
    ]);
    check_arm_priorities(delta, Vector::zeros());
}

#[test]
fn report_stacks_unweighted_residuals_within_each_level() {
    let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64);
    let reach = step.linearize(&Vector([3.0]));
    let disabled = step.linearize(&Vector([-4.0]));
    let return_home = step.linearize(&Vector([-2.0]));
    let high = [reach.objective().gain(0.5).weight(2.0), disabled.objective().weight(0.0)];
    let (_, report) = step.solve_hierarchy(&[&high, &[], &[return_home.objective()]]).unwrap();
    assert_eq!(report.task_residuals(), Vector([5.0, 0.0, 2.0]));
}

#[test]
fn report_counts_tight_bounds_at_the_final_velocity() {
    let joint = Screw::prismatic(Vec3::unit(0));
    let arm = Chain::new([joint, joint], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64)
        .velocity_limits(Vector([-0.5; 2]), Vector([0.5; 2]));
    let first = TaskLinearization::new(Vector([-1.0]), Matrix([[1.0, 0.0]]));
    let second = TaskLinearization::new(Vector([-1.0]), Matrix([[0.0, 1.0]]));
    let (_, report) = step.solve_hierarchy(&[&[first.objective()], &[second.objective()]]).unwrap();
    assert_eq!(report.active_count(), 2);
}

#[test]
fn report_sums_iterations_across_priority_levels() {
    let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64);
    // The origin is already feasible and optimal. Each level takes one optimality check.
    let (_, report) = step.solve_hierarchy(&[&[], &[], &[]]).unwrap();
    assert_eq!(report.iterations(), 3);
}

#[test]
fn near_parallel_tasks_remain_feasible_at_lower_priorities() {
    let joint = Screw::prismatic(Vec3::unit(0));
    let arm = Chain::new([joint, joint], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64);
    let first = TaskLinearization::new(Vector([-1.0]), Matrix([[1.0, 0.0]]));
    let second = TaskLinearization::new(Vector([-1.0001]), Matrix([[1.0, 0.0001]]));
    let rest = step.linearize(&Vector::zeros());
    let high = [first.objective(), second.objective()];
    let (alone, _) = step.solve(&high).unwrap();
    let (v, _) = step.solve_hierarchy(&[&high, &[rest.objective()]]).unwrap();
    assert!((v - alone).norm() < 1e-14);
}

#[test]
fn cancellations_between_tasks_cannot_create_a_descent_ray() {
    let joint = Screw::prismatic(Vec3::unit(0));
    let arm = Chain::new([joint; 2], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64).damping(0.0);
    let tasks = [0.1, 0.2, -0.3].map(|r| TaskLinearization::new(Vector([r]), Matrix([[1.0, 3.0]])));
    let high = tasks.each_ref().map(TaskLinearization::objective);
    let posture = step.linearize(&Vector([3.0, -1.0]));
    let (v, _) = step.solve_hierarchy(&[&high, &[posture.objective()]]).unwrap();
    // The high-priority mean vanishes to roundoff. The posture is in the null space.
    // Allow two three-term sums and two two-coordinate projections at unit scale.
    assert!((v - Vector([3.0, -1.0])).norm() <= 16.0 * f64::EPSILON);
}
