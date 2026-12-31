//! Strict priorities for redundant arms with hard safety bounds.

#[path = "../../robots.rs"]
pub mod robots;

use liebe::kinematics::differential::qp::Halfspace;
use liebe::kinematics::differential::{DifferentialIk, Level, TaskLinearization};
use liebe::kinematics::{Chain, Screw, task};
use liebe::{LieGroup, Mat3, Matrix, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;
use robots::arm7;

// These small rails have unit Jacobian entries and speeds below one.
// Allow two projections and a four-term dot product at each of three levels.
const RAIL_TOLERANCE: f64 = 32.0 * f64::EPSILON;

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
    assert_close!((closure * (move_box - hold)).norm(), 0.0, RAIL_TOLERANCE);
    assert_close!((closure * (v - hold)).norm(), 0.0, RAIL_TOLERANCE);
    assert_close!(center.dot(&(v - move_box)), 0.0, RAIL_TOLERANCE);
    assert_close!(center.dot(&v), 0.4, RAIL_TOLERANCE);
    // With v₁ + v₂ = v₃ + v₄ = 0.4 the closest speeds to −q are analytic.
    assert_close!((v - Vector([0.1, 0.3, 0.3, 0.1])).norm(), 0.0, RAIL_TOLERANCE);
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
    assert_close!((v - Vector([0.2, -0.1])).norm(), 0.0, RAIL_TOLERANCE);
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

const SPEED: f64 = 0.3;

/// With M − 1 independent equalities, each minimal dependence has at most M
/// columns. Every feasible motion is a sign-compatible sum of these directions.
/// Convexity then makes nonnegative slopes sufficient for global optimality.
fn check_minimum<const M: usize>(
    velocity: Vector<f64, 7>,
    gradient: Vector<f64, 7>,
    scale: f64,
    null_direction: impl Fn([usize; M]) -> Vector<f64, M>,
) {
    // Each slope uses M terms, with the QP row budget of 8(N + 1) ε per term.
    let tolerance = M as f64 * 64.0 * f64::EPSILON * scale;
    let mut full_rank = false;
    for mask in (0_u8..1 << 7).filter(|m| m.count_ones() as usize == M) {
        let mut support = (0..7).filter(|i| mask & (1 << i) != 0);
        let indices = core::array::from_fn(|_| support.next().expect("M selected joints"));
        let direction = null_direction(indices);
        full_rank |= direction.max_abs() > 0.0;
        for step in [direction, -direction] {
            let outward =
                |(&i, s): (&usize, f64)| velocity[i].abs() == SPEED && velocity[i] * s > 0.0;
            if indices.iter().zip(*step).any(outward) {
                continue;
            }
            let slope = Vector(indices.map(|i| gradient[i])).dot(&step);
            assert!(slope >= -tolerance, "feasible descent {slope:e} on joints {indices:?}");
        }
    }
    assert!(full_rank, "the fixture needs independent task rows");
}

fn check_arm_priorities(delta: Vector<f64, 7>, preferred: Vector<f64, 7>) {
    let arm = arm7();
    let q = Vector([0.2, 0.5, -0.3, 1.0, 0.4, -0.2, 0.3]);
    let target = arm.forward(&(q + delta));
    let gaze = target * Vec3::unit(2);
    let step = DifferentialIk::new(&arm, &q, 0.002)
        .velocity_limits(Vector([-SPEED; 7]), Vector([SPEED; 7]));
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
    let tolerance = 64.0 * 7.0 * f64::EPSILON * (1.0 + gaze_only.norm());
    assert_close!((*pointing.jacobian() * (both - gaze_only)).norm(), 0.0, tolerance);
    assert_close!((*pointing.jacobian() * (v - gaze_only)).norm(), 0.0, tolerance);
    assert_close!((*height.jacobian() * (v - both)).norm(), 0.0, tolerance);
    assert!(both.iter().chain(v.iter()).all(|x| x.abs() <= SPEED));

    // Half-gradients include the default damping. Signed minors of the
    // locked Jacobian give null directions by cofactor expansion.
    let damping = f64::EPSILON.sqrt();
    let [vertical] = **height.jacobian();
    let vertical = Vector(vertical);
    let rise = -10.0 * height.residual()[0];
    let gradient = vertical * (vertical.dot(&both) - rise) + both * damping;
    let pointing = *pointing.jacobian();
    let scale = pointing.max_abs().powi(2) * (1.0 + rise.abs()) * vertical.norm();
    check_minimum(both, gradient, scale, |indices| {
        let [a, b, c] = indices.map(|i| pointing.column(i));
        let det = |Vector([x, y]), Vector([u, v])| x * v - y * u;
        Vector([det(b, c), -det(a, c), det(a, b)])
    });

    let [pan, tilt] = *pointing;
    let locked = Matrix([pan, tilt, vertical.0]);
    let gradient = v * (1.0 + damping) - (preferred - q);
    let scale = locked.max_abs().powi(3) * (1.0 + (preferred - q).norm());
    check_minimum(v, gradient, scale, |indices| {
        let [a, b, c, d] = indices.map(|i| locked.column(i));
        Vector([
            b.dot(&c.cross(&d)),
            -a.dot(&c.cross(&d)),
            a.dot(&b.cross(&d)),
            -a.dot(&b.cross(&c)),
        ])
    });
}

fn vector() -> impl Strategy<Value = Vec3<f64>> {
    proptest::array::uniform3(-1.0..1.0).prop_map(Vector)
}

fn check_pseudoinverse(left: Vec3<f64>, right: Vec3<f64>, target: Vec3<f64>, preferred: Vec3<f64>) {
    // Prescribe the SVD so the independent reference needs no rank test.
    // The component of target along u₃ cannot be met at any velocity.
    let u = So3::exp(left).to_matrix();
    let v = So3::exp(right).to_matrix();
    let j = u * Mat3::diagonal(&Vector([2.0, 1.0, 0.0])) * v.transpose();
    let pinv = v * Mat3::diagonal(&Vector([0.5, 1.0, 0.0])) * u.transpose();
    let expected = preferred + pinv * (target - j * preferred);

    let joint = Screw::prismatic(Vec3::unit(0));
    let arm = Chain::new([joint; 3], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002).damping(0.0);
    let high = TaskLinearization::new(-target, j);
    let low = step.linearize(&preferred);
    let (velocity, _) = step.solve_hierarchy(&[&[high.objective()], &[low.objective()]]).unwrap();

    // Two projections with a rank-two task of condition number two,
    // charged at the solver's 8(N + 1) ε per projected row.
    let tolerance = 128.0 * f64::EPSILON * (1.0 + target.norm() + preferred.norm());
    assert_close!((velocity - expected).norm(), 0.0, tolerance);
}

#[test]
fn a_nearly_orthogonal_target_still_has_a_finite_minimum() {
    // The target lies near the u₃ axis. Cancellation in Jᵀr once produced a false
    // unbounded direction before the posture task could select a minimizer.
    check_pseudoinverse(
        Vector([-0.004922360723649998, -0.8833212776253628, -0.03521575224072743]),
        Vector([0.29737711801292815, -0.9169009989871824, -0.5969057888143025]),
        Vector([0.5186558697395123, -0.13754702665870686, -0.3690392023093707]),
        Vector::zeros(),
    );
}

proptest! {
    #[test]
    fn arm_posture_preserves_the_optimal_pointing_and_translation(
        delta in proptest::array::uniform7(-0.05..0.05_f64),
        preferred in proptest::array::uniform7(-1.0..1.0_f64),
    ) {
        check_arm_priorities(Vector(delta), Vector(preferred));
    }

    #[test]
    fn unreachable_task_then_posture_matches_the_pseudoinverse(
        left in vector(), right in vector(), target in vector(), preferred in vector(),
    ) {
        check_pseudoinverse(left, right, target, preferred);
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
fn subnormal_residuals_share_one_scale_across_tasks_in_a_level() {
    let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f32);
    let tiny = f32::from_bits(1);
    let task = TaskLinearization::new(Vector([tiny; 2]), Matrix::zeros());
    let level = [task.objective(), task.objective().weight(0.0)];
    let (_, report) = step.solve_hierarchy(&[&level]).unwrap();
    assert_eq!(report.task_residuals(), Vector([2.0 * tiny]));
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
    // Both rows lock the two velocities. Account for two orthogonal
    // projections and dot products at speed ‖[1, 1]‖ < 1.5.
    assert_close!((v - alone).norm(), 0.0, 16.0 * f64::EPSILON * 1.5);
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
    assert_close!((v - Vector([3.0, -1.0])).norm(), 0.0, 16.0 * f64::EPSILON);
}
