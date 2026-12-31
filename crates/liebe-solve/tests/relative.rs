//! A box carried by a pair of seven-axis arms on one tree.

#[path = "common/dual.rs"]
mod dual;
#[path = "../../robots.rs"]
pub mod robots;

use dual::dual_arm;
use liebe::kinematics::task;
use liebe::{LieGroup, Se3, Vector};
use liebe_solve::LmOptions;
use liebe_solve::ik::IkProblem;

#[test]
fn both_hands_track_a_box_without_changing_the_grasp() {
    let (tree, left, right) = dual_arm();
    let mut q = [0.2, -0.6, 0.4, 1.2, -0.4, 0.5, 0.2].repeat(2);
    let home = tree.forward(&q);
    let (a, b) = (home[left.index()], home[right.index()]);
    let left_from_right = a.inverse() * b;
    let home_box = Se3::new(a.rotation(), (a.translation() + b.translation()) * 0.5);
    let left_from_box = a.inverse() * home_box;
    let right_from_box = b.inverse() * home_box;
    let motion = Vector([0.05, -0.02, 0.04, 0.05, 0.02, -0.08]);
    let options = LmOptions { gradient_tolerance: 1e-12, ..LmOptions::default() };
    for step in 1..=10 {
        let target = home_box * Se3::exp(motion * (0.1 * f64::from(step)));
        let solution = IkProblem::new(&tree)
            .pose(left, target * left_from_box.inverse(), 1.0)
            .relative(left, right, left_from_right, 1.0)
            .solve(&q, &options);
        assert!(solution.summary().converged());
        assert!(solution.residuals()[1].translation().unwrap() < 1e-9);
        assert!(solution.residuals()[1].rotation().unwrap() < 1e-9);
        q = solution.into_q();
        let hands = tree.forward(&q);
        for (hand, grip) in [(left, left_from_box), (right, right_from_box)] {
            let actual = hands[hand.index()] * grip;
            assert!((target.inverse() * actual).log().norm() < 1e-9);
        }
    }
}

#[test]
fn relative_residual_and_jacobians_are_invariant_to_a_change_of_world_frame() {
    let a = Se3::exp(Vector([0.3, -0.4, 0.5, 0.2, 0.5, 0.4]));
    let b = Se3::exp(Vector([-0.3, 0.2, -0.1, 0.6, -0.2, 0.1]));
    let change = Se3::exp(Vector([0.5, 0.1, 0.3, 0.2, -0.8, 0.7]));
    let target = Se3::<f64>::exp(Vector([0.7, -0.1, 0.3, 0.3, -0.1, 0.2]));
    let (r, j_a, j_b) = task::relative(&a, &b, &target);
    let (changed, left, right) = task::relative(&(change * a), &(change * b), &target);
    // Unit-scale products of a few rigid motions accumulate a few dozen ulp.
    let tolerance = 64.0 * f64::EPSILON;
    assert!((r - changed).norm() < tolerance);
    assert!((j_a - left).max_abs() < tolerance);
    assert!((j_b - right).max_abs() < tolerance);
    let shared = j_a * a.inverse().adjoint() + j_b * b.inverse().adjoint();
    assert!(shared.max_abs() < tolerance);
}

#[test]
fn multistart_matches_serial_for_mixed_geometric_goals() {
    use liebe::{Line, Plane, Vec3};

    let (tree, left, right) = dual_arm();
    let q = [0.2, -0.6, 0.4, 1.2, -0.4, 0.5, 0.2].repeat(2);
    let poses = tree.forward(&q);
    let (a, b) = (poses[left.index()], poses[right.index()]);
    let point = b.translation();
    let problem = IkProblem::new(&tree)
        .relative(left, right, a.inverse() * b, 1.0)
        .axis(left, a.translation(), a.rotation() * Vec3::unit(2), 1.0)
        .look_at(right, Vec3::unit(0), point + b.rotation() * Vec3::unit(0), 1.0)
        .on_line(right, Vec3::zeros(), Line::through(point, Vec3::unit(1)), 1.0)
        .on_plane(right, Vec3::zeros(), Plane::new(0.0, 1.0, 0.0, -point[1]), 1.0);
    let starts: Vec<_> = (0..8)
        .map(|i| {
            let mut start = q.clone();
            start[0] += 0.02 * (f64::from(i) - 3.5);
            start[7] -= 0.04;
            start
        })
        .collect();
    let options = LmOptions::default();
    let expected = starts
        .iter()
        .map(|start| problem.solve(start, &options))
        .min_by(|a, b| a.summary().final_cost().total_cmp(&b.summary().final_cost()))
        .unwrap();
    let actual = problem.solve_multistart(starts, &options);
    assert!(actual.summary().converged());
    assert_eq!(actual, expected);
    assert_eq!(
        actual.joints::<14>().0.map(f64::to_bits),
        expected.joints::<14>().0.map(f64::to_bits)
    );
}
