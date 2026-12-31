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
        assert!(solution.summary.converged());
        assert!(solution.errors[1].translation.unwrap() < 1e-9);
        assert!(solution.errors[1].rotation.unwrap() < 1e-9);
        q = solution.q;
        let hands = tree.forward(&q);
        for (hand, grip) in [(left, left_from_box), (right, right_from_box)] {
            let actual = hands[hand.index()] * grip;
            assert!((target.inverse() * actual).log().norm() < 1e-9);
        }
    }
}

#[test]
fn relative_error_and_jacobians_are_invariant_to_a_change_of_world_frame() {
    let a = Se3::exp(Vector([0.3, -0.4, 0.5, 0.2, 0.5, 0.4]));
    let b = Se3::exp(Vector([-0.3, 0.2, -0.1, 0.6, -0.2, 0.1]));
    let change = Se3::exp(Vector([0.5, 0.1, 0.3, 0.2, -0.8, 0.7]));
    let target = Se3::<f64>::exp(Vector([0.7, -0.1, 0.3, 0.3, -0.1, 0.2]));
    let (error, j_a, j_b) = task::relative(&a, &b, &target);
    let (changed, left, right) = task::relative(&(change * a), &(change * b), &target);
    // Unit-scale products of a few rigid motions accumulate a few dozen ulp.
    let tolerance = 64.0 * f64::EPSILON;
    assert!((error - changed).norm() < tolerance);
    assert!((j_a - left).max_abs() < tolerance);
    assert!((j_b - right).max_abs() < tolerance);
    let shared = j_a * a.inverse().adjoint() + j_b * b.inverse().adjoint();
    assert!(shared.max_abs() < tolerance);
}
