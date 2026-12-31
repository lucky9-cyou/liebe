//! Cooperative task space with a noisy grasp observation and an exact closure.

#[path = "common/dual.rs"]
mod dual;
#[path = "../../robots.rs"]
pub mod robots;

use dual::dual_arm;
use liebe::{LieGroup, Se3, Vector};
use liebe_solve::ik::{Goal, IkProblem};
use liebe_solve::{AugmentedLagrangian, LmOptions};

#[test]
fn rigid_grasp_survives_a_conflicting_relative_measurement() {
    let (tree, left, right) = dual_arm();
    let q = [0.1, 0.5, -0.2, 0.9, 0.3, -0.5, 0.2, -0.1, 0.6, 0.2, 0.8, -0.3, -0.4, -0.2];
    let grasp = tree.forward(&q);
    let left_from_right = grasp[left.index()].inverse() * grasp[right.index()];
    // Put the box frame halfway along the screw joining the grasp frames.
    let left_from_box = Se3::exp(left_from_right.log() * 0.5);
    let box_from_left = left_from_box.inverse();
    let box_from_right = box_from_left * left_from_right;
    let world_from_box = grasp[left.index()] * left_from_box;
    let target = world_from_box * Se3::exp(Vector([0.01, -0.02, 0.01, 0.015, 0.01, -0.02]));

    // The absolute task moves the box. A biased sensor disagrees by 2 cm
    // with the rigid relative transform inferred from the original grasp.
    let biased = left_from_right * Se3::exp(Vector([0.02, 0.0, 0.0, 0.0, 0.0, 0.0]));
    let tasks = IkProblem::new(&tree)
        .goal(Goal::pose(left, target * box_from_left))
        .goal(Goal::relative(left, right, biased).weight(0.1));
    let closure = Goal::relative(left, right, left_from_right);
    // Joint gradients are attenuated along the least observable task direction.
    let options = LmOptions { gradient_tolerance: 1e-12, ..LmOptions::default() };
    let mut solver = AugmentedLagrangian::default();
    solver.inner.options = options;
    let soft = tasks.clone().goal(closure.clone()).solve(&q, &options);
    assert!(soft.summary().converged(), "{soft:?}");
    assert!(soft.residuals()[2].translation().unwrap() > 1e-4);

    let solution = tasks.constraint(closure).solve_constrained(&q, &mut solver);
    assert!(solution.summary().converged(), "{solution:?}");
    assert!(solution.summary().violation() < 1e-10);
    let poses = tree.forward(solution.q());
    let relative = poses[left.index()].inverse() * poses[right.index()];
    assert!((left_from_right.inverse() * relative).log().norm() < 1e-10);
    for (link, box_from_hand) in [(left, box_from_left), (right, box_from_right)] {
        let actual = poses[link.index()] * box_from_hand.inverse();
        assert!((target.inverse() * actual).log().norm() < 1e-9);
    }
}
