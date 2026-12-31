//! Hard goals and joint charts in constrained inverse kinematics.

use liebe::kinematics::{Chain, Screw};
use liebe::{Se3, Vec3, Vector};
use liebe_solve::ik::{Goal, IkProblem};
use liebe_solve::{AugmentedLagrangian, Loss};

const AXIS: Vec3<f64> = Vector([1.0, 0.0, 0.0]);

fn slider() -> Chain<f64, 1> {
    Chain::new([Screw::prismatic(AXIS)], Se3::IDENTITY).with_limits(Vector([-1.0]), Vector([1.0]))
}

#[test]
fn an_equality_overrides_the_prior_inside_joint_limits() {
    let chain = slider();
    let solution = IkProblem::from(&chain)
        .constraint(Goal::position(chain.end_effector(), AXIS * 0.5))
        .prior(&[-0.5], 1.0)
        .solve_constrained(&[2.0], &mut AugmentedLagrangian::default());
    assert!(solution.summary().converged(), "{solution:?}");
    assert!((solution.joints::<1>()[0] - 0.5).abs() < 1e-10);
    assert!(solution.worst_residual().0 < 1e-10);
}

#[test]
fn a_fixed_joint_cannot_falsely_satisfy_an_impossible_goal() {
    let chain = slider();
    let tip = chain.end_effector();
    let mut solver = AugmentedLagrangian::default();
    solver.options.max_iterations = 3;
    let solution = IkProblem::from(&chain)
        .limit(tip, 0.0, 0.0)
        .constraint(Goal::position(tip, AXIS * 0.5))
        .solve_constrained(&[0.0], &mut solver);
    assert!(!solution.summary().converged());
    assert_eq!(solution.summary().violation(), 0.5);
    assert_eq!(solution.q(), [0.0]);
}

#[test]
#[should_panic(expected = "a constraint has no robust loss")]
fn a_robust_goal_cannot_become_a_constraint() {
    let chain = slider();
    let goal = Goal::position(chain.end_effector(), AXIS).loss(Loss::Huber(0.1));
    let _ = IkProblem::from(&chain).constraint(goal);
}

#[test]
#[should_panic(expected = "constraint weights must be positive and finite")]
fn a_zero_weight_cannot_hide_violation() {
    let chain = slider();
    let goal = Goal::position(chain.end_effector(), AXIS).weight(0.0);
    let _ = IkProblem::from(&chain).constraint(goal);
}
