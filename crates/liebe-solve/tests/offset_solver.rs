//! Independent numerical checks on the offset wrist solver for the Franka Panda.

#[path = "common/branches.rs"]
mod branches;
#[path = "../../robots.rs"]
pub mod robots;

use branches::{ANGLE_TOLERANCE, angle_gap, assert_same_branches};
use liebe::Vector;
use liebe::kinematics::Chain;
use liebe::kinematics::analytic::SevenOffset;
use liebe_solve::ik::{General6R, IkProblem};
use robots::panda;

#[test]
fn fixing_the_optimized_last_joint_recovers_the_lm_solution() {
    let arm = panda::<f64>();
    let solver = SevenOffset::new(&arm).unwrap();
    let target = arm.forward(&Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]));
    let problem = IkProblem::from(&arm).pose(arm.end_effector(), target, 1.0);
    for start in [[0.1, -0.4, 0.4, -1.2, 0.5, 1.2, 0.0], [0.6, -0.8, -0.2, -1.6, -0.2, 1.6, 0.1]] {
        let solution = problem.solve(&start, &Default::default());
        let (translation, rotation) = solution.worst_residual();
        // On this metre-scale arm the pose budget is ten times the f64
        // LM step tolerance. Inverting the wrist can amplify it in q.
        assert!(translation < 1e-9 && rotation < 1e-9);
        let q = Vector::from_fn(|i| solution.q[i]);
        let roots = solver.solve_with_limits(&target, q[6], arm.limits());
        assert!(roots.iter().any(|joints| (Vector(joints) - q).norm() < ANGLE_TOLERANCE));
    }
}

#[test]
fn fixing_joint_seven_agrees_with_six_axis_homotopy() {
    let arm = panda::<f64>();
    let q = Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]);
    let target = arm.forward(&q);
    let [a, b, c, d, e, f, last] = *arm.screws();
    let reduced = Chain::new([a, b, c, d, e, f], last.motion(q[6]) * arm.home());
    let general = General6R::new(&reduced).unwrap().solve(&target);
    let roots = SevenOffset::new(&arm).unwrap().solve(&target, q[6]);
    assert_eq!(roots.len(), 8);
    let analytic: Vec<_> = roots
        .iter()
        .map(|joint| {
            assert_eq!(joint[6], q[6]);
            Vector(joint).segment::<6>(0)
        })
        .collect();
    assert_same_branches(&analytic, general, |a, b| angle_gap(a, b).norm() < ANGLE_TOLERANCE);
}
