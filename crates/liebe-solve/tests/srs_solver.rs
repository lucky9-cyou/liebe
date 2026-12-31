//! Independent checks on seven-axis solutions from optimization and homotopy.

#[path = "../../robots.rs"]
pub mod robots;

use liebe::kinematics::Chain;
use liebe::kinematics::analytic::SevenSrs;
use liebe::{Se3, Vector};
use liebe_solve::ik::{General6R, IkProblem};
use robots::arm7;

fn recovered(solver: &SevenSrs<f64>, target: &Se3<f64>, q: Vector<f64, 7>) -> bool {
    let psi = solver.psi(&q).unwrap();
    solver.solve(target, psi).iter().any(|found| {
        found.iter().zip(q.0).all(|(angle, expected)| {
            let gap = angle - expected;
            gap.sin().atan2(gap.cos()).abs() < 1e-7
        })
    })
}

#[test]
fn analytic_swivel_recovers_the_configuration_chosen_by_lm() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let target = arm.forward(&Vector([0.6, -0.7, 1.1, -1.3, -0.9, 0.6, -0.5]));
    let problem = IkProblem::from(&arm).pose(arm.end_effector(), target, 1.0);
    for start in [[0.1; 7], [0.5, -0.3, 0.2, -0.9, -0.7, 0.5, -0.4]] {
        let solution = problem.solve(&start, &Default::default());
        let (translation, rotation) = solution.worst_error();
        assert!(translation < 1e-9 && rotation < 1e-9);
        let q = Vector::from_fn(|i| solution.q[i]);
        assert!(recovered(&solver, &target, q));
    }
}

#[test]
fn fixing_the_first_joint_agrees_with_six_axis_homotopy() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let [_, a, b, c, d, e, f] = *arm.screws();
    let reduced = Chain::new([a, b, c, d, e, f], arm.home());
    let general = General6R::new(&reduced).unwrap();
    let q = Vector([-0.7, 1.1, -1.3, -0.9, 0.6, -0.5]);
    let target = reduced.forward(&q);
    let roots = general.solve(&target);
    assert!(roots.iter().any(|found| (found - q).norm() < 1e-7));
    for found in roots {
        let mut lifted = Vector::zeros();
        lifted.set_segment(1, &found);
        assert!(recovered(&solver, &target, lifted), "missing {lifted:?}");
    }
}
