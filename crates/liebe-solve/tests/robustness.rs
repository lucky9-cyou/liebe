//! Regressions for solver edge cases found by the numerics review: non-finite
//! inputs, steps that are never accepted, and precision-dependent defaults.

use liebe_core::{Matrix, Scalar, Vector};
use liebe_solve::{
    Factor, Jacobians, Keys, LevenbergMarquardt, Problem, Termination, Values, VarId,
};

/// `r = x − target`, with a Jacobian supplied by the test (possibly wrong).
struct Offset<S> {
    x: VarId<Vector<S, 1>>,
    target: S,
    jacobian: S,
}

impl<S: Scalar> Factor<S, 1> for Offset<S> {
    fn keys(&self) -> impl Keys {
        self.x
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        Vector([x[self.x][0] - self.target])
    }

    fn jacobians(&self, _: &Values<S>, j: &mut Jacobians<S, 1>) {
        j.set(self.x, Matrix([[self.jacobian]]));
    }
}

fn offset_problem<S: Scalar>(start: S, jacobian: S) -> (Problem<S>, VarId<Vector<S, 1>>) {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([start]));
    problem.add_factor(Offset { x, target: S::ONE, jacobian });
    (problem, x)
}

/// A NaN Jacobian makes the gradient NaN; it used to pass the gradient test
/// (`max` skips NaN) and report `GradientTolerance`.
#[test]
fn nan_gradient_is_not_reported_as_converged() {
    let (mut problem, x) = offset_problem(5.0, f64::NAN);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination, Termination::NonFinite, "{summary:?}");
    assert!(!summary.converged());
    assert_eq!(problem[x][0], 5.0);
}

/// With a wrong-sign Jacobian every step is rejected. λ then shrinks δ until it
/// fell under the step tolerance, which used to end with `StepTolerance` and
/// `converged() = true` after zero accepted steps.
#[test]
fn rejected_steps_are_not_reported_as_converged() {
    let (mut problem, x) = offset_problem(5.0, -1.0);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.successful_steps, 0, "{summary:?}");
    assert_eq!(summary.termination, Termination::NoProgress, "{summary:?}");
    assert!(!summary.converged());
    assert_eq!(problem[x][0], 5.0);
}

#[test]
fn nan_residual_is_not_reported_as_converged() {
    let (mut problem, _) = offset_problem(f64::NAN, 1.0);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination, Termination::NonFinite, "{summary:?}");
    assert!(!summary.converged());
}
