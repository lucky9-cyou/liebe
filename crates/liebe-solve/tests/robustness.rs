//! Regressions for solver edge cases found by the numerics review: non-finite
//! inputs, steps that are never accepted, and precision-dependent defaults.

use liebe_core::{Matrix, Scalar, Vec3, Vector};
use liebe_solve::{
    Factor, Jacobians, Keys, LevenbergMarquardt, Manifold, PositiveScalar, Problem, S2,
    Termination, Values, VarId,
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

/// The clamp used `f32` bounds in generic code: an `f64` ρ of 1e-40 or 1e300
/// moved under a zero step, breaking `ρ ⊞ 0 = ρ`.
#[test]
fn positive_scalar_zero_step_is_the_identity_across_the_f64_range() {
    for rho in [1e-300, 1e-40, 1.0, 1e40, 1e300] {
        assert_eq!(PositiveScalar::new(rho).boxplus(Vector([0.0])).get(), rho);
    }
    assert_eq!(PositiveScalar::new(1e-30_f32).boxplus(Vector([0.0])).get(), 1e-30);
}

#[test]
fn positive_scalar_clamps_to_the_normal_range_of_its_own_type() {
    let tiny = PositiveScalar::new(1.0_f64).boxplus(Vector([-1e4]));
    assert_eq!(tiny.get(), f64::MIN_POSITIVE);
    let huge = PositiveScalar::new(1.0_f64).boxplus(Vector([1e4]));
    assert_eq!(huge.get(), f64::MAX);
    assert_eq!(PositiveScalar::new(1.0_f32).boxplus(Vector([-1e4])).get(), f32::MIN_POSITIVE);
}

/// `max` used to replace a NaN step by the lower bound, a valid-looking value.
#[test]
fn positive_scalar_propagates_a_nan_step() {
    assert!(PositiveScalar::new(2.0_f64).boxplus(Vector([f64::NAN])).get().is_nan());
}

/// `S2 ⊞` went through the checked constructor and panicked on a NaN step,
/// aborting a whole solve before the gain ratio could reject the trial.
#[test]
fn sphere_propagates_a_nan_step_instead_of_panicking() {
    let x = S2::new(Vec3::new(0.0, 0.0, 1.0));
    assert!(x.boxplus(Vector([f64::NAN, 0.0])).get().iter().all(|c| c.is_nan()));
    assert!(x.boxplus(Vector([f64::INFINITY, 0.0])).get().iter().all(|c| c.is_nan()));
}

#[test]
fn sphere_step_stays_unit_length() {
    let x = S2::new(Vec3::new(0.3, -0.4, 0.8));
    for step in [[0.0, 0.0], [1e-9, 2e-9], [0.7, -1.3], [3.0, 2.0]] {
        assert!((x.boxplus(Vector(step)).get().norm() - 1.0).abs() < 4.0 * f64::EPSILON);
    }
}
