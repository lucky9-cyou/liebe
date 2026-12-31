//! Regressions for solver edge cases found by the numerics review: non-finite
//! inputs, steps that are never accepted, and precision-dependent defaults.

use liebe::{Manifold, Matrix, Scalar, Vec3, Vector};
use liebe_solve::{
    Factor, Jacobians, Keys, LevenbergMarquardt, LmTermination, Loss, PositiveScalar, Problem, S2,
    Values, VarId,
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

/// A non-finite entry on either side must fail a Jacobian check.
#[test]
fn jacobian_check_propagates_nan() {
    let (problem, x) = offset_problem(5.0, 1.0);
    for (target, jacobian) in [(f64::NAN, 1.0), (1.0, f64::NAN)] {
        let factor = Offset { x, target, jacobian };
        let error = liebe_solve::check::max_jacobian_error(&factor, problem.values(), 1e-6);
        assert!(error.is_nan());
    }
}

/// A NaN Jacobian makes the gradient NaN; it used to pass the gradient test
/// (`max` skips NaN) and report `GradientTolerance`.
#[test]
fn nan_gradient_is_not_reported_as_converged() {
    let (mut problem, x) = offset_problem(5.0, f64::NAN);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination, LmTermination::NonFinite, "{summary:?}");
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
    assert_eq!(summary.termination, LmTermination::NoProgress, "{summary:?}");
    assert!(!summary.converged());
    assert_eq!(problem[x][0], 5.0);
}

#[test]
fn nan_residual_is_not_reported_as_converged() {
    let (mut problem, _) = offset_problem(f64::NAN, 1.0);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination, LmTermination::NonFinite, "{summary:?}");
    assert!(!summary.converged());
}

/// The clamp used `f32` bounds in generic code: an `f64` ρ of 1e-40 or 1e300
/// moved under a zero step, breaking `ρ ⊞ 0 = ρ`.
#[test]
fn positive_scalar_zero_step_is_the_identity_across_the_f64_range() {
    for rho in [1e-300, 1e-40, 1.0, 1e40, 1e300] {
        assert_eq!(PositiveScalar::new(rho).boxplus(Vector([0.0])).value(), rho);
    }
    assert_eq!(PositiveScalar::new(1e-30_f32).boxplus(Vector([0.0])).value(), 1e-30);
}

#[test]
fn positive_scalar_clamps_to_the_normal_range_of_its_own_type() {
    let tiny = PositiveScalar::new(1.0_f64).boxplus(Vector([-1e4]));
    assert_eq!(tiny.value(), f64::MIN_POSITIVE);
    let huge = PositiveScalar::new(1.0_f64).boxplus(Vector([1e4]));
    assert_eq!(huge.value(), f64::MAX);
    assert_eq!(PositiveScalar::new(1.0_f32).boxplus(Vector([-1e4])).value(), f32::MIN_POSITIVE);
}

/// `max` used to replace a NaN step by the lower bound, a valid-looking value.
#[test]
fn positive_scalar_propagates_a_nan_step() {
    assert!(PositiveScalar::new(2.0_f64).boxplus(Vector([f64::NAN])).value().is_nan());
}

/// `S2 ⊞` went through the checked constructor and panicked on a NaN step,
/// aborting a whole solve before the gain ratio could reject the trial.
#[test]
fn sphere_propagates_a_nan_step_instead_of_panicking() {
    let x = S2::new(Vec3::new(0.0, 0.0, 1.0));
    assert!(x.boxplus(Vector([f64::NAN, 0.0])).direction().iter().all(|c| c.is_nan()));
    assert!(x.boxplus(Vector([f64::INFINITY, 0.0])).direction().iter().all(|c| c.is_nan()));
}

#[test]
fn sphere_step_stays_unit_length() {
    let x = S2::new(Vec3::new(0.3, -0.4, 0.8));
    for step in [[0.0, 0.0], [1e-9, 2e-9], [0.7, -1.3], [3.0, 2.0]] {
        assert!((x.boxplus(Vector(step)).direction().norm() - 1.0).abs() < 4.0 * f64::EPSILON);
    }
}

/// Next to the antipode the old code returned the fixed `[π, 0]` whenever
/// `sin ≤ ε`, an absolute threshold, discarding the actual direction of approach.
/// Only the exact antipode is ambiguous; just short of it `⊟` must still point
/// along the geodesic that `⊞` follows.
#[test]
fn sphere_boxminus_keeps_the_direction_next_to_the_antipode() {
    let y = S2::new(Vec3::new(0.0, 0.0, 1.0));
    for angle in [core::f64::consts::PI - 1e-7, core::f64::consts::PI - 1e-12] {
        for direction in [[0.0, 1.0], [-1.0, 0.0], [0.6, -0.8]] {
            let delta = Vector(direction) * angle;
            let back = y.boxplus(delta).boxminus(&y);
            let rel = (back - delta).norm() / angle;
            assert!(rel < 1e-3, "angle {angle}, direction {direction:?}: {back:?}");
        }
    }
    let antipode = S2::new(Vec3::new(0.0, 0.0, -1.0));
    assert_eq!(antipode.boxminus(&y).norm(), core::f64::consts::PI);
}

/// `r = x² − 2`: a nonlinear residual whose gradient at the root is only as
/// small as `f32` rounding allows (about 1e-7), far above the `f64` tolerance.
struct Square<S> {
    x: VarId<Vector<S, 1>>,
}

impl<S: Scalar> Factor<S, 1> for Square<S> {
    fn keys(&self) -> impl Keys {
        self.x
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        let v = x[self.x][0];
        Vector([v * v - S::TWO])
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<S, 1>) {
        j.set(self.x, Matrix([[S::TWO * x[self.x][0]]]));
    }
}

/// With the `f64`-calibrated defaults an `f32` solve could not meet any tolerance
/// and ran until its steps were rejected; the defaults now follow the precision.
#[test]
fn f32_solve_converges_with_default_options() {
    let mut problem = Problem::<f32>::new();
    let x = problem.add_variable(Vector([3.0_f32]));
    problem.add_factor(Square { x });
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!((problem[x][0] - core::f32::consts::SQRT_2).abs() < 4.0 * f32::EPSILON);
}

/// The `f64` damping bounds overflowed `λ D` in `f32`, so an `f32` solve with no
/// acceptable step failed through repeated non-finite factorizations.
#[test]
fn f32_rejected_steps_end_with_no_progress_before_the_damping_overflows() {
    let (mut problem, x) = offset_problem(5.0_f32, -1.0);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination, LmTermination::NoProgress, "{summary:?}");
    assert!(summary.iterations < 50, "{summary:?}");
    assert_eq!(problem[x][0], 5.0);
}

/// `initial_lambda = 0` starts as pure Gauss–Newton. On the first rejection the
/// update `λ ← λν` left `λ = 0`, so the solve was stuck until `MaxIterations`.
#[test]
fn zero_initial_damping_recovers_after_a_rejected_step() {
    let mut problem = Problem::<f64>::new();
    // Near the extremum of x² − 2 the Gauss–Newton step overshoots to x ≈ 100.
    let x = problem.add_variable(Vector([0.01]));
    problem.add_factor(Square { x });
    let options = liebe_solve::LmOptions { initial_lambda: 0.0, ..Default::default() };
    let summary = LevenbergMarquardt::new(options).solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!(summary.successful_steps > 0, "{summary:?}");
    assert!((problem[x][0] - core::f64::consts::SQRT_2).abs() < 1e-6, "{}", problem[x][0]);
}

/// `Cauchy(0)` used to evaluate `0/0 = NaN` at `s = 0` deep inside the solve.
#[test]
#[should_panic(expected = "robust loss scale must be positive and finite")]
fn zero_cauchy_scale_is_rejected_when_the_factor_is_added() {
    let mut problem = Problem::<f64>::new();
    let x = problem.add_variable(Vector([0.0]));
    problem.add_robust_factor(Offset { x, target: 1.0, jacobian: 1.0 }, Loss::Cauchy(0.0));
}

#[test]
#[should_panic(expected = "robust loss scale must be positive and finite")]
fn negative_huber_scale_is_rejected_when_the_factor_is_added() {
    let mut problem = Problem::<f64>::new();
    let x = problem.add_variable(Vector([0.0]));
    problem.add_robust_factor(Offset { x, target: 1.0, jacobian: 1.0 }, Loss::Huber(-1.0));
}

#[test]
fn loss_validity() {
    assert!(Loss::<f64>::Squared.is_valid());
    assert!(Loss::Huber(0.5).is_valid() && Loss::Cauchy(2.0).is_valid());
    for k in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(!Loss::Huber(k).is_valid() && !Loss::Cauchy(k).is_valid());
    }
}

#[test]
fn f64_defaults_are_unchanged() {
    let o = liebe_solve::LmOptions::<f64>::default();
    assert_eq!((o.gradient_tolerance, o.step_tolerance, o.cost_tolerance), (1e-10, 1e-10, 1e-12));
}

/// A `VarId` only stored its bucket and slot, so an id from one problem silently read the
/// variable at the same position of another.
#[test]
#[should_panic(expected = "VarId used with a different problem")]
fn a_var_id_from_another_problem_is_rejected_on_read() {
    let mut first = Problem::<f64>::new();
    let id = first.add_variable(Vector([1.0, 2.0]));
    let mut second = Problem::<f64>::new();
    second.add_variable(Vector([3.0, 4.0]));
    let _ = second.values()[id];
}

#[test]
#[should_panic(expected = "VarId used with a different problem")]
fn a_var_id_from_another_problem_is_rejected_by_fix() {
    let mut first = Problem::<f64>::new();
    let id = first.add_variable(Vector([1.0]));
    let mut second = Problem::<f64>::new();
    second.add_variable(Vector([3.0]));
    second.fix(id);
}

#[test]
fn a_cloned_problem_accepts_the_original_ids() {
    let mut problem = Problem::<f64>::new();
    let id = problem.add_variable(Vector([1.0, 2.0]));
    let copy = problem.values().clone();
    assert_eq!(copy[id], Vector([1.0, 2.0]));
}

/// A large constant term can dwarf a wrong step's predicted cost reduction.
/// It gives no evidence of convergence on the very first iteration.
#[test]
fn a_large_fixed_cost_cannot_turn_the_first_rejection_into_convergence() {
    let (mut problem, x) = offset_problem(5.0, -1.0);
    let fixed = problem.add_variable(Vector([1e8]));
    problem.fix(fixed);
    problem.add_factor(Offset { x: fixed, target: 0.0, jacobian: 1.0 });
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.successful_steps, 0);
    assert_eq!(summary.termination, LmTermination::NoProgress, "{summary:?}");
    assert_eq!(problem[x][0], 5.0);
}

#[test]
fn an_overflowed_normal_diagonal_cannot_certify_stationarity() {
    // At zero residual Jᵀr is exactly zero even though squaring J overflows.
    let (mut problem, _) = offset_problem(1.0, f64::MAX);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination, LmTermination::NonFinite);
}

#[test]
fn nan_damping_cannot_recover_as_a_positive_number() {
    let (mut problem, x) = offset_problem(5.0, 1.0);
    let mut solver = LevenbergMarquardt::default();
    solver.options.initial_lambda = f64::NAN;
    let summary = solver.solve(&mut problem);
    assert_eq!(summary.termination, LmTermination::NonFinite);
    assert_eq!(problem[x], Vector([5.0]));
}
