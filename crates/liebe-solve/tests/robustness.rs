//! Regressions for solver edge cases found by the numerics review: non-finite
//! inputs, steps that are never accepted, and precision-dependent defaults.

use liebe::{Manifold, Matrix, Scalar, Vec3, Vector, assert_close};
use liebe_solve::{
    Factor, Jacobians, Keys, LevenbergMarquardt, LinearSolver, LmTermination, Loss, PositiveScalar,
    Problem, S2, Values, VarId,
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

#[test]
fn second_lm_step_reflects_the_gain_ratio_and_nielsen_floor() {
    // At x = 0, λ = 1, the first step gives x = 1/(2J) and the model
    // residual goes from −1 to −1/2. The predicted decrease is 3/8.
    // For J = 1, 2, 4 the gain ratios are 1, 7/12, 5/16.
    for (jacobian, next_lambda) in [(1.0, 1.0 / 3.0), (2.0, 215.0 / 216.0), (4.0, 539.0 / 512.0)] {
        let (mut problem, x) = offset_problem(0.0_f64, jacobian);
        let mut lm = LevenbergMarquardt::default();
        lm.options.initial_lambda = 1.0;
        lm.options.max_iterations = 2;
        let summary = lm.solve(&mut problem);
        assert_eq!(summary.successful_steps(), 2);
        let first = 0.5 / jacobian;
        let expected = first + (1.0 - first) / (jacobian * (1.0 + next_lambda));
        // Two scalar solves and one cubic at unit scale.
        assert!((problem[x][0] - expected).abs() <= 8.0 * f64::EPSILON, "J={jacobian}");
    }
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
    assert_eq!(summary.termination(), LmTermination::NonFinite, "{summary:?}");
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
    assert_eq!(summary.successful_steps(), 0, "{summary:?}");
    assert_eq!(summary.termination(), LmTermination::NoProgress, "{summary:?}");
    assert!(!summary.converged());
    assert_eq!(problem[x][0], 5.0);
}

#[test]
fn nan_residual_is_not_reported_as_converged() {
    let (mut problem, _) = offset_problem(f64::NAN, 1.0);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination(), LmTermination::NonFinite, "{summary:?}");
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

/// `r = a ((b x)² − 2)`. Scaling x and r independently keeps JᵀJ and r²
/// representable even when the square of the first step is out of range.
struct Square<S> {
    x: VarId<Vector<S, 1>>,
    a: S,
    b: S,
}

impl<S: Scalar> Factor<S, 1> for Square<S> {
    fn keys(&self) -> impl Keys {
        self.x
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        let z = self.b * x[self.x][0];
        Vector([self.a * (z * z - S::TWO)])
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<S, 1>) {
        let z = self.b * x[self.x][0];
        j.set(self.x, Matrix([[S::TWO * self.a * self.b * z]]));
    }
}

/// With the `f64`-calibrated defaults an `f32` solve could not meet any tolerance
/// and ran until its steps were rejected; the defaults now follow the precision.
#[test]
fn f32_solve_converges_with_default_options() {
    let mut problem = Problem::<f32>::new();
    let x = problem.add_variable(Vector([3.0_f32]));
    problem.add_factor(Square { x, a: 1.0, b: 1.0 });
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!((problem[x][0] - core::f32::consts::SQRT_2).abs() < 4.0 * f32::EPSILON);
}

/// In double precision the first step is 5e−191. Its square rounds to zero
/// while the gradient at the trial point is still 7.5e109.
#[test]
fn a_nonzero_step_cannot_meet_zero_tolerance_when_its_square_underflows() {
    fn check<S: Scalar>(start: S, a: S) {
        let mut problem = Problem::new();
        let x = problem.add_variable(Vector([start]));
        let b = S::ONE / start;
        problem.add_factor(Square { x, a, b });
        let mut solver = LevenbergMarquardt::default();
        solver.options.max_iterations = 1;
        solver.options.step_tolerance = S::ZERO;
        let summary = solver.solve(&mut problem);
        assert_eq!(summary.successful_steps(), 1);
        // z = 1 − (1² − 2)/2. Allow rounding in the products, solve and retraction.
        assert_close!((b * problem[x][0]).to_f64(), 1.5, 8.0 * S::EPSILON.to_f64());
        assert_eq!(summary.termination(), LmTermination::MaxIterations, "{summary:?}");
    }
    check(1e-25_f32, 1e-8);
    check(1e-190_f64, 1e-40);
}

/// λD = 25H keeps the damped step's square finite. The undamped step
/// x₀/2 also meets the tolerance, but its square overflows.
#[test]
fn an_undamped_step_can_meet_tolerance_when_its_square_overflows() {
    fn check<S: Scalar>(start: S) {
        let mut problem = Problem::new();
        let x = problem.add_variable(Vector([start]));
        problem.add_factor(Square { x, a: start * S::lit(1e-15), b: S::ONE / start });
        let mut solver = LevenbergMarquardt::default();
        solver.options.max_iterations = 1;
        solver.options.gradient_tolerance = S::ZERO;
        solver.options.initial_lambda = S::lit(1e-22);
        solver.options.step_tolerance = start;
        let summary = solver.solve(&mut problem);
        assert_eq!(solver.linear_solver().factorizations().numeric, 2);
        assert_eq!(summary.termination(), LmTermination::StepTolerance, "{summary:?}");
    }
    check(1e20_f32);
    check(1e155_f64);
}

/// The `f64` damping bounds overflowed `λ D` in `f32`, so an `f32` solve with no
/// acceptable step failed through repeated non-finite factorizations.
#[test]
fn f32_rejected_steps_end_with_no_progress_before_the_damping_overflows() {
    let (mut problem, x) = offset_problem(5.0_f32, -1.0);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination(), LmTermination::NoProgress, "{summary:?}");
    assert!(summary.iterations() < 50, "{summary:?}");
    assert_eq!(problem[x][0], 5.0);
}

/// `initial_lambda = 0` starts as pure Gauss–Newton. On the first rejection the
/// update `λ ← λν` left `λ = 0`, so the solve was stuck until `MaxIterations`.
#[test]
fn zero_initial_damping_recovers_after_a_rejected_step() {
    let mut problem = Problem::<f64>::new();
    // Near the extremum of x² − 2 the Gauss–Newton step overshoots to x ≈ 100.
    let x = problem.add_variable(Vector([0.01]));
    problem.add_factor(Square { x, a: 1.0, b: 1.0 });
    let options = liebe_solve::LmOptions { initial_lambda: 0.0, ..Default::default() };
    let summary = LevenbergMarquardt::new(options).solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!(summary.successful_steps() > 0, "{summary:?}");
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

/// At unit residual the quadratic limit is exact to working precision here.
#[test]
fn cauchy_keeps_unit_residuals_when_the_squared_scale_overflows() {
    assert_eq!(Loss::Cauchy(1e20_f32).rho(1.0), 1.0);
    assert_eq!(Loss::Cauchy(1e156_f64).rho(1.0), 1.0);
    assert_eq!(Loss::Cauchy(f32::MAX).rho(1.0), 1.0);
    assert_eq!(Loss::Cauchy(f64::MAX).rho(1.0), 1.0);
}

/// A finite residual can be comparable to an unrepresentable k².
#[test]
fn cauchy_preserves_the_ratio_when_the_squared_scale_overflows() {
    fn check<S: Scalar>() {
        let s = S::ONE / S::MIN_POSITIVE;
        let loss = Loss::Cauchy(S::TWO * s.sqrt());
        // s/k² = 1/4 exactly. Allow one ulp each for log and log1p.
        let expected = S::lit(4.0) * S::lit(1.25).ln();
        assert!((loss.rho(s) / s - expected).abs() <= S::TWO * S::EPSILON);
        assert_eq!(loss.weight(s), S::lit(0.8));
    }

    check::<f32>();
    check::<f64>();
}

/// Reference values rounded from the exact binary inputs with 800 decimal digits.
#[test]
fn cauchy_retains_subnormal_values_and_weights_at_unit_residual() {
    let single = Loss::Cauchy(1e-20_f32);
    let double = Loss::Cauchy(1e-156_f64);
    assert_eq!(single.weight(1.0), 1e-40);
    assert_eq!(double.weight(1.0), 1e-312);
    assert_eq!(single.rho(1.0), 9.21034e-39);
    assert_eq!(double.rho(1.0), 7.1840654901414e-310);
}

/// k² itself rounds to zero. Multiplication by ln(1 + 1/k²) rescues several
/// subnormal units, rounded using the same high-precision reference.
#[test]
fn cauchy_retains_a_nonzero_loss_when_the_weight_rounds_to_zero() {
    assert_eq!(Loss::Cauchy(1e-23_f32).rho(1.0), f32::from_bits(8));
    assert_eq!(Loss::Cauchy(1e-163_f64).rho(1.0), f64::from_bits(2));
}

/// k² rounds to zero, yet s/k² = 16 and ρ(s) rounds to one subnormal unit.
#[test]
fn cauchy_preserves_the_ratio_when_the_squared_scale_underflows() {
    let unit = f64::from_bits(1);
    let loss = Loss::Cauchy(0.5 * unit.sqrt());
    assert_eq!(loss.rho(4.0 * unit), unit);
    assert_eq!(loss.weight(4.0 * unit), 1.0 / 17.0);
    assert_eq!(loss.rho(0.0), 0.0);
    assert_eq!(loss.weight(0.0), 1.0);
}

/// 2 k √s overflows even though the actual loss is 15 s / 16.
#[test]
fn huber_keeps_large_finite_costs() {
    fn check<S: Scalar>() {
        let s = S::MAX;
        let loss = Loss::Huber(S::lit(0.75) * s.sqrt());
        // One square root and two products on a unit relative scale.
        assert!((loss.rho(s) / s - S::lit(0.9375)).abs() <= S::lit(3.0) * S::EPSILON);
    }

    check::<f32>();
    check::<f64>();
}

/// k² = 9 s / 16 rounds to s, but the residual is still in the linear region.
#[test]
fn huber_uses_the_linear_weight_for_a_subnormal_squared_residual() {
    let s = f64::from_bits(1);
    assert_eq!(Loss::Huber(0.75 * s.sqrt()).weight(s), 0.75);
}

fn repeated_cost<S: Scalar>(r: S, loss: Loss<S>, count: usize) -> S {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([r]));
    for _ in 0..count {
        problem.add_robust_factor(Offset { x, target: S::ZERO, jacobian: S::ONE }, loss);
    }
    problem.cost()
}

/// Here both ρ and ρ/2 round to the least positive subnormal. Halving the
/// already rounded ρ gives exactly half a subnormal unit and rounds to zero.
#[test]
fn cauchy_cost_rounds_only_once_at_the_subnormal_limit() {
    assert_eq!(repeated_cost(1.0, Loss::Cauchy(4e-24_f32), 1), f32::from_bits(1));
    assert_eq!(repeated_cost(1.0, Loss::Cauchy(9e-164_f64), 1), f64::from_bits(1));
}

/// In subnormal units, ρ = ln(5)/4 rounds to zero but 3ρ/2 rounds to one.
#[test]
fn tiny_cauchy_terms_can_sum_to_a_representable_cost() {
    let unit = f64::from_bits(1);
    let r = unit.sqrt();
    assert_eq!(repeated_cost(r, Loss::Cauchy(0.5 * r), 3), unit);
}

/// The two identical terms give ½ (s + s) = s, although s + s overflows.
#[test]
fn a_finite_total_cost_survives_overflow_of_the_unhalved_sum() {
    fn check<S: Scalar>() {
        let r = S::MAX.sqrt();
        for loss in [Loss::Squared, Loss::Huber(S::MAX), Loss::Cauchy(S::MAX)] {
            assert_eq!(repeated_cost(r, loss, 2), r * r);
        }
    }

    check::<f32>();
    check::<f64>();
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
    assert_eq!(summary.successful_steps(), 0);
    assert_eq!(summary.termination(), LmTermination::NoProgress, "{summary:?}");
    assert_eq!(problem[x][0], 5.0);
}

#[test]
fn an_overflowed_normal_diagonal_cannot_certify_stationarity() {
    // At zero residual Jᵀr is exactly zero even though squaring J overflows.
    let (mut problem, _) = offset_problem(1.0, f64::MAX);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination(), LmTermination::NonFinite);
}

#[test]
fn nan_damping_cannot_recover_as_a_positive_number() {
    let (mut problem, x) = offset_problem(5.0, 1.0);
    let mut solver = LevenbergMarquardt::default();
    solver.options.initial_lambda = f64::NAN;
    let summary = solver.solve(&mut problem);
    assert_eq!(summary.termination(), LmTermination::NonFinite);
    assert_eq!(problem[x], Vector([5.0]));
}

#[test]
fn positive_scalar_retracts_across_unrepresentable_ratios() {
    fn check<S: Scalar>(half: S) {
        let start = PositiveScalar::new((-half).exp());
        let target = PositiveScalar::new(half.exp());
        // Two rounded endpoints, one exponential and up to four products.
        let tolerance = S::lit(8.0) * S::EPSILON;
        let delta = S::TWO * half;
        assert!(
            (start.boxplus(Vector([delta])).value() / target.value() - S::ONE).abs() <= tolerance
        );
        assert!((target.boxminus(&start)[0] / delta - S::ONE).abs() <= tolerance);
    }
    for half in [50.0_f32, 60.0] {
        check(half);
        check(-half);
    }
    for half in [370.0_f64, 500.0] {
        check(half);
        check(-half);
    }
}

#[test]
fn positive_scalar_preserves_a_subnormal_input_at_zero_step() {
    let rho = PositiveScalar::new(f64::from_bits(1));
    assert_eq!(rho.boxplus(Vector::zeros()), rho);
}

#[test]
fn positive_scalar_log_ratios_are_finite_between_extreme_values() {
    let small = PositiveScalar::new(f32::MIN_POSITIVE);
    let large = PositiveScalar::new(f32::MAX);
    let delta = f32::MAX.ln() - f32::MIN_POSITIVE.ln();
    assert_eq!(large.boxminus(&small), Vector([delta]));
    assert_eq!(small.boxminus(&large), Vector([-delta]));
}

/// Heavy damping can reduce both the step and the cost change before the
/// gradient of a scalar quadratic has changed by even one part in 10¹².
#[test]
fn a_tiny_accepted_step_under_heavy_damping_does_not_imply_convergence() {
    let mut solver = LevenbergMarquardt::default();
    solver.options.initial_lambda = 1e13;
    // Exercise the relative cost test in isolation, then the step test.
    for threshold in [0.0, solver.options.step_tolerance] {
        let (mut problem, x) = offset_problem(0.0_f64, 1.0);
        solver.options.step_tolerance = threshold;
        let summary = solver.solve(&mut problem);
        assert!(summary.converged(), "{summary:?}");
        assert!((problem[x][0] - 1.0).abs() <= solver.options.gradient_tolerance, "{summary:?}");
    }
}
