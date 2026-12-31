//! Constrained optima with closed forms, and failure modes of the outer solve.

use liebe::{Matrix, Scalar, Vec3, Vector};
use liebe_solve::check::max_jacobian_error;
use liebe_solve::{
    AlmOptions, AlmTermination, AugmentedLagrangian, Constraint, Jacobians, Keys,
    LevenbergMarquardt, LmOptions, LmTermination, Loss, Problem, SparseLdlt, Values, VarId,
};

#[derive(Clone, Copy)]
struct Pin<S, const N: usize>(VarId<Vector<S, N>>, Vector<S, N>);

impl<S: Scalar, const N: usize> Constraint<S, N> for Pin<S, N> {
    fn keys(&self) -> impl Keys {
        self.0
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, N> {
        x[self.0] - self.1
    }

    fn jacobians(&self, _: &Values<S>, j: &mut Jacobians<'_, S, N>) {
        j.set(self.0, Matrix::identity());
    }
}

/// `c(x) = (xᵀx − 1)/2`.
#[derive(Clone, Copy)]
struct Sphere(VarId<Vec3<f64>>);

impl Constraint<f64, 1> for Sphere {
    fn keys(&self) -> impl Keys {
        self.0
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 1> {
        Vector([0.5 * (x[self.0].norm_squared() - 1.0)])
    }

    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<'_, f64, 1>) {
        j.set(self.0, Matrix([x[self.0].0]));
    }
}

#[test]
fn closest_point_on_the_unit_sphere_matches_radial_projection() {
    let target = Vector([2.0, -2.0, 1.0]);
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([1.0, -1.0, 0.25]));
    let sphere = Sphere(x);
    let objective = Pin(x, target);
    problem.add_factor(objective.into_factor());
    let cost = problem.cost();
    problem.add_constraint(sphere);
    assert_eq!(problem.cost(), cost);
    // Centered differences of a quadratic are exact apart from rounding
    // in the two three-term dot products and division by 2h.
    let h = 1e-5;
    assert!(
        max_jacobian_error(&sphere.into_factor(), problem.values(), h) < 4.0 * f64::EPSILON / h
    );
    let summary = AugmentedLagrangian::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!(summary.inner().converged());
    assert!(summary.iterations() > 1);
    assert!(summary.violation() <= AlmOptions::default().constraint_tolerance);
    assert_eq!(summary.violation(), sphere.residual(problem.values())[0].abs());
    assert_eq!(summary.initial_cost(), cost);
    assert_eq!(summary.final_cost(), problem.cost());
    // The optimal multiplier is 2. Allow twice its first-order effect on cost.
    assert!(
        (summary.final_cost() - 2.0).abs()
            < 4.0 * AlmOptions::<f64>::default().constraint_tolerance
    );
    // The squared objective loses sensitivity to tangential errors below √ε.
    let error = (problem[x] - target.normalized()).norm();
    assert!(error < f64::EPSILON.sqrt(), "projection error = {error:e}");
}

#[test]
fn projecting_a_point_near_the_center_requires_tangential_accuracy() {
    let target = Vector([0.02, -0.02, 0.01]);
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([-1.0, -1.0, 0.25]));
    problem.add_factor(Pin(x, target).into_factor());
    problem.add_constraint(Sphere(x));

    // The tangential curvature is ‖target‖. Near the center this makes
    // Gauss–Newton slow even when feasibility improves at every outer step.
    let mut solver = AugmentedLagrangian::default();
    solver.inner.options.max_iterations = 1000;
    solver.inner.options.gradient_tolerance = 1e-12;
    solver.inner.options.cost_tolerance = 4.0 * f64::EPSILON;
    let summary = solver.solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!(summary.violation() <= AlmOptions::default().constraint_tolerance);
    let expected = 0.5 * (1.0 - target.norm()).powi(2);
    // |λ*| = 1 − ‖target‖. Allow a second feasibility budget for tangential error.
    assert!((summary.final_cost() - expected).abs() < 2.0 * solver.options.constraint_tolerance);
    let error = (problem[x] - target.normalized()).norm();
    // The gradient along the sphere changes by ‖target‖ per radian.
    // Amplify the inner solver's √(4ε) cost resolution by this inverse curvature.
    let tolerance = solver.inner.options.cost_tolerance.sqrt() / target.norm();
    assert!(error < tolerance, "projection error = {error:e}");
}

#[test]
fn finite_soft_weight_leaves_a_sphere_violation() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([1.0, -1.0, 0.25]));
    let sphere = Sphere(x);
    problem.add_factor(Pin(x, Vector([2.0, -2.0, 1.0])).into_factor());
    problem.add_factor(sphere.into_factor());
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!(sphere.residual(problem.values())[0].abs() > 0.1);
}

type Point = VarId<Vector<f64, 2>>;

struct Coincident(Point, Point);

impl Constraint<f64, 2> for Coincident {
    fn keys(&self) -> impl Keys {
        (self.0, self.1)
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 2> {
        x[self.0] - x[self.1]
    }

    fn jacobians(&self, _: &Values<f64>, j: &mut Jacobians<'_, f64, 2>) {
        j.set(self.0, Matrix::identity());
        j.set(self.1, -Matrix::identity());
    }
}

struct Abscissa(Point, VarId<Vector<f64, 1>>);

impl Constraint<f64, 1> for Abscissa {
    fn keys(&self) -> impl Keys {
        (self.0, self.1)
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 1> {
        Vector([x[self.0][0] - x[self.1][0]])
    }

    fn jacobians(&self, _: &Values<f64>, j: &mut Jacobians<'_, f64, 1>) {
        j.set(self.0, Matrix([[1.0, 0.0]]));
        j.set(self.1, Matrix([[-1.0]]));
    }
}

#[test]
fn interleaved_constraints_couple_sparse_blocks_and_respect_fixed_variables() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0, 0.0]));
    let y = problem.add_variable(Vector([4.0, -2.0]));
    let fixed = problem.add_variable(Vector([1.0]));
    problem.fix(fixed);
    problem.add_factor(Pin(x, Vector([0.0, 0.0])).into_factor());
    problem.add_constraint(Coincident(y, x));
    problem.add_robust_factor(Pin(y, Vector([4.0, -2.0])).into_factor(), Loss::Huber(5.0));
    problem.add_constraint(Abscissa(x, fixed));
    assert_eq!(problem.constraint_dim(), 3);
    assert_eq!(problem.pattern().above(1), &[0]);

    let mut solver = AugmentedLagrangian {
        inner: LevenbergMarquardt::with_solver(LmOptions::default(), SparseLdlt::default()),
        options: AlmOptions::default(),
    };
    let summary = solver.solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!(summary.violation() <= AlmOptions::default().constraint_tolerance);
    assert_eq!(problem[fixed][0], 1.0);
    for p in [x, y] {
        // The common ordinate is stationary in the free tangent direction.
        let tolerance = solver.inner.options.gradient_tolerance;
        assert!((problem[p] - Vector([1.0, -1.0])).norm() < tolerance, "{:?}", problem[p]);
    }
}

#[test]
fn single_precision_tolerances_are_reachable() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0f32]));
    problem.add_factor(Pin(x, Vector([1.0])).into_factor());
    problem.add_constraint(Pin(x, Vector([2.0])));
    let mut solver = AugmentedLagrangian::default();
    let summary = solver.solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!((problem[x][0] - 2.0).abs() <= solver.options.constraint_tolerance);
}

#[test]
fn a_feasible_point_still_requires_inner_convergence() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0f64]));
    problem.add_factor(Pin(x, Vector([1.0])).into_factor());
    problem.add_constraint(Pin(x, Vector([0.0])));
    let mut solver = AugmentedLagrangian::default();
    solver.inner.options.max_iterations = 0;
    let summary = solver.solve(&mut problem);
    assert_eq!(summary.violation(), 0.0);
    assert_eq!(summary.termination(), AlmTermination::InnerFailure);
    assert_eq!(summary.inner().termination(), LmTermination::MaxIterations);
    assert!(!summary.converged());
}

#[test]
fn infeasibility_exhausts_the_outer_budget() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0f64]));
    problem.fix(x);
    problem.add_constraint(Pin(x, Vector([1.0])));
    let mut solver = AugmentedLagrangian::default();
    solver.options.max_iterations = 3;
    let summary = solver.solve(&mut problem);
    assert!(!summary.converged());
    assert!(summary.inner().converged());
    assert_eq!(summary.iterations(), 3);
    assert_eq!(summary.violation(), 1.0);
    assert_eq!(summary.termination(), AlmTermination::MaxIterations);
}

#[test]
fn penalty_overflow_stops_before_an_invalid_inner_solve() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0f64]));
    problem.fix(x);
    problem.add_constraint(Pin(x, Vector([0.5])));
    let mut solver = AugmentedLagrangian::default();
    solver.options.initial_penalty = f64::MAX;
    let summary = solver.solve(&mut problem);
    assert_eq!(summary.iterations(), 1);
    assert_eq!(summary.termination(), AlmTermination::NonFinite);
}

#[test]
fn non_finite_constraint_is_visible_in_the_outer_report() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([1.0f64, 0.0, 0.0]));
    problem.add_constraint(Pin(x, Vector([0.0, f64::NAN, 2.0])));
    let summary = AugmentedLagrangian::default().solve(&mut problem);
    assert_eq!(summary.termination(), AlmTermination::NonFinite);
    assert!(summary.violation().is_nan());
    assert!(!summary.converged());
}

#[test]
#[should_panic(expected = "equality constraints require AugmentedLagrangian")]
fn plain_lm_cannot_silently_ignore_an_equality() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([1.0f64]));
    problem.add_constraint(Pin(x, Vector([0.0])));
    let _ = LevenbergMarquardt::default().solve(&mut problem);
}

#[test]
fn a_solve_without_constraints_matches_plain_lm() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0f64]));
    problem.add_factor(Pin(x, Vector([2.0])).into_factor());
    let lm = LevenbergMarquardt::default().solve(&mut problem);
    let expected = problem[x];
    problem[x] = Vector([0.0]);
    let summary = AugmentedLagrangian::default().solve(&mut problem);
    assert!(summary.converged());
    assert_eq!(summary.iterations(), 1);
    assert_eq!(summary.inner(), lm);
    assert_eq!(problem[x], expected);
}

proptest::proptest! {
    #[test]
    fn a_hard_pin_survives_a_conflicting_objective(
        start in -5.0f64..5.0,
        target in -5.0f64..5.0,
        prior in -5.0f64..5.0,
    ) {
        let mut problem = Problem::new();
        let x = problem.add_variable(Vector([start]));
        problem.add_factor(Pin(x, Vector([prior])).into_factor());
        problem.add_constraint(Pin(x, Vector([target])));
        let summary = AugmentedLagrangian::default().solve(&mut problem);
        proptest::prop_assert!(summary.converged(), "{summary:?}");
        let tolerance = AlmOptions::<f64>::default().constraint_tolerance;
        proptest::prop_assert!((problem[x][0] - target).abs() <= tolerance);
    }
}

/// A later subproblem can start at round-off accuracy after making progress
/// in an earlier solve. Carry the accepted steps across multiplier updates.
#[test]
fn multiplier_updates_reuse_progress_at_the_rounding_limit() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0_f64]));
    problem.add_factor(Pin(x, Vector([-1.4504784906762247])).into_factor());
    problem.add_constraint(Pin(x, Vector([0.0])));
    let summary = AugmentedLagrangian::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!(problem[x][0].abs() <= AlmOptions::default().constraint_tolerance);
}

/// `a x - b`, for testing independent changes of residual units.
struct Affine<S>(VarId<Vector<S, 1>>, S, S);

impl<S: Scalar> Constraint<S, 1> for Affine<S> {
    fn keys(&self) -> impl Keys {
        self.0
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        Vector([self.1 * x[self.0][0] - self.2])
    }

    fn jacobians(&self, _: &Values<S>, j: &mut Jacobians<'_, S, 1>) {
        j.set(self.0, Matrix([[self.1]]));
    }
}

#[test]
fn stiff_objective_reaches_feasibility_before_the_outer_budget() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0_f64]));
    problem.add_factor(Affine(x, 1e6, 1e12).into_factor());
    problem.add_constraint(Pin(x, Vector([-3.0])));
    let mut solver = AugmentedLagrangian::default();
    let summary = solver.solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!((problem[x][0] + 3.0).abs() <= solver.options.constraint_tolerance);
}

#[test]
fn changing_residual_units_does_not_consume_the_outer_budget() {
    for (objective, constraint) in [(1.0_f64, 1.0), (1e6, 1.0), (1.0, 1e-8)] {
        let mut problem = Problem::new();
        let x = problem.add_variable(Vector([0.0]));
        problem.add_factor(Affine(x, objective, 5.0 * objective).into_factor());
        problem.add_constraint(Affine(x, constraint, constraint));
        let mut solver = AugmentedLagrangian::default();
        solver.options.max_iterations /= 2;
        let summary = solver.solve(&mut problem);
        assert!(summary.converged(), "{objective}/{constraint}: {summary:?}");
        assert!(summary.violation() <= solver.options.constraint_tolerance);
    }
}

#[test]
fn starting_penalty_uses_robust_weights_and_excludes_fixed_columns() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0_f64]));
    let fixed = problem.add_variable(Vector([0.0]));
    problem.fix(fixed);
    problem.add_robust_factor(Affine(x, 4.0, 4.0).into_factor(), Loss::Huber(1.0));
    problem.add_factor(Affine(fixed, 1e6, 0.0).into_factor());
    problem.add_constraint(Pin(x, Vector([1.0])));
    problem.add_constraint(Affine(fixed, 1e3, 0.0));

    let mut solver = AugmentedLagrangian::default();
    solver.options.max_iterations = 1;
    let summary = solver.solve(&mut problem);
    // Huber weight 1/4 gives JᵀWJ = 4 and CᵀC = 1. The initial violation is one.
    let mu = 4.0 * solver.options.initial_penalty;
    assert_eq!(summary.inner().initial_cost(), 3.5 + 0.5 * mu);
}

#[test]
fn a_finite_penalty_survives_overflow_of_the_objective_trace() {
    fn check<S: Scalar>(a: S) {
        let mut problem = Problem::new();
        // tr(JᵀJ) = 16a² overflows, but μ = 10a² and each Hᵢᵢ = 11a² fit.
        for _ in 0..16 {
            let x = problem.add_variable(Vector([S::ZERO]));
            problem.add_factor(Affine(x, a, S::ZERO).into_factor());
            problem.add_constraint(Pin(x, Vector([S::ZERO])));
        }
        let summary = AugmentedLagrangian::default().solve(&mut problem);
        assert!(summary.converged(), "{summary:?}");
        assert_eq!(summary.inner().initial_cost(), S::ZERO);
    }

    check(2.0_f32.powi(62));
    check(2.0_f64.powi(510));
    assert_eq!(starting_penalty(16, 2.0_f64.powi(510), 1.0, 10.0), 10.0 * 2.0_f64.powi(1020));
}

/// F = 0 and ‖c‖ = 1 at the start, so the first augmented cost is exactly μ/2.
fn starting_penalty(count: usize, objective: f64, constraint: f64, floor: f64) -> f64 {
    let mut problem = Problem::new();
    for i in 0..count {
        let x = problem.add_variable(Vector([0.0]));
        problem.add_factor(Affine(x, objective, 0.0).into_factor());
        problem.add_constraint(Affine(x, constraint, f64::from(i == 0)));
    }
    let mut solver = AugmentedLagrangian::default();
    solver.options.initial_penalty = floor;
    solver.options.max_iterations = 1;
    solver.inner.options.max_iterations = 0;
    2.0 * solver.solve(&mut problem).inner().initial_cost()
}

#[test]
fn the_ratio_survives_overflow_or_underflow_of_both_traces() {
    for (count, c) in [(1, f64::from_bits(1)), (1, 2.0_f64.powi(-600)), (64, 2.0_f64.powi(509))] {
        assert_eq!(starting_penalty(count, 2.0 * c, c, 10.0), 40.0);
    }
}

#[test]
fn a_small_floor_can_make_an_overflowing_ratio_representable() {
    assert_eq!(starting_penalty(1, 1.0, 2.0_f64.powi(-512), 0.25), 2.0_f64.powi(1022));
}

#[test]
fn an_unrepresentable_starting_penalty_keeps_the_finite_floor() {
    assert_eq!(starting_penalty(1, 2.0_f64.powi(510), 0.5, 10.0), 10.0);
}

/// `a(y − z) − b` leaves the common translation of `y` and `z` free.
struct Difference<S>(VarId<Vector<S, 2>>, S, S);

impl<S: Scalar> Constraint<S, 1> for Difference<S> {
    fn keys(&self) -> impl Keys {
        self.0
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        let [y, z] = x[self.0].0;
        Vector([self.1 * (y - z) - self.2])
    }

    fn jacobians(&self, _: &Values<S>, j: &mut Jacobians<'_, S, 1>) {
        j.set(self.0, Matrix([[self.1, -self.1]]));
    }
}

#[test]
fn a_stiff_penalty_preserves_progress_along_the_constraint() {
    // An initial offset makes the normal gradient much larger than the
    // tangential one. A norm comparison alone can miss the remaining error.
    for (coupled, offset) in [(true, 1e-12), (false, 1e-12), (true, 0.0), (false, 0.0)] {
        let mut problem = Problem::new();
        let yz = problem.add_variable(Vector([offset, -offset]));
        let target = Vector([1.0, 1.0]);
        problem.add_factor(Pin(yz, target).into_factor());
        problem.add_constraint(Difference(yz, 1.0, 0.0));
        if coupled {
            problem.add_factor(Difference(yz, 5e6, 0.0).into_factor());
        } else {
            let x = problem.add_variable(Vector([offset]));
            problem.add_factor(Affine(x, 1e7, 0.0).into_factor());
        }

        let mut solver = AugmentedLagrangian::default();
        let summary = solver.solve(&mut problem);
        assert!(summary.converged(), "{summary:?}");
        let error = (problem[yz] - target).max_abs();
        assert!(error <= solver.inner.options.gradient_tolerance, "{error:e}, {summary:?}");
    }
}

#[test]
fn a_rejected_step_after_progress_cannot_hide_an_unresolved_tangent() {
    // At this scale the unit tangential curvature is lost in H. The first
    // step closes the gap, then even a full LM trial rounds to the same cost.
    let mut problem = Problem::new();
    let yz = problem.add_variable(Vector([1e-16, -1e-16]));
    let target = Vector([1.0, 1.0]);
    problem.add_factor(Pin(yz, target).into_factor());
    problem.add_factor(Difference(yz, 2.0_f64.powi(33), 0.0).into_factor());
    problem.add_constraint(Difference(yz, 1.0, 0.0));
    let mut solver = AugmentedLagrangian::default();
    solver.inner.options.step_tolerance = 0.0;
    let summary = solver.solve(&mut problem);
    assert_eq!(summary.termination(), AlmTermination::InnerFailure, "{summary:?}");
    assert!(summary.inner().successful_steps() > 0);
}

#[test]
fn nonzero_residuals_can_be_optimal_with_a_free_translation() {
    fn check<S: Scalar>(a: S) {
        let mut problem = Problem::new();
        let yz = problem.add_variable(Vector([S::ZERO, S::ZERO]));
        for target in [S::ZERO, S::TWO] {
            problem.add_factor(Difference(yz, a, target).into_factor());
        }
        let summary = LevenbergMarquardt::default().solve(&mut problem);
        assert!(summary.converged(), "{summary:?}");
        // At a(y − z) = 1, the two unit residuals contribute ½ each.
        // Allow rounding the difference, both squares and their sum.
        assert!((summary.final_cost() - S::ONE).abs() <= S::lit(4.0) * S::EPSILON);
    }

    check(8192.0_f32);
    check(2.0_f64.powi(33));
}

#[test]
fn stalled_feasibility_raises_the_penalty_after_updating_the_multiplier() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([0.0_f64]));
    problem.fix(x);
    problem.add_constraint(Pin(x, Vector([1.0])));
    let mut solver = AugmentedLagrangian::default();
    solver.options.max_iterations = 2;
    solver.options.initial_penalty = 2.0;
    solver.options.penalty_growth = 4.0;
    let summary = solver.solve(&mut problem);
    // c = −1 gives λ = −2 and μ = 8 at the start of the second solve.
    assert_eq!(summary.inner().initial_cost(), 4.0 * (1.0_f64 + 2.0 / 8.0).powi(2));
}

#[test]
#[should_panic(expected = "penalty_growth")]
fn penalty_growth_must_increase_the_penalty() {
    let mut solver = AugmentedLagrangian::<f64>::default();
    solver.options.penalty_growth = 1.0;
    let _ = solver.solve(&mut Problem::new());
}

#[test]
fn a_scalar_pin_converges_within_five_multiplier_iterations() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([1.0_f64]));
    problem.add_factor(Pin(x, Vector([1.0])).into_factor());
    problem.add_constraint(Affine(x, 64.0, 0.0));
    let summary = AugmentedLagrangian::default().solve(&mut problem);
    // With μ = 10 the exact residual contracts by 1/(1 + 10 · 64²)
    // per step. Three suffice in exact arithmetic, with two for LM rounding.
    assert!(summary.converged() && summary.iterations() <= 5, "{summary:?}");
    assert!(summary.violation() <= AlmOptions::default().constraint_tolerance);
}

#[test]
fn a_scalar_pin_uses_the_signed_analytic_multiplier() {
    for target in [-2.0_f64, 2.0] {
        let mut problem = Problem::new();
        let x = problem.add_variable(Vector([target]));
        problem.add_factor(Pin(x, Vector([target])).into_factor());
        problem.add_constraint(Pin(x, Vector([0.0])));
        let mut solver = AugmentedLagrangian::default();
        // μ = 3 gives exact dyadic Gauss–Newton steps, xₖ = target/4ᵏ.
        solver.options.initial_penalty = 3.0;
        solver.options.reduction_ratio = 0.5;
        solver.options.max_iterations = 4;
        solver.inner.options.initial_lambda = 0.0;
        let summary = solver.solve(&mut problem);
        assert_eq!(summary.termination(), AlmTermination::MaxIterations);
        assert!(summary.inner().converged());
        // The fourth inner optimum satisfies (1 + μ)x₄ = target − λ₃.
        // Compare the multiplier actually used with the geometric sum.
        let multiplier = target - 4.0 * problem[x][0];
        let expected = target * (1.0 - 1.0 / 64.0);
        assert_eq!(multiplier, expected);
        // Independently check the same shift in the augmented objective.
        let shifted = problem[x][0] + expected / 3.0;
        assert_eq!(summary.inner().final_cost(), summary.final_cost() + 1.5 * shifted.squared());
    }
}
