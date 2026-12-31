//! Equality-constrained least squares on manifolds.

use liebe::{Scalar, Vector};

use crate::factor::{Factor, Jacobians, Keys};
use crate::linear::{DenseLdlt, LinearSolver};
use crate::lm::{LevenbergMarquardt, LmSummary, LmTermination};
use crate::{Problem, Values};

/// A hard equality `c(x) = 0` with Jacobian blocks in the local tangent coordinates.
///
/// Use [`Problem::add_constraint`] to impose the equality and [`AugmentedLagrangian`]
/// to solve. Each residual component gets its own Lagrange multiplier.
pub trait Constraint<S: Scalar, const R: usize>: 'static {
    /// The constrained variables, each listed once.
    fn keys(&self) -> impl Keys;

    /// `c(x)`, with zero denoting feasibility.
    fn residual(&self, x: &Values<S>) -> Vector<S, R>;

    /// `∂c(x ⊞ δ)/∂δ` at `δ = 0`, one block per variable.
    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, R>);

    /// Exposes the same residual as a soft factor, e.g. for [`crate::check::max_jacobian_error`].
    fn into_factor(self) -> impl Factor<S, R>
    where
        Self: Sized,
    {
        Equality(self)
    }
}

struct Equality<C>(C);

impl<S: Scalar, C: Constraint<S, R>, const R: usize> Factor<S, R> for Equality<C> {
    fn keys(&self) -> impl Keys {
        self.0.keys()
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, R> {
        self.0.residual(x)
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, R>) {
        self.0.jacobians(x, j);
    }
}

/// Outer-loop controls for [`AugmentedLagrangian`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlmOptions<S> {
    /// Maximum number of inner solves, at least one.
    pub max_iterations: usize,
    /// Feasibility threshold on `‖c(x)‖∞`, positive and finite.
    pub constraint_tolerance: S,
    /// Positive finite floor for `μ`. Multiplied by the ratio of objective to
    /// constraint curvature when that ratio exceeds one at the starting point
    /// and the resulting penalty is representable.
    pub initial_penalty: S,
    /// Fraction in `(0, 1)`. Increase `μ` when violation exceeds this fraction of its previous value.
    pub reduction_ratio: S,
    /// Factor multiplying `μ` when feasibility stalls, finite and greater than one.
    pub penalty_growth: S,
}

impl<S: Scalar> Default for AlmOptions<S> {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            constraint_tolerance: S::lit(1e-11).max(S::lit(64.0) * S::EPSILON),
            initial_penalty: S::lit(10.0),
            reduction_ratio: S::lit(0.25),
            penalty_growth: S::lit(10.0),
        }
    }
}

/// Why the augmented Lagrangian stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlmTermination {
    /// The constraints meet the tolerance and the inner solve converged.
    Converged,
    /// The outer iteration budget was exhausted before feasibility.
    MaxIterations,
    /// The inner solve stopped without converging. See [`AlmSummary::inner`].
    InnerFailure,
    /// A cost, gradient, constraint, multiplier or penalty became non-finite.
    NonFinite,
}

impl<S: Scalar> AlmOptions<S> {
    fn termination(
        &self,
        inner: &LmSummary<S>,
        violation: S,
        iterations: usize,
    ) -> Option<AlmTermination> {
        if !violation.is_finite() || inner.termination() == LmTermination::NonFinite {
            Some(AlmTermination::NonFinite)
        } else if !inner.converged() {
            Some(AlmTermination::InnerFailure)
        } else if violation <= self.constraint_tolerance {
            Some(AlmTermination::Converged)
        } else if iterations == self.max_iterations {
            Some(AlmTermination::MaxIterations)
        } else {
            None
        }
    }
}

/// Shifted penalty `μ ‖c + λ/μ‖² / 2` for one inner solve.
pub(crate) struct Penalty<S> {
    pub(crate) multipliers: Vec<S>,
    pub(crate) mu: S,
    // A new subproblem can start at round-off accuracy after earlier accepted steps.
    pub(crate) prior_steps: usize,
}

impl<S: Scalar> Penalty<S> {
    pub(crate) const NONE: Self = Self { multipliers: Vec::new(), mu: S::ONE, prior_steps: 0 };

    /// `λ ← λ + μ c` with the *current* penalty, before increasing it for the next solve.
    fn update(&mut self, residuals: &[S], growth: S) -> bool {
        for (multiplier, &c) in self.multipliers.iter_mut().zip(residuals) {
            *multiplier = self.mu.mul_add(c, *multiplier);
        }
        self.mu *= growth;
        self.mu.is_finite() && self.multipliers.iter().all(|x| x.is_finite())
    }
}

/// The original objective, feasibility and last inner solve at the returned point.
///
/// Convergence requires both feasibility and a converged inner solve.
///
/// ```compile_fail,E0616
/// use liebe_solve::{AlmSummary, AlmTermination};
///
/// fn force_convergence(summary: &mut AlmSummary<f64>) {
///     summary.termination = AlmTermination::Converged;
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_solve::{AlmSummary, LmSummary};
///
/// fn replace_inner(summary: &mut AlmSummary<f64>, other: LmSummary<f64>) {
///     summary.inner = other;
/// }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlmSummary<S> {
    initial_cost: S,
    final_cost: S,
    violation: S,
    iterations: usize,
    inner: LmSummary<S>,
    termination: AlmTermination,
}

impl<S: Copy> AlmSummary<S> {
    /// Original objective before the first inner solve.
    pub const fn initial_cost(&self) -> S {
        self.initial_cost
    }

    /// Original objective at the returned values, excluding the penalty.
    pub const fn final_cost(&self) -> S {
        self.final_cost
    }

    /// Largest absolute constraint component `‖c(x)‖∞` at the returned values.
    pub const fn violation(&self) -> S {
        self.violation
    }

    /// Last inner solve. Its costs include the shifted quadratic penalty.
    pub const fn inner(&self) -> LmSummary<S> {
        self.inner
    }
}

impl<S> AlmSummary<S> {
    /// Number of inner solves.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Why the outer iteration stopped.
    pub const fn termination(&self) -> AlmTermination {
        self.termination
    }

    /// Whether both feasibility and inner convergence hold.
    pub const fn converged(&self) -> bool {
        matches!(self.termination, AlmTermination::Converged)
    }
}

/// `min F(x)` subject to `c(x) = 0` by the method of multipliers.
///
/// Each inner solve minimizes `F(x) + μ/2 ‖c(x) + λ/μ‖²`. Completing the square
/// adds only the constant `‖λ‖²/(2μ)` to the augmented Lagrangian. The shift
/// leaves the constraint Jacobians and the sparse block pattern unchanged.
///
/// At the initial point the penalty is `initial_penalty · max(1, tr(JᵀWJ) / tr(CᵀC))`.
/// Here `J` and `C` are the objective and equality Jacobians on free variables,
/// and `W` contains the robust loss weights. Use the floor directly when `C = 0`
/// or the scaled penalty would overflow. Non-finite Jacobians still fail the solve.
/// The feasibility threshold always applies to the original constraint units.
///
/// With only hard equalities, the first inner solve minimizes the norm of
/// their unshifted residuals. It checks feasibility directly before using
/// step or gradient tolerances, since near a singularity the gradient can
/// be tiny while the residuals are still significant.
///
/// A small violation measures feasibility. Accuracy along the feasible set also
/// depends on the inner solve. For shallow objectives the default LM budget may
/// give [`AlmTermination::InnerFailure`]. Increase `inner.options.max_iterations`
/// or tighten `inner.options.cost_tolerance` if the objective needs more accuracy.
///
/// ```
/// use liebe::{Matrix, Vector};
/// use liebe_solve::{AugmentedLagrangian, Constraint, Jacobians, Keys, Problem, Values, VarId};
///
/// struct Pin(VarId<Vector<f64, 1>>);
/// impl Constraint<f64, 1> for Pin {
///     fn keys(&self) -> impl Keys { self.0 }
///     fn residual(&self, x: &Values<f64>) -> Vector<f64, 1> { x[self.0] - Vector([2.0]) }
///     fn jacobians(&self, _: &Values<f64>, j: &mut Jacobians<f64, 1>) {
///         j.set(self.0, Matrix([[1.0]]));
///     }
/// }
///
/// let mut problem = Problem::new();
/// let x = problem.add_variable(Vector([0.0]));
/// problem.add_constraint(Pin(x));
/// let summary = AugmentedLagrangian::default().solve(&mut problem);
/// assert!(summary.converged());
/// assert!((problem[x][0] - 2.0).abs() < 1e-10);
/// ```
#[derive(Clone, Debug)]
pub struct AugmentedLagrangian<S, L = DenseLdlt<S>> {
    /// Inner solver with its own stopping criteria and choice of linear backend.
    pub inner: LevenbergMarquardt<S, L>,
    /// Feasibility and penalty controls.
    pub options: AlmOptions<S>,
}

impl<S: Scalar> Default for AugmentedLagrangian<S> {
    fn default() -> Self {
        Self { inner: LevenbergMarquardt::default(), options: AlmOptions::default() }
    }
}

impl<S: Scalar, L: LinearSolver<S>> AugmentedLagrangian<S, L> {
    /// Solves from the current variables with zero initial multipliers.
    ///
    /// # Panics
    /// If the outer iteration budget is zero, the penalty or tolerance is not
    /// positive and finite, the reduction ratio lies outside `(0, 1)`, or
    /// the penalty growth is non-finite or at most one.
    pub fn solve(&mut self, problem: &mut Problem<S>) -> AlmSummary<S> {
        let o = self.options;
        assert!(o.max_iterations > 0, "at least one inner solve is required");
        assert!(o.constraint_tolerance > S::ZERO && o.constraint_tolerance.is_finite());
        assert!(o.initial_penalty > S::ZERO && o.initial_penalty.is_finite());
        assert!(o.reduction_ratio > S::ZERO && o.reduction_ratio < S::ONE);
        assert!(o.penalty_growth > S::ONE && o.penalty_growth.is_finite());

        let (initial_cost, mu) = problem.initial_cost_and_penalty(o.initial_penalty);
        let mut penalty =
            Penalty { multipliers: vec![S::ZERO; problem.constraint_dim()], mu, prior_steps: 0 };
        let mut c = vec![S::ZERO; problem.constraint_dim()];
        let mut previous = violation(problem, &mut c);
        let mut iterations = 0;
        // Only the first pure feasibility solve has residuals exactly c(x).
        let pure =
            problem.constraint_dim() > 0 && problem.constraint_dim() == problem.residual_dim();
        let mut feasibility = pure.then_some(o.constraint_tolerance);
        let (inner, violation, termination) = loop {
            iterations += 1;
            let inner = self.inner.solve_augmented(problem, &penalty, feasibility.take());
            let violation = violation(problem, &mut c);
            if let Some(reason) = o.termination(&inner, violation, iterations) {
                break (inner, violation, reason);
            }

            let growth =
                if violation > o.reduction_ratio * previous { o.penalty_growth } else { S::ONE };
            if !penalty.update(&c, growth) {
                break (inner, violation, AlmTermination::NonFinite);
            }
            penalty.prior_steps += inner.successful_steps();
            previous = violation;
        };
        AlmSummary {
            initial_cost,
            final_cost: problem.cost(),
            violation,
            iterations,
            inner,
            termination,
        }
    }
}

fn violation<S: Scalar>(problem: &Problem<S>, c: &mut [S]) -> S {
    problem.constraints(problem.values(), c);
    liebe::linalg::max_abs(c.iter().copied())
}
