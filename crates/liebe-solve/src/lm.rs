//! Levenberg–Marquardt on manifolds (§6.1).
//!
//! Each iteration solves `(H + λD) δ = b` with `b = −∇F` and Marquardt scaling
//! `D = clamp(diag H)`, tries `x ⊞ δ`, and accepts it when the gain ratio
//! `ϱ = (F(x) − F(x ⊞ δ)) / (L(0) − L(δ))` is positive. The damping follows
//! Nielsen: on success `λ ← λ · max(⅓, 1 − (2ϱ − 1)³)`, `ν ← 2`; on failure
//! `λ ← λν`, `ν ← 2ν`. A rejected step costs nothing to undo: the trial point
//! lives in a second buffer and is only swapped in on acceptance.
//!
//! The structure of `H` is fixed for the whole solve: the linear solver
//! allocates it once from the block pattern of the factor graph (and runs any
//! symbolic analysis then), and every iteration only refills its values.

use liebe::Scalar;
use liebe::linalg::max_abs;

use crate::alm::Penalty;
use crate::linear::{DenseLdlt, LinearSolver, NormalMatrix};
use crate::problem::Problem;

/// Stopping criteria and initial damping.
///
/// If the model gradient `‖Hδ − b‖∞` exceeds the gradient tolerance, the
/// step and relative cost tests must also hold for the undamped model.
/// If that factorization fails, LM retries with a shift at the numerical
/// rank threshold and checks the model gradient again. These extra
/// factorizations leave the accepted point unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct LmOptions<S> {
    /// Maximum number of iterations (accepted or rejected steps).
    pub max_iterations: usize,
    /// Stop when `‖∇F‖∞` falls below this.
    pub gradient_tolerance: S,
    /// Stop when an accepted step has `‖δ‖` below this. `δ` lives in the tangent
    /// spaces of the variables, so the tolerance is absolute in those units: a
    /// manifold has no ambient norm `‖x‖` to scale it by, as Ceres does.
    pub step_tolerance: S,
    /// Stop when an accepted step lowers the cost by less than this fraction.
    pub cost_tolerance: S,
    /// Initial `λ`.
    pub initial_lambda: S,
}

/// Tolerances depend on the precision: the `f64` values are far below what
/// `f32` rounding allows (its ε is 1.2e-7), so an `f32` solve could never meet them.
impl<S: Scalar> Default for LmOptions<S> {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            gradient_tolerance: by_precision(1e-10, 1e-5),
            step_tolerance: by_precision(1e-10, 1e-5),
            cost_tolerance: by_precision(1e-12, 1e-6),
            initial_lambda: S::lit(1e-4),
        }
    }
}

/// Why the solver stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmTermination {
    /// `‖∇F‖∞` is below the gradient tolerance.
    GradientTolerance,
    /// An accepted step is below the step tolerance.
    StepTolerance,
    /// The relative cost decrease is below the cost tolerance, or an
    /// equality-only problem has met its residual tolerance.
    CostTolerance,
    /// The iteration limit was reached.
    MaxIterations,
    /// The damping overflowed without finding an acceptable step.
    NoProgress,
    /// The cost, gradient, normal diagonal or damping is not finite.
    NonFinite,
}

/// Costs, step counts and stopping reason from one Levenberg–Marquardt solve.
///
/// Each accepted step counts as one iteration.
///
/// ```compile_fail,E0616
/// use liebe_solve::LmSummary;
///
/// fn add_unattempted_step(summary: &mut LmSummary<f64>) {
///     summary.successful_steps += 1;
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct LmSummary<S> {
    initial_cost: S,
    final_cost: S,
    iterations: usize,
    successful_steps: usize,
    termination: LmTermination,
}

impl<S: Copy> LmSummary<S> {
    /// Cost before the first step.
    pub const fn initial_cost(&self) -> S {
        self.initial_cost
    }

    /// Cost at the returned values.
    pub const fn final_cost(&self) -> S {
        self.final_cost
    }
}

impl<S> LmSummary<S> {
    /// Number of steps attempted, including rejected steps and failed linear solves.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Number of accepted steps among the [attempts](Self::iterations).
    pub const fn successful_steps(&self) -> usize {
        self.successful_steps
    }

    /// Why the solver stopped.
    pub const fn termination(&self) -> LmTermination {
        self.termination
    }

    /// Whether one of the tolerances was met.
    pub const fn converged(&self) -> bool {
        !matches!(
            self.termination,
            LmTermination::MaxIterations | LmTermination::NoProgress | LmTermination::NonFinite
        )
    }
}

/// Lower bound on the Marquardt scaling `D = diag H`, as in Ceres.
const MIN_DIAGONAL: f64 = 1e-6;

/// Upper bound on `D`, as in Ceres for `f64`. For `f32` it is lowered so that
/// `λ D ≤ max_lambda · max_diagonal = 1e32` stays finite (`f32::MAX ≈ 3.4e38`).
fn max_diagonal<S: Scalar>() -> S {
    by_precision(1e32, 1e16)
}

/// Damping beyond which the step is negligible; bounded like [`max_diagonal`].
fn max_lambda<S: Scalar>() -> S {
    by_precision(1e32, 1e16)
}

/// Nielsen's failure update `λ ← λν`, `ν ← 2ν`. `λ` is floored at `ε` first:
/// starting from `λ = 0` (pure Gauss–Newton) the product would stay `0` forever.
#[inline]
fn raise<S: Scalar>(lambda: S, nu: S) -> (S, S) {
    let base = if lambda < S::EPSILON { S::EPSILON } else { lambda };
    (base * nu, nu * S::TWO)
}

/// `double` for `f64`, `single` for `f32` (the only two `Scalar` types).
#[inline]
fn by_precision<S: Scalar>(double: f64, single: f64) -> S {
    S::lit(if S::EPSILON.to_f64() < 1e-10 { double } else { single })
}

/// The Levenberg–Marquardt solver, generic over its linear solver.
#[derive(Clone, Debug)]
pub struct LevenbergMarquardt<S, L = DenseLdlt<S>> {
    /// Stopping criteria and initial damping.
    pub options: LmOptions<S>,
    solver: L,
}

impl<S: Scalar> Default for LevenbergMarquardt<S> {
    fn default() -> Self {
        Self::new(LmOptions::default())
    }
}

impl<S: Scalar> LevenbergMarquardt<S> {
    /// A solver with the dense `L D Lᵀ` backend.
    pub const fn new(options: LmOptions<S>) -> Self {
        Self { options, solver: DenseLdlt::new() }
    }
}

impl<S: Scalar, L: LinearSolver<S>> LevenbergMarquardt<S, L> {
    /// A solver with a custom linear backend, e.g. [`SparseLdlt`](crate::SparseLdlt).
    pub const fn with_solver(options: LmOptions<S>, solver: L) -> Self {
        Self { options, solver }
    }

    /// The linear backend, e.g. to read its factorization counts.
    pub const fn linear_solver(&self) -> &L {
        &self.solver
    }

    /// Minimizes the cost of `problem`, leaving the best values found in it.
    ///
    /// # Panics
    /// If the problem has hard constraints. Use [`crate::AugmentedLagrangian`] for those.
    pub fn solve(&mut self, problem: &mut Problem<S>) -> LmSummary<S> {
        assert_eq!(problem.constraint_dim(), 0, "equality constraints require AugmentedLagrangian");
        self.solve_augmented(problem, &Penalty::NONE, None)
    }

    pub(crate) fn solve_augmented(
        &mut self,
        problem: &mut Problem<S>,
        penalty: &Penalty<S>,
        feasibility: Option<S>,
    ) -> LmSummary<S> {
        let o = self.options;
        let mut workspace = problem.workspace();
        let n = workspace.layout.dim();

        let mut residuals = vec![S::ZERO; problem.residual_dim()];
        let mut trial_residuals = residuals.clone();
        let mut h = self.solver.allocate(&problem.pattern_for(&workspace.layout));
        let mut b = vec![S::ZERO; n];
        let mut damping = vec![S::ZERO; n];
        let mut delta = vec![S::ZERO; n];
        let mut trial = problem.values.clone();

        let mut cost = problem.evaluate(&problem.values, &mut residuals, penalty);
        // For a tiny rod and a sliding joint, J ∝ 1/ℓ can be representable
        // while JᵀJ is not. A feasible start needs no normal equations.
        let feasible = |c: &[S]| feasibility.is_some_and(|tol| max_abs(c.iter().copied()) <= tol);
        if feasible(&residuals) && o.initial_lambda.is_finite() && cost.is_finite() {
            return LmSummary {
                initial_cost: cost,
                final_cost: cost,
                iterations: 0,
                successful_steps: 0,
                termination: LmTermination::CostTolerance,
            };
        }
        problem.linearize(&residuals, penalty.mu, &mut workspace, &mut h, &mut b);
        let initial_cost = cost;
        let (mut lambda, mut nu) = (o.initial_lambda, S::TWO);
        let (mut iterations, mut successful_steps) = (0, 0);

        let termination = 'iterations: loop {
            let gradient = max_abs(b.iter().copied());
            if !cost.is_finite() || !gradient.is_finite() || !lambda.is_finite() {
                break LmTermination::NonFinite;
            }
            if lambda > max_lambda::<S>() {
                break LmTermination::NoProgress;
            }
            // Jᵀr can vanish even when JᵀJ overflowed. Check the diagonal before
            // either clipping it or taking a zero gradient as convergence.
            for (i, d) in damping.iter_mut().enumerate() {
                let diagonal = h.diagonal(i);
                if !diagonal.is_finite() {
                    break 'iterations LmTermination::NonFinite;
                }
                let scale = if diagonal < S::lit(MIN_DIAGONAL) {
                    S::lit(MIN_DIAGONAL)
                } else if diagonal > max_diagonal() {
                    max_diagonal()
                } else {
                    diagonal
                };
                *d = lambda * scale;
            }
            // Near a toggle, c = O(δ²) but Jᵀc = O(δ³). A small nonzero
            // gradient can leave enough gap to trigger a multiplier update.
            let tolerance = if feasibility.is_some() { S::ZERO } else { o.gradient_tolerance };
            if gradient <= tolerance {
                break LmTermination::GradientTolerance;
            }
            if iterations == o.max_iterations {
                break LmTermination::MaxIterations;
            }
            iterations += 1;

            if self.solver.solve(&h, &damping, &b, &mut delta).is_err() {
                (lambda, nu) = raise(lambda, nu);
                continue;
            }

            trial.retract_all(&problem.values, &delta, workspace.layout.columns());
            let trial_cost = problem.evaluate(&trial, &mut trial_residuals, penalty);
            let predicted = predicted_decrease(&delta, &b, &damping);
            let gain = (cost - trial_cost) / predicted;
            let cost_limit = o.cost_tolerance * cost;
            let accepted = predicted > S::ZERO && gain > S::ZERO;
            let made_progress = successful_steps > 0 || penalty.prior_steps > 0;
            let stop = if accepted {
                core::mem::swap(&mut problem.values, &mut trial);
                core::mem::swap(&mut residuals, &mut trial_residuals);
                let decrease = cost - trial_cost;
                cost = trial_cost;
                successful_steps += 1;
                let ratio = S::TWO * gain - S::ONE;
                let shrink = S::ONE - ratio * ratio.squared();
                let floor = S::ONE / S::lit(3.0);
                lambda *= if shrink < floor { floor } else { shrink };
                nu = S::TWO;
                if feasible(&residuals) {
                    break LmTermination::CostTolerance;
                }
                if feasibility.is_none() && norm(&delta) <= o.step_tolerance {
                    Some(LmTermination::StepTolerance)
                } else if decrease <= cost_limit {
                    Some(LmTermination::CostTolerance)
                } else {
                    None
                }
            } else if made_progress && nu == S::TWO && predicted.abs() <= cost_limit {
                // At the rounding limit the very first rejection can follow
                // progress in a previous subproblem. Later rejections raise λ.
                Some(LmTermination::CostTolerance)
            } else {
                None
            };

            if let Some(reason) = stop
                && self.confirm_stop(reason, cost_limit, &h, &b, &mut damping, &mut delta)
            {
                break reason;
            }
            if accepted {
                problem.linearize(&residuals, penalty.mu, &mut workspace, &mut h, &mut b);
            } else {
                (lambda, nu) = raise(lambda, nu);
            }
        };

        LmSummary { initial_cost, final_cost: cost, iterations, successful_steps, termination }
    }

    /// A stiff constraint can suppress motion even along its tangent. When
    /// `Hδ − b = −λDδ` remains large, check the same tolerance without damping.
    fn confirm_stop(
        &mut self,
        reason: LmTermination,
        cost_limit: S,
        h: &L::Matrix,
        b: &[S],
        damping: &mut [S],
        delta: &mut [S],
    ) -> bool {
        let stationary = |step: &[S], shift: &[S]| {
            max_abs(step.iter().zip(shift).map(|(&x, &d)| d * x)) <= self.options.gradient_tolerance
        };
        if stationary(delta, damping) {
            return true;
        }
        damping.fill(S::ZERO);
        if self.solver.solve(h, damping, b, delta).is_err() {
            // A gauge freedom makes H singular even at a minimum. Use twice
            // the LDLᵀ pivot threshold and verify the model gradient again.
            let shift = S::TWO * S::lit(b.len() as f64) * S::EPSILON;
            for (i, d) in damping.iter_mut().enumerate() {
                *d = shift * h.diagonal(i) + S::MIN_POSITIVE;
            }
            if self.solver.solve(h, damping, b, delta).is_err() || !stationary(delta, damping) {
                return false;
            }
        }
        if reason == LmTermination::StepTolerance {
            norm(delta) <= self.options.step_tolerance
        } else {
            predicted_decrease(delta, b, damping).abs() <= cost_limit
        }
    }
}

/// `L(0) − L(δ) = ½ δᵀ(b + λDδ)` from `(H + λD)δ = b`.
#[inline]
fn predicted_decrease<S: Scalar>(delta: &[S], b: &[S], damping: &[S]) -> S {
    S::HALF
        * delta
            .iter()
            .zip(b)
            .zip(damping)
            .fold(S::ZERO, |acc, ((&x, &bi), &di)| acc + x * (bi + di * x))
}

#[inline]
fn norm<S: Scalar>(v: &[S]) -> S {
    v.iter().fold(S::ZERO, |acc, &x| x.mul_add(x, acc)).sqrt()
}
