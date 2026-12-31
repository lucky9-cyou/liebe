//! The IK problem builder and its solution.

use core::cmp::Ordering;
use std::sync::Arc;
use std::vec::Vec;

use liebe::kinematics::proximity::DistanceQuery;
use liebe::kinematics::{Chain, JointId, Tree, task};
use liebe::{LieGroup, Line, Plane, Scalar, Se3, So3, Vec3, Vector};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::chart::Chart;
use super::factors::{
    Branch, Model, OrientationFactor, PoseFactor, PositionFactor, PriorFactor, RelativeFactor,
    SeparationFactor, TaskFactor,
};
use super::goal::{Anchor, Goal, GoalResidual, Target};
use crate::problem::Term;
use crate::{
    AlmSummary, AugmentedLagrangian, LevenbergMarquardt, LinearSolver, LmOptions, LmSummary, Loss,
    Problem,
};

/// Inverse kinematics as manifold least squares on a [`Tree`] (or a [`Chain`]).
///
/// Build it once from goals, then [`solve`](Self::solve) from any start; it is cheap to
/// re-solve, e.g. for random restarts.
///
/// ```
/// use liebe::{Se3, So3, Vec3, Vector};
/// use liebe_solve::ik::IkProblem;
/// use liebe_solve::LmOptions;
/// use liebe::kinematics::{Chain, Screw};
///
/// let z = Vec3::new(0.0, 0.0, 1.0);
/// let arm = Chain::new(
///     [Screw::revolute(z, Vec3::zeros()), Screw::revolute(z, Vec3::new(1.0, 0.0, 0.0))],
///     Se3::new(So3::IDENTITY, Vec3::new(2.0, 0.0, 0.0)),
/// )
/// .with_limits(Vector([-3.0, 0.0]), Vector([3.0, 3.0])); // the elbow bends one way only
///
/// let tip = arm.end_effector();
/// let solution = IkProblem::from(&arm)
///     .position(tip, Vec3::new(1.0, 1.0, 0.0), 1.0)
///     .solve(&[0.0, 0.5], &LmOptions::default());
///
/// assert!(solution.summary.converged());
/// assert!(solution.errors[0].translation.unwrap() < 1e-9);
/// assert!(solution.q[1] >= 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct IkProblem<S: Scalar> {
    tree: Tree<S>,
    lower: Vec<S>,
    upper: Vec<S>,
    goals: Vec<Goal<S>>,
    prior: Option<(Vec<S>, S)>,
}

/// The joint values an [`IkProblem`] found, with the solver summary and per-goal errors.
#[derive(Clone, Debug, PartialEq)]
pub struct IkSolution<S: Scalar, Report = LmSummary<S>> {
    /// Joint values, always inside the limits.
    pub q: Vec<S>,
    /// The solver summary, [`LmSummary`] or [`AlmSummary`] for a constrained solve.
    pub summary: Report,
    /// The error of every goal, in the order they were added.
    pub errors: Vec<GoalResidual<S>>,
}

impl<S: Scalar> IkProblem<S> {
    /// A problem on `tree` with the tree's joint limits and no goals or prior.
    pub fn new(tree: &Tree<S>) -> Self {
        let (lower, upper) = tree.joints().map(|j| tree.limits(j)).unzip();
        Self { tree: tree.clone(), lower, upper, goals: Vec::new(), prior: None }
    }

    /// Limits `lower ≤ q ≤ upper` on one joint; an infinite bound means none.
    ///
    /// # Panics
    /// If the index is outside this tree, `lower > upper`, or a bound is NaN.
    #[must_use]
    pub fn limit(mut self, joint: JointId, lower: S, upper: S) -> Self {
        assert!(lower <= upper, "empty or NaN joint range");
        self.lower[joint.index()] = lower;
        self.upper[joint.index()] = upper;
        self
    }

    /// Adds a goal.
    ///
    /// # Panics
    /// If the goal names a link the tree does not have.
    #[must_use]
    pub fn goal(mut self, goal: Goal<S>) -> Self {
        assert!(goal.target.links().all(|link| link.index() < self.tree.len()), "unknown link");
        self.goals.push(goal);
        self
    }

    /// Adds `goal` as a hard equality for [`solve_constrained`](Self::solve_constrained).
    ///
    /// Weights scale the residual components checked against the feasibility threshold.
    /// For a rigid grasp, fix the transform between the hands with [`Goal::relative`]
    /// and direct one hand to the desired object pose with a soft pose goal.
    ///
    /// # Panics
    /// If the goal names an unknown link, uses a robust loss or has a weight
    /// that is non-positive or non-finite.
    #[must_use]
    pub fn constraint(self, mut goal: Goal<S>) -> Self {
        assert_eq!(goal.term, Term::Objective(Loss::Squared), "a constraint has no robust loss");
        for w in [goal.translation_weight, goal.rotation_weight] {
            assert!(w > S::ZERO && w.is_finite(), "constraint weights must be positive and finite");
        }
        goal.term = Term::Equality;
        self.goal(goal)
    }

    /// Bring `link` to `pose`, weighting translation and rotation alike.
    ///
    /// # Panics
    /// If `link` is absent from the tree.
    #[must_use]
    pub fn pose(self, link: JointId, pose: Se3<S>, weight: S) -> Self {
        self.goal(Goal::pose(link, pose).weight(weight))
    }

    /// Bring the origin of `link` to `position`.
    ///
    /// # Panics
    /// If `link` is absent from the tree.
    #[must_use]
    pub fn position(self, link: JointId, position: Vec3<S>, weight: S) -> Self {
        self.goal(Goal::position(link, position).weight(weight))
    }

    /// Turn `link` to `orientation`.
    ///
    /// # Panics
    /// If `link` is absent from the tree.
    #[must_use]
    pub fn orientation(self, link: JointId, orientation: So3<S>, weight: S) -> Self {
        self.goal(Goal::orientation(link, orientation).weight(weight))
    }

    /// Place the origin at `point` and align the local `+z` direction with `axis`.
    ///
    /// # Panics
    /// If `link` is outside this tree.
    #[must_use]
    pub fn axis(self, link: JointId, point: Vec3<S>, axis: Vec3<S>, weight: S) -> Self {
        self.goal(Goal::axis(link, point, axis).weight(weight))
    }

    /// Aim the local `axis` from the link origin at a world point.
    ///
    /// # Panics
    /// If `link` is outside this tree.
    #[must_use]
    pub fn look_at(self, link: JointId, axis: Vec3<S>, target: Vec3<S>, weight: S) -> Self {
        self.goal(Goal::look_at(link, axis, target).weight(weight))
    }

    /// Put a link-local point on a world line.
    ///
    /// # Panics
    /// If `link` is outside this tree.
    #[must_use]
    pub fn on_line(self, link: JointId, local: Vec3<S>, line: Line<S>, weight: S) -> Self {
        self.goal(Goal::on_line(link, local, line).weight(weight))
    }

    /// Put a link-local point on a world plane.
    ///
    /// # Panics
    /// If `link` is outside this tree.
    #[must_use]
    pub fn on_plane(self, link: JointId, local: Vec3<S>, plane: Plane<S>, weight: S) -> Self {
        self.goal(Goal::on_plane(link, local, plane).weight(weight))
    }

    /// Keep the pose of `link_b` in `link_a` at `a_from_b`.
    ///
    /// # Panics
    /// If either link is outside this tree.
    #[must_use]
    pub fn relative(self, link_a: JointId, link_b: JointId, a_from_b: Se3<S>, weight: S) -> Self {
        self.goal(Goal::relative(link_a, link_b, a_from_b).weight(weight))
    }

    /// Keep the shapes of `query` on `a` and `b` at least `margin` apart; see
    /// [`Goal::separation`].
    ///
    /// # Panics
    /// If both anchors are the world, a link is absent, or `margin` is non-finite.
    #[must_use]
    pub fn separation(
        self,
        a: impl Into<Anchor>,
        b: impl Into<Anchor>,
        query: impl DistanceQuery<S> + Send + Sync + 'static,
        margin: S,
    ) -> Self {
        self.goal(Goal::separation(a, b, query, margin))
    }

    /// Pull every joint towards `rest` with residual `w (q − q̄)`: it resolves redundancy
    /// and keeps unreachable goals from driving joints anywhere.
    ///
    /// A small `w` biases the goals only by `O(w²)`, but progress along the redundant
    /// directions is then slow, since Levenberg–Marquardt sees their curvature `w²` next to
    /// the goals' much larger one; allow a few hundred iterations for weights around `1e-5`.
    ///
    /// # Panics
    /// If `rest` does not contain one value per joint.
    #[must_use]
    pub fn prior(mut self, rest: &[S], weight: S) -> Self {
        assert_eq!(rest.len(), self.tree.len(), "one rest value per joint");
        self.prior = Some((rest.into(), weight));
        self
    }

    /// Minimizes the weighted goal residuals from `q0`, which is moved inside the limits.
    ///
    /// Joints that no goal or prior depends on keep their start value. Uses the dense linear
    /// solver, which suits the small systems of a single arm or hand; see
    /// [`solve_with`](Self::solve_with) to choose another.
    ///
    /// # Panics
    /// If `q0` has the wrong length, a robust loss is invalid or the problem contains
    /// a hard constraint. Use [`solve_constrained`](Self::solve_constrained) in that case.
    pub fn solve(&self, q0: &[S], options: &LmOptions<S>) -> IkSolution<S> {
        self.solve_with(q0, &mut LevenbergMarquardt::new(*options))
    }

    /// [`solve`](Self::solve) with a caller-configured solver, e.g. a sparse backend for large
    /// kinematic trees. The solver's linear-algebra state is reused across calls.
    ///
    /// # Panics
    /// If `q0` has the wrong length, a robust loss is invalid or the problem contains
    /// a hard constraint. Use [`solve_constrained`](Self::solve_constrained) in that case.
    pub fn solve_with<L: LinearSolver<S>>(
        &self,
        q0: &[S],
        lm: &mut LevenbergMarquardt<S, L>,
    ) -> IkSolution<S> {
        self.optimize(q0, |problem| lm.solve(problem))
    }

    /// Minimizes the soft goals subject to [`constraint`](Self::constraint) equalities.
    ///
    /// The per-goal errors include constraints in their insertion order. Check
    /// [`AlmSummary::converged`] before using the result as a feasible configuration.
    ///
    /// # Panics
    /// If `q0` has the wrong length, a robust loss is invalid or the outer options
    /// violate [`AugmentedLagrangian::solve`]'s preconditions.
    pub fn solve_constrained<L: LinearSolver<S>>(
        &self,
        q0: &[S],
        solver: &mut AugmentedLagrangian<S, L>,
    ) -> IkSolution<S, AlmSummary<S>> {
        self.optimize(q0, |problem| solver.solve(problem))
    }

    fn optimize<Report>(
        &self,
        q0: &[S],
        solve: impl FnOnce(&mut Problem<S>) -> Report,
    ) -> IkSolution<S, Report> {
        assert_eq!(q0.len(), self.tree.len(), "one start value per joint");
        let charts: Vec<_> =
            self.lower.iter().zip(&self.upper).map(|(&a, &b)| Chart::new(a, b)).collect();

        let mut problem = Problem::new();
        let variables: Vec<_> = charts
            .iter()
            .zip(q0)
            .map(|(chart, &q)| problem.add_variable(Vector([chart.coordinate(q)])))
            .collect();
        let mut moved = std::vec![self.prior.is_some(); self.tree.len()];
        for link in self.goals.iter().flat_map(|g| g.target.links()) {
            self.tree.path(link).into_iter().for_each(|j| moved[j.index()] = true);
        }
        for ((variable, chart), moved) in variables.iter().zip(&charts).zip(&moved) {
            if !moved || chart.is_fixed() {
                problem.fix(*variable);
            }
        }

        let model = Arc::new(Model {
            tree: self.tree.clone(),
            charts: charts.into(),
            variables: variables.into(),
        });
        for goal in &self.goals {
            add_goal(&mut problem, &model, goal);
        }
        if let Some((rest, weight)) = &self.prior {
            for (joint, &rest) in self.tree.joints().zip(rest) {
                let prior = PriorFactor { model: model.clone(), joint, rest, weight: *weight };
                problem.add_factor(prior);
            }
        }

        let summary = solve(&mut problem);
        let x = problem.values();
        let q = (0..self.tree.len()).map(|j| model.charts[j].joint(x[model.variables[j]][0]));
        let q: Vec<S> = q.collect();
        let poses = self.tree.forward(&q);
        let errors = self.goals.iter().map(|g| g.target.error(&poses)).collect();
        IkSolution { q, summary, errors }
    }
}

impl<S: Scalar> IkProblem<S> {
    /// Solves from every start and keeps the solution of lowest cost.
    ///
    /// Joint limits split configuration space into basins, and a local solver from a single
    /// start stays in its own; a handful of starts (random, or previous solutions) finds the
    /// basin that reaches the goals.
    ///
    /// The default `rayon` feature collects the starts and solves them in parallel. Without
    /// it the solves run in sequence. A numeric cost always beats NaN. Ties, including an
    /// all-NaN result, go to the earliest input in either mode.
    ///
    /// # Panics
    /// If `starts` is empty or any start violates the requirements of [`solve`](Self::solve).
    pub fn solve_multistart<Q: AsRef<[S]> + Send>(
        &self,
        starts: impl IntoIterator<Item = Q>,
        options: &LmOptions<S>,
    ) -> IkSolution<S> {
        let starts = starts.into_iter();
        #[cfg(feature = "rayon")]
        let starts = starts.collect::<Vec<_>>().into_par_iter();

        // Rayon may combine partial minima in any order. Rank by input index on ties.
        starts
            .enumerate()
            .map(|(i, q0)| (i, self.solve(q0.as_ref(), options)))
            .min_by(|(i, a), (j, b)| {
                compare_cost(a.summary.final_cost, b.summary.final_cost).then(i.cmp(j))
            })
            .expect("at least one start")
            .1
    }
}

fn add_goal<S: Scalar>(problem: &mut Problem<S>, model: &Arc<Model<S>>, goal: &Goal<S>) {
    let branch = |link| Branch::new(model.clone(), link);
    let (wt, wr) = (goal.translation_weight, goal.rotation_weight);
    match goal.target.clone() {
        Target::Pose(link, pose) => problem.add_term(
            PoseFactor {
                branch: branch(link),
                target_inverse: pose.inverse(),
                weight: Vector([wt, wt, wt, wr, wr, wr]),
            },
            goal.term,
        ),
        Target::Position(link, target) => {
            problem.add_term(PositionFactor { branch: branch(link), target, weight: wt }, goal.term)
        }
        Target::Orientation(link, r) => problem.add_term(
            OrientationFactor { branch: branch(link), target_inverse: r.inverse(), weight: wr },
            goal.term,
        ),
        Target::Axis { link, local, point, axis } => problem.add_term(
            TaskFactor {
                branch: branch(link),
                weight: Vector([wt, wt, wt, wr, wr]),
                task: move |pose: &Se3<S>| task::axis_with(pose, local, point, axis),
            },
            goal.term,
        ),
        Target::LookAt { link, local, target } => problem.add_term(
            TaskFactor {
                branch: branch(link),
                weight: Vector([wr; 2]),
                task: move |pose: &Se3<S>| task::look_at(pose, local, target),
            },
            goal.term,
        ),
        Target::OnLine(link, local, line) => problem.add_term(
            TaskFactor {
                branch: branch(link),
                weight: Vector([wt; 2]),
                task: move |pose: &Se3<S>| task::on_line(pose, local, line),
            },
            goal.term,
        ),
        Target::OnPlane(link, local, plane) => problem.add_term(
            TaskFactor {
                branch: branch(link),
                weight: Vector([wt]),
                task: move |pose: &Se3<S>| task::on_plane(pose, local, plane),
            },
            goal.term,
        ),
        Target::Relative { a, b, a_from_b } => problem.add_term(
            RelativeFactor {
                a: branch(a),
                b: branch(b),
                a_from_b,
                weight: Vector([wt, wt, wt, wr, wr, wr]),
            },
            goal.term,
        ),
        Target::Join(a, b, connection) => connection.add(problem, branch(a), branch(b)),
        Target::Separation { a, b, query, margin } => problem.add_term(
            SeparationFactor {
                a: Branch::of(model.clone(), a),
                b: Branch::of(model.clone(), b),
                query,
                margin,
                weight: wt,
            },
            goal.term,
        ),
    }
}

impl<S: Scalar> From<&Tree<S>> for IkProblem<S> {
    /// A problem with the tree's joint limits, ready for goals.
    fn from(tree: &Tree<S>) -> Self {
        Self::new(tree)
    }
}

impl<S: Scalar, const N: usize> From<&Chain<S, N>> for IkProblem<S> {
    /// The chain as a single-branch tree with its joint limits; goals for the end effector
    /// use [`Chain::end_effector`].
    fn from(chain: &Chain<S, N>) -> Self {
        Self::new(&chain.to_tree())
    }
}

impl<S: Scalar, Report> IkSolution<S, Report> {
    /// The joint values as a fixed-size vector, for a [`Chain`] with `N` joints.
    ///
    /// # Panics
    /// If `N` differs from the number of joints.
    pub fn joints<const N: usize>(&self) -> Vector<S, N> {
        assert_eq!(self.q.len(), N, "joint count mismatch");
        Vector::from_fn(|i| self.q[i])
    }

    /// The largest translation and rotation errors over all goals; NaN if any error is NaN.
    pub fn worst_error(&self) -> (S, S) {
        self.errors.iter().fold((S::ZERO, S::ZERO), |(t, r), e| {
            (worse(t, e.translation.unwrap_or(S::ZERO)), worse(r, e.rotation.unwrap_or(S::ZERO)))
        })
    }
}

/// Numeric costs in ascending order followed by all NaNs.
fn compare_cost<S: Scalar>(a: S, b: S) -> Ordering {
    match a.partial_cmp(&b) {
        Some(order) => order,
        None => a.is_nan().cmp(&b.is_nan()),
    }
}

/// The larger error, propagating NaN instead of ignoring it like `max` does.
fn worse<S: Scalar>(a: S, b: S) -> S {
    if a.is_nan() || b.is_nan() { S::lit(f64::NAN) } else { a.max(b) }
}
