//! The IK problem builder and its solution.

use core::cmp::Ordering;
use std::sync::Arc;

use liebe::kinematics::proximity::DistanceQuery;
use liebe::kinematics::{Chain, JointId, Tree, task};
use liebe::{Line, Plane, Scalar, Se3, So3, Vec3, Vector};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::chart::Chart;
use super::factors::{Branch, Model, PriorFactor, SeparationFactor};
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
/// assert!(solution.summary().converged());
/// assert!(solution.residuals()[0].translation().unwrap() < 1e-9);
/// assert!(solution.q()[1] >= 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct IkProblem<S: Scalar> {
    tree: Arc<Tree<S>>,
    charts: Box<[Chart<S>]>,
    goals: Vec<Goal<S>>,
    prior: Option<(Vec<S>, S)>,
}

/// The joint values an [`IkProblem`] found, with the solver summary and per-goal residuals.
///
/// All three describe the same final configuration.
///
/// ```compile_fail,E0616
/// use liebe_solve::ik::IkSolution;
///
/// fn reset_joint(solution: &mut IkSolution<f64>) {
///     solution.q[0] = 0.0;
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_solve::ik::IkSolution;
///
/// fn discard_residuals(solution: &mut IkSolution<f64>) {
///     solution.residuals.clear();
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_solve::{ik::IkSolution, LmSummary};
///
/// fn replace_summary(solution: &mut IkSolution<f64>, other: LmSummary<f64>) {
///     solution.summary = other;
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct IkSolution<S: Scalar, Report = LmSummary<S>> {
    q: Vec<S>,
    summary: Report,
    residuals: Vec<GoalResidual<S>>,
}

impl<S: Scalar> IkProblem<S> {
    /// A snapshot of `tree` with its joint limits and no goals or prior.
    ///
    /// Clones and repeated solves share this snapshot. To reuse an existing
    /// `Arc<Tree<S>>`, pass it to [`IkProblem::from`].
    pub fn new(tree: &Tree<S>) -> Self {
        Self::from(Arc::new(tree.clone()))
    }

    /// Limits `lower ≤ q ≤ upper` on one joint. Use `−∞` for no lower limit and `+∞` for no upper limit.
    ///
    /// # Panics
    /// If the index is outside this tree or the bounds admit no finite coordinate
    /// (see [`liebe::kinematics::valid_joint_limits`]).
    #[must_use]
    pub fn limit(mut self, joint: JointId, lower: S, upper: S) -> Self {
        self.charts[joint.index()] = Chart::new(lower, upper);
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

    /// Aim the local `axis` from the link origin at the world point `target`.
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
    /// The per-goal residuals include constraints in their insertion order. Check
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
        let mut problem = Problem::new();
        let variables: Box<[_]> = self
            .charts
            .iter()
            .zip(q0)
            .map(|(chart, &q)| problem.add_variable(chart.coordinate(q)))
            .collect();
        let mut moved = vec![self.prior.is_some(); self.tree.len()];
        for link in self.goals.iter().flat_map(|g| g.target.links()) {
            self.tree.path(link).into_iter().for_each(|j| moved[j.index()] = true);
        }
        for ((variable, chart), moved) in variables.iter().zip(&self.charts).zip(&moved) {
            if !moved || chart.is_fixed() {
                problem.fix(*variable);
            }
        }

        let model = Arc::new(Model { tree: Arc::clone(&self.tree), variables });
        for goal in &self.goals {
            add_goal(&mut problem, &model, goal);
        }
        if let Some((rest, weight)) = &self.prior {
            for (&variable, &rest) in model.variables.iter().zip(rest) {
                problem.add_factor(PriorFactor { variable, rest, weight: *weight });
            }
        }

        let summary = solve(&mut problem);
        let x = problem.values();
        let q: Vec<_> = model.variables.iter().map(|&id| x[id].q()).collect();
        let poses = self.tree.forward(&q);
        let residuals = self.goals.iter().map(|g| g.target.residual(&poses)).collect();
        IkSolution { q, summary, residuals }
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
                compare_cost(a.summary().final_cost(), b.summary().final_cost()).then(i.cmp(j))
            })
            .expect("at least one start")
            .1
    }
}

fn add_goal<S: Scalar>(problem: &mut Problem<S>, model: &Arc<Model<S>>, goal: &Goal<S>) {
    let branch = |link| Branch::new(Arc::clone(model), link);
    let (wt, wr) = (goal.translation_weight, goal.rotation_weight);
    match &goal.target {
        &Target::Pose { link, pose: target } => problem.add_term(
            branch(link)
                .task(Vector([wt, wt, wt, wr, wr, wr]), move |pose| task::pose(pose, &target)),
            goal.term,
        ),
        &Target::Position { link, position: target } => problem.add_term(
            branch(link).task(Vector([wt; 3]), move |pose| task::position(pose, target)),
            goal.term,
        ),
        &Target::Orientation { link, orientation: target } => problem.add_term(
            branch(link).task(Vector([wr; 3]), move |pose| task::orientation(pose, &target)),
            goal.term,
        ),
        &Target::Axis { link, local, point, axis } => problem.add_term(
            branch(link).task(Vector([wt, wt, wt, wr, wr]), move |pose| {
                task::axis_with(pose, local, point, axis)
            }),
            goal.term,
        ),
        &Target::LookAt { link, local, target } => problem.add_term(
            branch(link).task(Vector([wr; 2]), move |pose| task::look_at(pose, local, target)),
            goal.term,
        ),
        &Target::OnLine { link, local, line } => problem.add_term(
            branch(link).task(Vector([wt; 2]), move |pose| task::on_line(pose, local, line)),
            goal.term,
        ),
        &Target::OnPlane { link, local, plane } => problem.add_term(
            branch(link).task(Vector([wt]), move |pose| task::on_plane(pose, local, plane)),
            goal.term,
        ),
        &Target::Closure { a, b, closure } => {
            closure.add(problem, branch(a), branch(b), (wt, wr), goal.term)
        }
        Target::Separation { a, b, query, margin } => problem.add_term(
            SeparationFactor::new(
                Branch::of(Arc::clone(model), *a),
                Branch::of(Arc::clone(model), *b),
                query.clone(),
                *margin,
                wt,
            ),
            goal.term,
        ),
    }
}

impl<S: Scalar> From<Arc<Tree<S>>> for IkProblem<S> {
    /// A problem on a shared tree, with independent limits and goals.
    fn from(tree: Arc<Tree<S>>) -> Self {
        let charts = tree
            .joints()
            .map(|j| {
                let (lower, upper) = tree.limits(j);
                Chart::new(lower, upper)
            })
            .collect();
        Self { tree, charts, goals: Vec::new(), prior: None }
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
        Self::from(Arc::new(chain.to_tree()))
    }
}

impl<S: Scalar, Report> IkSolution<S, Report> {
    /// Final joint coordinates in tree order, subject to the problem's limits.
    pub const fn q(&self) -> &[S] {
        self.q.as_slice()
    }

    /// Consumes the solution and returns its joint coordinates without copying them.
    pub fn into_q(self) -> Vec<S> {
        self.q
    }

    /// The solver summary, [`LmSummary`] or [`AlmSummary`] for a constrained solve.
    pub const fn summary(&self) -> &Report {
        &self.summary
    }

    /// Unweighted residuals for goals and hard constraints in insertion order.
    pub const fn residuals(&self) -> &[GoalResidual<S>] {
        self.residuals.as_slice()
    }

    /// The joint values as a fixed-size vector, for a [`Chain`] with `N` joints.
    ///
    /// # Panics
    /// If `N` differs from the number of joints.
    pub fn joints<const N: usize>(&self) -> Vector<S, N> {
        assert_eq!(self.q.len(), N, "joint count mismatch");
        Vector::from_fn(|i| self.q[i])
    }

    /// The largest translation and rotation residuals over all goals.
    ///
    /// Each component propagates NaN independently and defaults to zero if absent.
    /// Separation goals report signed distances only in [`Self::residuals`].
    pub fn worst_residual(&self) -> (S, S) {
        let translation =
            liebe::linalg::max_abs(self.residuals.iter().filter_map(GoalResidual::translation));
        let rotation =
            liebe::linalg::max_abs(self.residuals.iter().filter_map(GoalResidual::rotation));
        (translation, rotation)
    }
}

/// Numeric costs in ascending order followed by all NaNs.
fn compare_cost<S: Scalar>(a: S, b: S) -> Ordering {
    match a.partial_cmp(&b) {
        Some(order) => order,
        None => a.is_nan().cmp(&b.is_nan()),
    }
}
