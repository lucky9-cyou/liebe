//! The coupled spline fitter.

use liebe::spline::{ControlPoint, CubicSpline, Knots, SegmentTime};
use liebe::{LieGroup, Matrix, Scalar, Vector};

use super::factors::{Derivative, Motion, Pose, Window};
use super::group::SplineGroup;
use crate::linear::LinearSolver;
use crate::lm::{LevenbergMarquardt, LmSummary};
use crate::loss::Loss;
use crate::problem::Problem;
use crate::values::VarId;

/// Fits a uniform cumulative cubic spline on `G` to timestamped measurements.
///
/// ```
/// use liebe::{LieGroup, Manifold, Matrix, Se3, Vector};
/// use liebe_solve::fit::SplineFitter;
/// use liebe_solve::{LevenbergMarquardt, Loss};
/// use liebe::spline::Knots;
///
/// let truth = |t: f64| Se3::exp(Vector([t, 0.5 * t, 0.0, 0.0, 0.0, 0.8 * t]));
/// let mut fitter = SplineFitter::<Se3<f64>, 6>::new(Knots::covering(0.0, 2.0, 0.25));
/// for i in 0..=40 {
///     let t = 0.05 * f64::from(i);
///     fitter.add_pose(t, truth(t), Matrix::identity(), Loss::Squared);
/// }
/// fitter.add_smoothness(1e-6, 4);
///
/// let (spline, summary) = fitter.solve(&mut LevenbergMarquardt::default());
/// assert!(summary.converged());
/// assert!(spline.evaluate(1.3).boxminus(&truth(1.3)).norm() < 1e-4);
/// ```
///
/// Supplying a frame-tagged pose keeps the frames on the optimization
/// variables and on the returned spline.
///
/// ```
/// use liebe::frames::{Transform, frames};
/// use liebe::spline::Knots;
/// use liebe::{Matrix, Se3};
/// use liebe_solve::fit::SplineFitter;
/// use liebe_solve::{LevenbergMarquardt, Loss, VarId};
///
/// frames!(World, Camera);
/// let home = Transform::<World, Camera>::new(Se3::IDENTITY);
/// let mut fitter = SplineFitter::new(Knots::new(0.0, 1.0, 4));
/// for t in [0.0, 0.3, 0.6, 1.0] {
///     fitter.add_pose(t, home, Matrix::identity(), Loss::Squared);
/// }
/// let first: VarId<Transform<World, Camera>> = fitter.points()[0];
/// let (path, summary) = fitter.solve(&mut LevenbergMarquardt::default());
/// let pose: Transform<World, Camera> = path.evaluate(0.5);
/// assert!(summary.converged());
/// assert_eq!(pose, home);
/// ```
pub struct SplineFitter<G: SplineGroup<DOF>, const DOF: usize, P: ControlPoint<G, DOF> = G> {
    knots: Knots<G::Scalar>,
    problem: Problem<G::Scalar>,
    points: Vec<VarId<P>>,
    poses: Vec<(G::Scalar, G)>,
    initialized: bool,
}

impl<G: SplineGroup<DOF>, const DOF: usize, P: ControlPoint<G, DOF>> SplineFitter<G, DOF, P> {
    /// A fitter for a spline on `knots`, with every control point at the identity.
    pub fn new(knots: Knots<G::Scalar>) -> Self {
        let mut problem = Problem::new();
        let points = (0..knots.point_count())
            .map(|_| problem.add_variable(P::from_group(G::IDENTITY)))
            .collect();
        Self { knots, problem, points, poses: Vec::new(), initialized: false }
    }

    /// The knot vector.
    pub const fn knots(&self) -> Knots<G::Scalar> {
        self.knots
    }

    /// The underlying problem, for extra factors or to [`fix`](Problem::fix) the gauge.
    pub const fn problem_mut(&mut self) -> &mut Problem<G::Scalar> {
        &mut self.problem
    }

    /// The control-point variables.
    pub fn points(&self) -> &[VarId<P>] {
        &self.points
    }

    /// Observes `T(t) = pose` with residual `W log(pose⁻¹ T(t))`, where
    /// `W = sqrt_information` is the square root of the information in the
    /// tangent space at `T(t)`.
    ///
    /// # Panics
    ///
    /// If `t` lies outside the knot domain or the loss scale is invalid.
    pub fn add_pose(
        &mut self,
        t: G::Scalar,
        pose: P,
        sqrt_information: Matrix<G::Scalar, DOF, DOF>,
        loss: Loss<G::Scalar>,
    ) {
        let SegmentTime { segment, u } = observation_time(self.knots, t);
        let window = self.window(segment);
        let pose = pose.group();
        self.poses.push((t, pose));
        let factor = Pose { window, u, measured_inverse: pose.inverse(), sqrt_information };
        self.problem.add_robust_factor(factor, loss);
    }

    /// Observes the body velocity linearly, with residual `H ξ_b(t) − z`.
    ///
    /// Whitening goes into `H` and `z`: a gyroscope on `SE(3)` with noise `σ` is
    /// `H = σ⁻¹[0 I]`, `z = σ⁻¹ω̄`.
    ///
    /// # Panics
    ///
    /// If `t` lies outside the knot domain or the loss scale is invalid.
    pub fn add_velocity<const R: usize>(
        &mut self,
        t: G::Scalar,
        h: Matrix<G::Scalar, R, DOF>,
        z: Vector<G::Scalar, R>,
        loss: Loss<G::Scalar>,
    ) {
        self.add_motion(observation_time(self.knots, t), Derivative::Velocity, h, z, loss);
    }

    /// Penalizes `weight · ∫‖ξ̇_b‖² dt`, by the midpoint rule with `samples`
    /// points per segment.
    pub fn add_smoothness(&mut self, weight: G::Scalar, samples: usize) {
        let scale = (weight * self.knots.step() / G::Scalar::lit(samples as f64)).sqrt();
        let h = Matrix::<G::Scalar, DOF, DOF>::identity() * scale;
        for time in midpoints(self.knots, samples) {
            self.add_motion(time, Derivative::Acceleration, h, Vector::zeros(), Loss::Squared);
        }
    }

    /// Starts every control point on the geodesic between the two pose
    /// observations around its center; [`solve`](Self::solve) does this on its own
    /// unless this or [`initialize_with`](Self::initialize_with) ran first.
    ///
    /// # Panics
    ///
    /// If an observation timestamp is NaN. [`Self::add_pose`] rejects such timestamps.
    pub fn initialize_from_poses(&mut self) {
        self.poses.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("timestamps are not NaN"));
        if !self.poses.is_empty() {
            for (k, &id) in self.points.iter().enumerate() {
                self.problem[id] =
                    P::from_group(interpolate(&self.poses, self.knots.center(k), geodesic));
            }
        }
        self.initialized = true;
    }

    /// Starts control point `k` at `initial(center(k))`, e.g. from a prior trajectory.
    pub fn initialize_with(&mut self, initial: impl Fn(G::Scalar) -> P) {
        for (k, &id) in self.points.iter().enumerate() {
            self.problem[id] = initial(self.knots.center(k));
        }
        self.initialized = true;
    }

    /// Runs `solver` and returns the fitted spline.
    pub fn solve<L: LinearSolver<G::Scalar>>(
        mut self,
        solver: &mut LevenbergMarquardt<G::Scalar, L>,
    ) -> (CubicSpline<G, DOF, P>, LmSummary<G::Scalar>) {
        if !self.initialized {
            self.initialize_from_poses();
        }
        let summary = solver.solve(&mut self.problem);
        let points = self.points.iter().map(|&id| self.problem[id]).collect();
        (CubicSpline::new(self.knots, points), summary)
    }

    fn add_motion<const R: usize>(
        &mut self,
        time: SegmentTime<G::Scalar>,
        derivative: Derivative,
        h: Matrix<G::Scalar, R, DOF>,
        z: Vector<G::Scalar, R>,
        loss: Loss<G::Scalar>,
    ) {
        let SegmentTime { segment, u } = time;
        let window = self.window(segment);
        let step = self.knots.step();
        self.problem
            .add_robust_factor(Motion::<G, DOF, R, P> { window, u, step, derivative, h, z }, loss);
    }

    fn window(&self, segment: usize) -> Window<P> {
        core::array::from_fn(|k| self.points[segment + k])
    }
}

/// Local time of a timestamped observation.
///
/// # Panics
///
/// If `t` lies outside the knot domain or is NaN.
pub(crate) fn observation_time<S: Scalar>(knots: Knots<S>, t: S) -> SegmentTime<S> {
    knots.try_locate(t).unwrap_or_else(|| panic!("observation at {t:?} outside the knot domain"))
}

/// Local midpoints `u = (q + ½) / samples` of every segment.
///
/// Adding the time origin could round these to the segment endpoints.
pub(crate) fn midpoints<S: Scalar>(
    knots: Knots<S>,
    samples: usize,
) -> impl Iterator<Item = SegmentTime<S>> {
    let count = S::lit(samples as f64);
    (0..knots.segment_count()).flat_map(move |segment| {
        (0..samples).map(move |q| SegmentTime { segment, u: (S::lit(q as f64) + S::HALF) / count })
    })
}

/// The value at `t` between the samples around it, `between(a, b, s)` with
/// `s ∈ [0, 1]`, holding the first or last sample outside their span.
///
/// `samples` is sorted by time and not empty.
pub(crate) fn interpolate<S: Scalar, T: Copy>(
    samples: &[(S, T)],
    t: S,
    between: impl Fn(T, T, S) -> T,
) -> T {
    let after = samples.partition_point(|&(time, _)| time <= t);
    match (after.checked_sub(1).map(|i| samples[i]), samples.get(after)) {
        (Some((t0, a)), Some(&(t1, b))) if t1 > t0 => between(a, b, (t - t0) / (t1 - t0)),
        (Some((_, a)), _) => a,
        (_, Some(&(_, b))) => b,
        (None, None) => unreachable!("interpolating no samples"),
    }
}

/// The geodesic `a ⊞ s·(b ⊟ a)`.
#[inline]
pub(crate) fn geodesic<G: LieGroup<DOF>, const DOF: usize>(a: G, b: G, s: G::Scalar) -> G {
    a.boxplus(b.boxminus(&a) * s)
}
