//! The coupled spline fitter.

use liebe::spline::{CubicSpline, Knot, Knots};
use liebe_core::{LieGroup, Matrix, Scalar, Vector};

use super::factors::{Derivative, Motion, Pose, Window};
use super::group::{Real, SplineGroup};
use crate::linear::LinearSolver;
use crate::lm::{LevenbergMarquardt, Summary};
use crate::loss::Loss;
use crate::problem::Problem;
use crate::values::VarId;

/// Fits a uniform cumulative cubic spline on `G` to timestamped measurements.
///
/// ```
/// use liebe_core::{LieGroup, Matrix, Se3, Vector};
/// use liebe_solve::{LevenbergMarquardt, Loss, SplineFitter};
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
pub struct SplineFitter<G: SplineGroup<DOF>, const DOF: usize> {
    knots: Knots<Real<G, DOF>>,
    problem: Problem<Real<G, DOF>>,
    points: Vec<VarId<G>>,
    poses: Vec<(Real<G, DOF>, G)>,
    initialized: bool,
}

impl<G: SplineGroup<DOF>, const DOF: usize> SplineFitter<G, DOF> {
    /// A fitter for a spline on `knots`, with every control point at the identity.
    pub fn new(knots: Knots<Real<G, DOF>>) -> Self {
        let mut problem = Problem::new();
        let points = (0..knots.count()).map(|_| problem.add_variable(G::identity())).collect();
        Self { knots, problem, points, poses: Vec::new(), initialized: false }
    }

    /// The knot vector.
    pub const fn knots(&self) -> Knots<Real<G, DOF>> {
        self.knots
    }

    /// The underlying problem, for extra factors or to [`fix`](Problem::fix) the gauge.
    pub const fn problem_mut(&mut self) -> &mut Problem<Real<G, DOF>> {
        &mut self.problem
    }

    /// The control-point variables.
    pub fn points(&self) -> &[VarId<G>] {
        &self.points
    }

    /// Observes `T(t) = pose` with residual `W log(pose⁻¹ T(t))`, where
    /// `W = sqrt_information` is the square root of the information in the
    /// tangent space at `T(t)`.
    ///
    /// # Panics
    ///
    /// If `t` lies outside the knot domain.
    pub fn add_pose(
        &mut self,
        t: Real<G, DOF>,
        pose: G,
        sqrt_information: Matrix<Real<G, DOF>, DOF, DOF>,
        loss: Loss<Real<G, DOF>>,
    ) {
        let (window, u) = self.window(t);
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
    /// If `t` lies outside the knot domain.
    pub fn add_velocity<const R: usize>(
        &mut self,
        t: Real<G, DOF>,
        h: Matrix<Real<G, DOF>, R, DOF>,
        z: Vector<Real<G, DOF>, R>,
        loss: Loss<Real<G, DOF>>,
    ) {
        self.add_motion(t, Derivative::Velocity, h, z, loss);
    }

    /// Penalizes `weight · ∫‖ξ̇_b‖² dt`, by the midpoint rule with `samples`
    /// points per segment.
    pub fn add_smoothness(&mut self, weight: Real<G, DOF>, samples: usize) {
        let scale = (weight * self.knots.step() / <Real<G, DOF>>::lit(samples as f64)).sqrt();
        let h = Matrix::<Real<G, DOF>, DOF, DOF>::identity() * scale;
        for t in midpoints(self.knots, samples) {
            self.add_motion(t, Derivative::Acceleration, h, Vector::zeros(), Loss::Squared);
        }
    }

    /// Starts every control point on the geodesic between the two pose
    /// observations around its center; [`solve`](Self::solve) does this on its own
    /// unless this or [`initialize_with`](Self::initialize_with) ran first.
    pub fn initialize_from_poses(&mut self) {
        self.poses.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("timestamps are not NaN"));
        if !self.poses.is_empty() {
            for (k, &id) in self.points.iter().enumerate() {
                self.problem[id] = interpolate(&self.poses, self.knots.center(k), geodesic);
            }
        }
        self.initialized = true;
    }

    /// Starts control point `k` at `initial(center(k))`, e.g. from a prior trajectory.
    pub fn initialize_with(&mut self, initial: impl Fn(Real<G, DOF>) -> G) {
        for (k, &id) in self.points.iter().enumerate() {
            self.problem[id] = initial(self.knots.center(k));
        }
        self.initialized = true;
    }

    /// Runs `solver` and returns the fitted spline.
    pub fn solve<L: LinearSolver<Real<G, DOF>>>(
        mut self,
        solver: &mut LevenbergMarquardt<Real<G, DOF>, L>,
    ) -> (CubicSpline<G, DOF>, Summary<Real<G, DOF>>) {
        if !self.initialized {
            self.initialize_from_poses();
        }
        let summary = solver.solve(&mut self.problem);
        let points = self.points.iter().map(|&id| self.problem[id]).collect();
        (CubicSpline::on(self.knots, points), summary)
    }

    fn add_motion<const R: usize>(
        &mut self,
        t: Real<G, DOF>,
        derivative: Derivative,
        h: Matrix<Real<G, DOF>, R, DOF>,
        z: Vector<Real<G, DOF>, R>,
        loss: Loss<Real<G, DOF>>,
    ) {
        let (window, u) = self.window(t);
        let step = self.knots.step();
        self.problem.add_robust_factor(Motion { window, u, step, derivative, h, z }, loss);
    }

    fn window(&self, t: Real<G, DOF>) -> (Window<G>, Real<G, DOF>) {
        assert!(self.knots.contains(t), "observation at {t:?} outside the knot domain");
        let Knot { segment, u } = self.knots.locate(t);
        (core::array::from_fn(|k| self.points[segment + k]), u)
    }
}

/// Midpoints of `samples` equal sub-intervals of every segment.
pub(crate) fn midpoints<S: Scalar>(knots: Knots<S>, samples: usize) -> impl Iterator<Item = S> {
    let per = S::ONE / S::lit(samples as f64);
    (0..knots.segments()).flat_map(move |segment| {
        (0..samples).map(move |q| {
            let u = (S::lit(q as f64) + S::HALF) * per;
            knots.start() + knots.step() * (S::lit(segment as f64) + u)
        })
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
pub(crate) fn geodesic<G: LieGroup<DOF>, const DOF: usize>(a: G, b: G, s: Real<G, DOF>) -> G {
    a.boxplus(b.boxminus(&a) * s)
}
