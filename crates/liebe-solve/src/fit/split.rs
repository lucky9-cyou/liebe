//! The split `SO(3) × ℝ³` spline fitter for inertial sensing.

use liebe::spline::{
    ControlPoint, Knots, SegmentTime, SplitAttitude, SplitControlPoint, SplitSe3Spline,
};
use liebe::{LieGroup, Manifold, Matrix, Scalar, Se3, So3, Tangent, Vec3};

use super::factors::{Accelerometer, Gyroscope, SplitPose, SplitSmoothness, SplitWindow};
use super::fitter::{geodesic, interpolate, midpoints, observation_time};
use crate::linear::LinearSolver;
use crate::lm::{LevenbergMarquardt, LmSummary};
use crate::loss::Loss;
use crate::problem::Problem;
use crate::values::VarId;

type Attitude<S, P> = <P as SplitControlPoint<S>>::Attitude;
type Body<S, P> = <Attitude<S, P> as Manifold>::Tangent;
type World<S, P> = <Attitude<S, P> as SplitAttitude<S>>::Position;

/// Fits a [`SplitSe3Spline`] to poses, gyroscope and accelerometer readings.
///
/// Poses use the residual `W [p(t) − p̄; log(R̄⁻¹R(t))]` (tangent order `[v; ω]`),
/// the gyroscope `W(ω_b − ω̄)` and the accelerometer `W(Rᵀ(p̈ − g) − f̄)`.
///
/// Pose observations of type `Transform<World, Imu>` put accelerometer and
/// gyroscope readings in `Imu` and gravity in `World`.
///
/// ```
/// use liebe::frames::{frames, In, Transform};
/// use liebe::spline::Knots;
/// use liebe::{Matrix, Se3, Vec3};
/// use liebe_solve::{LevenbergMarquardt, Loss};
/// use liebe_solve::fit::SplitSe3Fitter;
///
/// frames!(World, Imu);
/// let pose = Transform::<World, Imu>::new(Se3::IDENTITY);
/// let gravity = In::<World, _>::new(Vec3::new(0.0, 0.0, -9.81));
/// let force = In::<Imu, _>::new(Vec3::new(0.0, 0.0, 9.81));
/// let mut fitter = SplitSe3Fitter::new(Knots::new(0.0, 1.0, 4));
/// fitter.add_pose(0.0, pose, Matrix::identity(), Loss::Squared);
/// fitter.add_gyroscope(0.5, In::new(Vec3::zeros()), Matrix::identity(), Loss::Squared);
/// fitter.add_accelerometer(0.5, force, gravity, Matrix::identity(), Loss::Squared);
/// let (path, summary) = fitter.solve(&mut LevenbergMarquardt::default());
/// assert!(summary.converged());
/// assert_eq!(path.sample(0.5).specific_force(gravity), force);
/// ```
///
/// Passing gravity in the sensor frame is a type error.
///
/// ```compile_fail
/// # use liebe::frames::{frames, In, Transform};
/// # use liebe::spline::Knots;
/// # use liebe::{Matrix, Vec3};
/// # use liebe_solve::Loss;
/// # use liebe_solve::fit::SplitSe3Fitter;
/// # frames!(World, Imu);
/// let mut fitter = SplitSe3Fitter::<f64, Transform<World, Imu>>::new(Knots::new(0.0, 1.0, 4));
/// let force = In::<Imu, _>::new(Vec3::new(0.0, 0.0, 9.81));
/// let gravity = In::<Imu, _>::new(Vec3::new(0.0, 0.0, -9.81));
/// fitter.add_accelerometer(0.5, force, gravity, Matrix::identity(), Loss::Squared);
/// ```
pub struct SplitSe3Fitter<S: Scalar, P: SplitControlPoint<S> = Se3<S>> {
    knots: Knots<S>,
    problem: Problem<S>,
    rotations: Vec<VarId<So3<S>>>,
    positions: Vec<VarId<Vec3<S>>>,
    poses: Vec<(S, P)>,
    initialized: bool,
}

impl<S: Scalar, P: SplitControlPoint<S>> SplitSe3Fitter<S, P> {
    /// A fitter for a split spline on `knots`, starting at rest at the origin.
    pub fn new(knots: Knots<S>) -> Self {
        let mut problem = Problem::new();
        let rotations =
            (0..knots.point_count()).map(|_| problem.add_variable(So3::IDENTITY)).collect();
        let positions =
            (0..knots.point_count()).map(|_| problem.add_variable(Vec3::zeros())).collect();
        Self { knots, problem, rotations, positions, poses: Vec::new(), initialized: false }
    }

    /// The knot vector.
    pub const fn knots(&self) -> Knots<S> {
        self.knots
    }

    /// The underlying problem, for extra factors or to fix variables.
    pub const fn problem_mut(&mut self) -> &mut Problem<S> {
        &mut self.problem
    }

    /// Observes the pose at `t`.
    ///
    /// # Panics
    ///
    /// If `t` lies outside the knot domain or the loss scale is invalid.
    pub fn add_pose(&mut self, t: S, pose: P, sqrt_information: Matrix<S, 6, 6>, loss: Loss<S>) {
        let window = self.window(t);
        self.poses.push((t, pose));
        let pose = pose.group();
        let factor = SplitPose {
            window,
            rotation_inverse: pose.rotation().inverse(),
            translation: pose.translation(),
            sqrt_information,
        };
        self.problem.add_robust_factor(factor, loss);
    }

    /// Observes the body angular velocity `ω̄` at `t`.
    ///
    /// # Panics
    ///
    /// If `t` lies outside the knot domain or the loss scale is invalid.
    pub fn add_gyroscope(
        &mut self,
        t: S,
        measured: Body<S, P>,
        sqrt_information: Matrix<S, 3, 3>,
        loss: Loss<S>,
    ) {
        let measured = Vec3::from_slice(measured.as_slice());
        let factor = Gyroscope { window: self.window(t), measured, sqrt_information };
        self.problem.add_robust_factor(factor, loss);
    }

    /// Observes the specific force `f̄ = Rᵀ(p̈ − g)` at `t`, for gravity `g` in the world.
    ///
    /// # Panics
    ///
    /// If `t` lies outside the knot domain or the loss scale is invalid.
    pub fn add_accelerometer(
        &mut self,
        t: S,
        measured: Body<S, P>,
        gravity: World<S, P>,
        sqrt_information: Matrix<S, 3, 3>,
        loss: Loss<S>,
    ) {
        let measured = Vec3::from_slice(measured.as_slice());
        let gravity = Vec3::from_slice(gravity.as_slice());
        let factor = Accelerometer { window: self.window(t), measured, gravity, sqrt_information };
        self.problem.add_robust_factor(factor, loss);
    }

    /// Penalizes `weight · ∫(‖p̈‖² + ‖ω̇_b‖²) dt`, by the midpoint rule with
    /// `samples` points per segment.
    pub fn add_smoothness(&mut self, weight: S, samples: usize) {
        let scale = (weight * self.knots.step() / S::lit(samples as f64)).sqrt();
        for time in midpoints(self.knots, samples) {
            self.problem.add_factor(SplitSmoothness { window: self.segment_window(time), scale });
        }
    }

    /// Starts the control points on the interpolated pose observations; see
    /// [`SplineFitter::initialize_from_poses`](super::SplineFitter::initialize_from_poses).
    ///
    /// # Panics
    ///
    /// If an observation timestamp is NaN. [`Self::add_pose`] rejects such timestamps.
    pub fn initialize_from_poses(&mut self) {
        self.poses.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("timestamps are not NaN"));
        if !self.poses.is_empty() {
            let rotations: Vec<_> =
                self.poses.iter().map(|&(t, p)| (t, p.group().rotation())).collect();
            let positions: Vec<_> =
                self.poses.iter().map(|&(t, p)| (t, p.group().translation())).collect();
            let lerp = |a: Vec3<S>, b: Vec3<S>, s: S| a + (b - a) * s;
            for k in 0..self.knots.point_count() {
                let center = self.knots.center(k);
                self.problem[self.rotations[k]] = interpolate(&rotations, center, geodesic);
                self.problem[self.positions[k]] = interpolate(&positions, center, lerp);
            }
        }
        self.initialized = true;
    }

    /// Runs `solver` and returns the fitted spline.
    pub fn solve<L: LinearSolver<S>>(
        mut self,
        solver: &mut LevenbergMarquardt<S, L>,
    ) -> (SplitSe3Spline<S, P::Attitude>, LmSummary<S>) {
        if !self.initialized {
            self.initialize_from_poses();
        }
        let summary = solver.solve(&mut self.problem);
        let rotations =
            self.rotations.iter().map(|&id| P::Attitude::from_group(self.problem[id])).collect();
        let positions = self
            .positions
            .iter()
            .map(|&id| World::<S, P>::from_slice(&self.problem[id].0))
            .collect();
        (SplitSe3Spline::new(self.knots, rotations, positions), summary)
    }

    fn window(&self, t: S) -> SplitWindow<S> {
        self.segment_window(observation_time(self.knots, t))
    }

    fn segment_window(&self, time: SegmentTime<S>) -> SplitWindow<S> {
        let SegmentTime { segment, u } = time;
        SplitWindow {
            rotations: core::array::from_fn(|k| self.rotations[segment + k]),
            positions: core::array::from_fn(|k| self.positions[segment + k]),
            u,
            step: self.knots.step(),
        }
    }
}
