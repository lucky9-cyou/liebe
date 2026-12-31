//! The split `SO(3) × ℝ³` spline fitter for inertial sensing.

use liebe::spline::{Knot, Knots, SplitSe3Spline};
use liebe_core::{LieGroup, Matrix, Scalar, Se3, So3, Vec3};

use super::factors::{Accelerometer, Gyroscope, SplitPose, SplitSmoothness, SplitWindow};
use super::fitter::{geodesic, interpolate, midpoints};
use crate::linear::LinearSolver;
use crate::lm::{LevenbergMarquardt, Summary};
use crate::loss::Loss;
use crate::problem::Problem;
use crate::values::VarId;

/// Fits a [`SplitSe3Spline`] to poses, gyroscope and accelerometer readings.
///
/// Poses use the residual `W [p(t) − p̄; log(R̄⁻¹R(t))]` (tangent order `[v; ω]`),
/// the gyroscope `W(ω_b − ω̄)` and the accelerometer `W(Rᵀ(p̈ − g) − f̄)`.
pub struct SplitSe3Fitter<S: Scalar> {
    knots: Knots<S>,
    problem: Problem<S>,
    rotations: Vec<VarId<So3<S>>>,
    positions: Vec<VarId<Vec3<S>>>,
    poses: Vec<(S, Se3<S>)>,
    initialized: bool,
}

impl<S: Scalar> SplitSe3Fitter<S> {
    /// A fitter for a split spline on `knots`, starting at rest at the origin.
    pub fn new(knots: Knots<S>) -> Self {
        let mut problem = Problem::new();
        let rotations = (0..knots.count()).map(|_| problem.add_variable(So3::IDENTITY)).collect();
        let positions = (0..knots.count()).map(|_| problem.add_variable(Vec3::zeros())).collect();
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
    /// If `t` lies outside the knot domain.
    pub fn add_pose(
        &mut self,
        t: S,
        pose: Se3<S>,
        sqrt_information: Matrix<S, 6, 6>,
        loss: Loss<S>,
    ) {
        let window = self.window(t);
        self.poses.push((t, pose));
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
    /// If `t` lies outside the knot domain.
    pub fn add_gyroscope(
        &mut self,
        t: S,
        measured: Vec3<S>,
        sqrt_information: Matrix<S, 3, 3>,
        loss: Loss<S>,
    ) {
        let factor = Gyroscope { window: self.window(t), measured, sqrt_information };
        self.problem.add_robust_factor(factor, loss);
    }

    /// Observes the specific force `f̄ = Rᵀ(p̈ − g)` at `t`, for gravity `g` in the world.
    ///
    /// # Panics
    ///
    /// If `t` lies outside the knot domain.
    pub fn add_accelerometer(
        &mut self,
        t: S,
        measured: Vec3<S>,
        gravity: Vec3<S>,
        sqrt_information: Matrix<S, 3, 3>,
        loss: Loss<S>,
    ) {
        let factor = Accelerometer { window: self.window(t), measured, gravity, sqrt_information };
        self.problem.add_robust_factor(factor, loss);
    }

    /// Penalizes `weight · ∫(‖p̈‖² + ‖ω̇_b‖²) dt`, by the midpoint rule with
    /// `samples` points per segment.
    pub fn add_smoothness(&mut self, weight: S, samples: usize) {
        let scale = (weight * self.knots.step() / S::lit(samples as f64)).sqrt();
        for t in midpoints(self.knots, samples) {
            self.problem.add_factor(SplitSmoothness { window: self.window(t), scale });
        }
    }

    /// Starts the control points on the interpolated pose observations; see
    /// [`SplineFitter::initialize_from_poses`](super::SplineFitter::initialize_from_poses).
    pub fn initialize_from_poses(&mut self) {
        self.poses.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("timestamps are not NaN"));
        if !self.poses.is_empty() {
            let rotations: Vec<_> = self.poses.iter().map(|&(t, p)| (t, p.rotation())).collect();
            let positions: Vec<_> = self.poses.iter().map(|&(t, p)| (t, p.translation())).collect();
            let lerp = |a: Vec3<S>, b: Vec3<S>, s: S| a + (b - a) * s;
            for k in 0..self.knots.count() {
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
    ) -> (SplitSe3Spline<S>, Summary<S>) {
        if !self.initialized {
            self.initialize_from_poses();
        }
        let summary = solver.solve(&mut self.problem);
        let rotations = self.rotations.iter().map(|&id| self.problem[id]).collect();
        let positions = self.positions.iter().map(|&id| self.problem[id]).collect();
        (SplitSe3Spline::on(self.knots, rotations, positions), summary)
    }

    fn window(&self, t: S) -> SplitWindow<S> {
        assert!(self.knots.contains(t), "observation at {t:?} outside the knot domain");
        let Knot { segment, u } = self.knots.locate(t);
        SplitWindow {
            rotations: core::array::from_fn(|k| self.rotations[segment + k]),
            positions: core::array::from_fn(|k| self.positions[segment + k]),
            u,
            step: self.knots.step(),
        }
    }
}
