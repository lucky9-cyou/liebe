//! The split `SO(3) × ℝ³` spline for inertial sensing (§5.1).

use alloc::vec::Vec;

use liebe_core::{LieGroup, Matrix, Scalar, Se3, So3, Vec3};

use crate::spline::basis::Weights;
use crate::spline::cubic::CubicSpline;
use crate::spline::knots::{Knot, Knots};
use crate::spline::segment::{Linearization, MotionLinearization};

/// A trajectory `(R(t), p(t))` with a cumulative spline on `SO(3)` for the
/// attitude and an ordinary cubic B-spline in `ℝ³` for the position.
///
/// Unlike the coupled [`CubicSpline`] on `SE(3)`, the world-frame position is
/// linear in its control points, so the linear acceleration `p̈` is a plain
/// weighted sum and does not pick up the rotation: what an accelerometer sees
/// is exactly `Rᵀ(p̈ − g)`.
///
/// Both parts share one knot vector.
#[derive(Clone, Debug)]
pub struct SplitSe3Spline<S: Scalar> {
    rotation: CubicSpline<So3<S>, 3>,
    positions: Vec<Vec3<S>>,
}

/// Attitude, position and their derivatives at one instant.
#[derive(Clone, Copy, Debug)]
pub struct SplitSample<S: Scalar> {
    /// `(R, p)` as a rigid motion.
    pub pose: Se3<S>,
    /// Body angular velocity `ω_b = (RᵀṘ)^∨`.
    pub angular_velocity: Vec3<S>,
    /// Body angular acceleration `ω̇_b`.
    pub angular_acceleration: Vec3<S>,
    /// World linear velocity `ṗ`.
    pub velocity: Vec3<S>,
    /// World linear acceleration `p̈`.
    pub acceleration: Vec3<S>,
}

impl<S: Scalar> SplitSample<S> {
    /// The specific force an accelerometer measures, `Rᵀ(p̈ − g)`.
    #[inline]
    pub fn proper_acceleration(&self, gravity: Vec3<S>) -> Vec3<S> {
        self.pose.rotation().inverse() * (self.acceleration - gravity)
    }
}

/// A split sample with its control-point Jacobians.
#[derive(Clone, Copy, Debug)]
pub struct SplitLinearization<S: Scalar> {
    /// The sample.
    pub sample: SplitSample<S>,
    /// Index of the first of the four control points it depends on.
    pub first: usize,
    /// `∂R/∂δₖ` of the attitude under `Rₖ ↦ Rₖ·exp(δₖ)`.
    pub rotation: [Matrix<S, 3, 3>; 4],
    /// `∂ω_b/∂δₖ` and `∂ω̇_b/∂δₖ` under the same perturbation.
    pub angular: MotionLinearization<So3<S>, 3>,
    /// `∂p/∂pₖ = wₖ I`, and likewise for `ṗ` and `p̈`.
    pub weights: Weights<S>,
}

impl<S: Scalar> SplitSe3Spline<S> {
    /// The spline through `rotations` and `positions` with knots `start, start + step, …`.
    ///
    /// # Panics
    ///
    /// If the control points are fewer than four or unequal in number, or
    /// `step` is not positive.
    pub fn new(start: S, step: S, rotations: Vec<So3<S>>, positions: Vec<Vec3<S>>) -> Self {
        Self::on(Knots::new(start, step, rotations.len()), rotations, positions)
    }

    /// The spline on `knots`.
    ///
    /// # Panics
    ///
    /// If either list of control points does not have `knots.count()` entries.
    pub fn on(knots: Knots<S>, rotations: Vec<So3<S>>, positions: Vec<Vec3<S>>) -> Self {
        assert_eq!(positions.len(), knots.count(), "one position per knot");
        Self { rotation: CubicSpline::on(knots, rotations), positions }
    }

    /// The knot vector.
    #[inline]
    pub const fn knots(&self) -> Knots<S> {
        self.rotation.knots()
    }

    /// The attitude spline.
    #[inline]
    pub const fn rotation(&self) -> &CubicSpline<So3<S>, 3> {
        &self.rotation
    }

    /// The position control points.
    #[inline]
    pub fn positions(&self) -> &[Vec3<S>] {
        &self.positions
    }

    /// `(R(t), p(t))`.
    #[inline]
    pub fn evaluate(&self, t: S) -> Se3<S> {
        let Knot { segment, u } = self.knots().locate(t);
        let w = Weights::at(u, self.knots().step());
        Se3::from_rotation_translation(self.rotation.evaluate(t), self.combine(segment, w.position))
    }

    /// `(R(t), p(t))`, or `None` if `t` is outside the domain or NaN (see the
    /// [module docs](super)).
    #[inline]
    pub fn try_evaluate(&self, t: S) -> Option<Se3<S>> {
        self.knots().contains(t).then(|| self.evaluate(t))
    }

    /// [`sample`](Self::sample), or `None` if `t` is outside the domain or NaN.
    #[inline]
    pub fn try_sample(&self, t: S) -> Option<SplitSample<S>> {
        self.knots().contains(t).then(|| self.sample(t))
    }

    /// Attitude, position and their derivatives at `t`.
    #[inline]
    pub fn sample(&self, t: S) -> SplitSample<S> {
        let Knot { segment, u } = self.knots().locate(t);
        let w = Weights::at(u, self.knots().step());
        let angular = self.rotation.sample(t);
        SplitSample {
            pose: Se3::from_rotation_translation(angular.pose, self.combine(segment, w.position)),
            angular_velocity: angular.velocity,
            angular_acceleration: angular.acceleration,
            velocity: self.combine(segment, w.velocity),
            acceleration: self.combine(segment, w.acceleration),
        }
    }

    /// The sample at `t` with its control-point Jacobians.
    pub fn linearize(&self, t: S) -> SplitLinearization<S> {
        let Knot { segment, u } = self.knots().locate(t);
        let weights = Weights::at(u, self.knots().step());
        let Linearization { jacobians: rotation, .. } = self.rotation.linearize(t);
        let angular = self.rotation.linearize_motion(t);
        let sample = SplitSample {
            pose: Se3::from_rotation_translation(
                angular.sample.pose,
                self.combine(segment, weights.position),
            ),
            angular_velocity: angular.sample.velocity,
            angular_acceleration: angular.sample.acceleration,
            velocity: self.combine(segment, weights.velocity),
            acceleration: self.combine(segment, weights.acceleration),
        };
        SplitLinearization { sample, first: segment, rotation, angular, weights }
    }

    /// `Σₖ wₖ p_{first+k}`.
    #[inline(always)]
    fn combine(&self, first: usize, w: [S; 4]) -> Vec3<S> {
        (0..4).fold(Vec3::zeros(), |sum, k| sum + self.positions[first + k] * w[k])
    }
}
