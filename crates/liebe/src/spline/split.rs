//! The split `SO(3) × ℝ³` spline for inertial sensing (§5.1).

use alloc::vec::Vec;

use liebe_core::{LieGroup, Matrix, Scalar, Se3, So3, Tangent, Vec3, Vector};

use super::{
    ControlPoint, Knots, MotionLinearization, Sample, Segment, So3Spline, SplitAttitude, Weights,
};

/// A trajectory `(R(t), p(t))` with a cumulative spline on `SO(3)` for the
/// attitude and an ordinary cubic B-spline in `ℝ³` for the position.
///
/// Both parts share one knot vector. Position is linear in the world-frame
/// control points, so `p̈` is a weighted sum and the specific force is `Rᵀ(p̈ − g)`.
///
/// ```
/// use liebe::frames::{frames, In, Transform};
/// use liebe::spline::{Knots, SplitSe3Spline};
/// use liebe::{So3, Vec3};
///
/// frames!(World, Imu);
/// let attitude = Transform::<World, Imu, So3<f64>>::new(So3::IDENTITY);
/// let origin = In::<World, _>::new(Vec3::zeros());
/// let path = SplitSe3Spline::new(Knots::new(0.0, 0.1, 4), vec![attitude; 4], vec![origin; 4]);
/// let gravity = In::<World, _>::new(Vec3::new(0.0, 0.0, -9.81));
/// let sample = path.sample(0.05);
/// let pose: Transform<World, Imu> = sample.pose();
/// let force: In<Imu, _> = sample.specific_force(gravity);
/// assert_eq!(force.get()[2], 9.81);
/// ```
#[must_use]
#[derive(Clone, Debug)]
pub struct SplitSe3Spline<S: Scalar, A: SplitAttitude<S> = So3<S>> {
    attitude: So3Spline<S, A>,
    positions: Vec<A::Position>,
}

/// Four consecutive attitude and position control points of a split spline.
///
/// Use [`SplitSe3Spline::segment`] for a cached segment or [`Self::from_points`]
/// when the four control points live in an optimization problem.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct SplitSegment<S: Scalar, A: SplitAttitude<S> = So3<S>> {
    attitude: Segment<So3<S>, 3, A>,
    positions: [A::Position; 4],
}

/// Attitude, position and their derivatives at one instant.
///
/// The acceleration used by [`Self::specific_force`] stays paired with the pose.
///
/// ```compile_fail,E0616
/// # use liebe::{Vec3, spline::SplitSample};
/// # fn replace_acceleration(mut sample: SplitSample<f64>) {
/// sample.linear_acceleration = Vec3::zeros();
/// # }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct SplitSample<S: Scalar, A: SplitAttitude<S> = So3<S>> {
    pose: A::Pose,
    angular_velocity: A::Tangent,
    angular_acceleration: A::Tangent,
    linear_velocity: A::Position,
    linear_acceleration: A::Position,
}

impl<S: Scalar, A: SplitAttitude<S>> SplitSample<S, A> {
    /// `(R, p)` as a rigid motion.
    #[inline]
    pub const fn pose(&self) -> A::Pose {
        self.pose
    }

    /// Body angular velocity `ω_b = (RᵀṘ)^∨`.
    #[inline]
    pub const fn angular_velocity(&self) -> A::Tangent {
        self.angular_velocity
    }

    /// Body angular acceleration `ω̇_b`.
    #[inline]
    pub const fn angular_acceleration(&self) -> A::Tangent {
        self.angular_acceleration
    }

    /// World linear velocity `ṗ`.
    #[inline]
    pub const fn linear_velocity(&self) -> A::Position {
        self.linear_velocity
    }

    /// World linear acceleration `p̈`.
    #[inline]
    pub const fn linear_acceleration(&self) -> A::Position {
        self.linear_acceleration
    }

    /// The specific force an accelerometer measures, `Rᵀ(p̈ − g)`.
    #[inline]
    pub fn specific_force(&self, gravity: A::Position) -> A::Tangent {
        let to_body = self.pose.group().rotation().inverse();
        let acceleration = self.linear_acceleration.coordinates();
        A::body(to_body * (acceleration - gravity.coordinates()))
    }
}

/// A split sample with its control-point Jacobians.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct SplitLinearization<S: Scalar, A: SplitAttitude<S> = So3<S>> {
    sample: SplitSample<S, A>,
    rotation_jacobians: [Matrix<S, 3, 3>; 4],
    angular: MotionLinearization<A, 3>,
    weights: Weights<S>,
}

impl<S: Scalar, A: SplitAttitude<S>> SplitLinearization<S, A> {
    /// Pose and time derivatives at the linearization point.
    #[inline]
    pub const fn sample(&self) -> &SplitSample<S, A> {
        &self.sample
    }

    /// Index of the first of the four shared attitude and position controls.
    #[inline]
    pub const fn first(&self) -> usize {
        self.angular.first()
    }

    /// `∂R/∂δₖ` of the attitude under `Rₖ ↦ Rₖ·exp(δₖ)`.
    #[inline]
    pub const fn rotation_jacobians(&self) -> &[Matrix<S, 3, 3>; 4] {
        &self.rotation_jacobians
    }

    /// `∂ω_b/∂δₖ` and `∂ω̇_b/∂δₖ` under the same perturbation.
    #[inline]
    pub const fn angular(&self) -> &MotionLinearization<A, 3> {
        &self.angular
    }

    /// `∂p/∂pₖ = wₖ I`, and likewise for `ṗ` and `p̈`.
    #[inline]
    pub const fn weights(&self) -> &Weights<S> {
        &self.weights
    }
}

impl<S: Scalar, A: SplitAttitude<S>> SplitSe3Spline<S, A> {
    /// The spline on `knots` with attitude and position control points.
    ///
    /// # Panics
    ///
    /// If either list of control points does not have `knots.point_count()` entries.
    pub fn new(knots: Knots<S>, rotations: Vec<A>, positions: Vec<A::Position>) -> Self {
        assert_eq!(positions.len(), knots.point_count(), "one position per knot");
        Self { attitude: So3Spline::new(knots, rotations), positions }
    }

    /// The knot vector.
    #[inline]
    pub const fn knots(&self) -> Knots<S> {
        self.attitude.knots()
    }

    /// The attitude spline.
    #[inline]
    pub const fn attitude(&self) -> &So3Spline<S, A> {
        &self.attitude
    }

    /// The position control points.
    #[inline]
    pub fn positions(&self) -> &[A::Position] {
        &self.positions
    }

    /// The segment holding `t` and its normalized time `u`.
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn segment(&self, t: S) -> (SplitSegment<S, A>, S) {
        let (attitude, u) = self.attitude.segment(t);
        let positions = core::array::from_fn(|k| self.positions[attitude.first() + k]);
        (SplitSegment { attitude, positions }, u)
    }

    /// `(R(t), p(t))`.
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn evaluate(&self, t: S) -> A::Pose {
        let (segment, u) = self.segment(t);
        segment.evaluate(u)
    }

    /// `(R(t), p(t))`, or `None` if `t` is outside the domain or NaN.
    #[inline]
    pub fn try_evaluate(&self, t: S) -> Option<A::Pose> {
        self.knots().contains(t).then(|| self.evaluate(t))
    }

    /// [`sample`](Self::sample), or `None` if `t` is outside the domain or NaN.
    #[inline]
    pub fn try_sample(&self, t: S) -> Option<SplitSample<S, A>> {
        self.knots().contains(t).then(|| self.sample(t))
    }

    /// Attitude, position and their derivatives at `t`.
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn sample(&self, t: S) -> SplitSample<S, A> {
        let (segment, u) = self.segment(t);
        segment.sample(u, self.knots().step())
    }

    /// The sample at `t` with its control-point Jacobians.
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn linearize(&self, t: S) -> SplitLinearization<S, A> {
        let (segment, u) = self.segment(t);
        segment.linearize(u, self.knots().step())
    }
}

impl<S: Scalar, A: SplitAttitude<S>> SplitSegment<S, A> {
    /// The segment from four attitude and position control points, numbered `0..4`.
    #[inline]
    pub fn from_points(rotations: [A; 4], positions: [A::Position; 4]) -> Self {
        Self { attitude: Segment::from_points(rotations), positions }
    }

    /// The attitude segment, for measurements that depend on rotation alone.
    #[inline]
    pub const fn attitude(&self) -> &Segment<So3<S>, 3, A> {
        &self.attitude
    }

    /// `Σₖ wₖ pₖ` for arbitrary weights in control-point order.
    ///
    /// For time derivatives, use [`Self::linear_velocity`] and [`Self::linear_acceleration`]
    /// to cancel any common world offset before applying the time scale.
    #[inline]
    pub fn weighted_position(&self, weights: Vector<S, 4>) -> A::Position {
        let Vector([a, b, c, d]) = weights;
        let [p0, p1, p2, p3] = self.positions.map(|p| p.coordinates());
        A::Position::from_coordinates(p0 * a + p1 * b + p2 * c + p3 * d)
    }

    /// World position `p = Σₖ wₖ pₖ` at the time specified by [`Weights::at`].
    #[inline]
    pub fn position(&self, weights: &Weights<S>) -> A::Position {
        self.weighted_position(Vector(weights.position()))
    }

    /// World velocity `ṗ = Σᵢ (dB̃ᵢ₊₁/dt) Δpᵢ` with `Δpᵢ = pᵢ₊₁ − pᵢ`.
    #[inline]
    pub fn linear_velocity(&self, weights: &Weights<S>) -> A::Position {
        self.derivative(weights.first_difference_weights(), |[left, middle, right], [a, b, c]| {
            left * a + middle * b + right * c
        })
    }

    /// World acceleration `p̈ = ((1 − u) Δ²p₀ + u Δ²p₁) / step²`.
    #[inline]
    pub fn linear_acceleration(&self, weights: &Weights<S>) -> A::Position {
        self.derivative(weights.second_difference_weights(), |[left, middle, right], [a, b]| {
            (middle - left) * a + (right - middle) * b
        })
    }

    #[inline]
    fn derivative<const N: usize>(
        &self,
        weights: Vector<S, N>,
        combine: impl Fn([Vec3<S>; 3], [S; N]) -> Vec3<S>,
    ) -> A::Position {
        let derivative = |scale| {
            let [p0, p1, p2, p3] = self.positions.map(|p| p.coordinates() * scale);
            combine([p1 - p0, p2 - p1, p3 - p2], weights.0)
        };
        let value = derivative(S::ONE);
        if value.is_finite() {
            return A::Position::from_coordinates(value);
        }
        // Four controls of opposite signs can overflow even before weighting.
        // Reserve room for both second differences and their time scaling.
        let scale = S::lit(0.125) / (S::ONE + weights.max_abs());
        let restored =
            value.zip_map(derivative(scale), |x, y| if x.is_finite() { x } else { y / scale });
        A::Position::from_coordinates(restored)
    }

    /// `(R(u), Σₖ wₖ(u) pₖ)`.
    #[inline]
    pub fn evaluate(&self, u: S) -> A::Pose {
        let position = self.position(&Weights::at(u, S::ONE)).coordinates();
        A::Pose::from_group(Se3::new(self.attitude.evaluate(u).group(), position))
    }

    /// Attitude, position and their derivatives at `u` for knot spacing `step`.
    #[inline]
    pub fn sample(&self, u: S, step: S) -> SplitSample<S, A> {
        self.with_position(self.attitude.sample(u, step), Weights::at(u, step))
    }

    /// The sample and its control-point Jacobians at `u` for knot spacing `step`.
    #[inline]
    pub fn linearize(&self, u: S, step: S) -> SplitLinearization<S, A> {
        let rotation_jacobians = *self.attitude.linearize(u).pose_jacobians();
        let angular = self.attitude.linearize_motion(u, step);
        let weights = Weights::at(u, step);
        let sample = self.with_position(*angular.sample(), weights);
        SplitLinearization { sample, rotation_jacobians, angular, weights }
    }

    #[inline]
    fn with_position(&self, angular: Sample<A, 3>, weights: Weights<S>) -> SplitSample<S, A> {
        SplitSample {
            pose: A::Pose::from_group(Se3::new(
                angular.pose().group(),
                self.position(&weights).coordinates(),
            )),
            angular_velocity: angular.velocity(),
            angular_acceleration: angular.acceleration(),
            linear_velocity: self.linear_velocity(&weights),
            linear_acceleration: self.linear_acceleration(&weights),
        }
    }
}
