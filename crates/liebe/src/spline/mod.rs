//! Continuous-time trajectories on Lie groups (§5).
//!
//! - [`CubicSpline`] is a uniform cumulative cubic B-spline over any
//!   [`LieGroup`](crate::LieGroup): `C²` in time, exactly on the group, with
//!   analytic body velocity, body acceleration and their control-point Jacobians.
//! - [`SplitSe3Spline`] pairs an `SO(3)` spline with a Euclidean one for the
//!   position, the usual choice for inertial sensing.
//! - [`Segment`] and [`SplitSegment`] evaluate four consecutive control points
//!   without constructing a trajectory.
//! - [`So3Spline`], [`Se3Spline`] and [`Sim3Spline`] infer the tangent dimension.
//!   With [`Transform`](crate::frames::Transform) control points, samples preserve
//!   the frames of poses, body derivatives and world-frame vectors.
//!
//! Fitting splines to measurements is an optimization problem and lives in
//! `liebe_solve::fit`; this module only evaluates and differentiates.
//!
//! [`Knots::try_new`] checks that the acceleration weights fit in the working
//! precision. When calling [`Segment`], [`SplitSegment`] or [`Weights::at`]
//! directly, use a positive finite spacing with finite `2 / step²`.
//!
//! # Querying outside the domain
//!
//! A spline is defined on `[start, end]` (see [`Knots`]).
//!
//! - `evaluate`, `sample`, `linearize`, … treat an instant outside the domain as a logic error.
//!   Debug builds panic; release builds clamp it to the nearest end, and a NaN instant gives
//!   a NaN result. Use these when the instant is known to be in range (e.g. a fitter's own
//!   knots).
//! - `try_evaluate`, `try_sample` return `None` outside the domain or for NaN, in every build.
//!   Use these for instants that come from outside, such as sensor timestamps.
mod basis;
mod cubic;
mod knots;
mod point;
mod segment;
mod split;

pub use basis::Weights;
pub use cubic::CubicSpline;
pub use knots::{Knots, SegmentTime};
pub use point::{ControlPoint, SplitAttitude, SplitControlPoint};
pub use segment::{Linearization, MotionLinearization, Sample, Segment};
pub use split::{SplitLinearization, SplitSample, SplitSe3Spline, SplitSegment};

/// A cubic spline of rotations on `SO(3)`.
pub type So3Spline<S, P = crate::So3<S>> = CubicSpline<crate::So3<S>, 3, P>;

/// A cubic spline of rigid motions on `SE(3)`.
pub type Se3Spline<S, P = crate::Se3<S>> = CubicSpline<crate::Se3<S>, 6, P>;

/// A cubic spline of similarities on `Sim(3)`.
pub type Sim3Spline<S, P = crate::Sim3<S>> = CubicSpline<crate::Sim3<S>, 7, P>;
