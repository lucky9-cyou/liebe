//! Continuous-time trajectories on Lie groups (§5).
//!
//! - [`CubicSpline`] is a uniform cumulative cubic B-spline over any
//!   [`LieGroup`](crate::LieGroup): `C²` in time, exactly on the group, with
//!   analytic body velocity, body acceleration and their control-point Jacobians.
//! - [`SplitSe3Spline`] pairs an `SO(3)` spline with a Euclidean one for the
//!   position, the usual choice for inertial sensing.
//! - [`Segment`] is one segment built from four control points, for fitters
//!   that hold the control points elsewhere.
//!
//! Fitting splines to measurements is an optimization problem and lives in
//! `liebe_solve::fit`; this module only evaluates and differentiates.
//!
//! # Querying outside the domain
//!
//! A spline is defined on `[start, end]` (see [`Knots`]). Every query method has two forms:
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
mod segment;
mod split;

pub use basis::Weights;
pub use cubic::CubicSpline;
pub use knots::{Knot, Knots};
pub use segment::{Linearization, MotionLinearization, Sample, Segment};
pub use split::{SplitLinearization, SplitSample, SplitSe3Spline};
