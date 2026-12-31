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
