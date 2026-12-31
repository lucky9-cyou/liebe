//! Fitting continuous-time splines to asynchronous measurements (§5.3).
//!
//! A fitter owns a [`Problem`](crate::Problem) whose variables are the spline's
//! control points. Each measurement becomes a factor on the four control points
//! of the segment holding its timestamp, so sensors at any rate and with any
//! jitter mix freely; an optional prior penalizes `∫‖acceleration‖² dt`.
//!
//! - [`SplineFitter`] fits a coupled [`CubicSpline`](liebe::spline::CubicSpline)
//!   on `SO(3)`, `SE(3)` or `Sim(3)` to poses and body-velocity readings.
//! - [`SplitSe3Fitter`] fits a [`SplitSe3Spline`](liebe::spline::SplitSe3Spline)
//!   to poses, gyroscope and accelerometer readings.
//!
//! The normal equations are block-banded (each factor touches four consecutive
//! control points): pass [`SparseLdlt`](crate::SparseLdlt) to
//! [`LevenbergMarquardt::with_solver`](crate::LevenbergMarquardt::with_solver)
//! for long splines, where its cost grows linearly with their length.

mod factors;
mod fitter;
mod group;
mod split;
#[cfg(test)]
mod tests;

pub use fitter::SplineFitter;
pub use group::SplineGroup;
pub use split::SplitSe3Fitter;
