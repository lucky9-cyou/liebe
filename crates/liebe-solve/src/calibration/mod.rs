//! Geometric calibration from synchronized measurements.
//!
//! - [`HandEye::ax_xb`] estimates a fixed transform from pairs of relative motions.
//! - [`HandEye::ax_yb`] estimates two fixed transforms from pairs of absolute poses.
//! - [`HandEye::refine`] fits the original equations on `SE(3)`. The same
//!   [`HandEyeFactor`] can be added to a custom [`Problem`](crate::Problem).

//! - [`camera`] projects a 3D point and fits intrinsics and poses from pixel residuals.

pub mod camera;
mod hand_eye;

pub use hand_eye::{HandEye, HandEyeError, HandEyeFactor};
