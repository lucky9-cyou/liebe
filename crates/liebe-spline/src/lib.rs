//! `liebe-spline`: continuous-time trajectories on Lie groups (§5).
//!
//! [`CubicSpline`] is a uniform cumulative cubic B-spline over any
//! [`LieGroup`](liebe_core::LieGroup): `C²` in time, exactly on the group, with
//! analytic body velocity, body acceleration and control-point Jacobians.
//!
//! Fitting splines to measurements is an optimization problem and lives in
//! `liebe-optim`; this crate only evaluates and differentiates.
#![no_std]

extern crate alloc;
// Unit tests replay Lean oracle fixtures from disk.
#[cfg(test)]
#[macro_use]
extern crate std;

mod basis;
mod cubic;

pub use cubic::{CubicSpline, Linearization, Sample};
