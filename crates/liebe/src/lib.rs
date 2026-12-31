//! `liebe`: singularity-free 3D spatial computing.
//!
//! Facade crate re-exporting [`liebe_core`], [`liebe_frames`] and [`liebe_spline`].
#![no_std]

pub use liebe_core as core;
pub use liebe_frames as frames;
pub use liebe_spline as spline;
