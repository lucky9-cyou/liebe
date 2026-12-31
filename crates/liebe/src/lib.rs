//! `liebe`: singularity-free 3D spatial computing.
//!
//! One crate to depend on, re-exporting the layers:
//!
//! - [`core`]: plane-based PGA `R(3,0,1)`, the Lie groups `SO(3)` / `SE(3)` / `Sim(3)` with
//!   closed-form Jacobians, and the `Rot6D` / `Rot9D` learning representations.
//! - [`frames`]: zero-cost compile-time coordinate frames.
//! - [`spline`]: continuous-time cumulative B-splines on any Lie group.
//!
//! ```
//! use core::f64::consts::PI;
//!
//! use liebe::core::{LieGroup, Plane, Point, So3, Vec3};
//! use liebe::frames::{self, Transform, frames};
//! use liebe::spline::CubicSpline;
//!
//! // Rotations: the logarithm stays exact through the half turn.
//! let half_turn = So3::exp(Vec3::new(0.0, 0.0, PI));
//! assert!((half_turn.log().norm() - PI).abs() < 1e-15);
//!
//! // Geometry: two planes meet in a line, and the line meets a third plane in a point.
//! let (x1, y2, z0) = (
//!     Plane::new(1.0, 0.0, 0.0, -1.0),
//!     Plane::new(0.0, 1.0, 0.0, -2.0),
//!     Plane::new(0.0, 0.0, 1.0, 0.0),
//! );
//! let corner = z0 ^ (x1 ^ y2);
//! assert_eq!(corner.xyz(), Point::new(1.0, 2.0, 0.0).xyz());
//!
//! // Frames: transforms only compose when their frames chain.
//! frames!(World, Camera);
//! let world_from_camera: Transform<Camera, World, So3<f64>> = Transform::new(half_turn);
//! let forward = frames::Vec3::<Camera>::new(Vec3::new(1.0, 0.0, 0.0));
//! let in_world: frames::Vec3<World> = world_from_camera * forward;
//! assert!((in_world.get()[0] + 1.0).abs() < 1e-15);
//!
//! // Trajectories: a C² spline through rotations, with analytic body velocity.
//! let spin = (0..6).map(|k| So3::exp(Vec3::new(0.0, 0.0, 0.2 * k as f64))).collect();
//! let spline = CubicSpline::new(0.0, 0.1, spin);
//! assert!((spline.sample(0.15).velocity[2] - 2.0).abs() < 1e-12);
//! ```
//!
//! Conventions — storage orders, tangent order `[v; ω; σ]`, right perturbation — are fixed
//! in `docs/decisions.md` and summarized in `docs/guide.md`.
#![no_std]

pub use liebe_core as core;
pub use liebe_frames as frames;
pub use liebe_kinematics as kinematics;
#[cfg(feature = "std")]
pub use liebe_optim as optim;
pub use liebe_spline as spline;
