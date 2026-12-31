//! Typed geometry, trajectories, kinematics, dynamics and state estimation for 3D robots.
//!
//! This crate re-exports `liebe_core`. Use [`frames`] for coordinate systems,
//! [`pga`] for planes, lines and points, or the optional `cga` module for spheres and circles.
//! [`So3`], [`Se3`], [`Se23`] and [`Sim3`] share the same [`LieGroup`] operations.
//!
//! - [`spline`] evaluates cubic Lie group trajectories, body derivatives and control Jacobians.
//! - [`kinematics`] models serial chains and trees. Choose damped least squares,
//!   [analytic IK](kinematics::analytic) or [bounded velocity IK](kinematics::differential).
//! - [`dynamics`] integrates rigid bodies. Its [multibody](dynamics::multibody) module
//!   computes inverse and forward dynamics, the mass matrix and centroidal momentum.
//! - The optional `model` module loads named links, joint limits and inertias from XML.
//! - [`estimation`] fuses IMU, absolute position and foot contact measurements on [`Se23`].
//!
//! For sparse optimization, hard constraints, closed chains and spline fitting, use
//! `liebe-solve` with `std`.
//!
//! # Features
//!
//! | Feature | Default | What it enables |
//! | --- | --- | --- |
//! | `std` | yes | Standard floating-point functions |
//! | `libm` | no | Math functions on targets without `std` |
//! | `glam` | no | Vector, matrix and Lie group conversions with glam |
//! | `nalgebra` | no | Fixed-size vector, matrix and Lie group conversions with nalgebra |
//! | `cga` | yes | Conformal geometry in `liebe::cga` |
//! | `simd` | no | Portable SIMD for the batch kernels |
//! | `serde` | no | Checked serialization of fixed-size [core geometry](liebe_core) and static frame tags |
//! | `urdf` | no | Fixed-base URDF import with `model::RobotModel` |
//! | `mjcf` | no | Fixed-base MJCF import with `model::RobotModel` |
//!
//! This crate always enables `liebe-core/alloc`. For bare-metal builds with no allocator,
//! use `liebe-core` with `default-features = false` and `features = ["libm"]`.
//!
//! # Example
//!
//! ```
//! use core::f64::consts::PI;
//!
//! use liebe::frames::{In, Transform, frames};
//! use liebe::spline::{Knots, So3Spline};
//! use liebe::{LieGroup, Plane, Point, So3, Vec3, assert_close};
//!
//! // The principal logarithm includes a half turn.
//! let half_turn = So3::exp(Vec3::new(0.0, 0.0, PI));
//! // Allow two ulps at π for the exp/log round trip.
//! assert_close!(half_turn.log().norm(), PI, 4.0 * f64::EPSILON);
//!
//! // Intersect three planes to find a corner.
//! let (x1, y2, z0) = (
//!     Plane::new(1.0, 0.0, 0.0, -1.0),
//!     Plane::new(0.0, 1.0, 0.0, -2.0),
//!     Plane::new(0.0, 0.0, 1.0, 0.0),
//! );
//! let corner = z0 ^ (x1 ^ y2);
//! assert_eq!(corner.xyz(), Point::new(1.0, 2.0, 0.0).xyz());
//!
//! // Express the camera direction in the world frame.
//! frames!(World, Camera);
//! let world_from_camera: Transform<World, Camera, So3<f64>> = Transform::new(half_turn);
//! let forward = In::<Camera, _>::new(Vec3::new(1.0, 0.0, 0.0));
//! let in_world: In<World, Vec3<f64>> = world_from_camera * forward;
//! assert_close!(in_world.get()[0], -1.0, 4.0 * f64::EPSILON);
//!
//! // Sample a C² rotation spline with analytic body velocity.
//! let spin = (0..6).map(|k| So3::exp(Vec3::new(0.0, 0.0, 0.2 * f64::from(k)))).collect();
//! let spline = So3Spline::new(Knots::new(0.0, 0.1, 6), spin);
//! // Three increments share a span of 0.1 s, which scales the derivative by ten.
//! assert_close!(spline.sample(0.15).velocity()[2], 2.0, 3.0 * 10.0 * 4.0 * f64::EPSILON);
//! ```
//!
//! See the [guide](https://github.com/lucky9-cyou/liebe/blob/main/docs/guide.md) for frame
//! conventions, tangent order and right perturbations.
#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
// Unit tests replay Lean oracle fixtures from disk.
#[cfg(test)]
#[macro_use]
extern crate std;

pub use liebe_core::*;

pub mod dynamics;
pub mod estimation;
pub mod kinematics;
#[cfg(any(feature = "urdf", feature = "mjcf"))]
pub mod model;
pub mod spline;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
mod readme {}

#[cfg(doctest)]
#[doc = include_str!("../../../docs/guide.md")]
mod guide {}
