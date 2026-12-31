//! `liebe`: singularity-free 3D spatial computing.
//!
//! The crate to depend on. It re-exports all of [`liebe_core`] at the root and adds
//! estimation, trajectory and robotics algorithms:
//!
//! - the core: plane-based PGA `R(3,0,1)`, the Lie groups `SO(3)` / `SE(3)` / `SE₂(3)` / `Sim(3)` with
//!   closed-form Jacobians, the `Rot6D` / `Rot9D` learning representations and the
//!   zero-cost coordinate [`frames`];
//! - `cga` (feature `cga`, on by default): conformal geometric algebra `R(4,1)` — spheres,
//!   circles, point pairs, inversions and similarity versors, always written `cga::Point` etc.
//!   because the bare names belong to PGA;
//! - [`estimation`]: a fixed-size invariant Kalman filter on [`Se23`] for IMU and position data;
//! - [`spline`]: continuous-time cumulative B-splines on any Lie group;
//! - [`kinematics`]: product-of-exponentials chains and trees, damped IK and closed-form
//!   Paden–Kahan IK;
//! - [`dynamics`]: rigid-body integrators on `SO(3) × ℝ³` — a variational integrator that
//!   conserves momentum maps, plus Runge–Kutta–Munthe-Kaas and Crouch–Grossman — and
//!   articulated-body dynamics on kinematic trees (RNEA, CRBA, ABA, centroidal momentum).
//!
//! Solvers that need `std` — manifold Levenberg–Marquardt, sparse normal equations, spline
//! fitting and optimization-based IK — live in the `liebe-solve` crate.
//!
//! # Features
//!
//! | Feature | Default | What it enables |
//! | --- | --- | --- |
//! | `std` | yes | Standard floating-point functions |
//! | `libm` | no | Math functions on targets without `std` |
//! | `cga` | yes | Conformal geometry in `liebe::cga` |
//! | `simd` | no | Portable SIMD for the batch kernels |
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
//! use liebe::{LieGroup, Plane, Point, So3, Vec3};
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
//! let world_from_camera: Transform<World, Camera, So3<f64>> = Transform::new(half_turn);
//! let forward = In::<Camera, _>::new(Vec3::new(1.0, 0.0, 0.0));
//! let in_world: In<World, Vec3<f64>> = world_from_camera * forward;
//! assert!((in_world.get()[0] + 1.0).abs() < 1e-15);
//!
//! // Trajectories: a C² spline through rotations, with analytic body velocity.
//! let spin = (0..6).map(|k| So3::exp(Vec3::new(0.0, 0.0, 0.2 * k as f64))).collect();
//! let spline = So3Spline::new(Knots::new(0.0, 0.1, 6), spin);
//! assert!((spline.sample(0.15).velocity[2] - 2.0).abs() < 1e-12);
//! ```
//!
//! Conventions — storage orders, tangent order `[v; ω; σ]`, right perturbation — are fixed
//! in `docs/decisions.md` and summarized in `docs/guide.md`.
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
pub mod spline;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
mod readme {}
