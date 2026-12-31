//! Fixed-size 3D geometry and Lie groups for `f32` and `f64`, usable without an allocator.
//!
//! # Move a point between coordinate systems
//!
//! A camera sits two metres above the origin, rotated a quarter turn about the world z-axis.
//! A point one metre along its x-axis has world coordinates `(0, 1, 2)`.
//!
//! ```
//! use liebe_core::{LieGroup, Point, Se3, So3, Vec3};
//!
//! let yaw = Vec3::new(0.0, 0.0, core::f64::consts::FRAC_PI_2);
//! let world_from_camera = Se3::new(So3::exp(yaw), Vec3::new(0.0, 0.0, 2.0));
//! let camera_point = Point::new(1.0, 0.0, 0.0);
//! let world_point = world_from_camera * camera_point;
//! // Two ulps at the camera height cover the quarter turn and its inverse.
//! let tolerance = 2.0 * f64::EPSILON * 2.0;
//! assert!((world_point.xyz() - Vec3::new(0.0, 1.0, 2.0)).norm() < tolerance);
//!
//! let recovered = world_from_camera.inverse() * world_point;
//! assert!((recovered.xyz() - camera_point.xyz()).norm() < tolerance);
//! ```
//!
//! # Modules
//!
//! - [`so3`], [`se3`] and [`sim3`] implement the [Lie group traits](lie) for rotations,
//!   rigid motions and similarities. [`manifold`] defines right perturbations.
//! - [`se23`] pairs the same rotation with both velocity and position for navigation.
//! - [`frames`] checks coordinate systems at compile time.
//! - [`pga`] provides planes, lines, points and motors.
//! - `cga` adds conformal geometry for spheres, circles, point pairs and inversions.
//! - `batch` applies rotations and motors to columns of coordinates.
//! - [`align`] registers paired point sets and computes weighted means of group elements.
//! - [`rot`] provides [`Rot6D`] and [`Rot9D`] with analytic vector–Jacobian products.
//! - [`linalg`] supplies vectors and row-major matrices. [`numeric`] computes central differences.
//! - [`scalar`] defines precision thresholds. [`series`] evaluates coefficients near removable
//!   singularities using the same [`lanes`] operations on scalars and batches.
//!
//! # Features
//!
//! Enable at least one of `std` and `libm`. For an allocator-free build, disable the default
//! features and enable `libm`.
//!
//! | Feature | Default | Effect |
//! | --- | --- | --- |
//! | `std` | Yes | Uses standard library math and enables `alloc`. |
//! | `alloc` | Via `std` | Enables `batch` and the runtime `frames::FrameTree`. |
//! | `libm` | No | Provides math functions when `std` is off. |
//! | `glam` | No | Enables `interop` conversions with glam vectors, matrices and transforms. |
//! | `nalgebra` | No | Enables `interop` conversions with fixed-size nalgebra types. |
//! | `simd` | No | Enables nightly portable SIMD for lane operations and batch kernels. |
//! | `cga` | Yes | Enables the `cga` module for conformal geometry in `R(4,1)`. |
//! | `serde` | No | Serializes fixed-size geometry and static frame tags without an allocator. |
#![cfg_attr(feature = "serde", doc = include_str!("serialization.md"))]
#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(feature = "simd", feature(portable_simd))]

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("liebe-core needs the `std` or the `libm` feature for transcendental functions");

#[cfg(feature = "std")]
extern crate std;

// With both backends enabled, the scalar methods use std.
#[cfg(all(feature = "std", feature = "libm"))]
use libm as _;

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod align;
#[cfg(feature = "alloc")]
pub mod batch;
#[cfg(feature = "cga")]
pub mod cga;
pub mod frames;
#[cfg(any(feature = "glam", feature = "nalgebra"))]
pub mod interop;
pub mod lanes;
pub mod lie;
pub mod linalg;
pub mod manifold;
pub mod numeric;
pub mod pga;
pub mod rot;
pub mod scalar;
pub mod se23;
pub mod se3;
#[cfg(feature = "serde")]
mod serialization;
pub mod series;
pub mod sim3;
pub mod so3;

pub use lie::{LieAlgebra, LieGroup, LieJacobian};
pub use linalg::{Mat3, Matrix, Vec3, Vector};
pub use manifold::{Manifold, Tangent};
pub use pga::{Bivector, Line, Motor, Plane, Point, Reflect};
pub use rot::{Rot6D, Rot9D};
pub use scalar::Scalar;
pub use se3::Se3;
pub use se23::Se23;
pub use sim3::Sim3;
pub use so3::So3;
