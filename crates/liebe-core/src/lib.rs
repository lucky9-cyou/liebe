//! `liebe-core`: Layer 1 math kernel (design doc §3).
//!
//! - [`pga`]: plane-based 3D PGA `R(3,0,1)` — planes, lines, points, motors.
//! - `cga` (feature `cga`, on by default): 3D conformal GA `R(4,1)` — spheres, circles, point
//!   pairs, inversions, similarity versors.
//! - [`so3`], [`se3`], [`sim3`]: Lie groups with exp/log, adjoints, Jacobians.
//! - [`manifold`]: right perturbations on Lie groups and additive updates on vectors.
//! - [`numeric`]: central differences of vector and manifold-valued functions.
//! - [`rot`]: ML rotation representations (`Rot6D`, `Rot9D`) with analytic VJPs.
//! - [`align`]: Kabsch/Umeyama registration of paired points and means of group elements.
//! - [`frames`]: zero-cost compile-time coordinate frames; `FrameTree` with feature `alloc`.
//! - `batch` (feature `alloc`): structure-of-arrays kernels, SIMD with feature `simd`.
//!
//! Conventions are fixed in `docs/decisions.md`; read it before touching the math.
#![no_std]
#![cfg_attr(feature = "simd", feature(portable_simd))]

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("liebe-core needs the `std` or the `libm` feature for transcendental functions");

#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod align;
#[cfg(feature = "alloc")]
pub mod batch;
#[cfg(feature = "cga")]
pub mod cga;
pub mod frames;
pub mod lanes;
pub mod lie;
pub mod linalg;
pub mod manifold;
pub mod numeric;
pub mod pga;
pub mod rot;
pub mod scalar;
pub mod se3;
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
pub use sim3::Sim3;
pub use so3::So3;
