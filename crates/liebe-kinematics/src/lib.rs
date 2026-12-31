//! Screw-theory kinematics on `liebe-core` (design §6.2).
//!
//! - [`Screw`]: a joint's space-frame screw `S = [v; ω]` (revolute, prismatic, helical),
//!   with its PGA axis line.
//! - [`Chain`]: a serial chain `T(q) = exp(S₁q₁) ⋯ exp(S_N q_N) M`, sized at compile time;
//!   pose, space and body Jacobians in one sweep, and damped least-squares IK.
//! - [`Tree`]: branching chains (hands, skeletons) with every link pose in one pass.
//! - [`analytic`]: closed-form IK from Paden–Kahan / IK-Geo subproblems, with up to eight
//!   solutions for UR-type and spherical-wrist arms.
//! - `optim` (feature `optim`): IK as manifold least squares — many goals, priors and
//!   joint limits as reflecting charts, on Levenberg–Marquardt.
//!
//! No DH parameters, no Euler angles: every joint is one screw, and every query is a product
//! of exponentials.
//!
//! ```
//! use liebe_core::{LieGroup, Se3, So3, Vec3, Vector};
//! use liebe_kinematics::{Chain, IkOptions, Screw};
//!
//! // A planar two-link arm: links of 1 m turning about z.
//! let z = Vec3::new(0.0, 0.0, 1.0);
//! let arm = Chain::new(
//!     [Screw::revolute(z, Vec3::zeros()), Screw::revolute(z, Vec3::new(1.0, 0.0, 0.0))],
//!     Se3::from_rotation_translation(So3::IDENTITY, Vec3::new(2.0, 0.0, 0.0)),
//! );
//!
//! let elbow_up = Vector([0.3, 0.9]);
//! let target = arm.forward(&elbow_up);
//!
//! let mut q = Vector([0.1, 0.5]);
//! let report = arm.solve_ik(&target, &mut q, &IkOptions::default());
//! assert!(report.converged);
//! assert!((arm.forward(&q).translation() - target.translation()).norm() < 1e-9);
//! ```
#![no_std]

extern crate alloc;

pub mod analytic;
mod chain;
mod dense;
mod ik;
#[cfg(feature = "optim")]
pub mod optim;
mod screw;
mod tree;

pub use chain::{Chain, Kinematics};
pub use ik::{IkOptions, IkReport};
pub use screw::Screw;
pub use tree::{JointId, Tree};
