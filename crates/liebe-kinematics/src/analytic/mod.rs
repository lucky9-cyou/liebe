//! Closed-form inverse kinematics from geometric subproblems.
//!
//! Every revolute-arm IK below is a short sequence of four questions about rotating vectors
//! about axes (Paden–Kahan subproblems 1–3, and subproblem 4 from Elias & Wen, *IK-Geo*,
//! 2022). Each has at most two answers and closed-form solutions:
//!
//! | | Find | such that |
//! | :--- | :--- | :--- |
//! | [`rotate_onto`] (SP1) | `θ` | `R(k, θ) p₁ = p₂` |
//! | [`rotate_both_onto`] (SP2) | `θ₁, θ₂` | `R(k₁, θ₁) p₁ = R(k₂, θ₂) p₂` |
//! | [`rotate_to_distance`] (SP3) | `θ` | `‖R(k, θ) p₁ − p₂‖ = d` |
//! | [`rotate_into_plane`] (SP4) | `θ` | `hᵀ R(k, θ) p = d` |
//!
//! When a subproblem has no exact answer, it returns the least-squares one and says so through
//! [`Fit`], so an unreachable target still yields the closest configuration instead of NaN.
//!
//! The arm solvers [`SphericalWrist`] (two parallel axes and a spherical wrist: PUMA, KUKA,
//! ABB) and [`ThreeParallel`] (the UR family) return up to eight configurations.
//!
//! Everything is `no_std`, allocation-free and branch-light: solution sets live in
//! fixed-capacity [`Solutions`].
//!
//! ```
//! use liebe_core::{Se3, So3, Vec3, Vector};
//! use liebe_kinematics::analytic::{Fit, SphericalWrist};
//! use liebe_kinematics::{Chain, Screw};
//!
//! let (x, y, z) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
//! let wrist = Vec3::new(0.9, 0.0, 1.2);
//! let arm = Chain::new(
//!     [
//!         Screw::revolute(z, Vec3::zeros()),
//!         Screw::revolute(y, Vec3::new(0.1, 0.0, 0.5)),
//!         Screw::revolute(y, Vec3::new(0.1, 0.0, 1.2)),
//!         Screw::revolute(x, wrist),
//!         Screw::revolute(y, wrist),
//!         Screw::revolute(x, wrist),
//!     ],
//!     Se3::from_rotation_translation(So3::IDENTITY, wrist + x * 0.1),
//! );
//!
//! let q = Vector([0.4, -0.3, 0.8, 0.2, 0.6, -1.1]);
//! let solutions = SphericalWrist::new(&arm).unwrap().solve(&arm.forward(&q));
//! assert_eq!(solutions.fit(), Fit::Exact);
//! assert!(solutions.iter().any(|s| (s - q).norm() < 1e-9));
//! ```

mod arm;
mod solutions;
mod subproblem;

pub use arm::{SphericalWrist, Structure, ThreeParallel};
pub use solutions::{Fit, Solutions};
pub use subproblem::{rotate_both_onto, rotate_into_plane, rotate_onto, rotate_to_distance};
