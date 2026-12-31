//! Screw-theory kinematics (design §6.2).
//!
//! - [`Screw`]: a joint's space-frame screw `S = [v; ω]` (revolute, prismatic, helical),
//!   with its PGA axis line.
//! - [`Chain`]: a serial chain `T(q) = exp(S₁q₁) ⋯ exp(S_N q_N) M`, sized at compile time;
//!   pose, space and body Jacobians in one sweep, and damped least-squares IK.
//! - [`FramedChain`]: the same operations checked against base and tool frame tags.
//! - [`Tree`]: branching chains (hands, skeletons) with every link pose in one pass.
//! - [`task`]: geometric task residuals and their right-perturbation Jacobians.
//! - [`differential`]: bounded joint velocities from geometric tasks and a fixed-size convex QP.
//! - [`proximity`]: signed distances between posed shapes, with gradients, through the
//!   [`DistanceQuery`](proximity::DistanceQuery) hook that external collision libraries
//!   can implement.
//! - [`analytic`]: closed-form IK from Paden–Kahan / IK-Geo subproblems, with up to eight
//!   solutions for UR-type, spherical-wrist and seven-axis SRS arms.
//!
//! IK as manifold least squares — many goals, priors, joint limits as reflecting charts —
//! needs `std` and lives in `liebe_solve::ik`.
//!
//! No DH parameters, no Euler angles: every joint is one screw, and every query is a product
//! of exponentials.
//!
//! ```
//! use liebe::{Se3, So3, Vec3, Vector, assert_close};
//! use liebe::kinematics::{Chain, IkOptions, Screw};
//!
//! // A planar two-link arm: links of 1 m turning about z.
//! let z = Vec3::new(0.0, 0.0, 1.0);
//! let arm = Chain::new(
//!     [Screw::revolute(z, Vec3::zeros()), Screw::revolute(z, Vec3::new(1.0, 0.0, 0.0))],
//!     Se3::new(So3::IDENTITY, Vec3::new(2.0, 0.0, 0.0)),
//! );
//!
//! let elbow_up = Vector([0.3, 0.9]);
//! let target = arm.forward(&elbow_up);
//!
//! let mut q = Vector([0.1, 0.5]);
//! let options = IkOptions::default();
//! let report = arm.solve_ik(&target, &mut q, &options);
//! assert!(report.converged());
//! // The damped inverse can amplify rounding by up to 1/(2λ) on this 2 m arm.
//! let tolerance = 32.0 * f64::EPSILON * 2.0 / (2.0 * options.translation_damping);
//! assert_close!((arm.forward(&q).translation() - target.translation()).norm(), 0.0, tolerance);
//! ```
pub mod analytic;
mod chain;
mod dense;
pub mod differential;
mod framed;
mod ik;
pub mod proximity;
mod screw;
pub mod task;
mod tree;

pub use chain::{Chain, Kinematics};
pub use framed::{FramedChain, FramedKinematics};
pub use ik::{IkOptions, IkReport};
use liebe_core::Scalar;
pub use screw::Screw;
pub use tree::{JointId, LinkKinematics, Tree, TreeError};

/// Whether `lower ≤ q ≤ upper` admits at least one finite joint coordinate `q`.
///
/// Use `−∞` for no lower limit and `+∞` for no upper limit. Equal finite
/// bounds fix the joint. Reversed bounds, NaNs and equal infinities are invalid.
///
/// ```
/// use liebe::kinematics::valid_joint_limits;
///
/// assert!(valid_joint_limits(0.0, f32::INFINITY));
/// assert!(valid_joint_limits(0.5, 0.5));
/// assert!(!valid_joint_limits(f32::INFINITY, f32::INFINITY));
/// ```
#[inline]
pub fn valid_joint_limits<S: Scalar>(lower: S, upper: S) -> bool {
    lower <= upper && lower < S::INFINITY && upper > -S::INFINITY
}
