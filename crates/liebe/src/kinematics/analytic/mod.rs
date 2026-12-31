//! Closed-form inverse kinematics from geometric subproblems.
//!
//! Every revolute-arm IK below is a short sequence of questions about rotating vectors about
//! axes (Paden–Kahan subproblems 1–3, and 4–6 from Elias & Wen, *IK-Geo*, 2022). The first
//! four have at most two answers in closed form; SP5 and SP6 reduce to a quartic, solved by
//! root isolation ([`real_roots`]) rather than the fragile closed-form quartic formula:
//!
//! | | Find | such that | Answers |
//! | :--- | :--- | :--- | :---: |
//! | [`rotate_onto`] (SP1) | `θ` | `R(k, θ) p₁ = p₂` | 1 |
//! | [`rotate_both_onto`] (SP2) | `θ₁, θ₂` | `R(k₁, θ₁) p₁ = R(k₂, θ₂) p₂` | 2 |
//! | [`rotate_to_distance`] (SP3) | `θ` | `‖R(k, θ) p₁ − p₂‖ = d` | 2 |
//! | [`rotate_into_plane`] (SP4) | `θ` | `hᵀ R(k, θ) p = d` | 2 |
//! | [`rotate_three_onto`] (SP5) | `θ₁, θ₂, θ₃` | `p₀ + R(k₁, θ₁) p₁ = R(k₂, θ₂)(p₂ + R(k₃, θ₃) p₃)` | 4 |
//! | [`rotate_pairs_into_planes`] (SP6) | `θ₁, θ₂` | `Σ hᵢᵀ R(kᵢ, θ) pᵢ = dⱼ`, two equations | 4 |
//!
//! [`SphericalWrist`] uses SP5 for the position of the common centre of axes 4–6.
//! [`ThreeParallel`] uses SP6 when axes 2–4 are parallel and the wrist is offset.
//! Both return up to eight configurations. Extra geometric constraints reduce
//! these equations to SP1–SP4 on PUMA and UR arms, respectively. See
//! [Elias & Wen, *IK-Geo*, §IV](https://arxiv.org/pdf/2211.05737).
//!
//! The six-joint solvers return exact branches first. When no branch reaches
//! the target, [`Fit::LeastSquares`] identifies approximate configurations from
//! the individual subproblems. A degenerate system can have no isolated roots.
//!
//! [`SevenSrs`] solves a seven-joint arm at a specified swivel angle and finds
//! the intervals of admissible swivel analytically.
//! [`SevenOffset`] fixes the seventh joint to handle a wrist offset as on the Franka Panda.
//!
//! All solvers work in `no_std` without heap allocation and store their answers
//! in fixed-capacity [`Solutions`] for joint angles and [`Intervals`] for feasible swivels.
//!
//! ```
//! use liebe::{Se3, So3, Vec3, Vector};
//! use liebe::kinematics::analytic::{Fit, SphericalWrist};
//! use liebe::kinematics::{Chain, Screw};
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
//!     Se3::new(So3::IDENTITY, wrist + x * 0.1),
//! );
//!
//! let q = Vector([0.4_f64, -0.3, 0.8, 0.2, 0.6, -1.1]);
//! let solutions = SphericalWrist::new(&arm).unwrap().solve(&arm.forward(&q));
//! assert_eq!(solutions.fit(), Fit::Exact);
//! // Forward sweep and angular decomposition away from singularities.
//! let tolerance = 256.0 * f64::EPSILON * q.norm();
//! assert!(solutions.iter().any(|s| (s - q).norm() < tolerance));
//! ```

mod arm;
mod polynomial;
mod solutions;
mod subproblem;

pub use arm::{
    Interval, Intervals, SevenOffset, SevenSrs, SphericalWrist, StructureError, ThreeParallel,
};
pub use polynomial::real_roots;
pub use solutions::{Fit, Solutions};
pub use subproblem::{
    rotate_both_onto, rotate_into_plane, rotate_onto, rotate_pairs_into_planes, rotate_three_onto,
    rotate_to_distance,
};
