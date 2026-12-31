//! Inverse kinematics with limits and task constraints.
//!
//! Where [`Chain::solve_ik`](liebe::kinematics::Chain::solve_ik) follows one damped Jacobian step at a
//! time towards one pose, an [`IkProblem`] states the whole objective and hands it to
//! Levenberg–Marquardt with rollback:
//!
//! - any number of [`Goal`]s on any links of a [`Tree`](liebe::kinematics::Tree): full poses, positions
//!   only or orientations only, each weighted and optionally under a robust loss;
//! - [`Goal::axis`] and [`Goal::look_at`] for pointing, [`Goal::on_line`] and [`Goal::on_plane`]
//!   for placing a tool point, all sharing the [`liebe::kinematics::task`] Jacobians;
//! - [`Goal::relative`] for a two-hand grasp or a fixed link-to-link transform;
//! - [`Goal::separation`]: clearances between links and obstacles through any
//!   [`DistanceQuery`](liebe::kinematics::proximity::DistanceQuery) — the built-in
//!   spheres and capsules, or a collision library such as `parry` (feature `parry`);
//! - [`IkProblem::constraint`] and [`IkProblem::solve_constrained`] impose hard equalities
//!   with the augmented Lagrangian, including rigid grasps between two hands.
//! - a joint prior towards a rest pose, which resolves redundancy;
//! - joint limits as reflecting charts: the joint value is the solver's coordinate mirrored
//!   off the limits, so iterates never leave them and nothing is clamped;
//! - [`IkProblem::solve_multistart`], since limits split configuration space into basins
//!   that no single local solve can leave; for UR-type and spherical-wrist arms,
//!   [`AnalyticSeeds`] supplies one start per closed-form solution, and for any other
//!   six-revolute arm [`General6R`] supplies every solution, by homotopy continuation.
//!
//! Pose goals use the right ⊟ residual `log(T*⁻¹ T)`, the body-frame error. Its Jacobian
//! combines the body Jacobian with `J_r⁻¹` and the joint chart slope.
//!
//! With feature `clarabel`, `ik::global::GlobalIk` bounds the global minimum of a weighted
//! chordal pose distance on a serial chain, with a replayable branch-and-bound certificate.

mod chart;
pub mod closed;
mod factors;
mod framed;
mod general;
mod general_start;
#[cfg(feature = "clarabel")]
pub mod global;
mod goal;
mod problem;
mod seed;

#[cfg(test)]
mod tests;

pub use general::General6R;
pub use goal::{Anchor, Goal, GoalResidual};
pub use problem::{IkProblem, IkSolution};
pub use seed::AnalyticSeeds;
