//! Inverse kinematics as manifold least squares on `liebe-optim` (feature `optim`).
//!
//! Where [`Chain::solve_ik`](crate::Chain::solve_ik) follows one damped Jacobian step at a
//! time towards one pose, an [`IkProblem`] states the whole objective and hands it to
//! Levenberg–Marquardt with rollback:
//!
//! - any number of [`Goal`]s on any links of a [`Tree`](crate::Tree): full poses, positions
//!   only or orientations only, each weighted and optionally under a robust loss;
//! - a joint prior towards a rest pose, which resolves redundancy;
//! - joint limits as reflecting charts: the joint value is the solver's coordinate mirrored
//!   off the limits, so iterates never leave them and nothing is clamped;
//! - [`IkProblem::solve_multistart`], since limits split configuration space into basins
//!   that no single local solve can leave.
//!
//! Residuals are right-invariant, `log(T*⁻¹ T)`, and their Jacobians chain the body Jacobian
//! through `J_r⁻¹` and the chart slope; see the `factors` module for the table.

mod chart;
mod factors;
mod goal;
mod problem;

#[cfg(test)]
mod tests;

pub use goal::{Goal, GoalError};
pub use liebe_optim::{Loss, Options};
pub use problem::{IkProblem, IkSolution};
