//! Nonlinear least squares on manifolds, trajectory fitting and inverse kinematics with `std`.
//!
//! Build a [`Problem`] from typed [`VarId`]s, [`Factor`]s and robust [`Loss`]es.
//! Variables implement [`Manifold`](liebe::Manifold), including [`S2`], [`PositiveScalar`],
//! [`InverseDepth`] and the Lie groups in `liebe`. Use [`check`] to verify Jacobians.
//!
//! - [`LevenbergMarquardt`] builds the block [`Pattern`] once per solve. Choose [`DenseLdlt`],
//!   [`SparseLdlt`] or `FaerCholesky` as the [`LinearSolver`]. All three implement
//!   [`ReusableLinearSolver`] for repeated solves with a fixed matrix.
//! - [`AugmentedLagrangian`] adds equality [constraints](Constraint) to the same variables.
//! - [`calibration`] estimates hand–eye and robot–world transforms.
//! - [`fit`] estimates continuous-time splines from asynchronous observations.
//! - [`ik`] handles joint limits, priors, clearances and relative goals. [`ik::closed`]
//!   covers loop closure, projected Jacobians and constrained dynamics. The optional
//!   `parry` module provides a [distance query](liebe::kinematics::proximity::DistanceQuery).
//! - [`homotopy`] tracks polynomial systems and underlies [`ik::General6R`].
//! - [`global`] solves rotation averaging and pose graphs with Shonan and SE-Sync certificates.
//!
//! # Features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | Base | Dense and sparse LDLᵀ, calibration, spline fitting, IK, continuation, rotation averaging and pose graphs |
//! | `rayon` (default) | Parallel IK starts and homotopy paths with deterministic selection and ordering |
//! | `faer` | Sparse Cholesky with approximate minimum degree ordering |
//! | `parry` | Distance queries for `parry3d-f64` shapes |
//! | `clarabel` | SOCP relaxations and verifiable global bounds for joint-limited IK |
//!
//! # Fit a rotation with a Huber loss
//!
//! ```
//! use liebe::{LieGroup, LieJacobian, So3, Vector};
//! use liebe_solve::{Factor, Jacobians, Keys, LevenbergMarquardt, Loss, Problem, Values, VarId};
//!
//! struct Prior { rotation: VarId<So3<f64>>, measured: So3<f64> }
//!
//! impl Factor<f64, 3> for Prior {
//!     fn keys(&self) -> impl Keys { self.rotation }
//!     fn residual(&self, x: &Values<f64>) -> Vector<f64, 3> {
//!         (self.measured.inverse() * x[self.rotation]).log()
//!     }
//!     fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 3>) {
//!         j.set(self.rotation, So3::right_jacobian_inv(self.residual(x)));
//!     }
//! }
//!
//! let measured = So3::exp(Vector([0.3, -1.2, 2.0]));
//! let mut problem = Problem::new();
//! let rotation = problem.add_variable(So3::IDENTITY);
//! problem.add_robust_factor(Prior { rotation, measured }, Loss::Huber(0.1));
//!
//! let summary = LevenbergMarquardt::default().solve(&mut problem);
//! assert!(summary.converged());
//! assert!((measured.inverse() * problem[rotation]).angle() < 1e-9);
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

mod alm;
pub mod calibration;
pub mod check;
mod factor;
#[cfg(feature = "faer")]
mod faer_cholesky;
pub mod fit;
pub mod global;
pub mod homotopy;
pub mod ik;
mod linear;
mod lm;
mod loss;
mod manifold;
#[cfg(feature = "parry")]
pub mod parry;
mod pattern;
mod problem;
mod scaled;
mod sparse;
mod values;

pub use alm::{AlmOptions, AlmSummary, AlmTermination, AugmentedLagrangian, Constraint};
pub use factor::{Factor, Jacobians, Keys};
#[cfg(feature = "faer")]
pub use faer_cholesky::{FaerCholesky, FaerFactors};
pub use linear::{
    Block, DenseFactors, DenseLdlt, Factorization, Factorizations, LinearSolver, NormalMatrix,
    NotPositiveDefinite, ReusableLinearSolver, SymmetricMatrix,
};
pub use lm::{LevenbergMarquardt, LmOptions, LmSummary, LmTermination};
pub use loss::Loss;
pub use manifold::{InverseDepth, PositiveScalar, S2};
pub use pattern::Pattern;
pub use problem::Problem;
pub use sparse::{SparseFactors, SparseLdlt, SparseSymmetric};
pub use values::{Key, Values, VarId};
