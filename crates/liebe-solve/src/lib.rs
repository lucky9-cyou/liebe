//! `liebe-solve`: the solvers of liebe — nonlinear least squares on manifolds (design §6.1),
//! spline fitting and optimization-based inverse kinematics. Everything here needs `std`.
//!
//! - [`Manifold`](liebe::Manifold): `⊞`/`⊟` with a fixed-size tangent; implemented for `So3`, `Se3`,
//!   `Sim3`, Euclidean [`Vector`](liebe::Vector)s, [`PositiveScalar`], [`S2`] and
//!   [`InverseDepth`].
//! - [`Problem`]: typed variables ([`VarId`]), [`Factor`]s and robust [`Loss`]es.
//! - [`LevenbergMarquardt`]: Nielsen damping behind a [`LinearSolver`]:
//!   [`DenseLdlt`] (default, small problems), [`SparseLdlt`] (block-sparse,
//!   no dependencies) or, with the `faer` feature, `FaerCholesky` (AMD
//!   ordering). The block [`Pattern`] of `H` is computed once per solve.
//! - [`AugmentedLagrangian`]: equality [`Constraint`]s on the same manifold variables.
//! - [`fit`]: fitting continuous-time splines to asynchronous measurements.
//! - [`ik`]: inverse kinematics as manifold least squares — many goals, priors, joint limits,
//!   clearances. The default `rayon` feature solves independent starts in parallel.
//! - [`homotopy`]: polynomial homotopy continuation — linear-product start systems, parameter
//!   homotopies, a Cauchy endgame — and on it [`ik::General6R`], every IK solution of a
//!   general 6R arm.
//! - [`global`]: certifiably correct rotation averaging (chordal initialization, Shonan).
//! - `parry` (feature `parry`): a [`DistanceQuery`](liebe::kinematics::proximity::DistanceQuery)
//!   over `parry3d-f64` shapes, for separation goals against any convex shape or mesh.
//!
//! # Features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | Base | Dense and sparse LDLᵀ, spline fitting, IK, continuation and rotation averaging |
//! | `rayon` (default) | Solve independent IK starts in parallel with deterministic selection |
//! | `faer` | Sparse Cholesky with approximate minimum degree ordering |
//! | `parry` | Distance queries for `parry3d-f64` shapes |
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
mod sparse;
mod values;

pub use alm::{AlmOptions, AlmSummary, AlmTermination, AugmentedLagrangian, Constraint};
pub use factor::{Factor, Jacobians, Keys};
#[cfg(feature = "faer")]
pub use faer_cholesky::FaerCholesky;
pub use linear::{
    Block, DenseLdlt, Factorizations, LinearSolver, NormalMatrix, NotPositiveDefinite,
    SymmetricMatrix,
};
pub use lm::{LevenbergMarquardt, LmOptions, LmSummary, LmTermination};
pub use loss::Loss;
pub use manifold::{InverseDepth, PositiveScalar, S2};
pub use pattern::Pattern;
pub use problem::Problem;
pub use sparse::{SparseLdlt, SparseSymmetric};
pub use values::{Key, Values, VarId};
