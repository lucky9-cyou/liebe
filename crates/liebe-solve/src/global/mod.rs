//! Global initialization with optimality certificates (design §6.1, roadmap `global`).
//!
//! Local least squares (Levenberg–Marquardt) converges to the nearest critical point, which
//! for rotation averaging with large initial errors can be a non-global one. This module
//! finds — and *proves* — the global minimum of the chordal cost
//!
//! ```text
//! min_{R ∈ SO(3)ⁿ}  Σₑ κₑ ‖R_from R̃ₑ − R_to‖²_F  =  tr(Zᵀ L Z),   Zᵢ = Rᵢᵀ
//! ```
//!
//! with `L` the connection Laplacian of the [`RotationGraph`]:
//!
//! - [`RotationGraph::chordal`]: the linear relaxation, projected onto `SO(3)`; a cheap,
//!   usually good start.
//! - [`Shonan`]: the Riemannian staircase (SE-Sync / Shonan averaging). It optimizes over
//!   `St(3, p)ⁿ` for `p = 3, 4, …` with a trust region, and stops at the first rank whose
//!   critical point satisfies `S = L − Λ ⪰ 0`. That condition proves global optimality of
//!   the semidefinite relaxation, and when the rounded rotations pass it at rank 3 they are
//!   the global minimum of the original problem — [`Certificate::certified`].
//! - [`Shonan::certify`]: the same test for rotations from anywhere, e.g. a local solver.
//!
//! [`SeSync`] solves a [`PoseGraph`] with relative rotations and translations.
//! It eliminates positions by sparse triangular solves, runs the same staircase on
//! the reduced objective and verifies the rounded poses against a dual lower bound.
//!
//! Everything here is `f64`: the certificate compares eigenvalues against `−η` with
//! `η ≈ 1e-6 κ_max`, below what `f32` resolves on graphs of useful size.
//!
//! For bounded inverse kinematics on a serial chain, enable the optional
//! `clarabel` feature and use `ik::global::GlobalIk`. It bounds the chordal
//! pose error with second-order cone relaxations and branch and bound.

mod eigen;
mod graph;
mod lifted;
mod preconditioner;
mod se_sync;
mod shonan;
mod trust_region;

pub use eigen::{Eigenpair, smallest_eigenpair, symmetric_eigen};
pub use graph::{Edge, RotationGraph};
pub use se_sync::{PoseCertificate, PoseGraph, SeSync, SeSyncError, SeSyncSolution};
pub use shonan::{Certificate, Level, Shonan, ShonanOptions, ShonanSolution};
