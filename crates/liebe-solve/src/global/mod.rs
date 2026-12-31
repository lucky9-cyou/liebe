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
//! Everything here is `f64`: the certificate compares eigenvalues against `−η` with
//! `η ≈ 1e-6 κ_max`, below what `f32` resolves on graphs of useful size.
//!
//! # Deferred
//! - **SE-Sync for `SE(3)` pose graphs.** Translations enter linearly and can be eliminated
//!   exactly, leaving a rotation problem with data matrix `L + Q̃`,
//!   `Q̃ = Vᵀ Ω V − Vᵀ Ω B (Bᵀ Ω B)⁺ Bᵀ Ω V`. Every application of `Q̃` needs a solve with
//!   the translation Laplacian `Bᵀ Ω B`, which wants a factor-once, solve-many interface
//!   that [`LinearSolver`](crate::LinearSolver) (refactorizing on every solve) does not
//!   have yet. Once it does, `Shonan` runs unchanged on `L + Q̃`.
//! - **Certifiable global inverse kinematics.** Distance-geometric IK (Marić et al. 2021)
//!   is a low-rank Gram-matrix problem and fits the same staircase, but its useful
//!   relaxations (Giamou et al. 2022, convex IK) carry inequality constraints — joint limits —
//!   that a Burer–Monteiro factorization cannot express. They need a conic SDP solver;
//!   Clarabel.rs is the candidate. The intended interface is a `ConicSolver` trait in this
//!   module, with the IK relaxation building its PSD and second-order-cone blocks from a
//!   [`Chain`](liebe::kinematics::Chain); no dependency is added until it exists.

mod eigen;
mod graph;
mod lifted;
mod shonan;
mod trust_region;

pub use eigen::{Eigenpair, smallest_eigenpair, symmetric_eigen};
pub use graph::{Edge, RotationGraph};
pub use shonan::{Certificate, Level, Shonan, ShonanOptions, ShonanSolution};
