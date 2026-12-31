//! Global initialization with optimality certificates (design §6.1, roadmap `global`).
//!
//! Local least squares (Levenberg–Marquardt) converges to the nearest critical point, which
//! for rotation averaging with large initial errors can be a non-global one. This module
//! seeks the global minimum of the chordal cost and tests a numerical bound on suboptimality.
//!
//! ```text
//! min_{R ∈ SO(3)ⁿ}  Σₑ κₑ ‖R_from R̃ₑ − R_to‖²_F  =  tr(Zᵀ L Z),   Zᵢ = Rᵢᵀ
//! ```
//!
//! Here `L` is the connection Laplacian of the [`RotationGraph`].
//!
//! - [`RotationGraph::chordal`]: the linear relaxation, projected onto `SO(3)`; a cheap,
//!   usually good start.
//! - [`Shonan`]: the Riemannian staircase (SE-Sync / Shonan averaging). It optimizes over
//!   `St(3, p)ⁿ` for `p = 3, 4, …` with a trust region. The numerical certificate tests
//!   `S + η I ≻ 0` for `S = L − Λ`. At rank three this bounds the possible improvement
//!   of the rotations by `3nη` in exact arithmetic. A positive shift can accept
//!   rotations that have yet to reach a stationary point.
//! - [`Shonan::certify`]: the same test for rotations from anywhere, e.g. a local solver.
//!
//! [`SeSync`] solves a [`PoseGraph`] with relative rotations and translations.
//! It eliminates positions by sparse triangular solves, runs the same staircase on
//! the reduced objective and verifies the rounded poses against a dual lower bound.
//!
//! The default shift is `η = 1e-6 κ_max`. The tests use positive pivots from
//! an `f64` factorization and are subject to rounding and conditioning.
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

pub(crate) use eigen::binary_scale;
pub use eigen::{Eigenpair, smallest_eigenpair, symmetric_eigen};
pub use graph::{Edge, RotationGraph};
pub use se_sync::{PoseCertificate, PoseGraph, SeSync, SeSyncError, SeSyncSolution};
pub use shonan::{Certificate, Level, Shonan, ShonanOptions, ShonanSolution};

/// Neumaier summation for costs and dual traces. Many individual terms can be
/// smaller than half an ulp of the running total but exceed the gap budget together.
fn compensated_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut correction = 0.0;
    for term in terms {
        let next = sum + term;
        if next.is_finite() {
            correction +=
                if sum.abs() >= term.abs() { (sum - next) + term } else { (term - next) + sum };
        }
        sum = next;
    }
    sum + correction
}
