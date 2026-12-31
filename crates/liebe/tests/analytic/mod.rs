//! Round-trip checks for the six- and seven-axis analytic solvers.

use liebe::kinematics::Chain;
use liebe::kinematics::analytic::Solutions;
use liebe::{LieGroup, Se3, Vector, assert_close};

/// Largest absolute joint error modulo full turns.
fn joint_gap<const N: usize>(q: Vector<f64, N>, other: Vector<f64, N>) -> f64 {
    (q - other).map(|d| d.sin().atan2(d.cos())).max_abs()
}

/// At a tangency, 1 − cos δ ≈ δ²/2. About 16ε of rounding in the
/// normalized height can therefore move a root by nearly 6√ε radians.
pub(super) fn angular_resolution() -> f64 {
    6.0 * f64::EPSILON.sqrt()
}

pub(super) fn same_angles<const N: usize>(q: Vector<f64, N>, other: Vector<f64, N>) -> bool {
    joint_gap(q, other) < angular_resolution()
}

#[track_caller]
pub(super) fn assert_distinct<const N: usize>(roots: &Solutions<Vector<f64, N>, 8>) {
    // Two independently rounded roots can each move by 4√ε at an 8ε fold.
    let separation = 8.0 * f64::EPSILON.sqrt();
    for (i, q) in roots.iter().enumerate() {
        for other in roots.iter().take(i) {
            assert!(joint_gap(q, other) > separation, "duplicate branches {q:?} and {other:?}");
        }
    }
}

#[track_caller]
pub(super) fn assert_pose<const N: usize>(
    arm: &Chain<f64, N>,
    target: Se3<f64>,
    q: Vector<f64, N>,
) {
    // Forward error remains linear in ε even at a fold. Allow 64ε each for
    // two screw sweeps, the decomposition and log, scaled by the tool reach.
    let scale = 1.0 + target.translation().norm();
    let error = (arm.forward(&q).inverse() * target).log().norm();
    assert_close!(error, 0.0, 256.0 * f64::EPSILON * scale, "joints {q:?}");
}
