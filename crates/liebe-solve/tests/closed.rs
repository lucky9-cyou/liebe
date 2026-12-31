//! Parallel mechanisms checked against independent coordinates and force balances.

#[path = "closed/ankle.rs"]
mod ankle;
#[path = "closed/four_bar.rs"]
mod four_bar;
#[path = "closed/slides.rs"]
mod slides;
#[path = "closed/weld.rs"]
mod weld;

use liebe::dynamics::multibody::SpatialInertia;
use liebe::kinematics::{JointId, Screw, Tree};
use liebe::numeric::central_difference;
use liebe::{LieGroup, Mat3, Matrix, Se3, So3, Vec3, Vector, assert_close};
use liebe_solve::AugmentedLagrangian;
use liebe_solve::ik::closed::{ClosedChain, ClosureError, ConstrainedAcceleration};

const X: Vec3<f64> = Vector([1.0, 0.0, 0.0]);
const Y: Vec3<f64> = Vector([0.0, 1.0, 0.0]);
const Z: Vec3<f64> = Vector([0.0, 0.0, 1.0]);

const EPS: f64 = f64::EPSILON;
// At unit scale h³ ≈ ε. Allow ε/h for O(h²) truncation and four
// more for differencing rounded poses, attachment points and lengths.
const H: f64 = 6.0e-6;
const DIFFERENCE_TOLERANCE: f64 = 5.0 * EPS / H;
// Two passes of orthogonalization on up to four unit-scale coordinates.
const BASIS_TOLERANCE: f64 = 64.0 * EPS;
// The default assembly gap is 64ε in units of the characteristic length.
const ASSEMBLY_TOLERANCE: f64 = 64.0 * EPS;
// These regular IK targets have an exact zero-cost solution. Budget one
// assembly gap per row and coordinate of the largest (4 × 4) joint solve.
const IK_TOLERANCE: f64 = 16.0 * ASSEMBLY_TOLERANCE;

fn check_rows<const R: usize, const N: usize>(chain: &ClosedChain<f64, N>, q: Vector<f64, N>) {
    let rows = chain.linearize(&q).unwrap();
    assert_eq!(rows.len(), R);
    let analytic = Matrix::<_, R, N>::from_fn(|i, j| rows[i].jacobian()[j]);
    let numeric = central_difference(
        |delta| {
            let perturbed = chain.linearize(&(q + delta)).unwrap();
            Vector::from_fn(|i| perturbed[i].residual())
        },
        H,
    );
    assert_close!(analytic, numeric, DIFFERENCE_TOLERANCE);
}
