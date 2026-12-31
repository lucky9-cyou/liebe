//! Sphere angles and signed distances from the exact Lean geometry oracle.

use common::oracle::{self, Case};
use liebe::kinematics::task;
use liebe::{Scalar, Se3, Vec3, Vector};

#[path = "../../liebe-core/tests/common/mod.rs"]
mod common;

/// Read each oracle decimal directly at the precision of the Rust kernel.
trait Replay: Scalar {
    fn input<const N: usize>(case: &Case, key: &str) -> [Self; N];
    fn check<const N: usize>(case: &Case, key: &str, actual: [Self; N], budget: f64);
}

macro_rules! precision {
    ($s:ty, $input:ident, $check:ident) => {
        impl Replay for $s {
            fn input<const N: usize>(case: &Case, key: &str) -> [Self; N] {
                case.$input(key)
            }
            fn check<const N: usize>(case: &Case, key: &str, actual: [Self; N], budget: f64) {
                case.$check(key, actual, budget);
            }
        }
    };
}

precision!(f64, input, check);
precision!(f32, input_f32, check_f32);

// The core oracle's normalized-input budget covers two normalizations, atan2
// and the short products. Check each column separately so the singular
// transverse derivative near π cannot mask an error in another direction.
const NORMALIZED: f64 = 16.0;

fn replay_directions<S: Replay>() {
    for case in &oracle::load("direction").cases {
        let bearing = Vector(S::input(case, "bearing"));
        let [range] = S::input(case, "range");
        let north = Vec3::unit(2);
        let (axis, axis_j) = task::axis_with(&Se3::IDENTITY, bearing, Vec3::zeros(), north);
        let (look, look_j) = task::look_at(&Se3::IDENTITY, north, bearing * range);

        // Interchanging the two directions reverses the residual. The frame
        // of a look-at ray rotates in the opposite sense, cancelling that sign.
        S::check(case, "angle", axis.segment::<2>(3).0, NORMALIZED);
        S::check(case, "angle", (-look).0, NORMALIZED);
        for (i, label) in ["x", "y", "z"].iter().enumerate() {
            let turn = format!("turn_{label}");
            S::check(case, &turn, axis_j.column(3 + i).segment::<2>(3).0, NORMALIZED);
            S::check(case, &turn, look_j.column(3 + i).0, NORMALIZED);
            S::check(case, &format!("move_{label}"), look_j.column(i).0, NORMALIZED);
        }
    }
}

#[test]
fn axis_and_look_at_match_the_polar_differential() {
    replay_directions::<f64>();
}

#[test]
fn axis_and_look_at_match_the_polar_differential_in_f32() {
    replay_directions::<f32>();
}

/// For a fixed transverse offset (x, y), the azimuth is constant and
/// ∂r/∂p_z = (−y, x)/‖target‖². At this offset the squared range rounds to one.
#[test]
fn look_at_keeps_the_axial_slope_next_to_the_antipode() {
    fn check<S: Scalar>() {
        let offset = S::EPSILON;
        let x = S::lit(3.0) * offset;
        let y = S::lit(4.0) * offset;
        let target = Vec3::new(x, y, -S::ONE);
        let (_, jacobian) = task::look_at(&Se3::IDENTITY, Vec3::unit(2), target);
        common::assert_close!(
            jacobian.column(2),
            Vector([-y, x]),
            NORMALIZED * (S::EPSILON * y).to_f64(),
        );
    }
    check::<f32>();
    check::<f64>();
}
