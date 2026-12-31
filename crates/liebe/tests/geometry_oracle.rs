//! Sphere angles and signed distances from the exact Lean geometry oracle.

use common::oracle::{self, Case};
use liebe::kinematics::proximity::{Capsule, Shape, ShapePair, Sphere};
use liebe::kinematics::task;
use liebe::{Scalar, Se3, So3, Vec3, Vector};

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

fn posed_shape<S: Replay>(case: &Case, side: &str) -> (Se3<S>, Shape<S>) {
    let rotation = So3::from_quaternion(S::input(case, &format!("quaternion_{side}")));
    let translation = Vector(S::input(case, &format!("translation_{side}")));
    let start = Vector(S::input(case, &format!("start_{side}")));
    let end = Vector(S::input(case, &format!("end_{side}")));
    let [radius] = S::input(case, &format!("radius_{side}"));
    let shape = if start == end {
        Sphere::new(start, radius).into()
    } else {
        Capsule::new(start, end, radius).into()
    };
    (Se3::new(rotation, translation), shape)
}

fn replay_contacts<S: Replay>() {
    const DIVIDED: f64 = 8.0;
    for case in &oracle::load("proximity").cases {
        let (pose_a, a) = posed_shape::<S>(case, "a");
        let (pose_b, b) = posed_shape::<S>(case, "b");
        let contact = ShapePair::new(a, b).contact(&pose_a, &pose_b);
        // Signed permutations, core witnesses and lengths are small dyadics.
        // The oblique unit normal adds a division, then a short product and sum.
        S::check(case, "distance", [contact.distance()], 0.0);
        S::check(case, "normal", contact.normal().0, DIVIDED);
        S::check(case, "point_a", contact.point_a().0, DIVIDED);
        S::check(case, "point_b", contact.point_b().0, DIVIDED);

        // Lean evaluates the body wrench at the core. Rust transforms the surface
        // witness back to the body and projects its velocity onto the normal.
        let [ga, gb] = contact.gradient(&pose_a, &pose_b);
        S::check(case, "gradient_a", ga.0, NORMALIZED);
        S::check(case, "gradient_b", gb.0, NORMALIZED);
    }
}

#[test]
fn contacts_and_body_gradients_match_the_supporting_planes() {
    replay_contacts::<f64>();
}

#[test]
fn contacts_and_body_gradients_match_the_supporting_planes_in_f32() {
    replay_contacts::<f32>();
}
