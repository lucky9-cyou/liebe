//! Sphere angles and signed distances from the exact Lean geometry oracle.

use common::oracle::{self, Case, Precision};
use liebe::kinematics::proximity::{Capsule, Shape, ShapePair, Sphere};
use liebe::kinematics::task;
use liebe::{Scalar, Se3, So3, Vec3, Vector};

#[path = "../../liebe-core/tests/common/mod.rs"]
mod common;

// The core oracle's normalized-input budget covers two normalizations, atan2
// and the short products. Check each column separately so the singular
// transverse derivative near π cannot mask an error in another direction.
const NORMALIZED: f64 = 16.0;

fn replay_directions<S: Precision>() {
    for case in &oracle::load("direction").cases {
        let bearing = Vector(case.input_as::<S, _>("bearing"));
        let [range] = case.input_as::<S, _>("range");
        let north = Vec3::unit(2);
        let (axis, axis_j) = task::axis_with(&Se3::IDENTITY, bearing, Vec3::zeros(), north);
        let (look, look_j) = task::look_at(&Se3::IDENTITY, north, bearing * range);

        // Interchanging the two directions reverses the residual. The frame
        // of a look-at ray rotates in the opposite sense, cancelling that sign.
        case.check("task::axis_with", "angle", axis.segment::<2>(3).0, NORMALIZED);
        case.check("task::look_at", "angle", (-look).0, NORMALIZED);
        for (i, label) in ["x", "y", "z"].iter().enumerate() {
            let turn = format!("turn_{label}");
            case.check(
                "task::axis_with",
                &turn,
                axis_j.column(3 + i).segment::<2>(3).0,
                NORMALIZED,
            );
            case.check("task::look_at", &turn, look_j.column(3 + i).0, NORMALIZED);
            case.check("task::look_at", &format!("move_{label}"), look_j.column(i).0, NORMALIZED);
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

fn posed_shape<S: Precision>(case: &Case, side: &str) -> (Se3<S>, Shape<S>) {
    let rotation = So3::from_quaternion(case.input_as::<S, _>(&format!("quaternion_{side}")));
    let translation = Vector(case.input_as::<S, _>(&format!("translation_{side}")));
    let start = Vector(case.input_as::<S, _>(&format!("start_{side}")));
    let end = Vector(case.input_as::<S, _>(&format!("end_{side}")));
    let [radius] = case.input_as::<S, _>(&format!("radius_{side}"));
    let shape = if start == end {
        Sphere::new(start, radius).into()
    } else {
        Capsule::new(start, end, radius).into()
    };
    (Se3::new(rotation, translation), shape)
}

fn replay_contacts<S: Precision>() {
    const DIVIDED: f64 = 8.0;
    for case in &oracle::load("proximity").cases {
        let (pose_a, a) = posed_shape::<S>(case, "a");
        let (pose_b, b) = posed_shape::<S>(case, "b");
        let contact = ShapePair::new(a, b).contact(&pose_a, &pose_b);
        // Signed permutations, core witnesses and lengths are small dyadics.
        // The oblique unit normal adds a division, then a short product and sum.
        case.check("ShapePair::contact", "distance", [contact.distance()], 0.0);
        case.check("ShapePair::contact", "normal", contact.normal().0, DIVIDED);
        case.check("ShapePair::contact", "point_a", contact.point_a().0, DIVIDED);
        case.check("ShapePair::contact", "point_b", contact.point_b().0, DIVIDED);

        // Lean evaluates the body wrench at the core. Rust transforms the surface
        // witness back to the body and projects its velocity onto the normal.
        let [ga, gb] = contact.gradient(&pose_a, &pose_b);
        case.check("Contact::gradient", "gradient_a", ga.0, NORMALIZED);
        case.check("Contact::gradient", "gradient_b", gb.0, NORMALIZED);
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
