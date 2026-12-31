//! Roll and pitch actuated by two ball-ended rods on vertical slides.

use liebe::dynamics::multibody::Multibody;

use super::*;

const LENGTH: f64 = 0.5;
const PINS: [Vec3<f64>; 2] = [Vector([0.3, 0.15, 0.0]), Vector([0.3, -0.15, 0.0])];

fn ankle() -> (ClosedChain<f64, 4>, [JointId; 4]) {
    let mut tree = Tree::new();
    let roll = tree.add(None, Screw::revolute(X, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let foot = tree.add(Some(roll), Screw::revolute(Y, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let slides = PINS.map(|p| {
        tree.add(None, Screw::prismatic(Z), Se3::from_translation(p + Z * LENGTH)).unwrap()
    });
    let mut ankle = ClosedChain::new(&tree);
    for (point, slide) in PINS.into_iter().zip(slides) {
        ankle.add_rod(foot, point, slide, Vec3::zeros(), LENGTH).unwrap();
    }
    let [left, right] = slides;
    (ankle, [roll, foot, left, right])
}

type Pair = Vector<f64, 2>;
type JointVector = Vector<f64, 4>;

/// Independent geometry of the two vertical sliders and its first two derivatives.
fn ankle_motion(
    Vector([roll, pitch]): Pair,
    Vector([dr, dp]): Pair,
    Vector([ddr, ddp]): Pair,
) -> (JointVector, JointVector, JointVector) {
    let rotation = So3::exp(X * roll);
    let pitch_axis = rotation * Y;
    let omega = X * dr + pitch_axis * dp;
    let alpha = X * ddr + pitch_axis * ddp + X.cross(&pitch_axis) * (dr * dp);
    let mut q = Vector([roll, pitch, 0.0, 0.0]);
    let mut velocity = Vector([dr, dp, 0.0, 0.0]);
    let mut acceleration = Vector([ddr, ddp, 0.0, 0.0]);
    for (i, local) in PINS.into_iter().enumerate() {
        let pin = rotation * So3::exp(Y * pitch) * local;
        let v = omega.cross(&pin);
        let a = alpha.cross(&pin) + omega.cross(&v);
        let horizontal = (pin - local).segment::<2>(0);
        let speed = v.segment::<2>(0);
        let span = (LENGTH * LENGTH - horizontal.norm_squared()).sqrt();
        let rate = -horizontal.dot(&speed) / span;
        let curvature =
            -(horizontal.dot(&a.segment(0)) + speed.norm_squared() + rate * rate) / span;
        q[i + 2] = pin[2] + span - LENGTH;
        velocity[i + 2] = v[2] + rate;
        acceleration[i + 2] = a[2] + curvature;
    }
    (q, velocity, acceleration)
}

const ANGLES: Pair = Vector([0.15, -0.26]);

fn coordinates(angles: Pair) -> JointVector {
    ankle_motion(angles, Pair::zeros(), Pair::zeros()).0
}

#[test]
fn rod_rows_match_central_differences_off_the_loop() {
    let (ankle, _) = ankle();
    let q = coordinates(ANGLES);
    check_rows::<2, _>(&ankle, q + Vector([0.1, -0.2, 0.04, 0.07]));
}

#[test]
fn fixed_slides_recover_the_ankle_angles() {
    let (ankle, [_, _, left, right]) = ankle();
    let q = coordinates(ANGLES);
    let assembly = ankle.assemble(&Vector([0.0, 0.0, q[2], q[3]]), [left, right]).unwrap();
    // The roll lever arm is the shorter one. The rod gap divided by
    // that arm bounds the angular error up to the two-slide coupling.
    let tolerance = 2.0 * ASSEMBLY_TOLERANCE * LENGTH / PINS[0][1];
    assert_close!((assembly - q).norm(), 0.0, tolerance);
}

#[test]
fn inverse_kinematics_recovers_the_slides_from_the_foot_orientation() {
    let (ankle, [_, foot, _, _]) = ankle();
    let Vector([roll, pitch]) = ANGLES;
    let pose = So3::exp(X * roll) * So3::exp(Y * pitch);
    let result = ankle
        .ik()
        .orientation(foot, pose, 1.0)
        .solve_constrained(&[0.0; 4], &mut AugmentedLagrangian::default());
    assert!(result.summary().converged(), "{:?}", result.summary());
    assert_close!(result.summary().violation(), 0.0, ASSEMBLY_TOLERANCE);
    assert_close!((result.joints::<4>() - coordinates(ANGLES)).norm(), 0.0, IK_TOLERANCE);
}

#[test]
fn angular_actuation_matches_the_slider_geometry_derivative() {
    let (ankle, [roll, foot, _, _]) = ankle();
    let t = ankle.actuation(&coordinates(ANGLES), [roll, foot]).unwrap();
    let numeric = central_difference(|delta| coordinates(ANGLES + delta), H);
    assert_close!(t, numeric, DIFFERENCE_TOLERANCE);
}

#[test]
fn driving_the_slides_at_the_induced_rates_preserves_the_motion() {
    let (ankle, [roll, foot, left, right]) = ankle();
    let q = coordinates(ANGLES);
    let t = ankle.actuation(&q, [roll, foot]).unwrap();
    let driven = ankle.actuation(&q, [left, right]).unwrap();
    // Each chart uses a separate orthogonalization.
    assert_close!(driven * t.block::<2, 2>(2, 0), t, 2.0 * BASIS_TOLERANCE);
}

#[test]
fn repeating_a_slide_cannot_determine_both_ankle_rates() {
    let (ankle, [_, _, left, _]) = ankle();
    let q = coordinates(ANGLES);
    assert_eq!(ankle.actuation(&q, [left, left]), Err(ClosureError::SingularActuation));
}

const LOAD_ANGLES: Pair = Vector([0.17, -0.28]);
const LOAD_RATES: Pair = Vector([0.4, 0.6]);
const LOAD_ACCELERATIONS: Pair = Vector([0.1, -0.2]);
const ROD_FORCES: Pair = Vector([4.5, -2.8]);
const MASS: f64 = 2.0;
const GRAVITY: f64 = 9.81;

fn loaded_ankle() -> (ConstrainedAcceleration<f64, 4>, JointVector) {
    let (ankle, _) = ankle();
    let (q, velocity, acceleration) = ankle_motion(LOAD_ANGLES, LOAD_RATES, LOAD_ACCELERATIONS);
    let gravity = Z * -GRAVITY;
    let inertias = [SpatialInertia::new(MASS, X * 0.2, Mat3::identity() * 0.1); 4];
    let bodies = Multibody::new(ankle.tree(), &inertias, gravity);
    let forces = bodies.inverse_dynamics(&q.0, &velocity.0, &acceleration.0);
    let rows = ankle.linearize(&q).unwrap();
    let reaction = rows[0].jacobian() * ROD_FORCES[0] + rows[1].jacobian() * ROD_FORCES[1];
    let applied = Vector::from_fn(|i| forces[i]) - reaction;
    let response =
        ankle.dynamics(&inertias, gravity).forward_dynamics(&q, &velocity, &applied).unwrap();
    (response, reaction)
}

#[test]
fn constrained_ankle_dynamics_recovers_motion_under_arbitrary_rod_forces() {
    let (response, _) = loaded_ankle();
    let (_, _, acceleration) = ankle_motion(LOAD_ANGLES, LOAD_RATES, LOAD_ACCELERATIONS);
    // Removing gravity sets the acceleration scale in the reduced solve.
    assert_close!((response.acceleration() - acceleration).norm(), 0.0, BASIS_TOLERANCE * GRAVITY);
}

#[test]
fn constrained_ankle_dynamics_recovers_the_imposed_rod_reactions() {
    let (response, reaction) = loaded_ankle();
    // The support forces are differences of terms at the weight scale.
    let tolerance = BASIS_TOLERANCE * MASS * GRAVITY;
    assert_close!((response.reaction() - reaction).norm(), 0.0, tolerance);
}

#[test]
fn rod_reactions_match_the_forces_and_moments_at_the_pins() {
    let (response, _) = loaded_ankle();
    let Vector([roll, pitch]) = LOAD_ANGLES;
    let pitch_axis = So3::exp(X * roll) * Y;
    let rotation = So3::exp(X * roll) * So3::exp(Y * pitch);
    let q = coordinates(LOAD_ANGLES);
    // A rod pushes its slider along the rod axis. Its opposite force on
    // the foot exerts a moment about each hinge, independent of Cᵀλ.
    let mut expected = JointVector::zeros();
    for (i, local) in PINS.into_iter().enumerate() {
        let foot_pin = rotation * local;
        let slide_pin = local + Z * (LENGTH + q[i + 2]);
        let force = (slide_pin - foot_pin).normalized() * ROD_FORCES[i];
        let moment = foot_pin.cross(&-force);
        expected[0] += moment.dot(&X);
        expected[1] += moment.dot(&pitch_axis);
        expected[i + 2] = force.dot(&Z);
    }
    assert_close!(response.reaction(), expected, BASIS_TOLERANCE * MASS * GRAVITY);
}

#[test]
fn rod_reactions_do_no_work_on_the_moving_ankle() {
    let (response, _) = loaded_ankle();
    let (_, velocity, _) = ankle_motion(LOAD_ANGLES, LOAD_RATES, LOAD_ACCELERATIONS);
    let power = response.reaction().dot(&velocity);
    assert_close!(power, 0.0, BASIS_TOLERANCE * MASS * GRAVITY * velocity.norm());
}
