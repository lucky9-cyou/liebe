//! Parallel mechanisms checked against independent coordinates and force balances.

use liebe::dynamics::multibody::{Multibody, SpatialInertia};
use liebe::kinematics::{JointId, Screw, Tree};
use liebe::numeric::central_difference;
use liebe::{LieGroup, Mat3, Matrix, Scalar, Se3, So3, Vec3, Vector};
use liebe_solve::AugmentedLagrangian;
use liebe_solve::ik::closed::{ClosedChain, ClosureError, ConstrainedAcceleration};
use liebe_solve::ik::{Goal, IkProblem};
use proptest::prelude::*;

const X: Vec3<f64> = Vector([1.0, 0.0, 0.0]);
const Y: Vec3<f64> = Vector([0.0, 1.0, 0.0]);
const Z: Vec3<f64> = Vector([0.0, 0.0, 1.0]);

// At unit scale, h ≈ ε^(1/3) balances subtraction error with O(h²).
const H: f64 = 6.0e-6;
const DIFFERENCE_TOLERANCE: f64 = 2.0e-10;

fn translated(point: Vec3<f64>) -> Se3<f64> {
    Se3::from_translation(point)
}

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
    assert!((analytic - numeric).max_abs() < DIFFERENCE_TOLERANCE);
}

// Equal cranks of length 1 connected by a coupler of length 2.
// On the parallelogram branch, q(t) = [t, −t, t].
fn four_bar() -> (ClosedChain<f64, 3>, [JointId; 3]) {
    scaled_four_bar(1.0)
}

fn scaled_four_bar<S: Scalar>(length: S) -> (ClosedChain<S, 3>, [JointId; 3]) {
    let mut tree = Tree::new();
    let z = Vec3::unit(2);
    let arm = Vec3::unit(1) * length;
    let span = Vec3::unit(0) * (S::TWO * length);
    let crank = tree.add(None, Screw::revolute(z, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let coupler =
        tree.add(Some(crank), Screw::revolute(z, arm), Se3::from_translation(arm)).unwrap();
    let rocker = tree.add(None, Screw::revolute(z, span), Se3::from_translation(span)).unwrap();
    tree.set_limits(crank, -S::TWO, S::TWO).unwrap();
    let mut linkage = ClosedChain::new(&tree);
    linkage.add_ball(coupler, span, rocker, arm).unwrap();
    (linkage, [crank, coupler, rocker])
}

const DRIVE: Vec3<f64> = Vector([1.0, -1.0, 1.0]);

proptest! {
    #[test]
    fn four_bar_preserves_its_one_dimensional_motion(t in -0.8..0.8_f64) {
        let (linkage, [crank, coupler, _]) = four_bar();
        let q = DRIVE * t;
        let projection = linkage.projector(&q).unwrap();
        prop_assert!((projection - DRIVE.outer(&DRIVE) * (1.0 / 3.0)).max_abs() < 2e-14);
        let motion = linkage.actuation(&q, [crank]).unwrap();
        prop_assert!((motion.column(0) - DRIVE).norm() < 2e-14);
        let analytic = linkage.projected_jacobian(coupler, &q).unwrap() * motion;
        let numeric = central_difference(
            |Vector([delta])| linkage.tree().forward(&(DRIVE * (t + delta)).0)[coupler.index()],
            H,
        );
        prop_assert!((analytic - numeric).max_abs() < DIFFERENCE_TOLERANCE);
    }
}

#[test]
fn four_bar_assembles_from_one_actuator_and_solves_inverse_kinematics() {
    let (linkage, [crank, coupler, _]) = four_bar();
    check_rows::<3, _>(&linkage, Vector([0.24, -0.41, 0.57]));
    let q = linkage.assemble(&Vector([0.43, -0.2, 0.6]), [crank]).unwrap();
    assert!((q - DRIVE * 0.43).norm() < 1e-10);
    let target = So3::exp(Z * 0.25) * Y;
    let result = linkage
        .ik()
        .position(coupler, target, 1.0)
        .solve_constrained(&q.0, &mut AugmentedLagrangian::default());
    assert!(result.summary().converged(), "{:?}", result.summary());
    assert!(result.summary().violation < 1e-10);
    assert!((result.joints::<3>() - DRIVE * 0.25).norm() < 1e-9);
}

#[test]
fn four_bar_obeys_the_single_coordinate_lagrange_equation() {
    let (linkage, _) = four_bar();
    let inertias = [
        SpatialInertia::point(1.3, Y),
        SpatialInertia::point(1.9, X),
        SpatialInertia::point(1.7, Y),
    ];
    // All three masses trace unit circles at the same angular rate.
    // L = m ṫ²/2 − m g cos(t), so m ẗ = m g sin(t) + τᵀ dq/dt.
    let mass = 1.3 + 1.9 + 1.7;
    let gravity = 9.81;
    let mut dynamics = linkage.dynamics(&inertias, Y * -gravity);
    let torque = Vector([2.4, 0.5, -0.2]);
    for t in [-0.7, -0.1, 0.3, 0.9] {
        let q = DRIVE * t;
        let response: ConstrainedAcceleration<_, 3> =
            dynamics.forward_dynamics(&q, &(DRIVE * -1.3), &torque).unwrap();
        let angular = gravity * t.sin() + torque.dot(&DRIVE) / mass;
        assert!((response.acceleration() - DRIVE * angular).norm() < 1e-12);
        assert!(response.reaction().dot(&DRIVE).abs() < 1e-12);
    }
}

#[test]
fn dead_centre_exposes_rank_loss_and_second_order_incompatibility() {
    let (linkage, [crank, _, _]) = four_bar();
    let q = DRIVE * core::f64::consts::FRAC_PI_2;
    assert_eq!(linkage.actuation(&q, [crank]), Err(ClosureError::SingularActuation));
    let inertias = [SpatialInertia::new(1.0, Vec3::zeros(), Mat3::identity()); 3];
    let mut dynamics = linkage.dynamics(&inertias, Vec3::zeros());
    // This motion preserves both first derivatives at the toggle but violates ẍ.
    let velocity = Vector([1.0, 0.0, -1.0]);
    assert!((linkage.projector(&q).unwrap() * velocity - velocity).norm() < 1e-14);
    assert_eq!(
        dynamics.forward_dynamics(&q, &velocity, &Vec3::zeros()),
        Err(ClosureError::InconsistentMotion)
    );
}

#[test]
fn invalid_commands_and_open_loops_return_errors() {
    let (mut linkage, [crank, coupler, rocker]) = four_bar();
    assert_eq!(linkage.add_rod(crank, X, rocker, Y, 0.0), Err(ClosureError::InvalidClosure));
    assert_eq!(linkage.add_rod(crank, X, rocker, Y, f64::NAN), Err(ClosureError::InvalidClosure));
    assert_eq!(linkage.add_ball(crank, X, crank, Y), Err(ClosureError::InvalidClosure));
    assert_eq!(linkage.assemble(&(DRIVE * 3.0), [crank]), Err(ClosureError::JointLimit));
    assert_eq!(linkage.projector(&(DRIVE * f64::NAN)), Err(ClosureError::NonFinite));
    let open = Vector([0.4, 0.1, 0.2]);
    assert_eq!(linkage.projector(&open), Err(ClosureError::OpenLoop));
    assert_eq!(linkage.assemble(&open, [crank, coupler, rocker]), Err(ClosureError::OpenLoop));
    let mut dynamics = linkage.dynamics(&[SpatialInertia::ZERO; 3], Vec3::zeros());
    let zero = Vec3::zeros();
    assert_eq!(dynamics.forward_dynamics(&zero, &zero, &zero), Err(ClosureError::SingularInertia));
    assert_eq!(dynamics.forward_dynamics(&zero, &Y, &zero), Err(ClosureError::InconsistentMotion));
    assert_eq!(
        dynamics.forward_dynamics(&zero, &zero, &(Y * f64::NAN)),
        Err(ClosureError::NonFinite)
    );
}

// Roll and pitch at the ankle, with two independently driven vertical slides.
// Each ball-ended rod runs from a point on the foot to one slide.
const LENGTH: f64 = 0.5;
const PINS: [Vec3<f64>; 2] = [Vector([0.3, 0.15, 0.0]), Vector([0.3, -0.15, 0.0])];

fn ankle() -> (ClosedChain<f64, 4>, [JointId; 4]) {
    let mut tree = Tree::new();
    let roll = tree.add(None, Screw::revolute(X, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let foot = tree.add(Some(roll), Screw::revolute(Y, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let slides =
        PINS.map(|p| tree.add(None, Screw::prismatic(Z), translated(p + Z * LENGTH)).unwrap());
    let mut ankle = ClosedChain::new(&tree);
    for (point, slide) in PINS.into_iter().zip(slides) {
        ankle.add_rod(foot, point, slide, Vec3::zeros(), LENGTH).unwrap();
    }
    (ankle, [roll, foot, slides[0], slides[1]])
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

#[test]
fn ankle_assembly_inverse_and_rate_maps_agree_with_rod_geometry() {
    let (ankle, [roll, foot, left, right]) = ankle();
    let angles = Vector([0.15, -0.26]);
    let coordinates = |x| ankle_motion(x, Pair::zeros(), Pair::zeros()).0;
    let q = coordinates(angles);
    check_rows::<2, _>(&ankle, q + Vector([0.1, -0.2, 0.04, 0.07]));
    let assembly = ankle.assemble(&Vector([0.0, 0.0, q[2], q[3]]), [left, right]).unwrap();
    assert!((assembly - q).norm() < 1e-10);

    let pose = So3::exp(X * angles[0]) * So3::exp(Y * angles[1]);
    let result = ankle
        .ik()
        .orientation(foot, pose, 1.0)
        .solve_constrained(&[0.0; 4], &mut AugmentedLagrangian::default());
    assert!(result.summary().converged(), "{:?}", result.summary());
    assert!((result.joints::<4>() - q).norm() < 1e-9);
    let t = ankle.actuation(&q, [roll, foot]).unwrap();
    let numeric = central_difference(|delta| coordinates(angles + delta), H);
    assert!((t - numeric).max_abs() < DIFFERENCE_TOLERANCE);
    let driven = ankle.actuation(&q, [left, right]).unwrap();
    assert!((driven * t.block::<2, 2>(2, 0) - t).max_abs() < 1e-13);
    assert_eq!(ankle.actuation(&q, [left, left]), Err(ClosureError::SingularActuation));
}

#[test]
fn constrained_ankle_dynamics_recovers_motion_under_arbitrary_rod_forces() {
    let (ankle, _) = ankle();
    let (q, velocity, acceleration) =
        ankle_motion(Vector([0.17, -0.28]), Vector([0.4, 0.6]), Vector([0.1, -0.2]));
    let gravity = Z * -9.81;
    let inertias = [SpatialInertia::new(2.0, X * 0.2, Mat3::identity() * 0.1); 4];
    let bodies = Multibody::new(ankle.tree(), &inertias, gravity);
    let forces = bodies.inverse_dynamics(&q.0, &velocity.0, &acceleration.0);
    let rows = ankle.linearize(&q).unwrap();
    let reaction = rows[0].jacobian() * 4.5 - rows[1].jacobian() * 2.8;
    let applied = Vector::from_fn(|i| forces[i]) - reaction;
    let response =
        ankle.dynamics(&inertias, gravity).forward_dynamics(&q, &velocity, &applied).unwrap();
    assert!((response.acceleration() - acceleration).norm() < 1e-12);
    assert!((response.reaction() - reaction).norm() < 1e-12);
    assert!(response.reaction().dot(&velocity).abs() < 1e-12);
}

#[test]
fn a_weld_and_a_scaled_relative_goal_give_identical_solutions() {
    let mut tree = Tree::new();
    let slide = Screw::prismatic(Z);
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let a_from_b = translated(X * 2.0);
    let b = tree.add(None, slide, a_from_b).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_weld(a, b, a_from_b).unwrap();

    let start = Vector([0.25, 0.0]);
    let mut solver = AugmentedLagrangian::default();
    let relative = IkProblem::new(&tree)
        .constraint(Goal::relative(a, b, a_from_b).weights(0.5, 1.0))
        .solve_constrained(&start.0, &mut solver);
    assert!(relative.summary().converged());
    assert_eq!(chain.ik().solve_constrained(&start.0, &mut solver), relative);
    assert_eq!(chain.assemble_with(&start, [], &mut solver).unwrap(), relative.joints());
}

#[test]
fn redundant_welds_cancel_the_shared_ancestor() {
    let mut tree = Tree::new();
    let base = tree.add(None, Screw::revolute(Z, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let joint = Screw::revolute(X, Y);
    let home_a = translated(X);
    let home_b = translated(Z);
    let a = tree.add(Some(base), joint, home_a).unwrap();
    let b = tree.add(Some(base), joint, home_b).unwrap();
    let mut chain = ClosedChain::<_, 3>::new(&tree);
    for _ in 0..2 {
        chain.add_weld(a, b, home_a.inverse() * home_b).unwrap();
    }
    check_rows::<12, _>(&chain, Vector([0.4, 0.3, 0.1]));
    let q = Vector([0.4, 0.3, 0.3]);
    let projected = chain.projector(&q).unwrap();
    let expected = Matrix([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.5, 0.5]]);
    assert!((projected - expected).max_abs() < 2e-14);
    let assembled = chain.assemble(&Vector([0.4, 0.3, 0.1]), [base, a]).unwrap();
    assert!((assembled - q).norm() < 1e-10);
}

#[test]
fn f32_massless_follower_transmits_the_applied_force() {
    let mut tree = Tree::<f32>::new();
    let slide = Screw::prismatic(Vec3::unit(0));
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let b = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let mut mechanism = ClosedChain::<_, 2>::new(&tree);
    mechanism.add_ball(a, Vec3::zeros(), b, Vec3::zeros()).unwrap();
    let q = mechanism.assemble(&Vector([0.25, 0.0]), [a]).unwrap();
    assert!((q[0] - q[1]).abs() < 64.0 * f32::EPSILON);
    let inertias = [SpatialInertia::point(2.0, Vec3::zeros()), SpatialInertia::ZERO];
    let response = mechanism
        .dynamics(&inertias, Vec3::zeros())
        .forward_dynamics(&q, &Vector::zeros(), &Vector([0.0, 3.0]))
        .unwrap();
    assert!((response.acceleration() - Vector([1.5, 1.5])).norm() < 16.0 * f32::EPSILON);
    assert!((response.reaction() - Vector([3.0, -3.0])).norm() < 16.0 * f32::EPSILON);
}

// Each pair of slides shares a velocity, whatever the distance between them.
fn coupled_slides(length: f32) -> (ClosedChain<f32, 4>, [JointId; 2]) {
    let mut tree = Tree::new();
    let x = Vec3::unit(0);
    let [a, b, c, d] = [0.0, 1.0, 0.0, length]
        .map(|s| tree.add(None, Screw::prismatic(x), Se3::from_translation(x * s)).unwrap());
    let mut chain = ClosedChain::new(&tree);
    chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), 1.0).unwrap();
    chain.add_rod(c, Vec3::zeros(), d, Vec3::zeros(), length).unwrap();
    (chain, [a, c])
}

#[test]
fn a_short_rod_preserves_the_projection_of_an_independent_pair() {
    let (chain, _) = coupled_slides(1e-4);
    let p = chain.projector(&Vector::zeros()).unwrap();
    // Orthogonal projection averages each pair. Allow for normalizing by √2
    // and taking the outer product at unit scale.
    let average = Matrix::from_fn(|i, j| if i / 2 == j / 2 { 0.5 } else { 0.0 });
    assert!((p - average).max_abs() < 4.0 * f32::EPSILON);
}

#[test]
fn each_rod_transmits_its_driven_rate_at_different_scales() {
    let (chain, driven) = coupled_slides(1e-4);
    let t = chain.actuation(&Vector::zeros(), driven).unwrap();
    // Two projections and the actuator normalization cost a few ulps.
    assert!(
        (t * Vector([1.0, -1.0]) - Vector([1.0, 1.0, -1.0, -1.0])).max_abs() < 8.0 * f32::EPSILON
    );
}

#[test]
fn each_rod_shares_its_load_between_equal_masses_at_different_scales() {
    let (chain, _) = coupled_slides(1e4);
    let inertias = [SpatialInertia::point(1.0, Vec3::zeros()); 4];
    let mut dynamics = chain.dynamics(&inertias, Vec3::zeros());
    let forces = Vector([0.0, 2.0, 0.0, -2.0]);
    let response = dynamics.forward_dynamics(&Vector::zeros(), &Vector::zeros(), &forces).unwrap();
    // The two-dimensional reduced mass is the identity up to roundoff in
    // the tangent basis and its two projections.
    assert!(
        (response.acceleration() - Vector([1.0, 1.0, -1.0, -1.0])).max_abs() < 16.0 * f32::EPSILON
    );
}

#[test]
fn two_short_rods_lock_rotation_but_allow_the_slides_to_move_together() {
    fn check<S: Scalar>(length: S, axis: Vec3<S>) {
        let mut tree = Tree::new();
        let x = Vec3::unit(0);
        let home = Se3::from_translation(x * length);
        let a = tree.add(None, Screw::prismatic(x), Se3::IDENTITY).unwrap();
        let b = tree.add(None, Screw::prismatic(axis), home).unwrap();
        let rotor = tree.add(Some(b), Screw::revolute(Vec3::unit(2), x * length), home).unwrap();
        let mut chain = ClosedChain::<_, 3>::new(&tree);
        let pin = Vec3::unit(1) * length;
        chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), length).unwrap();
        chain.add_rod(a, pin, rotor, pin, length).unwrap();

        // The rows [−1, axis.x, 0] and [−1, axis.x, −length] differ only
        // in their last entry. Their common null direction is independent of length.
        let tangent = Vector([axis[0], S::ONE, S::ZERO]);
        let expected = tangent.outer(&tangent) * (S::ONE / tangent.norm_squared());
        let p = chain.projector(&Vector::zeros()).unwrap();
        // Two normalizations, two outer products and a 3-term dot product.
        let tolerance = S::lit(16.0) * S::EPSILON;
        assert!((p - expected).max_abs() < tolerance, "{p:?}");
        assert!((p * p - p).max_abs() < tolerance);
    }

    check(1e-6_f32, Vector([0.8, 0.6, 0.0]));
    check(1e-15_f32, Vec3::unit(0));
    check(1e-36_f64, Vec3::unit(0));
}

#[test]
fn three_short_rods_resolve_a_subnormal_angular_difference() {
    let length = f32::MIN_POSITIVE;
    let x = Vec3::unit(0);
    let mut tree = Tree::new();
    let [a, b, c] =
        [(x, 0.0), (Vector([0.8, 0.6, 0.0]), length), (Vector([0.6, 0.8, 0.0]), 2.0 * length)].map(
            |(axis, d)| {
                tree.add(None, Screw::prismatic(axis), Se3::from_translation(x * d)).unwrap()
            },
        );
    let span = x * (2.0 * length);
    let joint = Screw::revolute(Vec3::unit(2), span);
    let rotor = tree.add(Some(c), joint, Se3::from_translation(span)).unwrap();
    let tip = tree.add(Some(rotor), joint, Se3::from_translation(span)).unwrap();
    let mut chain = ClosedChain::<_, 5>::new(&tree);
    let pin = Vec3::unit(1) * (length * 0.001);
    chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), length).unwrap();
    chain.add_rod(b, Vec3::zeros(), c, Vec3::zeros(), length).unwrap();
    chain.add_rod(a, pin, tip, pin, 2.0 * length).unwrap();

    // The first two rods equate the horizontal slide speeds. Subtracting
    // their sum from the third row constrains the sum of the two angles.
    let slide = Vector([1.0, 1.0 / 0.8, 1.0 / 0.6, 0.0, 0.0]);
    let spin = Vector([0.0, 0.0, 0.0, 1.0, -1.0]);
    let expected = slide.outer(&slide) * (1.0 / slide.norm_squared()) + spin.outer(&spin) * 0.5;
    let p = chain.projector(&Vector::zeros()).unwrap();
    // A few ulps per normalization and outer product of the three normals.
    assert!((p - expected).max_abs() < 16.0 * f32::EPSILON);
}

fn slide_and_rotor(length: f32) -> (ClosedChain<f32, 2>, JointId, JointId, Vec3<f32>) {
    let mut tree = Tree::new();
    let offset = Vec3::unit(0) * length;
    let z = Vec3::unit(2);
    let slide = tree.add(None, Screw::prismatic(z), Se3::IDENTITY).unwrap();
    let rotor = tree.add(None, Screw::revolute(z, offset), Se3::from_translation(offset)).unwrap();
    (ClosedChain::new(&tree), slide, rotor, offset)
}

#[test]
fn a_weld_locks_a_slide_and_a_rotor_in_any_length_unit() {
    for length in [1e-4, 1e4] {
        let (mut chain, slide, rotor, offset) = slide_and_rotor(length);
        chain.add_weld(slide, rotor, Se3::from_translation(offset)).unwrap();
        // The two nonzero rows are signed coordinate vectors.
        assert_eq!(chain.projector(&Vector::zeros()).unwrap(), Matrix::zeros());
    }
}

#[test]
fn a_ball_joint_locks_perpendicular_slide_and_rotor_velocities_in_any_length_unit() {
    for length in [1e-4, 1e4] {
        let (mut chain, slide, rotor, offset) = slide_and_rotor(length);
        chain.add_ball(slide, Vec3::zeros(), rotor, -offset).unwrap();
        // The ball moves along z on the slide and along y on the rotor.
        assert_eq!(chain.projector(&Vector::zeros()).unwrap(), Matrix::zeros());
    }
}

#[test]
fn a_ball_at_both_rotation_centres_leaves_both_joints_free() {
    let mut tree = Tree::new();
    let centre = Vector([0.3, 0.4, 0.7]);
    let rotation = So3::exp(Vector([0.12, -0.04, 0.28]));
    let [pa, pb] = [Vector([0.1, -0.4, 0.5]), Vector([0.2, 0.3, -0.9])];
    let mut pivot = |axis, point| {
        let home = Se3::new(rotation, centre - rotation * point);
        tree.add(None, Screw::revolute(axis, centre), home).unwrap()
    };
    let (a, b) = (pivot(Z, pa), pivot(Y, pb));
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_ball(a, pa, b, pb).unwrap();
    // Body translation cancels rotation about the attachment. Any surviving
    // coefficient comes from rounding and must not seed a row-space basis.
    assert_eq!(chain.projector(&Vector([0.3, -0.5])).unwrap(), Matrix::identity());
}

#[test]
fn a_shallow_rod_angle_preserves_a_small_but_resolved_constraint() {
    let mut tree = Tree::new();
    let span = Vector([1e-7_f32, 1.0, 0.0]);
    let slide = Screw::prismatic(Vec3::unit(0));
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let b = tree.add(None, slide, Se3::from_translation(span)).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), span.norm()).unwrap();
    // Both slides still have the same rate. A small dot product without
    // cancellation supports the same relative accuracy as a horizontal rod.
    let p = chain.projector(&Vector::zeros()).unwrap();
    assert!((p - Matrix([[0.5; 2]; 2])).max_abs() < 4.0 * f32::EPSILON);
}

fn perpendicular_slides(length: f64) -> ClosedChain<f64, 2> {
    let mut tree = Tree::new();
    let a = tree.add(None, Screw::prismatic(X), Se3::IDENTITY).unwrap();
    let b = tree.add(None, Screw::prismatic(Y), translated(X * length)).unwrap();
    let mut mechanism = ClosedChain::new(&tree);
    mechanism.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), length).unwrap();
    mechanism
}

#[test]
fn the_tangent_basis_skips_a_constrained_axis_and_keeps_the_free_slide() {
    let mechanism = perpendicular_slides(2.0);
    let inertias = [SpatialInertia::point(2.0, Vec3::zeros()); 2];
    let zero = Vector::zeros();
    // C = [−1, 0] fixes the first slide. All of the second force accelerates its mass.
    let motion = mechanism
        .dynamics(&inertias, Vec3::zeros())
        .forward_dynamics(&zero, &zero, &Vector([1.0, 6.0]))
        .unwrap();
    assert_eq!(motion.acceleration(), Vector([0.0, 3.0]));
    assert_eq!(motion.reaction(), Vector([-1.0, 0.0]));
}

#[test]
fn a_rod_equation_preserves_the_signed_residual_and_its_physical_units() {
    let mechanism = perpendicular_slides(2.0);
    let rows = mechanism.linearize(&Vector([1.0, 0.0])).unwrap();
    // d = [2 − a, b, 0], so c = (dᵀd − 4)/4 and C = [a − 2, b]/2.
    assert_eq!(rows[0].residual(), -0.75);
    assert_eq!(rows[0].jacobian(), Vector([-0.5, 0.0]));
}

#[test]
fn rod_length_residual_stays_finite_across_scales() {
    for length in [1e200, 1e-200] {
        let mechanism = perpendicular_slides(length);
        let solution =
            mechanism.ik().solve_constrained(&[0.0; 2], &mut AugmentedLagrangian::default());
        assert!(solution.summary().converged(), "{solution:?}");
        assert_eq!(solution.residuals()[0].translation, Some(0.0));
    }
}

#[test]
fn rod_curvature_scales_linearly_at_fixed_angular_rate() {
    let inertias = [SpatialInertia::point(1.0, Vec3::zeros()); 2];
    for length in [1e200, 1e-200] {
        let mechanism = perpendicular_slides(length);
        let mut dynamics = mechanism.dynamics(&inertias, Vec3::zeros());
        // d = [ℓ − a, b, 0]. At a = b = ȧ = 0 and ḃ = ℓ, ä = ḃ² / ℓ = ℓ.
        let response = dynamics
            .forward_dynamics(&Vector::zeros(), &Vector([0.0, length]), &Vector::zeros())
            .unwrap();
        assert_eq!(response.acceleration(), Vector([length, 0.0]));
    }
}

#[test]
fn four_bar_assembly_angles_do_not_depend_on_length_units() {
    let t = 0.43;
    for length in [1e-5, 1.0, 1e5] {
        let (linkage, [crank, _, _]) = scaled_four_bar(length);
        let q = linkage.assemble(&Vector([t, -0.2, 0.6]), [crank]).unwrap();
        // At this regular point, the assembly tolerance bounds angle error
        // up to the inverse Jacobian and the two-arm-length span.
        assert!((q - DRIVE * t).norm() < 1e-10, "{length:e}: {q:?}");
    }
}

#[test]
fn single_precision_assembly_resolves_centimetre_sized_links() {
    let t = 0.43_f32;
    for length in [1e-2, 1.0, 1e3] {
        let (linkage, [crank, _, _]) = scaled_four_bar(length);
        let q = linkage.assemble(&Vector([t, -0.2, 0.6]), [crank]).unwrap();
        // The default f32 feasibility tolerance is 64 ulps at unit scale.
        assert!((q - Vector([t, -t, t])).norm() < 64.0 * f32::EPSILON, "{length:e}: {q:?}");
    }
}

#[test]
fn the_projector_rejects_a_relative_opening_on_a_small_four_bar() {
    let (linkage, _) = scaled_four_bar(1e-5);
    // 10⁻³ rad at a 10 µm arm leaves a 10 nm gap, below an absolute √ε.
    let open = DRIVE * 0.43 + Z * 1e-3;
    assert_eq!(linkage.projector(&open), Err(ClosureError::OpenLoop));
}

#[test]
fn small_rods_reject_relative_length_residuals() {
    let length = 1e-5;
    let mechanism = perpendicular_slides(length);
    // A displacement of 0.1% along the rod is much larger than √ε.
    assert_eq!(mechanism.projector(&Vector([length * 1e-3, 0.0])), Err(ClosureError::OpenLoop));
}

#[test]
fn a_non_finite_weld_leaves_the_mechanism_unchanged() {
    let mut tree = Tree::new();
    let slide = Screw::prismatic(Z);
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let b = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    // Each dual coefficient stays finite in the product, but the decoded
    // translation contains twice its magnitude and overflows.
    let large = translated(X * (0.75 * f64::MAX));
    let rotation = So3::exp(X * f64::NAN);
    for target in [Se3::from_rotation(rotation), translated(Z * f64::NAN), large * large] {
        assert_eq!(chain.add_weld(a, b, target), Err(ClosureError::NonFinite));
    }
    assert!(chain.linearize(&Vector::zeros()).unwrap().is_empty());
    chain.add_weld(a, b, large).unwrap();
}

#[test]
fn a_weld_reports_the_unscaled_gap_across_length_units() {
    for length in [1e-200, 1.0, 1e200] {
        let mut tree = Tree::new();
        let slide = Screw::prismatic(Z);
        let offset = translated(X * length);
        let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
        let b = tree.add(None, slide, offset).unwrap();
        let mut chain = ClosedChain::<_, 2>::new(&tree);
        chain.add_weld(a, b, offset).unwrap();

        // The relative gap is already below tolerance, so neither slide moves.
        let gap = length * 1e-20;
        let solution =
            chain.ik().solve_constrained(&[0.0, gap], &mut AugmentedLagrangian::default());
        assert!(solution.summary().converged(), "{solution:?}");
        assert_eq!(solution.residuals()[0].translation, Some(gap));
    }
}

#[test]
fn a_weld_keeps_its_angular_constraint_on_large_mechanisms() {
    // Both rotations must stop: translation alone restricts only a.
    let mut tree = Tree::new();
    let offset = X * 1e10;
    let a = tree.add(None, Screw::revolute(Z, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let b = tree.add(None, Screw::revolute(Z, offset), translated(offset)).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_weld(a, b, translated(offset)).unwrap();
    let projection = chain.projector(&Vector::zeros()).unwrap();
    assert!(projection.max_abs() <= 8.0 * f64::EPSILON);
}

#[test]
fn assembly_tolerance_can_account_for_rounding_at_a_distant_world_origin() {
    // The weld length includes a quarter of one ulp at the common offset.
    // Both home origins round to integers, so their difference loses this part.
    let offset = 2.0_f64.powi(20);
    let spacing = f64::EPSILON * offset;
    let length = 1.0 + 0.25 * spacing;
    let mut tree = Tree::new();
    let slide = Screw::prismatic(Z);
    let a = tree.add(None, slide, translated(X * offset)).unwrap();
    let b = tree.add(None, slide, translated(X * (offset + length))).unwrap();
    let mut mechanism = ClosedChain::<_, 2>::new(&tree);
    mechanism.add_weld(a, b, translated(X * length)).unwrap();

    let q = Vector::zeros();
    assert_eq!(mechanism.assemble(&q, [a, b]), Err(ClosureError::OpenLoop));
    let mut solver = AugmentedLagrangian::default();
    solver.options.constraint_tolerance = 0.5 * spacing / length;
    assert_eq!(mechanism.assemble_with(&q, [a, b], &mut solver), Ok(q));
}

#[test]
fn actuation_rejects_a_non_finite_configuration() {
    let (mechanism, [crank, _, _]) = four_bar();
    let q = Vector([0.0, f64::NAN, 0.0]);
    assert_eq!(mechanism.actuation(&q, [crank]), Err(ClosureError::NonFinite));
}

#[test]
fn assembly_respects_a_caller_supplied_iteration_budget() {
    let (linkage, [crank, _, _]) = four_bar();
    let start = Vector([0.43, -0.2, 0.6]);
    let mut solver = AugmentedLagrangian::default();
    solver.inner.options.max_iterations = 0;
    assert_eq!(linkage.assemble_with(&start, [crank], &mut solver), Err(ClosureError::OpenLoop));
}

#[test]
fn a_scaled_rod_recovers_a_large_finite_normal_acceleration() {
    let length = 1e-200;
    let mechanism = perpendicular_slides(length);
    let mut dynamics =
        mechanism.dynamics(&[SpatialInertia::point(1.0, Vec3::zeros()); 2], Vec3::zeros());
    // ä = ḃ² / ℓ is representable even when the scaled curvature ḃ² / ℓ² is not.
    let response =
        dynamics.forward_dynamics(&Vector::zeros(), &Vector([0.0, 1.0]), &Vector::zeros()).unwrap();
    assert_eq!(response.acceleration(), Vector([1.0 / length, 0.0]));
}

#[test]
fn a_four_bar_still_assembles_at_a_dead_centre() {
    let (linkage, [crank, _, _]) = four_bar();
    for offset in [1e-4, 1e-5, 0.0] {
        let t = core::f64::consts::FRAC_PI_2 - offset;
        let q = linkage.assemble(&Vector([t, -t + 0.05, t + 0.05]), [crank]).unwrap();
        assert_eq!(q[0], t);
        // Singular values vanish linearly. At the toggle the remaining
        // normal displacement is quadratic in the passive angle errors.
        let tol = 64.0 * f64::EPSILON;
        assert!((q - DRIVE * t).norm() < 4.0 * tol / (offset + tol.sqrt()), "{offset}: {q:?}");
        assert!(linkage.projector(&q).is_ok());
    }
}

#[test]
fn a_small_gradient_does_not_hide_a_dead_centre_gap_in_constrained_ik() {
    let (linkage, [crank, _, _]) = four_bar();
    let t = core::f64::consts::FRAC_PI_2 - 1e-5;
    let mut solver = AugmentedLagrangian::default();
    let solution =
        linkage.ik().limit(crank, t, t).solve_constrained(&[t, -t + 0.05, t + 0.05], &mut solver);
    assert!(solution.summary().converged(), "{:?}", solution.summary());
    assert!(solution.summary().violation <= solver.options.constraint_tolerance);
}

#[test]
fn a_fully_locked_mechanism_needs_no_free_inertia() {
    let mut tree = Tree::new();
    let a = tree.add(None, Screw::prismatic(X), Se3::IDENTITY).unwrap();
    let b = tree.add(None, Screw::prismatic(Y), Se3::IDENTITY).unwrap();
    let mut mechanism = ClosedChain::<_, 2>::new(&tree);
    mechanism.add_weld(a, b, Se3::IDENTITY).unwrap();
    let mut dynamics = mechanism.dynamics(&[SpatialInertia::ZERO; 2], Vec3::zeros());
    let torque = Vector([2.0, -3.0]);
    let response = dynamics.forward_dynamics(&Vector::zeros(), &Vector::zeros(), &torque).unwrap();
    assert_eq!(response.acceleration(), Vector::zeros());
    assert_eq!(response.reaction(), -torque);
}

#[test]
fn dynamics_clones_reuse_independent_workspaces_after_an_open_loop() {
    let mechanism = perpendicular_slides(2.0);
    let inertias = [SpatialInertia::point(1.0, Vec3::zeros()); 2];
    let mut dynamics = mechanism.dynamics(&inertias, Vec3::zeros());
    let mut parallel = dynamics.clone();
    let zero = Vector::zeros();
    let velocity = Vector([0.0, 4.0]);
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || parallel.forward_dynamics(&zero, &velocity, &zero));
        let moving = dynamics.forward_dynamics(&zero, &velocity, &zero).unwrap();
        assert_eq!(moving.acceleration(), Vector([8.0, 0.0]));
        let open = Vector([1.0, 0.0]);
        assert_eq!(dynamics.forward_dynamics(&open, &zero, &zero), Err(ClosureError::OpenLoop));
        let resting = dynamics.forward_dynamics(&zero, &zero, &zero).unwrap();
        assert_eq!(resting.acceleration(), zero);
        assert_eq!(worker.join().unwrap(), Ok(moving));
    });
}
