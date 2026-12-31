//! One-coordinate motion on the parallelogram branch, including the toggle.

use core::f64::consts::FRAC_PI_2;

use liebe::Scalar;
use proptest::prelude::*;

use super::*;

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
    fn the_projector_keeps_only_the_parallelogram_motion(t in -0.8..0.8_f64) {
        let (linkage, _) = four_bar();
        let projection = linkage.projector(&(DRIVE * t)).unwrap();
        assert_close!(projection, DRIVE.outer(&DRIVE) * (1.0 / 3.0), BASIS_TOLERANCE);
    }

    #[test]
    fn crank_actuation_recovers_the_parallelogram_rates(t in -0.8..0.8_f64) {
        let (linkage, [crank, _, _]) = four_bar();
        let motion = linkage.actuation(&(DRIVE * t), [crank]).unwrap();
        assert_close!((motion.column(0) - DRIVE).norm(), 0.0, BASIS_TOLERANCE);
    }

    #[test]
    fn coupler_twist_matches_central_differences_of_the_pose(t in -0.8..0.8_f64) {
        let (linkage, [crank, coupler, _]) = four_bar();
        let q = DRIVE * t;
        let motion = linkage.actuation(&q, [crank]).unwrap();
        let analytic = linkage.projected_jacobian(coupler, &q).unwrap() * motion;
        let numeric = central_difference(
            |Vector([delta])| linkage.tree().forward(&(DRIVE * (t + delta)).0)[coupler.index()],
            H,
        );
        assert_close!(analytic, numeric, DIFFERENCE_TOLERANCE);
    }
}

#[test]
fn the_full_projected_jacobian_matches_the_coupler_translation() {
    let (linkage, [_, coupler, _]) = four_bar();
    for t in [-0.7, 0.0, 0.9] {
        // The coupler translates without rotating. Projecting an arbitrary
        // rate u leaves the crank rate DRIVEᵀ u / 3.
        let velocity = Z.cross(&(So3::exp(Z * t) * Y));
        let mut expected = Matrix::zeros();
        expected.set_block(0, 0, &(velocity.outer(&DRIVE) * (1.0 / 3.0)));
        let projected = linkage.projected_jacobian(coupler, &(DRIVE * t)).unwrap();
        assert_close!(projected, expected, BASIS_TOLERANCE);
    }
}

#[test]
fn ball_rows_match_central_differences_off_the_loop() {
    let (linkage, _) = four_bar();
    check_rows::<3, _>(&linkage, Vector([0.24, -0.41, 0.57]));
}

#[test]
fn one_crank_angle_determines_the_passive_joints() {
    let (linkage, [crank, _, _]) = four_bar();
    let q = linkage.assemble(&Vector([0.43, -0.2, 0.6]), [crank]).unwrap();
    // Two components of the gap, each normalized by the two-unit span.
    assert_close!((q - DRIVE * 0.43).norm(), 0.0, 4.0 * ASSEMBLY_TOLERANCE);
}

#[test]
fn inverse_kinematics_recovers_the_parallelogram_from_the_coupler_position() {
    let (linkage, [crank, coupler, _]) = four_bar();
    let q = linkage.assemble(&Vector([0.43, -0.2, 0.6]), [crank]).unwrap();
    let target = So3::exp(Z * 0.25) * Y;
    let result = linkage
        .ik()
        .position(coupler, target, 1.0)
        .solve_constrained(&q.0, &mut AugmentedLagrangian::default());
    assert!(result.summary().converged(), "{:?}", result.summary());
    assert_close!(result.summary().violation(), 0.0, ASSEMBLY_TOLERANCE);
    assert_close!((result.joints::<3>() - DRIVE * 0.25).norm(), 0.0, IK_TOLERANCE);
}

const MASS: f64 = 1.3 + 1.9 + 1.7;
const GRAVITY: f64 = 9.81;
const TORQUE: Vec3<f64> = Vector([2.4, 0.5, -0.2]);
const ANGLES: [f64; 4] = [-0.7, -0.1, 0.3, 0.9];

fn loaded_four_bar(t: f64) -> ConstrainedAcceleration<f64, 3> {
    let (linkage, _) = four_bar();
    let inertias = [
        SpatialInertia::point(1.3, Y),
        SpatialInertia::point(1.9, X),
        SpatialInertia::point(1.7, Y),
    ];
    let mut dynamics = linkage.dynamics(&inertias, Y * -GRAVITY);
    dynamics.forward_dynamics(&(DRIVE * t), &(DRIVE * -1.3), &TORQUE).unwrap()
}

#[test]
fn four_bar_obeys_the_single_coordinate_lagrange_equation() {
    // All three masses trace unit circles at the same angular rate.
    // L = m ṫ²/2 − m g cos(t), so m ẗ = m g sin(t) + τᵀ dq/dt.
    for t in ANGLES {
        let angular = GRAVITY * t.sin() + TORQUE.dot(&DRIVE) / MASS;
        let error = (loaded_four_bar(t).acceleration() - DRIVE * angular).norm();
        assert_close!(error, 0.0, BASIS_TOLERANCE * GRAVITY);
    }
}

#[test]
fn ideal_ball_reactions_do_no_work_along_the_crank_motion() {
    // Terms up to the full weight times the unit lever arm cancel.
    for t in ANGLES {
        let work = loaded_four_bar(t).reaction().dot(&DRIVE);
        assert_close!(work, 0.0, BASIS_TOLERANCE * MASS * GRAVITY);
    }
}

#[test]
fn one_crank_cannot_parameterize_the_dead_centre() {
    let (linkage, [crank, _, _]) = four_bar();
    let q = DRIVE * FRAC_PI_2;
    assert_eq!(linkage.actuation(&q, [crank]), Err(ClosureError::SingularActuation));
}

// This velocity preserves both first derivatives at the toggle but violates ẍ.
const TOGGLE_VELOCITY: Vec3<f64> = Vector([1.0, 0.0, -1.0]);

#[test]
fn the_dead_centre_tangent_space_admits_counter_rotation() {
    let (linkage, _) = four_bar();
    let projection = linkage.projector(&(DRIVE * FRAC_PI_2)).unwrap();
    // Only one unit normal survives rank reduction at the toggle.
    let error = (projection * TOGGLE_VELOCITY - TOGGLE_VELOCITY).norm();
    assert_close!(error, 0.0, 16.0 * EPS * TOGGLE_VELOCITY.norm());
}

#[test]
fn counter_rotation_at_the_dead_centre_violates_second_order_closure() {
    let (linkage, _) = four_bar();
    let q = DRIVE * FRAC_PI_2;
    let inertias = [SpatialInertia::new(1.0, Vec3::zeros(), Mat3::identity()); 3];
    let mut dynamics = linkage.dynamics(&inertias, Vec3::zeros());
    assert_eq!(
        dynamics.forward_dynamics(&q, &TOGGLE_VELOCITY, &Vec3::zeros()),
        Err(ClosureError::InconsistentMotion)
    );
}

#[test]
fn rod_length_must_be_positive_and_finite() {
    let (mut linkage, [crank, _, rocker]) = four_bar();
    for length in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(linkage.add_rod(crank, X, rocker, Y, length), Err(ClosureError::InvalidClosure));
    }
}

#[test]
fn a_ball_cannot_join_a_link_to_itself() {
    let (mut linkage, [crank, _, _]) = four_bar();
    assert_eq!(linkage.add_ball(crank, X, crank, Y), Err(ClosureError::InvalidClosure));
}

#[test]
fn assembly_rejects_a_crank_command_outside_its_limits() {
    let (linkage, [crank, _, _]) = four_bar();
    assert_eq!(linkage.assemble(&(DRIVE * 3.0), [crank]), Err(ClosureError::JointLimit));
}

#[test]
fn projection_rejects_nonfinite_joint_positions() {
    let (linkage, _) = four_bar();
    assert_eq!(linkage.projector(&(DRIVE * f64::NAN)), Err(ClosureError::NonFinite));
}

const OPEN: Vec3<f64> = Vector([0.4, 0.1, 0.2]);

#[test]
fn projection_requires_a_closed_loop() {
    let (linkage, _) = four_bar();
    assert_eq!(linkage.projector(&OPEN), Err(ClosureError::OpenLoop));
}

#[test]
fn fixing_every_joint_prevents_an_open_loop_from_assembling() {
    let (linkage, drives) = four_bar();
    assert_eq!(linkage.assemble(&OPEN, drives), Err(ClosureError::OpenLoop));
}

fn massless_response(
    velocity: Vec3<f64>,
    torque: Vec3<f64>,
) -> Result<ConstrainedAcceleration<f64, 3>, ClosureError> {
    let (linkage, _) = four_bar();
    let mut dynamics = linkage.dynamics(&[SpatialInertia::ZERO; 3], Vec3::zeros());
    dynamics.forward_dynamics(&Vec3::zeros(), &velocity, &torque)
}

#[test]
fn zero_inertia_is_singular_on_the_free_crank_direction() {
    assert_eq!(massless_response(Vec3::zeros(), Vec3::zeros()), Err(ClosureError::SingularInertia));
}

#[test]
fn an_incompatible_velocity_is_rejected_before_the_inertia_solve() {
    assert_eq!(massless_response(Y, Vec3::zeros()), Err(ClosureError::InconsistentMotion));
}

#[test]
fn nonfinite_torque_is_rejected_before_the_inertia_solve() {
    assert_eq!(massless_response(Vec3::zeros(), Y * f64::NAN), Err(ClosureError::NonFinite));
}

#[test]
fn four_bar_assembly_angles_do_not_depend_on_length_units() {
    let t = 0.43;
    for length in [1e-5, 1.0, 1e5] {
        let (linkage, [crank, _, _]) = scaled_four_bar(length);
        let q = linkage.assemble(&Vector([t, -0.2, 0.6]), [crank]).unwrap();
        // At this regular point, the assembly tolerance bounds angle error
        // up to the inverse Jacobian and the two-arm-length span.
        assert_close!((q - DRIVE * t).norm(), 0.0, 4.0 * ASSEMBLY_TOLERANCE, "{length:e}: {q:?}");
    }
}

#[test]
fn single_precision_assembly_resolves_centimetre_sized_links() {
    let t = 0.43_f32;
    for length in [1e-2, 1.0, 1e3] {
        let (linkage, [crank, _, _]) = scaled_four_bar(length);
        let q = linkage.assemble(&Vector([t, -0.2, 0.6]), [crank]).unwrap();
        // At this regular angle the solution reaches half the 64ε gap budget.
        let error = (q - Vector([t, -t, t])).norm();
        assert_close!(error, 0.0, 32.0 * f32::EPSILON, "{length:e}: {q:?}");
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
fn assembly_respects_a_caller_supplied_iteration_budget() {
    let (linkage, [crank, _, _]) = four_bar();
    let start = Vector([0.43, -0.2, 0.6]);
    let mut solver = AugmentedLagrangian::default();
    solver.inner.options.max_iterations = 0;
    assert_eq!(linkage.assemble_with(&start, [crank], &mut solver), Err(ClosureError::OpenLoop));
}

const OFFSETS: [f64; 3] = [1e-4, 1e-5, 0.0];

fn assemble_near_toggle(linkage: &ClosedChain<f64, 3>, crank: JointId, t: f64) -> Vec3<f64> {
    linkage.assemble(&Vector([t, -t + 0.05, t + 0.05]), [crank]).unwrap()
}

#[test]
fn assembly_keeps_the_crank_fixed_even_at_the_toggle() {
    let (linkage, [crank, _, _]) = four_bar();
    for offset in OFFSETS {
        let t = FRAC_PI_2 - offset;
        let q = assemble_near_toggle(&linkage, crank, t);
        assert_eq!(q[0], t);
    }
}

#[test]
fn a_four_bar_still_assembles_at_a_dead_centre() {
    let (linkage, [crank, _, _]) = four_bar();
    for offset in OFFSETS {
        let t = FRAC_PI_2 - offset;
        let q = assemble_near_toggle(&linkage, crank, t);
        // Singular values vanish linearly. At the toggle the remaining
        // normal gap is quadratic in the passive angle errors.
        let gap = ASSEMBLY_TOLERANCE;
        let angle = 2.0 * gap / (offset + gap.sqrt());
        assert_close!((q - DRIVE * t).norm(), 0.0, angle, "{offset}: {q:?}");
    }
}

#[test]
fn projection_accepts_the_assembled_configuration_even_at_the_toggle() {
    let (linkage, [crank, _, _]) = four_bar();
    for offset in OFFSETS {
        let q = assemble_near_toggle(&linkage, crank, FRAC_PI_2 - offset);
        assert!(linkage.projector(&q).is_ok());
    }
}

#[test]
fn a_small_gradient_does_not_hide_a_dead_centre_gap_in_constrained_ik() {
    let (linkage, [crank, _, _]) = four_bar();
    let t = FRAC_PI_2 - 1e-5;
    let mut solver = AugmentedLagrangian::default();
    let solution =
        linkage.ik().limit(crank, t, t).solve_constrained(&[t, -t + 0.05, t + 0.05], &mut solver);
    assert!(solution.summary().converged(), "{:?}", solution.summary());
    assert_close!(solution.summary().violation(), 0.0, solver.options.constraint_tolerance);
}

#[test]
fn actuation_rejects_a_non_finite_configuration() {
    let (mechanism, [crank, _, _]) = four_bar();
    let q = Vector([0.0, f64::NAN, 0.0]);
    assert_eq!(mechanism.actuation(&q, [crank]), Err(ClosureError::NonFinite));
}
