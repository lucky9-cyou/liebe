//! Product-of-exponentials kinematics: FK, Jacobians, trees and IK.

#[path = "../../robots.rs"]
pub mod robots;

use core::f64::consts::{FRAC_PI_2, TAU};

use liebe::kinematics::{Chain, IkOptions, Screw, Tree, TreeError};
use liebe::numeric::central_difference;
use liebe::{LieGroup, Matrix, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;
use robots::{arm7, ur5};

// Sample the local IK basin only where the velocity ellipsoid retains
// at least a thousandth of the unit six-dimensional volume.
const REGULAR_VOLUME: f64 = 1e-3;

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn translation(x: f64, y: f64, z: f64) -> Se3<f64> {
    Se3::new(So3::IDENTITY, v3(x, y, z))
}

/// A chain mixing all three joint kinds.
fn mixed() -> Chain<f64, 4> {
    let screws = [
        Screw::prismatic(v3(0.0, 0.0, 2.0)),
        Screw::revolute(v3(0.0, 1.0, 0.0), v3(0.2, 0.0, 0.5)),
        Screw::helical(v3(1.0, 0.0, 1.0), v3(0.5, 0.1, 0.5), 0.07),
        Screw::revolute(v3(1.0, 0.0, 0.0), v3(0.9, 0.0, 0.5)),
    ];
    Chain::new(screws, translation(1.0, 0.0, 0.5))
}

fn joints<const N: usize>(r: f64) -> impl Strategy<Value = Vector<f64, N>> {
    proptest::array::uniform(-r..=r).prop_map(Vector)
}

fn check_jacobians<const N: usize>(chain: &Chain<f64, N>, q: &Vector<f64, N>) {
    let k = chain.kinematics(q);
    let h = 1e-6;
    let moved = |delta| chain.forward(&(*q + delta));
    let inverse = chain.forward(q).inverse();
    let body = central_difference(|delta| (inverse * moved(delta)).log(), h);
    let space = central_difference(|delta| (moved(delta) * inverse).log(), h);
    // Up to seven motions and a home transform on arms of metre scale.
    // The centered stencil adds O(h²) truncation and loses a factor 1/h
    // when subtracting two rounded poses.
    let difference = 4.0 * (N + 1) as f64 * (h * h + f64::EPSILON / h);
    assert_close!(k.body_jacobian(), body, difference);
    assert_close!(k.space_jacobian(), space, difference);
    // Two adjoint transports include cross products with a lever arm
    // of a few metres. Forward and reverse products round in different orders.
    let transport = 64.0 * f64::EPSILON * (N + 1) as f64 * 4.0;
    assert_close!(k.pose().adjoint() * k.body_jacobian(), k.space_jacobian(), transport);
    let composition = 5.0 * f64::EPSILON * (N + 1) as f64;
    assert_close!(k.pose().to_matrix(), chain.forward(q).to_matrix(), composition);
}

proptest! {
    #[test]
    fn forward_is_the_product_of_exponentials(q in joints::<6>(3.0)) {
        let chain = ur5();
        let product = chain
            .screws()
            .iter()
            .zip(q.iter())
            .fold(Matrix::identity(), |m, (s, &qi)| m * Se3::exp(s.twist() * qi).to_matrix());
        let expected = product * chain.home().to_matrix();
        // Each of seven factors takes a quaternion and a matrix route.
        assert_close!(chain.forward(&q).to_matrix(), expected, 32.0 * f64::EPSILON * 7.0);
    }

    #[test]
    fn ur5_jacobians_match_central_differences(q in joints::<6>(3.0)) {
        check_jacobians(&ur5(), &q);
    }

    #[test]
    fn seven_dof_jacobians_match_central_differences(q in joints::<7>(3.0)) {
        check_jacobians(&arm7(), &q);
    }

    #[test]
    fn mixed_joint_jacobians_match_central_differences(q in joints::<4>(2.0)) {
        check_jacobians(&mixed(), &q);
    }

    #[test]
    fn screw_transport_is_the_adjoint(q in joints::<6>(3.0), k in 0usize..6) {
        let g = ur5().forward(&q);
        let s = ur5().screws()[k];
        // Two rotations and a cross product, or six length-six dot products.
        let error = (g * s).twist() - g.adjoint() * s.twist();
        assert_close!(error.norm(), 0.0, 32.0 * f64::EPSILON * 6.0);
    }

    #[test]
    /// DLS is a local method: inside the Newton basin it must converge, and fast.
    fn ur5_ik_converges_inside_the_newton_basin(q in joints::<6>(2.5), noise in joints::<6>(0.05)) {
        let chain = ur5();
        let target = chain.forward(&q);
        let mut guess = q + noise;
        prop_assume!(chain.kinematics(&q).manipulability() > REGULAR_VOLUME);
        let report = chain.solve_ik(&target, &mut guess, &IkOptions::default());
        prop_assert!(report.converged(), "{report:?}");
        prop_assert!(report.iterations() < 50);
    }

    #[test]
    fn seven_dof_ik_reaches_random_targets(q in joints::<7>(2.0), noise in joints::<7>(0.6)) {
        let chain = arm7();
        let target = chain.forward(&q);
        let mut guess = q + noise;
        prop_assume!(chain.kinematics(&q).manipulability() > REGULAR_VOLUME);
        let report = chain.solve_ik(&target, &mut guess, &IkOptions::default());
        prop_assert!(report.converged(), "{report:?}");
    }

    #[test]
    fn joint_limits_hold_during_ik(q in joints::<6>(1.0), noise in joints::<6>(0.4)) {
        let limit = Vector([1.2; 6]);
        let chain = ur5().with_limits(-limit, limit);
        let target = chain.forward(&q);
        let mut guess = q + noise;
        let _ = chain.solve_ik(&target, &mut guess, &IkOptions::default());
        prop_assert!(guess.iter().all(|x| x.abs() <= 1.2));
    }

    #[test]
    fn tree_branches_match_their_chains(q in joints::<7>(2.0)) {
        // Two fingers sharing a palm joint: palm + 3 joints, palm + 3 joints.
        let chain = arm7();
        let s = chain.screws();
        let mut tree = Tree::new();
        let palm = tree.add(None, s[0], translation(0.0, 0.0, 0.3)).unwrap();
        let mut tip = palm;
        for (i, &screw) in s[1..4].iter().enumerate() {
            let home = if i == 2 { chain.home() } else { translation(0.0, 0.0, 0.5) };
            tip = tree.add(Some(tip), screw, home).unwrap();
        }
        let mut other = palm;
        for &screw in &s[4..7] {
            other = tree.add(Some(other), screw, chain.home()).unwrap();
        }

        let poses = tree.forward(&q.0);
        let first = Chain::new([s[0], s[1], s[2], s[3]], chain.home());
        let second = Chain::new([s[0], s[4], s[5], s[6]], chain.home());
        // Four joints per branch, with independent products in the local
        // and space frames and a final conversion to homogeneous coordinates.
        let tolerance = 64.0 * f64::EPSILON * 4.0;
        let other_q = Vector::concat(q.segment::<1>(0), q.segment::<3>(4));
        let a = first.forward(&q.segment(0));
        let b = second.forward(&other_q);
        assert_close!(poses[tip.index()].to_matrix(), a.to_matrix(), tolerance);
        assert_close!(poses[other.index()].to_matrix(), b.to_matrix(), tolerance);
        prop_assert_eq!(tree.parent(tip), tree.joint(2));
    }
}

#[test]
fn joint_twists_ignore_the_length_of_a_finite_nonzero_axis() {
    fn check<S: liebe::Scalar>(large: S) {
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        for scale in [large, S::MAX, S::ONE / large, S::MIN_POSITIVE * S::EPSILON] {
            let axis = x * scale;
            let slide = Screw::prismatic(axis);
            let hinge = Screw::revolute(axis, y);
            let helix = Screw::helical(axis, y, S::HALF);
            assert_eq!((slide.v(), slide.omega()), (x, Vec3::zeros()));
            assert_eq!((hinge.v(), hinge.omega()), (-z, x));
            assert_eq!((helix.v(), helix.omega()), (x * S::HALF - z, x));
        }
    }
    check(1e200_f64);
    check(1e30_f32);
}

#[test]
fn prismatic_and_helical_joints_move_as_their_screws_say() {
    let slide = Chain::new([Screw::prismatic(v3(0.0, 0.0, 3.0))], Se3::IDENTITY);
    // Normalizing the axis and multiplying by an exact quarter at unit scale.
    let displacement = slide.forward(&Vector([0.25])).translation();
    assert_close!((displacement - v3(0.0, 0.0, 0.25)).norm(), 0.0, 4.0 * f64::EPSILON);

    // A quarter turn about z through (1, 0, 0) advancing 0.1 per radian.
    let pitch = 0.1;
    let screw = Screw::helical(v3(0.0, 0.0, 1.0), v3(1.0, 0.0, 0.0), pitch);
    let nut = Chain::new([screw], Se3::IDENTITY);
    let moved = nut.forward(&Vector([FRAC_PI_2])) * v3(2.0, 0.0, 0.0);
    // The input point has norm two. Recovering the pitch
    // needs only a dot product with the unit axis.
    let expected = v3(1.0, 1.0, pitch * FRAC_PI_2);
    assert_close!((moved - expected).norm(), 0.0, 16.0 * f64::EPSILON * 2.0);
    assert_close!(screw.pitch(), pitch, 4.0 * f64::EPSILON);
}

#[test]
fn revolute_screws_are_their_axis_lines() {
    let (axis, point) = (v3(0.0, 2.0, 0.0), v3(0.3, -1.0, 0.7));
    let line = Screw::revolute(axis, point).axis().unwrap();
    let expected = liebe::Line::through(point, axis.normalized());
    // The normalized axis is a coordinate direction, so only a
    // unit-scale cross product and pitch subtraction can round.
    let tolerance = 4.0 * f64::EPSILON;
    assert_close!((line.direction() - expected.direction()).norm(), 0.0, tolerance);
    assert_close!((line.moment() - expected.moment()).norm(), 0.0, tolerance);
    assert!(Screw::<f64>::prismatic(axis).axis().is_none());

    // The helical axis strips the pitch from the moment.
    let helical = Screw::helical(axis, point, 0.4).axis().unwrap();
    assert_close!((helical.moment() - expected.moment()).norm(), 0.0, tolerance);
}

#[test]
fn revolute_axis_removes_the_axial_point_offset() {
    let z = Vec3::<f64>::unit(2);
    let point = v3(1.0, -2.0, 3.0);
    let hinge = Screw::revolute(z * 2.0, point);
    assert_eq!(hinge.revolute_axis(), Some((z, v3(1.0, -2.0, 0.0))));
    assert!(Screw::prismatic(z).revolute_axis().is_none());
    assert!(Screw::helical(z, point, 0.25).revolute_axis().is_none());
    assert!(Screw::helical(z, point, 1e-8).revolute_axis().is_none());
}

#[test]
fn a_transformed_revolute_axis_fixes_its_points() {
    let frame = Se3::new(So3::exp(v3(0.3, -0.7, 0.9)), v3(0.5, 1.2, -3.4));
    let screw = frame * Screw::revolute(v3(2.0, -1.0, 3.0), v3(-3.0, 1.5, 4.0));
    let (axis, origin) = screw.revolute_axis().unwrap();
    // Frame change, normalization and the screw exponential cost a few dozen ulps.
    let tolerance = 64.0 * f64::EPSILON;
    assert_close!(axis.norm(), 1.0, tolerance);
    assert_close!(axis.dot(&origin), 0.0, tolerance * (1.0 + origin.norm()));
    for point in [origin, origin + axis] {
        let displacement = screw.motion(1.4) * point - point;
        assert_close!(displacement.norm(), 0.0, tolerance * (1.0 + point.norm()));
    }
}

#[test]
fn an_unrepresentable_axis_point_is_rejected() {
    let screw = Screw::new(v3(f64::NAN, 0.0, 0.0), Vec3::unit(2));
    assert!(screw.axis().is_none());
    assert!(screw.revolute_axis().is_none());
}

#[test]
fn manipulability_is_frame_invariant_and_vanishes_at_singularities() {
    // Ad_T has unit determinant, so body and space Jacobians give the same measure.
    let chain = ur5();
    let q = Vector([0.3, -1.1, 0.8, 0.4, 1.3, -0.6]);
    let k = chain.kinematics(&q);
    // Choose a fixed tool offset that brings the tip to the space origin at this q.
    let space = Chain::new(*chain.screws(), chain.home() * k.pose().inverse()).kinematics(&q);
    // Transport the six columns through the two changes of frame.
    assert_close!(space.body_jacobian(), k.space_jacobian(), 2.0 * 64.0 * f64::EPSILON * 6.0);
    assert!(k.manipulability() > REGULAR_VOLUME);
    // Each six-column Gram determinant combines six-term dot products
    // with six elimination steps. Allow for both coordinate systems.
    let tolerance = 2.0 * 64.0 * f64::EPSILON * 6.0;
    assert_close!(k.manipulability(), space.manipulability(), tolerance);

    // Wrist singularity: q5 = 0 aligns the axes of joints 4 and 6.
    let wrist = chain.kinematics(&Vector([0.3, -1.1, 0.8, 0.4, 0.0, -0.6]));
    assert_close!(wrist.manipulability(), 0.0, tolerance);

    // Fewer than six joints still get a meaningful measure.
    let z = v3(0.0, 0.0, 1.0);
    let planar = Chain::new([Screw::revolute(z, v3(0.0, 0.0, 0.0))], translation(1.0, 0.0, 0.0));
    let one = planar.kinematics(&Vector([0.7])).manipulability();
    // One transported column has two unit components, followed by a norm.
    assert_close!(one, 2f64.sqrt(), 16.0 * f64::EPSILON * 2.0, "‖[v; ω]‖ = ‖[0, 1, 0, 0, 0, 1]‖");
}

#[test]
fn ik_stays_finite_at_the_elbow_singularity() {
    // Elbow fully straight: joints 2–4 align and the arm loses a direction.
    let chain = ur5();
    let target = chain.forward(&Vector([0.4, -0.3, 0.0, 0.2, 0.9, 0.1]));
    let mut q = Vector([0.4, -0.3, 0.3, 0.2, 0.9, 0.1]);
    let report = chain.solve_ik(&target, &mut q, &IkOptions::default());
    assert!(q.iter().all(|x| x.is_finite()));
    // At full extension the reach varies quadratically in elbow angle.
    // Require half the bits of accuracy on the metre/radian scale even if
    // damping prevents convergence in the allotted iterations.
    let tolerance = 4.0 * f64::EPSILON.sqrt();
    assert_close!(report.translation_error(), 0.0, tolerance, "{report:?}");
    assert_close!(report.rotation_error(), 0.0, tolerance, "{report:?}");
}

#[test]
fn ik_reports_unreachable_offsets_even_when_their_squares_overflow_or_underflow() {
    fn check<S: liebe::Scalar>(y: S) {
        let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
        let target = Se3::from_translation(Vec3::unit(1) * y);
        let options =
            IkOptions { translation_tolerance: S::ZERO, max_iterations: 1, ..IkOptions::default() };
        let report = slider.solve_ik(&target, &mut Vector::zeros(), &options);
        assert_eq!(report.translation_error(), y.abs());
        assert!(!report.converged());
    }
    check(1e200_f64);
    check(1e-200_f64);
    check(1e30_f32);
    check(1e-30_f32);
}

#[test]
fn ik_does_not_mistake_a_tiny_rotation_for_alignment() {
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let target = Se3::from_rotation(So3::from_quaternion([1.0, 0.0, 1e-200, 0.0]));
    let options = IkOptions { rotation_tolerance: 0.0, max_iterations: 1, ..IkOptions::default() };
    let report = slider.solve_ik(&target, &mut Vector::zeros(), &options);
    assert_eq!(report.rotation_error(), 2e-200);
    assert!(!report.converged());
}

#[test]
fn ik_accepts_progress_when_both_squared_errors_underflow() {
    fn check<S: liebe::Scalar>(distance: S) {
        let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
        let target = Se3::from_translation(Vec3::unit(0) * distance);
        let options = IkOptions { translation_tolerance: S::ZERO, ..IkOptions::default() };
        let mut q = Vector::zeros();
        let report = slider.solve_ik(&target, &mut q, &options);
        assert!(report.converged(), "{report:?}");
        assert_eq!(q, Vector([distance]));
    }
    check(1e-200_f64);
    check(1e-30_f32);
}

#[test]
fn ik_scales_the_translation_tolerance_by_a_large_finite_target() {
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let target = translation(1e200, 1.0, 0.0);
    let mut q = Vector([1e200]);
    for (tolerance, reached) in [(1e-201, false), (1e-199, true)] {
        let options = IkOptions {
            translation_tolerance: tolerance,
            max_iterations: 0,
            ..IkOptions::default()
        };
        let report = slider.solve_ik(&target, &mut q, &options);
        assert_eq!(report.translation_error(), 1.0);
        assert_eq!(report.converged(), reached);
    }
}

#[test]
fn ik_accepts_an_exact_pose_at_zero_tolerance_when_the_target_norm_overflows() {
    let home = translation(1.3e308, 1.3e308, 0.0);
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], home);
    let options =
        IkOptions { translation_tolerance: 0.0, max_iterations: 1, ..IkOptions::default() };
    let report = slider.solve_ik(&home, &mut Vector::zeros(), &options);
    assert_eq!(report.translation_error(), 0.0);
    assert!(report.converged() && report.iterations() == 0, "{report:?}");
}

#[test]
fn ik_preserves_the_translation_tolerance_when_the_target_norm_overflows() {
    let home = translation(1.3e308, 1.3e308, 0.0);
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], home);
    let options =
        IkOptions { translation_tolerance: 1e-310, max_iterations: 1, ..IkOptions::default() };
    // The absolute tolerance is 0.013 √2, strictly between these offsets.
    for (z, reached) in [(1.0, false), (0.015, true)] {
        let target = translation(1.3e308, 1.3e308, z);
        let report = slider.solve_ik(&target, &mut Vector::zeros(), &options);
        assert_eq!(report.translation_error(), z);
        assert_eq!(report.converged(), reached, "{report:?}");
    }
}

#[test]
fn ik_preserves_the_step_tolerance_when_the_joint_norm_overflows() {
    let slide = Screw::prismatic(Vec3::unit(0));
    let chain = Chain::new([slide; 2], Se3::IDENTITY);
    let mut q = Vector([1.3e308, -1.3e308]);
    for (step_tolerance, step, settled) in
        [(1e-310, 1.0, false), (1e-310, 0.01, true), (0.0, 0.0, true)]
    {
        let options = IkOptions { step_tolerance, max_iterations: 0, ..IkOptions::default() };
        let report =
            chain.solve_ik_with(&Se3::IDENTITY, &mut q, &options, |_| Vector([step, -step]));
        assert_eq!(report.converged(), settled, "{report:?}");
    }
}

#[test]
fn ik_resolves_null_space_steps_across_joint_scales() {
    let slide = Screw::prismatic(Vec3::unit(0));
    let chain = Chain::new([slide; 2], Se3::IDENTITY);
    let options = IkOptions {
        step_tolerance: 0.0,
        max_step: f64::MAX,
        max_iterations: 1,
        ..IkOptions::default()
    };
    for distance in [1e-200, 1e200] {
        let mut q = Vector::zeros();
        let rest = Vector([distance, -distance]);
        let report = chain.solve_ik_with(&Se3::IDENTITY, &mut q, &options, |q| rest - *q);
        assert_eq!(q, rest);
        assert!(report.converged(), "{report:?}");
    }
}

#[test]
fn zero_damping_recognizes_a_stationary_solution_on_a_slider() {
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::<f64>::IDENTITY);
    let target = slider.forward(&Vector([0.2]));
    for (v, w) in [(0.0, 0.0), (0.0, 1e-3), (1e-3, 0.0)] {
        let settings =
            IkOptions { translation_damping: v, rotation_damping: w, ..IkOptions::default() };
        let mut seed = Vector([0.2]);
        let report = slider.solve_ik(&target, &mut seed, &settings);
        assert!(report.converged() && report.iterations() == 0, "{report:?}");
        assert_eq!(seed, Vector([0.2]));
        let mut q = Vector([0.0]);
        let reached = slider.solve_ik(&target, &mut q, &settings);
        assert!(reached.converged(), "{reached:?}");
        // This unit slider maps the configured translation tolerance directly to q.
        assert_close!(q[0], 0.2, settings.translation_tolerance);
    }
}

#[test]
fn nonfinite_damping_cannot_certify_a_stationary_solution() {
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::<f64>::IDENTITY);
    let settings = IkOptions { translation_damping: f64::NAN, ..IkOptions::default() };
    let mut q = Vector::zeros();
    assert!(!slider.solve_ik(&Se3::IDENTITY, &mut q, &settings).converged());
}

#[test]
fn zero_damping_preserves_an_exact_null_space_step() {
    let slide = Screw::prismatic(Vec3::unit(0));
    let chain = Chain::new([slide; 2], Se3::<f64>::IDENTITY);
    let settings =
        IkOptions { translation_damping: 0.0, rotation_damping: 0.0, ..IkOptions::default() };
    let mut q = Vector::zeros();
    let rest = Vector([0.25, -0.25]);
    let report = chain.solve_ik_with(&Se3::IDENTITY, &mut q, &settings, |q| rest - *q);
    assert!(report.converged() && report.iterations() == 1, "{report:?}");
    assert_eq!(q, rest);

    let invalid =
        chain.solve_ik_with(&Se3::IDENTITY, &mut q, &settings, |_| Vector([f64::NAN, 0.0]));
    assert!(!invalid.converged());
    assert_eq!(q, rest);
}

#[test]
fn ik_projects_an_infeasible_seed_before_testing_the_pose() {
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::<f64>::IDENTITY)
        .with_limits(Vector([0.0]), Vector([1.0]));
    let mut q = Vector([2.0]);
    let target = slider.forward(&q);
    let settings = IkOptions { max_iterations: 0, ..IkOptions::default() };
    let report = slider.solve_ik(&target, &mut q, &settings);
    assert!(!report.converged());
    assert_eq!(report.translation_error(), 1.0);
    assert_eq!(q, Vector([1.0]));
}

#[test]
fn null_space_objective_keeps_the_task() {
    // Pull the redundant arm's third joint towards 1.0 while holding the end-effector.
    let chain = arm7();
    let q_task = Vector([0.2, 0.5, -0.3, 1.0, 0.4, -0.2, 0.3]);
    let target = chain.forward(&q_task);
    let mut q = q_task;
    let options = IkOptions { max_iterations: 300, ..IkOptions::default() };
    let pull = |q: &Vector<f64, 7>| {
        let mut v = Vector::zeros();
        v[2] = 0.2 * (1.0 - q[2]);
        v
    };
    let report = chain.solve_ik_with(&target, &mut q, &options, pull);
    // Holding a metre-scale pose while projecting a secondary step can
    // accumulate a few dozen ulps per projection over the full iteration budget.
    let tolerance = 64.0 * f64::EPSILON * options.max_iterations as f64;
    assert_close!(report.translation_error(), 0.0, tolerance, "{report:?}");
    assert_close!(report.rotation_error(), 0.0, tolerance, "{report:?}");
    assert!(q[2] > q_task[2] + 0.1, "the secondary objective moved nothing: {q:?}");
}

#[test]
fn ik_does_not_wander_from_a_poorly_conditioned_start() {
    // Found by proptest: with error-independent damping the first steps followed near-null
    // directions and drifted to q₁ ≈ 2 before stalling. Error-scaled damping fixes it.
    let chain = ur5();
    let q_target = Vector([0.0, -1.538_520_849, -0.737_947_907, 0.0, 1.331_200_682, 0.0]);
    let target = chain.forward(&q_target);
    let mut q = q_target + Vector([0.345_548_819, 0.245_141_079, 0.0, 0.0, 0.0, 0.0]);
    let report = chain.solve_ik(&target, &mut q, &IkOptions::default());
    assert!(report.converged() && report.iterations() < 15, "{report:?}");
    // Solving normal equations squares the Jacobian condition number.
    // Even with half the bits lost, the branch must match at radian scale.
    let tolerance = 6.0 * f64::EPSILON.sqrt();
    assert_close!((q - q_target).norm(), 0.0, tolerance, "converged to another branch: {q:?}");
}

#[test]
fn f32_chain_tracks_f64() {
    let z = Vec3::new(0.0f32, 0.0, 1.0);
    let arm = Chain::new(
        [Screw::revolute(z, Vec3::zeros()), Screw::revolute(z, Vec3::new(1.0, 0.0, 0.0))],
        Se3::new(So3::IDENTITY, Vec3::new(2.0, 0.0, 0.0)),
    );
    let p = arm.forward(&Vector([0.3, 0.9])).translation();
    let expected = Vector([0.3f32.cos() + 1.2f32.cos(), 0.3f32.sin() + 1.2f32.sin(), 0.0]);
    // Two single-precision rotations on an arm of length two.
    assert_close!(p, expected, 32.0 * f32::EPSILON * 2.0);
}

/// A planar two-link arm with link lengths `l`, in any scalar type.
fn planar_two_link<S: liebe_core::Scalar>(l: S) -> Chain<S, 2> {
    let z = Vec3::new(S::ZERO, S::ZERO, S::ONE);
    Chain::new(
        [Screw::revolute(z, Vec3::zeros()), Screw::revolute(z, Vec3::new(l, S::ZERO, S::ZERO))],
        Se3::new(So3::IDENTITY, Vec3::new(l + l, S::ZERO, S::ZERO)),
    )
}

/// Recorded by the numerics review: the defaults were `1e-9`, below one `f32` ulp at 1 m, so a
/// reachable target ran all 200 iterations and reported `converged = false` one ulp away.
#[test]
fn f32_ik_converges_with_default_options() {
    let arm = planar_two_link(1.0f32);
    for i in 0..8u8 {
        for j in 1..8u8 {
            let goal = Vector([f32::from(i) * 0.4 - 1.4, f32::from(j) * 0.35]);
            let target = arm.forward(&goal);
            let mut q = goal + Vector([0.1, -0.1]);
            let report = arm.solve_ik(&target, &mut q, &IkOptions::default());
            assert!(report.converged() && report.iterations() < 20, "{goal:?}: {report:?}");
        }
    }
}

/// The translation tolerance is relative to `max(1, ‖t*‖)`, so it stays reachable for a chain
/// measured in millimetres, in `f32` as well as `f64`.
#[test]
fn ik_tolerance_scales_with_the_target() {
    let arm = planar_two_link(1000.0f32);
    let target = arm.forward(&Vector([0.3, 0.9]));
    let mut q = Vector([0.2, 1.0]);
    let report = arm.solve_ik(&target, &mut q, &IkOptions::default());
    assert!(report.converged(), "{report:?}");

    let arm = planar_two_link(1000.0f64);
    let target = arm.forward(&Vector([0.3, 0.9]));
    let mut q = Vector([0.2, 1.0]);
    assert!(arm.solve_ik(&target, &mut q, &IkOptions::default()).converged());
}

/// A NaN step used to pass `(max_step / ‖Δq‖).min(1)` as a full step, and `Chain::clamp`
/// snapped NaN joints onto a limit. Now the solve stops unconverged and NaN stays NaN.
#[test]
fn ik_stops_on_a_non_finite_step() {
    let arm = planar_two_link(1.0f64).with_limits(Vector([-1.0, -1.0]), Vector([1.0, 1.0]));
    assert!(arm.clamp(Vector([f64::NAN, 5.0]))[0].is_nan());
    assert_eq!(arm.clamp(Vector([f64::NEG_INFINITY, 5.0])), Vector([-1.0, 1.0]));

    let target = arm.forward(&Vector([0.3, 0.9]));
    let mut q = Vector([0.2, 0.8]);
    let report =
        arm.solve_ik_with(&target, &mut q, &IkOptions::default(), |_| Vector([f64::NAN, 0.0]));
    assert!(!report.converged() && report.iterations() == 0, "{report:?}");
    assert_eq!(q, Vector([0.2, 0.8]), "q must be left untouched");
}

/// Far from the start, DLS converges most of the time but not always; global answers come
/// from the analytic solver. Fixed-seed sweep over 0.4 rad perturbations.
#[test]
fn ur5_ik_converges_from_far_starts_in_most_cases() {
    use proptest::strategy::ValueTree;
    use proptest::test_runner::{Config, TestRng, TestRunner};

    let chain = ur5();
    let mut runner =
        TestRunner::new_with_rng(Config::default(), TestRng::deterministic_rng(Default::default()));
    let strategy = (joints::<6>(2.5), joints::<6>(0.4));
    let (mut tried, mut converged) = (0, 0);
    while tried < 2000 {
        let (q, noise) = strategy.new_tree(&mut runner).unwrap().current();
        if chain.kinematics(&q).manipulability() <= REGULAR_VOLUME {
            continue;
        }
        let mut guess = q + noise;
        tried += 1;
        converged += usize::from(
            chain.solve_ik(&chain.forward(&q), &mut guess, &IkOptions::default()).converged(),
        );
    }
    assert!(converged * 100 >= tried * 95, "{converged}/{tried} converged");
}

/// Recorded by proptest: from this 0.4 rad start DLS walks into a singular configuration and
/// stalls. The run must stay finite, and the analytic solver must still recover `q`.
#[test]
fn ur5_far_start_stall_is_covered_by_the_analytic_solver() {
    use liebe::kinematics::analytic::ThreeParallel;

    let chain = ur5();
    let q = Vector([
        0.0,
        1.2585988558394816,
        0.501924879443343,
        -0.7193925769412262,
        -1.044950558262769,
        0.0,
    ]);
    let noise =
        Vector([0.37704645363973005, 0.0, -0.3758028371077612, 0.17571071418759635, 0.0, 0.0]);
    let target = chain.forward(&q);

    let mut guess = q + noise;
    let report = chain.solve_ik(&target, &mut guess, &IkOptions::default());
    assert!(report.translation_error().is_finite() && report.rotation_error().is_finite());

    let solutions = ThreeParallel::new(&chain).unwrap().solve(&target);
    let mut nearest = f64::INFINITY;
    for angles in solutions.iter() {
        let error = max_abs_angle(&(Vector(*angles) - q));
        assert!(error.is_finite(), "{angles:?}");
        nearest = nearest.min(error);
    }
    // The analytic roots include a full-turn reduction after the six
    // joint rotations and inverse trigonometric evaluations.
    assert_close!(nearest, 0.0, 64.0 * f64::EPSILON * TAU, "{solutions:?}");
}

fn max_abs_angle<const N: usize>(d: &Vector<f64, N>) -> f64 {
    use core::f64::consts::PI;
    d.map(|x| (x + PI).rem_euclid(TAU) - PI).max_abs()
}

/// `Chain::to_tree` used to build an unlimited tree, silently dropping the chain's joint limits.
#[test]
fn chain_tree_keeps_the_joint_limits() {
    let lower = Vector([-1.0, -2.0, -0.5, -3.0, -1.5, -0.25]);
    let upper = Vector([1.0, 0.5, 2.0, 3.0, 1.5, 0.25]);
    let tree = ur5().with_limits(lower, upper).to_tree();
    for j in tree.joints() {
        assert_eq!(tree.limits(j), (lower[j.index()], upper[j.index()]));
    }
}

#[test]
fn tree_joints_start_unlimited() {
    let mut tree = Tree::<f64>::new();
    let joint = tree.add(None, Screw::prismatic(Vec3::new(0.0, 0.0, 1.0)), Se3::IDENTITY).unwrap();
    assert_eq!(tree.limits(joint), (f64::NEG_INFINITY, f64::INFINITY));
}

#[test]
fn tree_rejects_an_empty_joint_range() {
    let mut tree = Tree::<f64>::new();
    let joint = tree.add(None, Screw::prismatic(Vec3::new(0.0, 0.0, 1.0)), Se3::IDENTITY).unwrap();
    assert_eq!(tree.set_limits(joint, 1.0, -1.0), Err(TreeError::InvalidLimits(joint)));
    assert_eq!(tree.limits(joint), (f64::NEG_INFINITY, f64::INFINITY));
}

#[test]
fn unknown_parent_preserves_tree_and_its_next_index() {
    let mut tree = Tree::new();
    let slider = Screw::prismatic(v3(0.0, 0.0, 1.0));
    let parent = mixed().end_effector();
    assert_eq!(
        tree.add(Some(parent), slider, Se3::IDENTITY),
        Err(TreeError::UnknownParent(parent))
    );
    assert!(tree.is_empty());
    let root = tree.add(None, slider, Se3::IDENTITY).unwrap();
    assert_eq!(root.index(), 0);
    assert_eq!(tree.joint(0), Some(root));
    assert_eq!(tree.joint(1), None);
    assert_eq!(mixed().joint(4), None);
}

#[test]
fn limits_for_an_unknown_joint_leave_the_tree_unchanged() {
    let mut tree = Tree::<f64>::new();
    let joint = mixed().end_effector();
    assert_eq!(tree.set_limits(joint, -1.0, 1.0), Err(TreeError::UnknownJoint(joint)));
    assert!(tree.is_empty());
}

#[test]
fn nan_limits_preserve_the_previous_interval() {
    let mut tree = mixed().to_tree();
    let joint = mixed().end_effector();
    tree.set_limits(joint, -1.0, 1.0).unwrap();
    for (lower, upper) in [(f64::NAN, 2.0), (-2.0, f64::NAN)] {
        assert_eq!(tree.set_limits(joint, lower, upper), Err(TreeError::InvalidLimits(joint)));
        assert_eq!(tree.limits(joint), (-1.0, 1.0));
    }
}

#[test]
fn coincident_infinite_limits_preserve_the_previous_interval() {
    let mut tree = mixed().to_tree();
    let joint = mixed().end_effector();
    tree.set_limits(joint, -1.0, 1.0).unwrap();
    for bound in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(tree.set_limits(joint, bound, bound), Err(TreeError::InvalidLimits(joint)));
        assert_eq!(tree.limits(joint), (-1.0, 1.0));
    }
}

#[test]
#[should_panic(expected = "empty or NaN joint range")]
fn a_chain_rejects_coincident_positive_infinite_limits() {
    let stop = Vector([0.0, 0.0, f64::INFINITY, 0.0]);
    let _ = mixed().with_limits(stop, stop);
}

#[test]
#[should_panic(expected = "empty or NaN joint range")]
fn a_chain_rejects_coincident_negative_infinite_limits() {
    let stop = Vector([0.0, f64::NEG_INFINITY, 0.0, 0.0]);
    let _ = mixed().with_limits(stop, stop);
}

#[test]
fn kinematics_visits_each_ancestor_once_from_link_to_root() {
    let mut tree = Tree::new();
    let slide = Screw::prismatic(Vec3::unit(2));
    let root = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let _sibling = tree.add(Some(root), slide, Se3::IDENTITY).unwrap();
    let tip = tree.add(Some(root), slide, Se3::IDENTITY).unwrap();
    let mut visits = Vec::new();
    let pose = tree.kinematics_with(tip, |id, column| {
        visits.push((id, column));
        if id == tip { 0.25 } else { 0.5 }
    });
    assert_eq!(visits, [(tip, slide.twist()), (root, slide.twist())]);
    assert_eq!(pose.translation(), Vec3::new(0.0, 0.0, 0.75));
}

proptest! {
    #[test]
    fn branch_columns_match_the_serial_jacobians(q in joints::<4>(2.0)) {
        let chain = mixed();
        let mut tree = Tree::new();
        let mut parent = None;
        for (i, &screw) in chain.screws().iter().enumerate() {
            let next = tree.add(parent, screw, chain.home()).unwrap();
            // Interleave unrelated siblings. Their NaN coordinates must never be read.
            let _ = tree.add(parent, screw, Se3::IDENTITY).unwrap();
            prop_assert_eq!(next.index(), 2 * i);
            parent = Some(next);
        }

        let tip = parent.unwrap();
        let angles = q.iter().flat_map(|&x| [x, f64::NAN]).collect::<Vec<_>>();
        let branch = tree.kinematics(tip, &angles);
        let reference = chain.kinematics(&q);
        prop_assert_eq!(branch.path(), tree.path(tip));
        prop_assert_eq!(branch.path().len(), 4);
        // Reverse and forward products round differently in four adjoint
        // transports, each with a metre-scale cross product and rotation.
        let tolerance = 64.0 * f64::EPSILON * 4.0;
        assert_close!(branch.pose().to_matrix(), reference.pose().to_matrix(), tolerance);
        for i in 0..4 {
            let body = branch.body_jacobian()[i] - reference.body_jacobian().column(i);
            let space = branch.space_jacobian()[i] - reference.space_jacobian().column(i);
            assert_close!(body.norm(), 0.0, tolerance, "body column {i}");
            assert_close!(space.norm(), 0.0, tolerance, "space column {i}");
        }
    }
}

#[test]
fn base_and_tip_jacobians_pair_with_wrenches_in_their_own_frames() {
    use liebe::frames::{Wrench, frames, power};
    frames!(Base, Tip);

    let chain = mixed().in_frames::<Base, Tip>();
    let q = Vector([0.5, 0.3, -0.4, 0.7]);
    let rates = Vector([-0.1, 0.3, 0.2, -0.5]);
    let tip_load = Wrench::<Tip>::new(Vector([0.8, -0.2, 1.0, -0.6, 0.1, 0.7]));
    let motion = chain.kinematics(&q);
    let space_load = motion.pose() * tip_load;
    let tip_power = power(motion.body_jacobian() * rates, tip_load);
    let space_power = power(motion.space_jacobian() * rates, space_load);
    let joint_torque = chain.space_jacobian(&q).transpose() * space_load;
    // Both transports involve several cross products and a quaternion product.
    let tolerance = 48.0 * f64::EPSILON;
    assert_close!(tip_power, space_power, tolerance);
    assert_close!(tip_power, rates.dot(&joint_torque), tolerance);
}

#[test]
fn a_nan_step_limit_never_allows_an_unrestricted_ik_step() {
    let arm = planar_two_link(1.0f64);
    let target = arm.forward(&Vector([0.3, 0.9]));
    let mut q = Vector([0.2, 0.8]);
    let options = IkOptions { max_step: f64::NAN, ..IkOptions::default() };
    let report = arm.solve_ik(&target, &mut q, &options);
    assert!(!report.converged());
    assert_eq!(q, Vector([0.2, 0.8]));
}

#[test]
fn an_unconverged_ik_report_describes_the_last_joint_vector() {
    let slider = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::<f64>::IDENTITY);
    let half_turn = So3::from_quaternion([0.0, 1.0, 0.0, 0.0]);
    let target = Se3::new(half_turn, Vec3::unit(0) * 3.0);
    let options = IkOptions { max_iterations: 1, ..IkOptions::default() };
    let mut q = Vector::zeros();
    let report = slider.solve_ik(&target, &mut q, &options);
    assert!(!report.converged());
    assert_eq!(report.iterations(), 1);
    assert!(q[0] > 0.0);
    assert_eq!(report.translation_error(), 3.0 - q[0]);
    assert_eq!(report.rotation_error(), core::f64::consts::PI);
    assert_eq!(report.manipulability(), 1.0);
}
