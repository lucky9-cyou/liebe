//! Product-of-exponentials kinematics: FK, Jacobians, trees and IK.

use core::f64::consts::FRAC_PI_2;

use liebe::kinematics::{Chain, IkOptions, JointId, Kinematics, Screw, Tree};
use liebe_core::{LieGroup, Matrix, Se3, So3, Vec3, Vector};
use proptest::prelude::*;

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn translation(x: f64, y: f64, z: f64) -> Se3<f64> {
    Se3::from_rotation_translation(So3::IDENTITY, v3(x, y, z))
}

/// The UR5 in its zero configuration (Lynch & Park, *Modern Robotics*, Example 4.5).
fn ur5() -> Chain<f64, 6> {
    let (w1, w2, l1, l2, h1, h2) = (0.109, 0.082, 0.425, 0.392, 0.089, 0.095);
    let (y, z) = (v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let screws = [
        Screw::revolute(z, v3(0.0, 0.0, 0.0)),
        Screw::revolute(y, v3(0.0, 0.0, h1)),
        Screw::revolute(y, v3(l1, 0.0, h1)),
        Screw::revolute(y, v3(l1 + l2, 0.0, h1)),
        Screw::revolute(-z, v3(l1 + l2, w1, 0.0)),
        Screw::revolute(y, v3(l1 + l2, 0.0, h1 - h2)),
    ];
    let r = So3::from_matrix(&Matrix([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]));
    Chain::new(screws, Se3::from_rotation_translation(r, v3(l1 + l2, w1 + w2, h1 - h2)))
}

/// A 7-DoF anthropomorphic arm: spherical shoulder, elbow, spherical wrist.
fn arm7() -> Chain<f64, 7> {
    let (x, y, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let (shoulder, elbow, wrist) = (v3(0.0, 0.0, 0.3), v3(0.0, 0.0, 0.7), v3(0.0, 0.0, 1.1));
    let screws = [
        Screw::revolute(z, shoulder),
        Screw::revolute(y, shoulder),
        Screw::revolute(z, shoulder),
        Screw::revolute(y, elbow),
        Screw::revolute(z, wrist),
        Screw::revolute(y, wrist),
        Screw::revolute(x, wrist),
    ];
    Chain::new(screws, translation(0.0, 0.0, 1.2))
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

fn max_abs<const R: usize, const C: usize>(m: Matrix<f64, R, C>) -> f64 {
    m.max_abs()
}

/// Central differences of `q ↦ log(T(q)⁻¹ T(q + h e_k))` (body) or `log(T(q + h e_k) T(q)⁻¹)`.
fn numeric_jacobian<const N: usize>(
    chain: &Chain<f64, N>,
    q: &Vector<f64, N>,
    body: bool,
) -> Matrix<f64, 6, N> {
    let h = 1e-6;
    let t = chain.forward(q);
    let twist = |dq: f64, k: usize| {
        let mut shifted = *q;
        shifted[k] += dq;
        let moved = chain.forward(&shifted);
        if body { (t.inverse() * moved).log() } else { (moved * t.inverse()).log() }
    };
    let mut j = Matrix::zeros();
    for k in 0..N {
        let column = (twist(h, k) - twist(-h, k)) * (0.5 / h);
        for i in 0..6 {
            j[i][k] = column[i];
        }
    }
    j
}

fn check_jacobians<const N: usize>(chain: &Chain<f64, N>, q: &Vector<f64, N>) {
    let k = chain.kinematics(q);
    assert!(max_abs(k.body_jacobian - numeric_jacobian(chain, q, true)) < 1e-8);
    assert!(max_abs(k.space_jacobian - numeric_jacobian(chain, q, false)) < 1e-8);
    assert!(max_abs(k.pose.adjoint() * k.body_jacobian - k.space_jacobian) < 1e-12);
    assert!(max_abs(k.pose.matrix() - chain.forward(q).matrix()) < 1e-14);
}

proptest! {
    #[test]
    fn forward_is_the_product_of_exponentials(q in joints::<6>(3.0)) {
        let chain = ur5();
        let product = chain
            .screws()
            .iter()
            .zip(q.iter())
            .fold(Matrix::identity(), |m, (s, &qi)| m * Se3::exp(s.0 * qi).matrix());
        let expected = product * chain.home().matrix();
        prop_assert!(max_abs(chain.forward(&q).matrix() - expected) < 1e-13);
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
        prop_assert!((s.transported(&g).0 - g.adjoint() * s.0).norm() < 1e-13);
    }

    #[test]
    /// DLS is a local method: inside the Newton basin it must converge, and fast.
    fn ur5_ik_converges_inside_the_newton_basin(q in joints::<6>(2.5), noise in joints::<6>(0.05)) {
        let chain = ur5();
        let target = chain.forward(&q);
        let mut guess = q + noise;
        prop_assume!(chain.kinematics(&q).manipulability() > 1e-3);
        let report = chain.solve_ik(&target, &mut guess, &IkOptions::default());
        prop_assert!(report.converged, "{report:?}");
        prop_assert!(report.iterations < 50);
    }

    #[test]
    fn seven_dof_ik_reaches_random_targets(q in joints::<7>(2.0), noise in joints::<7>(0.6)) {
        let chain = arm7();
        let target = chain.forward(&q);
        let mut guess = q + noise;
        prop_assume!(chain.kinematics(&q).manipulability() > 1e-3);
        let report = chain.solve_ik(&target, &mut guess, &IkOptions::default());
        prop_assert!(report.converged, "{report:?}");
    }

    #[test]
    fn joint_limits_hold_during_ik(q in joints::<6>(1.0), noise in joints::<6>(0.4)) {
        let limit = Vector([1.2; 6]);
        let chain = ur5().with_limits(-limit, limit);
        let target = chain.forward(&q);
        let mut guess = q + noise;
        chain.solve_ik(&target, &mut guess, &IkOptions::default());
        prop_assert!(guess.iter().all(|x| x.abs() <= 1.2));
    }

    #[test]
    fn tree_branches_match_their_chains(q in joints::<7>(2.0)) {
        // Two fingers sharing a palm joint: palm + 3 joints, palm + 3 joints.
        let chain = arm7();
        let s = chain.screws();
        let mut tree = Tree::new();
        let palm = tree.add(None, s[0], translation(0.0, 0.0, 0.3));
        let mut tip = palm;
        for (i, &screw) in s[1..4].iter().enumerate() {
            let home = if i == 2 { chain.home() } else { translation(0.0, 0.0, 0.5) };
            tip = tree.add(Some(tip), screw, home);
        }
        let mut other = palm;
        for &screw in &s[4..7] {
            other = tree.add(Some(other), screw, chain.home());
        }

        let qt = [q[0], q[1], q[2], q[3], q[4], q[5], q[6]];
        let poses = tree.forward(&qt);
        let first = Chain::new([s[0], s[1], s[2], s[3]], chain.home());
        let second = Chain::new([s[0], s[4], s[5], s[6]], chain.home());
        let close = |a: Se3<f64>, b: Se3<f64>| max_abs(a.matrix() - b.matrix()) < 1e-13;
        prop_assert!(close(poses[tip.0], first.forward(&Vector([q[0], q[1], q[2], q[3]]))));
        prop_assert!(close(poses[other.0], second.forward(&Vector([q[0], q[4], q[5], q[6]]))));
        prop_assert_eq!(tree.parent(tip), Some(JointId(2)));
    }
}

#[test]
fn prismatic_and_helical_joints_move_as_their_screws_say() {
    let slide = Chain::new([Screw::prismatic(v3(0.0, 0.0, 3.0))], Se3::IDENTITY);
    assert!((slide.forward(&Vector([0.25])).translation() - v3(0.0, 0.0, 0.25)).norm() < 1e-15);

    // A quarter turn about z through (1, 0, 0) advancing 0.1 per radian.
    let pitch = 0.1;
    let screw = Screw::helical(v3(0.0, 0.0, 1.0), v3(1.0, 0.0, 0.0), pitch);
    let nut = Chain::new([screw], Se3::IDENTITY);
    let moved = nut.forward(&Vector([FRAC_PI_2])) * v3(2.0, 0.0, 0.0);
    assert!((moved - v3(1.0, 1.0, pitch * FRAC_PI_2)).norm() < 1e-14);
    assert!((screw.pitch() - pitch).abs() < 1e-15);
}

#[test]
fn revolute_screws_are_their_axis_lines() {
    let (axis, point) = (v3(0.0, 2.0, 0.0), v3(0.3, -1.0, 0.7));
    let line = Screw::revolute(axis, point).axis().unwrap();
    let expected = liebe_core::Line::through(point, axis.normalized());
    assert!((line.direction() - expected.direction()).norm() < 1e-15);
    assert!((line.moment() - expected.moment()).norm() < 1e-15);
    assert!(Screw::<f64>::prismatic(axis).axis().is_none());

    // The helical axis strips the pitch from the moment.
    let helical = Screw::helical(axis, point, 0.4).axis().unwrap();
    assert!((helical.moment() - expected.moment()).norm() < 1e-15);
}

#[test]
fn manipulability_is_frame_invariant_and_vanishes_at_singularities() {
    // Ad_T has unit determinant, so body and space Jacobians give the same measure.
    let chain = ur5();
    let k = chain.kinematics(&Vector([0.3, -1.1, 0.8, 0.4, 1.3, -0.6]));
    let space = Kinematics { body_jacobian: k.space_jacobian, ..k };
    assert!(k.manipulability() > 1e-3);
    assert!((k.manipulability() - space.manipulability()).abs() < 1e-12);

    // Wrist singularity: q5 = 0 aligns the axes of joints 4 and 6.
    let wrist = chain.kinematics(&Vector([0.3, -1.1, 0.8, 0.4, 0.0, -0.6]));
    assert!(wrist.manipulability() < 1e-12);

    // Fewer than six joints still get a meaningful measure.
    let z = v3(0.0, 0.0, 1.0);
    let planar = Chain::new([Screw::revolute(z, v3(0.0, 0.0, 0.0))], translation(1.0, 0.0, 0.0));
    let one = planar.kinematics(&Vector([0.7])).manipulability();
    assert!((one - 2f64.sqrt()).abs() < 1e-14, "‖[v; ω]‖ = ‖[0, 1, 0, 0, 0, 1]‖, got {one}");
}

#[test]
fn ik_stays_finite_at_the_elbow_singularity() {
    // Elbow fully straight: joints 2–4 align and the arm loses a direction.
    let chain = ur5();
    let target = chain.forward(&Vector([0.4, -0.3, 0.0, 0.2, 0.9, 0.1]));
    let mut q = Vector([0.4, -0.3, 0.3, 0.2, 0.9, 0.1]);
    let report = chain.solve_ik(&target, &mut q, &IkOptions::default());
    assert!(q.iter().all(|x| x.is_finite()));
    assert!(report.translation_error < 1e-6 && report.rotation_error < 1e-6, "{report:?}");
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
    assert!(report.translation_error < 1e-6 && report.rotation_error < 1e-6, "{report:?}");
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
    assert!(report.converged && report.iterations < 15, "{report:?}");
    assert!((q - q_target).norm() < 1e-6, "converged to another branch: {q:?}");
}

#[test]
fn f32_chain_tracks_f64() {
    let z = Vec3::new(0.0f32, 0.0, 1.0);
    let arm = Chain::new(
        [Screw::revolute(z, Vec3::zeros()), Screw::revolute(z, Vec3::new(1.0, 0.0, 0.0))],
        Se3::from_rotation_translation(So3::IDENTITY, Vec3::new(2.0, 0.0, 0.0)),
    );
    let p = arm.forward(&Vector([0.3, 0.9])).translation();
    let expected = [0.3f32.cos() + 1.2f32.cos(), 0.3f32.sin() + 1.2f32.sin(), 0.0];
    assert!((0..3).all(|i| (p[i] - expected[i]).abs() < 1e-5));
}

/// A planar two-link arm with link lengths `l`, in any scalar type.
fn planar_two_link<S: liebe_core::Scalar>(l: S) -> Chain<S, 2> {
    let z = Vec3::new(S::ZERO, S::ZERO, S::ONE);
    Chain::new(
        [Screw::revolute(z, Vec3::zeros()), Screw::revolute(z, Vec3::new(l, S::ZERO, S::ZERO))],
        Se3::from_rotation_translation(So3::IDENTITY, Vec3::new(l + l, S::ZERO, S::ZERO)),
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
            assert!(report.converged && report.iterations < 20, "{goal:?}: {report:?}");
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
    assert!(report.converged, "{report:?}");

    let arm = planar_two_link(1000.0f64);
    let target = arm.forward(&Vector([0.3, 0.9]));
    let mut q = Vector([0.2, 1.0]);
    assert!(arm.solve_ik(&target, &mut q, &IkOptions::default()).converged);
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
    assert!(!report.converged && report.iterations == 0, "{report:?}");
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
        if chain.kinematics(&q).manipulability() <= 1e-3 {
            continue;
        }
        let mut guess = q + noise;
        tried += 1;
        converged += usize::from(
            chain.solve_ik(&chain.forward(&q), &mut guess, &IkOptions::default()).converged,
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
    assert!(report.translation_error.is_finite() && report.rotation_error.is_finite());

    let solutions = ThreeParallel::new(&chain).unwrap().solve(&target);
    assert!(solutions.iter().any(|s| max_abs_angle(&(Vector(*s) - q)) < 1e-9), "{solutions:?}");
}

fn max_abs_angle<const N: usize>(d: &Vector<f64, N>) -> f64 {
    use core::f64::consts::{PI, TAU};
    d.iter().map(|x| ((x + PI).rem_euclid(TAU) - PI).abs()).fold(0.0, nan_max)
}

/// `max(m, x)` that keeps NaN: `f64::max` ignores it, which would let a NaN error pass a check.
fn nan_max(m: f64, x: f64) -> f64 {
    if x.is_nan() || x > m { x } else { m }
}

/// `Chain::tree` used to build an unlimited tree, silently dropping the chain's joint limits.
#[test]
fn chain_tree_keeps_the_joint_limits() {
    let lower = Vector([-1.0, -2.0, -0.5, -3.0, -1.5, -0.25]);
    let upper = Vector([1.0, 0.5, 2.0, 3.0, 1.5, 0.25]);
    let tree = ur5().with_limits(lower, upper).tree();
    for j in 0..6 {
        assert_eq!(tree.limits(JointId(j)), (lower[j], upper[j]));
    }
}

#[test]
fn tree_joints_start_unlimited() {
    let mut tree = Tree::<f64>::new();
    let joint = tree.add(None, Screw::prismatic(Vec3::new(0.0, 0.0, 1.0)), Se3::IDENTITY);
    assert_eq!(tree.limits(joint), (f64::NEG_INFINITY, f64::INFINITY));
}

#[test]
#[should_panic(expected = "empty or NaN joint range")]
fn tree_rejects_an_empty_joint_range() {
    let mut tree = Tree::<f64>::new();
    let joint = tree.add(None, Screw::prismatic(Vec3::new(0.0, 0.0, 1.0)), Se3::IDENTITY);
    tree.set_limits(joint, 1.0, -1.0);
}
