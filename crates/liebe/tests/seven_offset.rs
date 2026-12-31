//! Seven-axis inverse kinematics at a prescribed seventh joint.

#[path = "../../robots.rs"]
pub mod robots;

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use liebe::kinematics::analytic::{Fit, SevenOffset, SevenSrs, StructureError};
use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Scalar, Se3, So3, Vec3, Vector};
use proptest::prelude::*;
use robots::panda;

/// Independently compose the local joint origins, rotations and flange from franka_ros.
fn flange(q: Vector<f64, 7>) -> Se3<f64> {
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    let origins = [
        (z * 0.333, 0.0),
        (Vec3::zeros(), -FRAC_PI_2),
        (-y * 0.316, FRAC_PI_2),
        (x * 0.0825, FRAC_PI_2),
        (-x * 0.0825 + y * 0.384, -FRAC_PI_2),
        (Vec3::zeros(), FRAC_PI_2),
        (x * 0.088, FRAC_PI_2),
    ];
    let mut pose = Se3::IDENTITY;
    for ((origin, roll), angle) in origins.into_iter().zip(q.0) {
        let rotation = So3::from_axis_angle(x, roll) * So3::from_axis_angle(z, angle);
        pose = pose * Se3::new(rotation, origin);
    }
    pose * Se3::from_translation(z * 0.107)
}

fn same_angles(q: Vector<f64, 7>, joints: Vector<f64, 7>) -> bool {
    // Near a reach extremum, O(ε) of Cartesian rounding can cost O(√ε) in a joint.
    q.iter().zip(joints.iter()).all(|(angle, found)| {
        let gap = angle - found;
        gap.sin().atan2(gap.cos()).abs() < 1e-7
    })
}

fn verify_pose(arm: &Chain<f64, 7>, target: Se3<f64>, joints: Vector<f64, 7>) {
    let error = (arm.forward(&joints).inverse() * target).log().norm();
    assert!(error < 1e-12, "{joints:?} gave pose error {error:e}");
}

fn panda_joints() -> impl Strategy<Value = Vector<f64, 7>> {
    let (lo, hi) = panda::<f64>().limits();
    proptest::array::uniform7(0.0..1.0)
        .prop_map(move |u| Vector::from_fn(|i| lo[i] + u[i] * (hi[i] - lo[i])))
}

proptest! {
    #[test]
    fn every_panda_branch_reaches_the_flange_and_one_recovers_the_input(q in panda_joints()) {
        let arm = panda();
        let solver = SevenOffset::new(&arm).unwrap();
        let target = arm.forward(&q);
        prop_assert!((flange(q).inverse() * target).log().norm() < 1e-12);
        let roots = solver.solve(&target, q[6]);
        prop_assert_eq!(roots.fit(), Fit::Exact);
        prop_assert!(roots.iter().any(|s| same_angles(q, s)), "lost {:?} in {:?}", q, roots);
        for joint in roots {
            prop_assert_eq!(joint[6], q[6]);
            verify_pose(&arm, target, joint);
        }
        let bounded = solver.solve_with_limits(&target, q[6], arm.limits());
        prop_assert!(bounded.iter().any(|s| same_angles(q, s)), "lost {:?} in {:?}", q, bounded);
        for joint in bounded {
            prop_assert_eq!(joint, arm.clamp(joint));
            verify_pose(&arm, target, joint);
        }
    }
}

#[test]
fn both_elbows_both_wrist_branches_and_both_shoulders_are_distinct() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let q = Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]);
    let target = flange(q);
    let roots = solver.solve(&target, q[6]);
    assert_eq!(roots.len(), 8);
    for (i, joint) in roots.iter().enumerate() {
        assert!(roots.iter().take(i).all(|other| !same_angles(joint, other)));
        verify_pose(&arm, target, joint);
    }
}

#[test]
fn a_change_of_base_and_tool_preserves_the_joint_solutions() {
    let arm = panda();
    let world_from_base = Se3::new(So3::exp(Vec3::new(0.4, -0.2, 0.7)), Vec3::new(0.8, -0.5, 0.1));
    let flange_from_tool =
        Se3::new(So3::exp(Vec3::new(-0.1, 0.9, 0.2)), Vec3::new(-0.05, 0.03, 0.14));
    let transformed = Chain::new(
        arm.screws().map(|screw| world_from_base * screw),
        world_from_base * arm.home() * flange_from_tool,
    );
    let q = Vector([0.5, -0.7, 0.1, -2.1, 1.2, 1.4, -0.1]);
    let target = world_from_base * flange(q) * flange_from_tool;
    let roots = SevenOffset::new(&transformed).unwrap().solve(&target, q[6]);
    assert!(roots.iter().any(|joint| (joint - q).norm() < 1e-12));
    for joint in roots {
        verify_pose(&transformed, target, joint);
    }
}

#[test]
fn singular_shoulder_keeps_a_feasible_sum_of_outer_joints() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let q = Vector([TAU + 0.4, 0.0, 1.1, -1.2, 0.5, 3.5, 0.8]);
    let target = arm.forward(&q);
    let margin = Vector([0.01; 7]);
    let roots = solver.solve_with_limits(&target, q[6], (q - margin, q + margin));
    assert_eq!(roots.len(), 1, "{roots:?}");
    for joint in roots {
        assert!((0..7).all(|i| q[i] - margin[i] <= joint[i] && joint[i] <= q[i] + margin[i]));
        verify_pose(&arm, target, joint);
    }
}

#[test]
fn free_fifth_joint_respects_a_narrow_shoulder_interval() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let q = Vector([0.5, -0.7, 0.1, 0.0, 1.2, 1.4, -0.1]);
    let target = arm.forward(&q);
    let margin = Vector([1e-6, 1e-6, 1e-6, 0.0, 0.5, 1e-6, 0.0]);
    let roots = solver.solve_with_limits(&target, q[6], (q - margin, q + margin));
    assert!(!roots.is_empty());
    for joint in roots {
        assert!((0..7).all(|i| q[i] - margin[i] <= joint[i] && joint[i] <= q[i] + margin[i]));
        verify_pose(&arm, target, joint);
    }
}

#[test]
fn free_sixth_joint_respects_a_locked_shoulder() {
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    let arm = Chain::new(
        [
            Screw::revolute(z, Vec3::zeros()),
            Screw::revolute(y, Vec3::zeros()),
            Screw::revolute(z, Vec3::zeros()),
            Screw::revolute(-y, z),
            Screw::revolute(z, z * 1.5),
            Screw::revolute(x, z * 1.5),
            Screw::revolute(-z, z * 1.5 + y * 0.1),
        ],
        Se3::IDENTITY,
    );
    let solver = SevenOffset::new(&arm).unwrap();
    let q = Vector([0.5, -0.7, 0.1, 2.0 * PI / 3.0, 0.0, 1.4, -0.1]);
    let target = arm.forward(&q);
    let margin = Vector([0.0, 0.0, 0.0, 0.0, 0.1, 0.5, 0.0]);
    let roots = solver.solve_with_limits(&target, q[6], (q - margin, q + margin));
    assert!(roots.iter().any(|joint| same_angles(q, joint)));
    for joint in roots {
        verify_pose(&arm, target, joint);
    }
}

#[test]
fn wrist_tangency_and_elbow_extension_allow_locked_joints() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let straight = -(0.0825_f64 / 0.316).atan() - (0.0825_f64 / 0.384).atan();
    for (q4, q5) in [(straight, 0.6), (-1.2, FRAC_PI_2), (-1.2, -FRAC_PI_2)] {
        let q = Vector([0.4, -0.8, 0.2, q4, q5, 1.4, -0.2]);
        let target = arm.forward(&q);
        assert_eq!(solver.solve_with_limits(&target, q[6], (q, q)).get(0), Some(q));
        let roots = solver.solve(&target, q[6]);
        assert!(roots.iter().any(|joint| same_angles(q, joint)), "{roots:?}");
        for joint in roots {
            verify_pose(&arm, target, joint);
        }
    }
}

#[test]
fn a_wrong_parameter_unreachable_target_or_invalid_bounds_yield_no_roots() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let far = Se3::from_translation(Vec3::new(5.0, 0.0, 0.0));
    assert!(solver.solve(&far, 0.0).is_empty());
    assert!(solver.solve(&arm.home(), f64::NAN).is_empty());
    let invalid = Se3::from_translation(Vec3::new(f64::NAN, 0.0, 1.0));
    assert!(solver.solve(&invalid, 0.0).is_empty());
    let q = Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]);
    let target = arm.forward(&q);
    assert!(solver.solve_with_limits(&target, q[6] + 0.1, (q, q)).is_empty());
    for i in 0..7 {
        let mut limits = arm.limits();
        limits.0[i] = f64::NAN;
        assert!(solver.solve_with_limits(&target, q[6], limits).is_empty());
    }
}

#[test]
fn only_the_first_six_axes_have_incidence_requirements() {
    let arm = panda::<f64>();
    let z = Vec3::unit(2);
    let build = |i: usize, screw| {
        let mut screws = *arm.screws();
        screws[i] = screw;
        SevenOffset::new(&Chain::new(screws, arm.home()))
    };
    assert!(SevenSrs::new(&arm).is_err());
    for i in 0..7 {
        assert_eq!(build(i, Screw::prismatic(z)), Err(StructureError::NotRevolute(i)));
        assert_eq!(build(i, Screw::helical(z, z, 0.1)), Err(StructureError::NotRevolute(i)));
        assert_eq!(
            build(i, Screw::new(Vec3::unit(0), z * 2.0)),
            Err(StructureError::NotRevolute(i))
        );
    }
    assert_eq!(
        build(0, Screw::revolute(z, Vec3::unit(0))),
        Err(StructureError::NotIntersecting(0, 1))
    );
    assert_eq!(build(3, Screw::revolute(z, z)), Err(StructureError::DegenerateElbow));
    assert_eq!(build(5, Screw::revolute(z, z)), Err(StructureError::Parallel(4, 5)));
    assert_eq!(
        build(5, Screw::revolute(Vec3::unit(1), Vec3::unit(0))),
        Err(StructureError::NotIntersecting(4, 5))
    );
    assert!(build(6, Screw::revolute(Vec3::unit(1), z)).is_ok());
}

fn wrist_axes<S: Scalar>(a: Vec3<S>, b: Vec3<S>, shift: Vec3<S>) -> Chain<S, 7> {
    let arm = panda::<S>();
    let wrist = Vec3::unit(2) * S::lit(1.033);
    let mut screws = *arm.screws();
    screws[4] = Screw::revolute(a, wrist);
    screws[5] = Screw::revolute(b, wrist + shift);
    Chain::new(screws, arm.home())
}

// The fifth axis is z. Tilting the sixth in the xz plane leaves y as
// the common normal, so the prescribed y shift is the actual line distance.
fn shallow_wrist<S: Scalar>(slope: S, shift: S) -> Chain<S, 7> {
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    wrist_axes(z, z + x * slope, y * shift)
}

fn check_wrist_gap<S: Scalar>(slope: S, gap: S) {
    assert!(SevenOffset::new(&shallow_wrist(slope, S::ZERO)).is_ok());
    for shift in [-gap, gap] {
        let arm = shallow_wrist(slope, shift);
        assert_eq!(SevenOffset::new(&arm), Err(StructureError::NotIntersecting(4, 5)));
    }
}

#[test]
fn a_shallow_wrist_angle_cannot_hide_a_centimetre_gap_in_f32() {
    check_wrist_gap(0.025_f32, 0.01);
}

#[test]
fn a_shallow_wrist_angle_cannot_hide_a_two_micrometre_gap_in_f64() {
    check_wrist_gap(0.004_f64, 2e-6);
}

#[test]
fn a_gap_within_the_structure_tolerance_cannot_create_false_exact_roots() {
    // 10 nm is below √ε on the metre-scale Panda, but moving the tilted
    // joint about the wrong line can still move the tool well beyond roundoff.
    let arm = shallow_wrist(0.004_f64, 1e-8);
    let solver = SevenOffset::new(&arm).unwrap();
    // The seven joint motions cost tens of ulps. The length scale includes
    // both the shoulder and wrist distances from the base (decisions.md).
    let roundoff = 64.0 * f64::EPSILON;
    let length = 1.0 + 0.333 + 1.033;
    for sixth in [0.0, 1.4] {
        let q = Vector([0.4, -0.7, 2.8, -1.7, 0.15, sixth, -0.2]);
        let target = arm.forward(&q);
        let roots = solver.solve(&target, q[6]);
        if sixth == 0.0 {
            // At zero angle a change of axis origin leaves the motion unchanged.
            assert!(roots.iter().any(|joint| same_angles(q, joint)));
        }
        for joint in roots {
            let error = arm.forward(&joint).inverse() * target;
            assert!(error.translation().norm() <= roundoff * length, "{error:?}");
            assert!(error.rotation().angle() <= roundoff, "{error:?}");
        }
    }
}

fn check_intersecting_wrist(arm: &Chain<f64, 7>, q: Vector<f64, 7>) {
    let target = arm.forward(&q);
    let roots = SevenOffset::new(arm).unwrap().solve(&target, q[6]);
    assert!(roots.iter().any(|joint| same_angles(q, joint)), "lost {q:?} in {roots:?}");
    for joint in roots {
        verify_pose(arm, target, joint);
    }
}

#[test]
fn a_nearly_parallel_or_antiparallel_wrist_recovers_the_generating_angles() {
    // A slope just above ε^(1/4) still defines a reliable intersection.
    let (x, z) = (Vec3::unit(0), Vec3::unit(2));
    for sign in [1.0, -1.0] {
        let arm = wrist_axes(z, z * sign + x * 0.00015, Vec3::zeros());
        // The two bends place the reach nearer the equator and pole, respectively.
        for bend in [-1.7, -0.3] {
            let q = Vector([0.4, -0.7, 2.8, bend, 0.15, 1.4, -0.2]);
            check_intersecting_wrist(&arm, q);
        }
    }
}

fn oblique_wrist<S: Scalar>(angle: S, roll: S, slope: S) -> Chain<S, 7> {
    let (x, z) = (Vec3::unit(0), Vec3::unit(2));
    let axis = Vector([0.31, -0.43, 0.81].map(S::lit)).normalized();
    let tilt = So3::from_axis_angle(axis, angle) * So3::from_axis_angle(x, roll);
    wrist_axes(tilt * z, tilt * (z + x * slope), Vec3::zeros())
}

#[test]
fn a_shallow_intersection_survives_oblique_wrist_axes() {
    let arm = oblique_wrist(0.4, 0.7, 0.00015);
    check_intersecting_wrist(&arm, Vector([1.3, 2.3, 0.6, 1.4, 2.8, 1.4, -0.3]));
}

#[test]
fn an_oblique_wrist_keeps_its_shallow_intersection_in_f32() {
    let arm = oblique_wrist(4.4_f32, 7.7, 0.025);
    let q = Vector([3.0, -2.6, 0.8, -1.1, 1.0, -0.4, -2.5]);
    let target = arm.forward(&q);
    let roots = SevenOffset::new(&arm).unwrap().solve(&target, q[6]);
    // At the smallest trusted sine, ε / sin² θ reaches √ε in the recovered angles.
    assert!(roots.iter().any(|joint| (joint - q).norm() < f32::EPSILON.sqrt()));
}

#[test]
fn single_precision_keeps_the_input_and_pose() {
    let arm = panda::<f32>();
    let solver = SevenOffset::new(&arm).unwrap();
    let q = Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]);
    let target = arm.forward(&q);
    let roots = solver.solve_with_limits(&target, q[6], arm.limits());
    // The forward sweep, reach reconstruction and decomposition cost a few dozen ulps.
    let tolerance = 64.0 * f32::EPSILON;
    assert!(roots.iter().any(|joint| (joint - q).norm() < tolerance));
    for joint in roots {
        assert!((arm.forward(&joint).inverse() * target).log().norm() < tolerance);
    }
}

#[test]
fn a_tangent_wrist_recovers_the_elbow_near_maximum_reach() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    // Reach alone ill-conditions the elbow. Tangency supplies an independent height.
    let q = Vector([
        0.5794092292079034,
        -1.6930983121706153,
        -2.766251477460294,
        -0.4859188338767768,
        FRAC_PI_2,
        3.2399217068552613,
        -2.5982802544896035,
    ]);
    let target = arm.forward(&q);
    let roots = solver.solve_with_limits(&target, q[6], arm.limits());
    assert!(roots.iter().any(|joint| same_angles(q, joint)), "{roots:?}");
    for joint in roots {
        verify_pose(&arm, target, joint);
    }
}

#[test]
fn a_locked_wrist_at_a_short_reach_uses_the_prescribed_angles() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let q = Vector([
        -2.3700756624005335,
        -1.5781849347979282,
        2.1064801613505018,
        2.6308414238150295,
        -0.8627709248778817,
        2.1920483529670896,
        0.5496011032782087,
    ]);
    let target = arm.forward(&q);
    assert_eq!(solver.solve_with_limits(&target, q[6], (q, q)).get(0), Some(q));
}

#[test]
fn all_panda_limit_corners_retain_their_admissible_joint_vector() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let (lo, hi) = arm.limits();
    for mask in 0..128 {
        let q = Vector::from_fn(|i| if mask & (1 << i) != 0 { hi[i] } else { lo[i] });
        let target = arm.forward(&q);
        let roots = solver.solve_with_limits(&target, q[6], arm.limits());
        assert!(roots.iter().any(|joint| (joint - q).norm() < 1e-12), "{q:?}");
        for joint in roots {
            assert_eq!(arm.clamp(joint), joint);
            verify_pose(&arm, target, joint);
        }
    }
}

#[test]
fn neutral_wrist_and_shoulder_recover_the_home_coordinates() {
    let arm = panda::<f64>();
    let solver = SevenOffset::new(&arm).unwrap();
    let roots = solver.solve(&arm.home(), 0.0);
    assert!(roots.iter().any(|joint| joint.norm() < 1e-12), "{roots:?}");
}

#[test]
fn an_isolated_active_limit_survives_roundoff_in_the_other_axes() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    // The shoulder and wrist decompose ill-conditioned rotations close to a pole.
    let cases = [
        [
            -2.8973,
            0.09360654916414224,
            -0.013970720363416511,
            -2.0006579361027033,
            1.5716360518149153,
            1.0672245436092285,
            1.8254711290079615,
        ],
        [
            -1.1810841335451363,
            1.7628,
            2.1022464219758086,
            -1.5573009815434353,
            -1.560703825950036,
            2.828189873172737,
            -1.3979008438823353,
        ],
        [
            0.10337382399423989,
            0.24490996268653475,
            2.8973,
            -1.573278750248927,
            1.5345190161288351,
            3.6505805528592874,
            -2.6451252994372334,
        ],
        [
            -2.800982550521026,
            -0.19434905067048946,
            -0.09018184314183442,
            -0.0698,
            -0.29115399961274946,
            2.901271752318634,
            0.07273898960157643,
        ],
        [
            -1.6329135589699264,
            0.5594823232960913,
            -2.2344844479526698,
            -0.5306615286497682,
            -2.8973,
            3.726909660692044,
            -2.4182452086294552,
        ],
        [
            1.5002697610378317,
            1.2267209923605713,
            2.7808842093980783,
            -2.772593077290248,
            -1.658950513830286,
            3.7525,
            -1.497742497907259,
        ],
    ];
    for joint in cases {
        let q = Vector(joint);
        let target = arm.forward(&q);
        let roots = solver.solve_with_limits(&target, q[6], arm.limits());
        assert!(roots.iter().any(|joint| same_angles(q, joint)), "{q:?}");
        for joint in roots {
            assert_eq!(arm.clamp(joint), joint);
            verify_pose(&arm, target, joint);
        }
    }
}

#[test]
fn an_infeasible_stop_near_a_regular_root_cannot_pass_the_pose_check() {
    let arm = panda();
    let solver = SevenOffset::new(&arm).unwrap();
    let q = Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]);
    let target = arm.forward(&q);
    let margin = Vector([0.01; 7]);
    for i in 0..6 {
        let mut lo = q - margin;
        lo[i] = q[i] + 1e-10;
        assert!(solver.solve_with_limits(&target, q[6], (lo, q + margin)).is_empty());
    }
}

#[test]
fn a_skew_elbow_and_nonorthogonal_wrist_keep_the_same_reach_equation() {
    let arm = panda();
    let mut screws = *arm.screws();
    let wrist = Vec3::new(0.15, -0.1, 1.1);
    screws[3] = Screw::revolute(Vec3::new(0.1, 1.0, -0.1), Vec3::new(0.15, 0.2, 0.7));
    screws[4] = Screw::revolute(Vec3::new(0.0, 0.1, 1.0), wrist);
    screws[5] = Screw::revolute(Vec3::new(-0.2, 1.0, 0.6), wrist);
    let chain = Chain::new(screws, arm.home());
    let solver = SevenOffset::new(&chain).unwrap();
    let q = Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]);
    let target = chain.forward(&q);
    let roots = solver.solve(&target, q[6]);
    assert!(roots.iter().any(|joint| (joint - q).norm() < 1e-12));
    for joint in roots {
        verify_pose(&chain, target, joint);
    }
}

#[test]
fn a_finite_seventh_joint_keeps_its_phase_and_prescribed_value() {
    let arm = panda::<f64>();
    let solver = SevenOffset::new(&arm).unwrap();
    for q7 in [1e100_f64, -1e155, 1e300, -f64::MAX] {
        let phase = q7.sin().atan2(q7.cos());
        let q = Vector([0.4, -0.7, 0.2, -1.7, 0.15, 1.4, phase]);
        let target = flange(q);
        let mut prescribed = q;
        prescribed[6] = q7;
        let locked = solver.solve_with_limits(&target, q7, (prescribed, prescribed));
        assert_eq!(locked.get(0), Some(prescribed));
        let roots = solver.solve(&target, q7);
        assert_eq!(roots.len(), 8);
        for mut joint in roots {
            assert_eq!(joint[6], q7);
            // The independent forward model uses rotations directly, so its
            // angular argument reduction stays accurate even on huge inputs.
            let error = (flange(joint).inverse() * target).log().norm();
            assert!(error <= 256.0 * f64::EPSILON);
            joint[6] = phase;
            verify_pose(&arm, target, joint);
        }
    }
}
