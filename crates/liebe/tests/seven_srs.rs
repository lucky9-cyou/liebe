//! The swivel angle parametrizes the SRS redundancy at a fixed tip pose.

mod analytic;

#[path = "../../robots.rs"]
pub mod robots;

use core::f64::consts::{FRAC_PI_2, PI};

use analytic::{assert_distinct, assert_pose, same_angles};
use liebe::kinematics::analytic::{Fit, SevenSrs, StructureError};
use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Scalar, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;
use robots::arm7;

// Solving an interval endpoint combines two spherical decompositions,
// a harmonic crossing and an azimuth, at a few dozen ulps apiece.
const SWIVEL_BUDGET: f64 = 256.0 * f64::EPSILON;

/// Nonorthogonal spherical joints, a skew elbow and a rotated tool.
fn skew_arm() -> Chain<f64, 7> {
    let p = Vec3::new;
    let shoulder = p(0.25, -0.08, 0.32);
    let elbow = p(0.17, 0.05, 0.8);
    let wrist = p(0.41, 0.13, 1.15);
    let screws = [
        Screw::revolute(p(0.2, 0.1, 1.0), shoulder),
        Screw::revolute(p(0.3, 1.0, 0.0), shoulder),
        Screw::revolute(p(0.0, 0.2, -1.0), shoulder),
        Screw::revolute(p(0.1, 1.0, 0.1), elbow),
        Screw::revolute(p(0.0, 0.1, 1.0), wrist),
        Screw::revolute(p(-0.2, 1.0, 0.0), wrist),
        Screw::revolute(p(1.0, 0.3, 0.1), wrist),
    ];
    Chain::new(screws, Se3::new(So3::exp(p(0.4, 0.3, -0.5)), wrist + p(0.3, 0.2, -0.1)))
}

fn verify(arm: &Chain<f64, 7>, q: Vector<f64, 7>) {
    let target = arm.forward(&q);
    let ik = SevenSrs::new(arm).unwrap();
    let psi = ik.psi(&q).unwrap();
    let roots = ik.solve(&target, psi);
    assert_eq!(roots.fit(), Fit::Exact);
    assert!(roots.iter().any(|s| same_angles(q, s)), "lost {q:?} at {psi:?} in {roots:?}");
    for joint in roots {
        assert_pose(arm, target, joint);
    }
}

fn joints() -> impl Strategy<Value = Vector<f64, 7>> {
    proptest::array::uniform7(-PI..PI).prop_map(Vector)
}

proptest! {
    #[test]
    fn both_elbows_and_both_spherical_joint_branches_recover_the_input(q in joints()) {
        verify(&arm7(), q);
        verify(&skew_arm(), q);
    }

    #[test]
    fn interval_union_agrees_with_independent_limit_tests(q in joints(), limit in 0.8..3.1) {
        for arm in [arm7(), skew_arm()] {
            let ik = SevenSrs::new(&arm).unwrap();
            let target = arm.forward(&q);
            let limits = (Vector([-limit;7]), Vector([limit;7]));
            let ranges = ik.feasible_psi(&target, limits);
            for i in 0..64 {
                let psi = -PI + (2.0 * PI / 64.0) * f64::from(i);
                let allowed = ik.solve(&target,psi).iter().any(|s| s.iter().all(|a| a.abs() <= limit));
                let included = ranges.iter().any(|range| range.contains(psi));
                prop_assert_eq!(allowed, included,"q={:?}, limit={}, psi={}, intervals={:?}", q, limit, psi, ranges);
            }
        }
    }
}

#[test]
fn all_eight_configurations_reach_the_same_target() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6, -0.5]);
    let target = arm.forward(&q);
    let ranges = ik.feasible_psi(&target, arm.limits());
    assert_eq!(ranges.len(), 1);
    assert_eq!((ranges[0].lo(), ranges[0].hi()), (-PI, PI));
    let solutions = ik.solve(&target, ik.psi(&q).unwrap());
    assert_eq!(solutions.len(), 8);
    assert_distinct(&solutions);
}

#[test]
fn a_narrow_interval_and_an_isolated_swivel_are_preserved() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6, -0.5]);
    let target = arm.forward(&q);
    let psi = ik.psi(&q).unwrap();
    for delta in [0.0, 1e-7] {
        let around = Vector([delta; 7]);
        let limits = (q - around, q + around);
        let ranges = ik.feasible_psi(&target, limits);
        assert_eq!(ranges.len(), 1, "{ranges:?}");
        let (lo, hi) = (ranges[0].lo(), ranges[0].hi());
        // Each shoulder axis can turn the elbow axis by at most δ. Here
        // it is perpendicular to the fixed reach, so the swivel spans ≤ 6δ.
        let roundoff = 2.0 * SWIVEL_BUDGET;
        assert!(lo <= psi + SWIVEL_BUDGET && psi <= hi + SWIVEL_BUDGET);
        assert!(hi - lo <= 6.0 * delta + roundoff);
        if delta > 0.0 {
            assert!(lo < psi && psi < hi);
        }
    }
}

#[test]
fn periodic_and_singular_joints_keep_their_allowed_representative() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.4 + 2.0 * PI, 0.0, -0.1, 1.2, 0.3, FRAC_PI_2, 0.7]);
    let target = arm.forward(&q);
    let psi = ik.psi(&q).unwrap();
    let margin = Vector([0.01; 7]);
    let limits = (q - margin, q + margin);
    let solutions = ik.solve_with_limits(&target, psi, limits);
    assert!(!solutions.is_empty());
    for angles in solutions {
        assert!((0..7).all(|j| limits.0[j] <= angles[j] && angles[j] <= limits.1[j]));
        assert_pose(&arm, target, angles);
    }
    assert!(
        ik.feasible_psi(&target, limits)
            .iter()
            .any(|range| range.lo() <= psi + SWIVEL_BUDGET && psi <= range.hi() + SWIVEL_BUDGET)
    );
}

#[test]
fn undefined_swivels_and_unreachable_targets_give_no_solutions() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let folded = Vector([0.0, 0.0, 0.0, PI, 0.0, 0.0, 0.0]);
    assert_eq!(ik.psi(&folded), None);
    let far = Se3::from_translation(Vec3::new(5.0, 0.0, 0.0));
    for target in [arm.forward(&folded), far] {
        assert!(ik.solve(&target, 0.0).is_empty());
        assert!(ik.feasible_psi(&target, arm.limits()).is_empty());
    }
    assert!(ik.solve(&arm.home(), f64::NAN).is_empty());
    let straight = ik.solve(&arm.home(), 0.0);
    assert!(!straight.is_empty());
    for q in straight {
        assert_pose(&arm, arm.home(), q);
    }
}

#[test]
fn constructor_rejects_nonrevolute_and_misaligned_axes() {
    let arm = arm7();
    let screws = *arm.screws();
    let z = Vec3::unit(2);
    let build = |i: usize, screw| {
        let mut changed = screws;
        changed[i] = screw;
        SevenSrs::new(&Chain::new(changed, arm.home()))
    };
    for i in 0..7 {
        assert_eq!(build(i, Screw::prismatic(z)), Err(StructureError::NotRevolute(i)));
    }
    assert_eq!(build(3, Screw::revolute(z, Vec3::zeros())), Err(StructureError::DegenerateElbow));
    assert_eq!(
        build(2, Screw::revolute(Vec3::unit(1), Vec3::zeros())),
        Err(StructureError::Parallel(1, 2))
    );
    assert_eq!(
        build(6, Screw::revolute(Vec3::unit(0), Vec3::zeros())),
        Err(StructureError::NotIntersecting(5, 6))
    );
    assert_eq!(
        build(0, Screw::revolute(z, Vec3::unit(0))),
        Err(StructureError::NotIntersecting(0, 1))
    );
}

#[test]
fn elbow_extension_preserves_the_oriented_swivel() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let straight = Vector([0.3, -0.7, 1.1, 0.0, -0.9, 0.6, -0.5]);
    let psi = ik.psi(&straight).unwrap();
    for bend in [-1e-7, -1e-8, 0.0, 1e-8, 1e-7] {
        let mut q = straight;
        q[3] = bend;
        // Equal links turn the reach by half the bend. In this northern
        // chart the reference twists by at most the change in reach direction.
        assert_close!(ik.psi(&q).unwrap(), psi, 0.5 * bend.abs() + SWIVEL_BUDGET);
        verify(&arm, q);
    }
}

#[test]
fn an_entirely_singular_shoulder_limits_the_sum_of_the_outer_angles() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let target = arm.home();
    let mut limits = arm.limits();
    limits.0[0] = 0.2;
    limits.1[0] = 0.3;
    limits.0[2] = 0.4;
    limits.1[2] = 0.5;
    let ranges = ik.feasible_psi(&target, limits);
    let home = ik.psi(&Vector::zeros()).unwrap();
    let (lo, hi) = (ranges[0].lo(), ranges[0].hi());
    assert_eq!(ranges.len(), 1);
    assert_close!(lo - home, 0.6, SWIVEL_BUDGET);
    assert_close!(hi - home, 0.8, SWIVEL_BUDGET);
}

#[test]
fn interval_endpoints_are_attainable_near_a_wrist_singularity() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.5, -0.7, 1.2, 1.3, 0.2, FRAC_PI_2 + 0.001, 0.4]);
    let target = arm.forward(&q);
    let margin = Vector([0.2; 7]);
    let limits = (q - margin, q + margin);
    let ranges = solver.feasible_psi(&target, limits);
    assert!(!ranges.is_empty());
    for range in &ranges {
        for endpoint in [range.lo(), range.hi()] {
            let solutions = solver.solve_with_limits(&target, endpoint, limits);
            assert!(!solutions.is_empty());
            for joints in solutions {
                assert_pose(&arm, target, joints);
            }
        }
    }
}

#[test]
fn single_precision_retains_the_swivel_and_poses() {
    let arm = arm7();
    let axes = arm.screws().map(|screw| {
        let (axis, point) = screw.revolute_axis().unwrap();
        let single = |v: Vec3<f64>| Vector(v.0.map(f32::lit));
        Screw::revolute(single(axis), single(point))
    });
    let chain = Chain::new(axes, Se3::from_translation(Vec3::new(0.0, 0.0, 1.2)));
    let ik = SevenSrs::new(&chain).unwrap();
    let q = Vector([-0.5, 0.7, 1.3, -1.0, 0.2, -0.8, 0.9]);
    let target = chain.forward(&q);
    let roots = ik.solve(&target, ik.psi(&q).unwrap());
    // The two spherical triples and FK sweep contribute a few dozen rounded operations.
    let tolerance = 64.0 * f32::EPSILON;
    assert!(roots.iter().any(|angles| (angles - q).norm() < tolerance));
    for angles in roots {
        assert_close!((chain.forward(&angles).inverse() * target).log().norm(), 0.0, tolerance);
    }
}

#[test]
fn swivel_is_stable_near_the_diagonal_reach_direction() {
    let arm = arm7();
    for bend in [0.1, 0.2, 0.5, 1.0, 1.1, 1.2, 2.0, 2.5] {
        verify(&arm, Vector([0.0, PI / 6.0 - bend / 2.0, 0.0, bend, -0.4, 0.5, -0.2]));
    }
}

#[test]
fn a_locked_straight_elbow_survives_roundoff_in_the_reach() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let mut limits = arm.limits();
    limits.0[3] = 0.0;
    limits.1[3] = 0.0;
    let q = Vector([0.0, 2.7, 2.4, 0.0, -2.9, -2.0, 1.1]);
    let target = arm.forward(&q);
    let roots = ik.solve_with_limits(&target, ik.psi(&q).unwrap(), limits);
    assert!(roots.iter().any(|joints| same_angles(q, joints)));
    let ranges = ik.feasible_psi(&target, limits);
    assert_eq!((ranges[0].lo(), ranges[0].hi()), (-PI, PI));
}

#[test]
fn widening_a_multi_turn_limit_preserves_an_interior_solution() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6, -0.5]);
    let target = arm.forward(&q);
    let psi = solver.psi(&q).unwrap();
    let margin = Vector([0.1; 7]);
    for stop in [332.0, 320.0] {
        let (mut lo, mut hi) = (q - margin, q + margin);
        lo[0] = stop;
        hi[0] = 360.0;
        let roots = solver.solve_with_limits(&target, psi, (lo, hi));
        assert_eq!(roots.len(), 1, "stop = {stop}");
        let joint = roots.get(0).unwrap();
        assert!((0..7).all(|i| lo[i] <= joint[i] && joint[i] <= hi[i]));
        assert_pose(&arm, target, joint);
    }
}

#[test]
fn a_large_limit_cannot_round_an_unrelated_angle_onto_the_bound() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.1, -0.7, 1.1, 0.4, -0.9, 0.6, -0.5]);
    let target = arm.forward(&q);
    for i in 0..7 {
        let mut limits = arm.limits();
        limits.0[i] = 1e20;
        limits.1[i] = 1e20;
        assert!(ik.solve_with_limits(&target, ik.psi(&q).unwrap(), limits).is_empty());
    }
}

#[test]
fn locked_spherical_joints_keep_an_isolated_swivel_near_a_fold() {
    let arm = arm7();
    let ik = SevenSrs::new(&arm).unwrap();
    for bend in [PI - 1e-5, -PI + 1e-6] {
        let q = Vector([0.1, -0.7, 1.1, bend, -0.9, 0.6, -0.5]);
        let target = arm.forward(&q);
        let psi = ik.psi(&q).unwrap();
        assert_eq!(ik.solve_with_limits(&target, psi, (q, q)).get(0), Some(q));
        let ranges = ik.feasible_psi(&target, (q, q));
        assert_eq!(ranges.len(), 1);
        let (lo, hi) = (ranges[0].lo(), ranges[0].hi());
        assert_eq!(lo, hi);
        assert_close!(lo, psi, SWIVEL_BUDGET);
    }
}

#[test]
fn a_downward_reach_recovers_the_swivel_on_both_sides_of_the_south_pole() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    // Equal links and q₃ = 0 put the reach at inclination q₂ + q₄ / 2.
    // The shoulder and wrist triples are regular, so FK, angle extraction
    // and the two decompositions cost at most a few hundred ulps.
    let tolerance = 256.0 * f64::EPSILON;
    for tilt in [-1e-7, -1e-13, 0.0, 1e-13, 1e-7] {
        let q = Vector([0.4, PI - 0.5 + tilt, 0.0, 1.0, 0.3, 1.2, -0.7]);
        let psi = solver.psi(&q).unwrap();
        let target = arm.forward(&q);
        let solutions = solver.solve(&target, psi);
        assert!(solutions.iter().any(|root| (root - q).norm() < tolerance));
        for root in solutions {
            let swivel = solver.psi(&root).unwrap();
            assert_close!(swivel, psi, tolerance);
        }
        let margin = Vector([1e-8; 7]);
        let intervals = solver.feasible_psi(&target, (q - margin, q + margin));
        assert!(intervals.iter().any(|range| range.contains(psi)));
    }
}

#[test]
fn the_swivel_chart_is_the_same_for_the_configuration_and_its_target() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    // The shoulder product and FK give opposite rounding at this chart seam.
    let q = Vector([FRAC_PI_2, 0.8943951023932113, 0.0, 2.4, 0.3, 1.2, -0.7]);
    let target = arm.forward(&q);
    let psi = solver.psi(&q).unwrap();
    let margin = Vector([1e-4; 7]);
    for limits in [(q - margin, q + margin), (q, q)] {
        let solutions = solver.solve_with_limits(&target, psi, limits);
        assert!(solutions.iter().any(|root| same_angles(q, root)));
        let intervals = solver.feasible_psi(&target, limits);
        // A locked shoulder gives an isolated angle reconstructed by SP1.
        let tolerance = 64.0 * f64::EPSILON;
        assert!(
            intervals
                .iter()
                .any(|range| range.lo() <= psi + tolerance && psi <= range.hi() + tolerance)
        );
    }
}

/// Equal elbow radii put the folded shoulder-to-wrist line on the hinge.
fn axial_arm(offset: f64) -> Chain<f64, 7> {
    let [a, b, c, elbow, ..] = *arm7().screws();
    let wrist = Vec3::new(0.0, offset, 1.1);
    let [e, f, g] = [2, 1, 0].map(|i| Screw::revolute(Vec3::unit(i), wrist));
    Chain::new([a, b, c, elbow, e, f, g], Se3::from_translation(Vec3::new(0.0, offset, 1.2)))
}

#[test]
fn folding_through_the_hinge_keeps_one_continuous_swivel() {
    for offset in [0.1, -0.1] {
        let arm = axial_arm(offset);
        let solver = SevenSrs::new(&arm).unwrap();
        let q = Vector([0.2, -0.2, 0.2, PI, -0.5, 0.4, 0.2]);
        let psi = solver.psi(&q).unwrap();
        // The arm length to offset ratio is four. Allow its amplification
        // through both reference rotations and a few dozen ulps of FK.
        let step = f64::EPSILON.sqrt();
        for bend in [PI - step, PI + step] {
            let mut nearby = q;
            nearby[3] = bend;
            let delta = solver.psi(&nearby).unwrap() - psi;
            assert_close!(delta.sin().atan2(delta.cos()), 0.0, 16.0 * step + 64.0 * f64::EPSILON);
        }
    }
}

#[test]
fn an_axial_fold_cannot_admit_the_opposite_swivel_in_a_tight_joint_box() {
    let arm = axial_arm(0.1);
    let solver = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.2, -0.2, 0.2, PI, -0.5, 0.4, 0.2]);
    let target = arm.forward(&q);
    let psi = solver.psi(&q).unwrap();
    let margin = Vector([1e-6; 7]);
    let limits = (q - margin, q + margin);
    assert!(!solver.solve_with_limits(&target, psi, limits).is_empty());
    assert!(solver.solve_with_limits(&target, psi + PI, limits).is_empty());
    let intervals = solver.feasible_psi(&target, limits);
    assert_eq!(intervals.len(), 1);
    assert!(intervals[0].contains(psi));
}

#[test]
fn a_straight_elbow_has_one_bend_for_each_pair_of_spherical_branches() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    for q in [
        Vector([0.2, -0.2, 0.2, 0.0, -0.5, 0.4, 0.2]),
        Vector([
            -0.864854155947675,
            2.8459191338887484,
            2.911622802730948,
            0.0,
            -3.069157814262528,
            3.1087030644272966,
            0.18575989518743485,
        ]),
    ] {
        let target = arm.forward(&q);
        let roots = solver.solve(&target, solver.psi(&q).unwrap());
        assert_eq!(roots.len(), 4);
        for root in roots {
            assert_eq!(root[3], 0.0);
            // FK, the centre reconstruction and two spherical decompositions.
            let residual = (arm.forward(&root).inverse() * target).log();
            assert_close!(residual.norm(), 0.0, 256.0 * f64::EPSILON);
        }
    }
}

#[test]
fn resolvable_bends_near_extension_still_supply_both_branches() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    // Equal links give relative reach loss 1 − cos(q₄/2) ≈ 32ε.
    let q = Vector([0.2, -0.2, 0.2, 16.0 * f64::EPSILON.sqrt(), -0.5, 0.4, 0.2]);
    let target = arm.forward(&q);
    let roots = solver.solve(&target, solver.psi(&q).unwrap());
    assert_eq!(roots.len(), 8);
    assert!(roots.iter().any(|root| root[3] < 0.0));
    assert!(roots.iter().any(|root| root[3] > 0.0));
}

#[test]
fn limits_can_distinguish_bends_that_merge_in_an_unbounded_solve() {
    fn check<S: Scalar>(bend: f64, margin: f64) {
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        let shoulder = z * S::lit(0.3);
        let elbow = z * S::lit(0.7);
        let wrist = z * S::lit(1.1);
        let arm = Chain::new(
            [
                Screw::revolute(z, shoulder),
                Screw::revolute(y, shoulder),
                Screw::revolute(z, shoulder),
                Screw::revolute(y, elbow),
                Screw::revolute(z, wrist),
                Screw::revolute(y, wrist),
                Screw::revolute(x, wrist),
            ],
            Se3::from_translation(z * S::lit(1.2)),
        );
        let solver = SevenSrs::new(&arm).unwrap();
        let q = Vector([0.2, 0.4, FRAC_PI_2, bend, -0.5, 0.4, 0.2].map(S::lit));
        let target = arm.forward(&q);
        let psi = solver.psi(&q).unwrap();
        let margin = Vector([S::lit(margin); 7]);
        let limits = (q - margin, q + margin);
        assert_eq!(solver.solve_with_limits(&target, psi, limits).len(), 1);
        let ranges = solver.feasible_psi(&target, limits);
        assert!(ranges.iter().any(|range| range.contains(psi)));
    }
    check::<f32>(0.002, 0.001);
    check::<f64>(1e-7, 4e-8);
    check::<f64>(6e-8, 4e-8);
}

#[test]
fn every_finite_swivel_preserves_its_phase_on_the_unit_circle() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let target = arm.forward(&Vector([0.2, -0.6, 0.1, 1.0, -0.5, 0.4, 0.2]));
    for psi in [1e100, -1e155, 1e300, -f64::MAX] {
        let roots = solver.solve(&target, psi);
        assert_eq!(roots.len(), 8);
        for root in roots {
            // Compare on the circle. Subtracting the recovered angle from
            // the huge input would lose it. Both spherical joints are regular.
            let recovered = solver.psi(&root).unwrap();
            let tolerance = 256.0 * f64::EPSILON;
            assert_close!(recovered.sin(), psi.sin(), tolerance);
            assert_close!(recovered.cos(), psi.cos(), tolerance);
            assert_close!((arm.forward(&root).inverse() * target).log().norm(), 0.0, tolerance);
        }
    }
}

#[test]
fn finite_joint_turns_keep_their_swivel_even_if_the_screw_exponential_overflows() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    for joint in 0..7 {
        let mut q = Vector([0.4, PI - 0.5, 0.0, 1.0, 0.3, 1.2, -0.7]);
        q[joint] = 1e300;
        let swivel = solver.psi(&q).unwrap();
        q[joint] = q[joint].sin().atan2(q[joint].cos());
        let reduced = solver.psi(&q).unwrap();
        // The direct half-angle and the principal-angle path each compose
        // three shoulder rotations and project the arm and reference.
        assert_close!(swivel, reduced, 128.0 * f64::EPSILON);
    }
}

#[test]
fn the_wrist_cannot_change_the_swivel_by_distorting_the_chart_direction() {
    let arm = skew_arm();
    let solver = SevenSrs::new(&arm).unwrap();
    let mut q = Vector([0.4, -0.6, 0.0, 1.0, 0.3, 1.2, 0.0]);
    let psi = solver.psi(&q).unwrap();
    // On skew axes a huge joint can give a finite but spurious translation
    // from the screw exponential. The wrist leaves the elbow stationary.
    q[6] = 1e100;
    assert_eq!(solver.psi(&q), Some(psi));
}

#[test]
fn a_locked_shoulder_or_wrist_determines_the_bend_at_full_extension() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let q = Vector([-2.0, -2.2, 0.0, 0.0, -0.5, 0.4, 0.2]);
    let target = arm.forward(&q);
    let psi = solver.psi(&q).unwrap();
    for locked in [0..3, 4..7] {
        let margin = Vector::from_fn(|i| if locked.contains(&i) { 0.0 } else { 0.5 });
        let limits = (q - margin, q + margin);
        let roots = solver.solve_with_limits(&target, psi, limits);
        assert_eq!(roots.len(), 1);
        // A fixed spherical joint supplies a vector, resolving the angle
        // linearly, even where reach length has zero derivative.
        let tolerance = 256.0 * f64::EPSILON;
        assert_close!((roots.get(0).unwrap() - q).norm(), 0.0, tolerance);
        let ranges = solver.feasible_psi(&target, limits);
        assert_eq!(ranges.len(), 1);
        let (lo, hi) = (ranges[0].lo(), ranges[0].hi());
        assert_eq!(lo, hi);
        assert_close!(lo, psi, tolerance);
    }
}

#[test]
fn a_locked_triple_does_not_override_an_incompatible_elbow_limit() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let q = Vector([0.2, 0.4, -0.8, 0.0, -0.5, 0.4, 0.2]);
    let target = arm.forward(&q);
    let mut limits = arm.limits();
    limits.0.set_segment(0, &q.segment::<3>(0));
    limits.1.set_segment(0, &q.segment::<3>(0));
    limits.0[3] = 0.01;
    limits.1[3] = 0.01;
    assert!(solver.solve_with_limits(&target, solver.psi(&q).unwrap(), limits).is_empty());
    assert!(solver.feasible_psi(&target, limits).is_empty());
}

#[test]
fn an_individual_joint_can_select_only_the_double_root_at_extension() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    let q = Vector([-2.0, -2.2, -2.2, 0.0, -0.5, 0.4, 0.2]);
    let target = arm.forward(&q);
    let psi = solver.psi(&q).unwrap();
    for joint in 0..7 {
        let mut margin = Vector([0.5; 7]);
        margin[joint] = 0.0;
        let limits = (q - margin, q + margin);
        let roots = solver.solve_with_limits(&target, psi, limits);
        assert!(roots.iter().any(|root| same_angles(q, root)), "joint {joint}");
        let ranges = solver.feasible_psi(&target, limits);
        // A single joint bound reduces a branch to a harmonic crossing.
        let tolerance = 256.0 * f64::EPSILON;
        assert!(
            ranges
                .iter()
                .any(|range| range.lo() <= psi + tolerance && psi <= range.hi() + tolerance)
        );
    }
}

#[test]
fn a_polar_shoulder_keeps_the_sum_or_difference_of_its_outer_angles() {
    let arm = arm7();
    let solver = SevenSrs::new(&arm).unwrap();
    for beta in [0.0, PI] {
        let q = Vector([0.4, beta, -0.1, 1.2, 0.3, 0.7, -0.2]);
        let target = arm.forward(&q);
        let psi = solver.psi(&q).unwrap();
        let mut lo = q - Vector([0.1; 7]);
        let mut hi = q + Vector([0.1; 7]);
        lo[0] += 2.0 * PI;
        hi[0] += 2.0 * PI;
        lo[2] = q[2];
        hi[2] = q[2];
        let roots = solver.solve_with_limits(&target, psi, (lo, hi));
        assert_eq!(roots.len(), 1);
        let joint = roots.get(0).unwrap();
        assert!(lo[0] <= joint[0] && joint[0] <= hi[0]);
        assert_eq!(joint[2], q[2]);
        // One spherical decomposition, a full turn and a seven-axis FK sweep.
        let tolerance = 256.0 * f64::EPSILON;
        assert_close!(joint[0] - q[0], 2.0 * PI, tolerance);
        assert_close!((arm.forward(&joint).inverse() * target).log().norm(), 0.0, tolerance);
    }
}
