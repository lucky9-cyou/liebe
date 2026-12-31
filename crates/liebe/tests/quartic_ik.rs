//! The two quartic IK-Geo families, including nontrivial base and tool frames.

use core::f64::consts::PI;

use liebe::kinematics::analytic::{Fit, Solutions, SphericalWrist, StructureError, ThreeParallel};
use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Scalar, Se3, So3, Vec3, Vector};
use proptest::prelude::*;

/// Three skew arm axes and a spherical wrist.
fn spherical<S: Scalar>() -> Chain<S, 6> {
    let point = |x, y, z| Vec3::new(S::lit(x), S::lit(y), S::lit(z));
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    let wrist = point(0.91, 0.18, 1.07);
    Chain::new(
        [
            Screw::revolute(z, point(0.02, -0.1, 0.0)),
            Screw::revolute(y, point(0.23, 0.0, 0.33)),
            Screw::revolute(point(0.5, 1.0, 0.3), point(0.42, 0.13, 0.94)),
            Screw::revolute(x, wrist),
            Screw::revolute(y, wrist),
            Screw::revolute(x, wrist),
        ],
        Se3::new(So3::exp(point(0.3, -0.1, 0.2)), wrist + point(0.1, -0.2, 0.05)),
    )
}

/// Antiparallel elbow and forearm axes followed by skew wrist axes.
fn parallel<S: Scalar>() -> Chain<S, 6> {
    let point = |x, y, z| Vec3::new(S::lit(x), S::lit(y), S::lit(z));
    let (y, z) = (Vec3::unit(1), Vec3::unit(2));
    Chain::new(
        [
            Screw::revolute(z, point(-0.21, 0.0, 0.0)),
            Screw::revolute(y, point(0.1, 0.0, 0.28)),
            Screw::revolute(-y, point(0.63, 0.0, 0.37)),
            Screw::revolute(-y, point(1.13, 0.0, 0.48)),
            Screw::revolute(-z, point(1.15, 0.13, 0.0)),
            Screw::revolute(y, point(1.31, 0.0, 0.38)),
        ],
        Se3::new(So3::exp(point(-0.1, 0.3, 0.6)), point(1.37, 0.14, 0.45)),
    )
}

// Two six-joint sweeps and the decomposition each contribute tens of ulps
// at these metre-scale link lengths.
const F32_POSE_BUDGET: f32 = 128.0 * f32::EPSILON;

fn same(q: Vector<f64, 6>, other: Vector<f64, 6>) -> bool {
    // A double root moves by O(√ε) under a one-ulp perturbation of the target.
    (q - other).iter().all(|d| d.sin().atan2(d.cos()).abs() < 1e-7)
}

fn verify(chain: &Chain<f64, 6>, target: Se3<f64>, solutions: Solutions<Vector<f64, 6>, 8>) {
    assert_eq!(solutions.fit(), Fit::Exact);
    assert!(!solutions.is_empty());
    for (i, joint) in solutions.iter().enumerate() {
        // Compare with a full sweep of screw exponentials, including both tool offsets.
        let error = (chain.forward(&joint).inverse() * target).log().norm();
        assert!(error < 1e-12, "{joint:?} misses the pose by {error:e}");
        assert!(solutions.iter().take(i).all(|other| !same(joint, other)));
    }
}

fn joints() -> impl Strategy<Value = Vector<f64, 6>> {
    proptest::array::uniform6(-PI..PI).prop_map(Vector)
}

proptest! {
    #[test]
    fn sp5_recovers_the_three_arm_angles_and_the_wrist(q in joints()) {
        let chain = spherical();
        let target = chain.forward(&q);
        let roots = SphericalWrist::new(&chain).unwrap().solve(&target);
        verify(&chain, target, roots);
        prop_assert!(roots.iter().any(|joint| same(q, joint)), "lost {q:?} in {roots:?}");
    }

    #[test]
    fn sp6_recovers_the_shoulder_and_offset_wrist_together(q in joints()) {
        let chain = parallel();
        let target = chain.forward(&q);
        let roots = ThreeParallel::new(&chain).unwrap().solve(&target);
        verify(&chain, target, roots);
        prop_assert!(roots.iter().any(|joint| same(q, joint)), "lost {q:?} in {roots:?}");
    }
}

#[test]
fn quartic_solvers_work_in_single_precision() {
    let q = Vector([0.41_f32, -0.3, 0.8, -0.2, 0.5, -1.1]);
    let (arm, offset) = (spherical(), parallel());
    let wrist = SphericalWrist::new(&arm).unwrap().solve(&arm.forward(&q));
    let planar = ThreeParallel::new(&offset).unwrap().solve(&offset.forward(&q));
    for (chain, roots) in [(arm, wrist), (offset, planar)] {
        assert_eq!(roots.fit(), Fit::Exact);
        assert!(roots.iter().any(|joint| (joint - q).norm() < f32::EPSILON.sqrt()));
        for joint in roots {
            let residual = (chain.forward(&joint).inverse() * chain.forward(&q)).log();
            assert!(residual.norm() < F32_POSE_BUDGET, "{joint:?} {residual:?}");
        }
    }
}

#[test]
fn unreachable_quartic_targets_yield_only_finite_approximate_branches() {
    let far = Se3::from_translation(Vec3::new(9.0_f64, 3.0, -5.0));
    let wrist = SphericalWrist::new(&spherical()).unwrap().solve(&far);
    let planar = ThreeParallel::new(&parallel()).unwrap().solve(&far);
    for roots in [wrist, planar] {
        assert_eq!(roots.fit(), Fit::LeastSquares);
        assert!(!roots.is_empty());
        assert!(roots.iter().all(|joint| joint.iter().all(|x| x.is_finite())));
    }
}

#[test]
fn quartic_solvers_reject_missing_geometric_constraints() {
    let (arm, offset) = (spherical::<f64>(), parallel::<f64>());
    let mut screws = *arm.screws();
    screws[5] = Screw::revolute(Vec3::unit(0), Vec3::zeros());
    let skew = Chain::new(screws, arm.home());
    assert_eq!(SphericalWrist::new(&skew), Err(StructureError::NotIntersecting(4, 5)));

    let mut screws = *offset.screws();
    screws[2] = Screw::revolute(Vec3::unit(0), Vec3::zeros());
    let skew = Chain::new(screws, offset.home());
    assert_eq!(ThreeParallel::new(&skew), Err(StructureError::NotParallel(1, 2)));

    for i in 0..6 {
        let slider = |chain: Chain<f64, 6>| {
            let mut screws = *chain.screws();
            screws[i] = Screw::prismatic(Vec3::unit(1));
            Chain::new(screws, chain.home())
        };
        assert_eq!(SphericalWrist::new(&slider(arm)), Err(StructureError::NotRevolute(i)));
        assert_eq!(ThreeParallel::new(&slider(offset)), Err(StructureError::NotRevolute(i)));
    }
}

#[test]
fn an_offset_wrist_near_a_half_turn_keeps_the_transverse_projection() {
    let chain = parallel();
    let q = Vector([0.0, 0.0, 0.0, 0.0, -3.141321691408516, 0.0]);
    let target = chain.forward(&q);
    let roots = ThreeParallel::new(&chain).unwrap().solve(&target);
    verify(&chain, target, roots);
    assert!(roots.iter().any(|joint| same(q, joint)));
}

#[test]
fn a_spherical_wrist_near_a_pole_keeps_the_transverse_projection() {
    let chain = spherical();
    let q = Vector([0.0, 0.0, 0.0, 0.0, -0.00011146228729246011, 0.0]);
    let target = chain.forward(&q);
    let roots = SphericalWrist::new(&chain).unwrap().solve(&target);
    verify(&chain, target, roots);
    assert!(roots.iter().any(|joint| same(q, joint)));
}

#[test]
fn a_wrist_pole_has_a_representative_in_both_families() {
    for q5 in [0.0, PI] {
        let q = Vector([0.3, 0.8, 0.1, 2.4, q5, -2.4]);
        let chain = spherical();
        let target = chain.forward(&q);
        let roots = SphericalWrist::new(&chain).unwrap().solve(&target);
        verify(&chain, target, roots);
        assert!(roots.iter().any(|joint| (joint - q).segment::<3>(0).norm() < 1e-7));

        let chain = parallel();
        let target = chain.forward(&q);
        let roots = ThreeParallel::new(&chain).unwrap().solve(&target);
        verify(&chain, target, roots);
        assert!(roots.iter().any(|joint| (joint[0] - q[0]).abs() < 1e-7));
    }
}

#[test]
fn two_distinct_intersections_along_the_shoulder_still_pin_both_angles() {
    // The height and norm constraints each trace a segment. Their supporting
    // lines cross when axes 1 and 3 meet axis 2 at different points.
    let chain = spherical();
    let mut screws = *chain.screws();
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    screws[0] = Screw::revolute(z, Vec3::zeros());
    screws[1] = Screw::revolute(y, Vec3::zeros());
    screws[2] = Screw::revolute(x, y * 0.7);
    let chain = Chain::new(screws, chain.home());
    let q = Vector([0.3, -0.4, 0.7, 0.1, 0.5, -0.3]);
    let target = chain.forward(&q);
    let roots = SphericalWrist::new(&chain).unwrap().solve(&target);
    verify(&chain, target, roots);
    assert!(roots.iter().any(|joint| same(q, joint)));
}

#[test]
fn parallel_base_axes_and_parallel_wrist_axes_preserve_isolated_solutions() {
    let (arm, offset) = (spherical(), parallel());
    let direction = Vec3::new(0.4, -0.7, 0.15);
    let mut screws = *arm.screws();
    screws[0] = Screw::revolute(direction, Vec3::zeros());
    screws[1] = Screw::revolute(direction, Vec3::unit(0) * 0.2);
    let arm = Chain::new(screws, arm.home());
    let mut screws = *offset.screws();
    screws[4] = Screw::revolute(direction, Vec3::new(1.2, 0.1, 0.3));
    screws[5] = Screw::revolute(direction, Vec3::new(1.4, 0.2, -0.2));
    let offset = Chain::new(screws, offset.home());
    let q = Vector([0.3, -0.4, 0.7, 0.1, 0.5, -0.3]);
    let wrist = SphericalWrist::new(&arm).unwrap().solve(&arm.forward(&q));
    let planar = ThreeParallel::new(&offset).unwrap().solve(&offset.forward(&q));
    for (chain, roots) in [(arm, wrist), (offset, planar)] {
        verify(&chain, chain.forward(&q), roots);
        assert!(roots.iter().any(|joint| same(q, joint)));
    }
}

#[test]
fn each_quartic_family_can_have_eight_distinct_solutions() {
    let (arm, offset) = (spherical(), parallel());
    let q = Vector([2.56, -0.82, -1.34, 2.8, -2.79, 1.31]);
    let p = Vector([0.51, 1.62, -2.90, 2.66, -1.02, -1.16]);
    let wrist = SphericalWrist::new(&arm).unwrap().solve(&arm.forward(&q));
    let planar = ThreeParallel::new(&offset).unwrap().solve(&offset.forward(&p));
    for (chain, joint, roots) in [(arm, q, wrist), (offset, p, planar)] {
        assert_eq!(roots.len(), 8);
        verify(&chain, chain.forward(&joint), roots);
    }
}

#[test]
fn offset_wrist_transverse_motion_survives_rounding_of_the_axial_height() {
    let chain = parallel();
    let solver = ThreeParallel::new(&chain).unwrap();
    for q5 in [0.0, 1e-9, -1e-9, PI - 1e-9] {
        let q = Vector([0.3, 0.8, 0.1, 2.4, q5, -2.4]);
        let target = chain.forward(&q);
        let roots = solver.solve(&target);
        verify(&chain, target, roots);
        // At a wrist pole the individual roll and elbow angles are unobservable.
        assert!(roots.iter().any(|joint| (joint[0] - q[0]).abs() < 1e-7));
    }
}

#[test]
fn a_near_tangent_f32_position_is_classified_in_cartesian_space() {
    let arm = spherical();
    let q = Vector([-2.8626242_f32, 2.717063, -1.1444659, -1.0292189, 2.662345, -2.8971741]);
    let target = arm.forward(&q);
    let roots = SphericalWrist::new(&arm).unwrap().solve(&target);
    assert_eq!(roots.fit(), Fit::Exact);
    assert!(!roots.is_empty());
    for joint in roots {
        assert!((arm.forward(&joint).inverse() * target).log().norm() < F32_POSE_BUDGET);
    }
}

#[test]
fn antiparallel_axes_in_the_ur_specialization_contribute_signed_angles() {
    let arm = parallel();
    let mut screws = *arm.screws();
    screws[5] = Screw::revolute(Vec3::unit(1), Vec3::new(1.15, 0.0, 0.38));
    let chain = Chain::new(screws, arm.home());
    let q = Vector([0.3, 0.4, -1.2, 0.1, 0.5, -0.8]);
    let target = chain.forward(&q);
    let roots = ThreeParallel::new(&chain).unwrap().solve(&target);
    verify(&chain, target, roots);
    assert!(roots.iter().any(|joint| same(q, joint)));
}

#[test]
fn a_nonzero_bend_retains_both_wrist_flips_near_a_pole() {
    let chain = spherical();
    let q = Vector([0.0, 0.0, 0.0, 0.31, 1e-9, 0.25]);
    let target = chain.forward(&q);
    let roots = SphericalWrist::new(&chain).unwrap().solve(&target);
    verify(&chain, target, roots);
    let flips = roots.iter().filter(|joint| joint.segment::<3>(0).norm() < 1e-7);
    assert_eq!(flips.count(), 2);
}

#[test]
fn coincident_neighbours_and_a_fixed_elbow_are_rejected() {
    let chain = parallel::<f64>();
    let mut screws = *chain.screws();
    screws[3] = screws[2];
    let repeated = Chain::new(screws, chain.home());
    assert_eq!(ThreeParallel::new(&repeated), Err(StructureError::Parallel(2, 3)));

    let chain = spherical::<f64>();
    let mut screws = *chain.screws();
    screws[2] = Screw::revolute(Vec3::unit(2), Vec3::new(0.91, 0.18, 1.07));
    let fixed = Chain::new(screws, chain.home());
    assert_eq!(SphericalWrist::new(&fixed), Err(StructureError::DegenerateElbow));
}

#[test]
fn nonunit_or_nonfinite_screws_do_not_define_joint_angles() {
    let chain = spherical::<f64>();
    for axis in [Vec3::unit(2) * 2.0, Vec3::new(f64::NAN, 0.0, 1.0)] {
        let mut screws = *chain.screws();
        screws[0] = Screw::from_parts(Vec3::zeros(), axis);
        let malformed = Chain::new(screws, chain.home());
        assert_eq!(SphericalWrist::new(&malformed), Err(StructureError::NotRevolute(0)));
    }
}

#[test]
fn a_nearly_reachable_elbow_cannot_pollute_exact_f32_solutions() {
    let chain = parallel();
    let q = Vector([-2.2643547_f32, 0.34046537, 1.7622406, -2.9393957, 2.5727432, -0.85485363]);
    let target = chain.forward(&q);
    let roots = ThreeParallel::new(&chain).unwrap().solve(&target);
    assert_eq!(roots.fit(), Fit::Exact);
    assert!(roots.iter().any(|joint| (joint - q).norm() < f32::EPSILON.sqrt()));
    for joint in roots {
        let residual = (chain.forward(&joint).inverse() * target).log();
        assert!(residual.norm() < F32_POSE_BUDGET, "{joint:?} {residual:?}");
    }
}
