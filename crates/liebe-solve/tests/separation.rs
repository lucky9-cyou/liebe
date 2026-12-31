//! Separation goals end to end: a 7-DoF arm reaches a target while its forearm keeps clear
//! of an obstacle placed exactly where the unconstrained solution puts it.

#[path = "../../robots.rs"]
pub mod robots;

use liebe::kinematics::proximity::{Capsule, DistanceQuery, ShapePair, Sphere};
use liebe::kinematics::{Chain, Screw};
use liebe::{Se3, Vec3, Vector};
use liebe_solve::LmOptions;
use liebe_solve::ik::{Anchor, IkProblem, IkSolution};
use robots::arm7;

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// The link the elbow joint moves. The chain's intermediate links sit at the identity at
/// `q = 0`, so the forearm capsule is the elbow-to-wrist segment in space coordinates.
const FOREARM: usize = 3;

fn forearm() -> Capsule<f64> {
    Capsule::new(v3(0.0, 0.0, 0.7), v3(0.0, 0.0, 1.1), 0.04)
}

const MARGIN: f64 = 0.05;
const GENERATING: [f64; 7] = [0.4, 0.7, -0.3, 1.2, 0.5, -0.6, 0.2];

/// Starts scattered around the configuration that generated the target.
fn starts() -> Vec<[f64; 7]> {
    (0..8)
        .map(|k| core::array::from_fn(|i| GENERATING[i] + 0.15 * (((k * 7 + i) % 5) as f64 - 2.0)))
        .collect()
}

fn forearm_pose(arm: &Chain<f64, 7>, solution: &IkSolution<f64>) -> Se3<f64> {
    arm.to_tree().forward(solution.q())[FOREARM]
}

/// Solves without the obstacle, builds it around the free solution's forearm midpoint
/// with `obstacle`, and solves again with a separation goal; checks both.
fn avoid<Q: DistanceQuery<f64> + Send + Sync + 'static>(obstacle: impl Fn(Vec3<f64>) -> Q) {
    let arm = arm7();
    let target = arm.forward(&Vector(GENERATING));
    let reach = IkProblem::from(&arm).pose(arm.end_effector(), target, 1.0);
    let options = LmOptions { max_iterations: 300, ..LmOptions::default() };

    let free = reach.clone().solve_multistart(starts(), &options);
    let [a, b] = forearm().ends().map(|p| forearm_pose(&arm, &free) * p);
    let midpoint = (a + b) * 0.5;
    let distance = |s: &IkSolution<f64>| {
        let contact =
            obstacle(midpoint).query(&forearm_pose(&arm, s), &Se3::IDENTITY, f64::INFINITY);
        contact.unwrap().distance()
    };
    assert!(free.worst_residual().0 < 1e-6, "{free:?}");
    assert!(distance(&free) < 0.0, "the obstacle must sit on the free solution's forearm");

    let constrained = reach
        .separation(arm.joint(FOREARM).unwrap(), Anchor::World, obstacle(midpoint), MARGIN)
        .solve_multistart(starts(), &options);
    let (translation, rotation) = constrained.worst_residual();
    assert!(translation < 1e-6 && rotation < 1e-6, "{constrained:?}");
    assert!(distance(&constrained) >= MARGIN - 1e-6, "clearance {}", distance(&constrained));
    let reported = constrained.residuals()[1].distance().unwrap();
    assert!((reported - distance(&constrained)).abs() < 1e-12);
}

#[test]
fn overlapping_spheres_report_only_signed_distance() {
    let x = Vec3::<f64>::unit(0);
    let slider = Chain::new([Screw::prismatic(x)], Se3::IDENTITY);
    let tip = slider.end_effector();
    let spheres = ShapePair::new(Sphere::new(Vec3::zeros(), 0.5), Sphere::new(x, 0.75));
    let solution = IkProblem::from(&slider)
        .limit(tip, 0.0, 0.0)
        .position(tip, x, 1.0)
        .separation(tip, Anchor::World, spheres, 0.5)
        .solve(&[0.0], &LmOptions::default());

    let [position, separation] = solution.residuals() else { panic!("two goals") };
    assert_eq!(position.translation(), Some(1.0));
    assert_eq!(position.distance(), None);
    assert_eq!(separation.translation(), None);
    assert_eq!(separation.rotation(), None);
    assert_eq!(separation.distance(), Some(-0.25));
}

#[test]
fn seven_dof_arm_keeps_its_forearm_clear_of_a_capsule() {
    avoid(|center| {
        let rod = Capsule::new(center + v3(0.0, -0.3, 0.0), center + v3(0.0, 0.3, 0.0), 0.03);
        ShapePair::new(forearm(), rod)
    });
}

#[cfg(feature = "parry")]
mod parry {
    use liebe::{LieGroup, Manifold, So3};
    use liebe_solve::parry::{ParryPair, parry_pose, se3_from_parry, vec3_from_parry};
    use parry3d_f64::math::Vector as Point;
    use parry3d_f64::shape::SharedShape;

    use super::*;

    fn point(p: Vec3<f64>) -> Point {
        Point::new(p[0], p[1], p[2])
    }

    fn capsule(c: Capsule<f64>) -> SharedShape {
        let [a, b] = c.ends();
        SharedShape::capsule(point(a), point(b), c.radius())
    }

    #[test]
    fn seven_dof_arm_keeps_its_forearm_clear_of_a_parry_cuboid() {
        avoid(|center| {
            let block = SharedShape::cuboid(0.03, 0.03, 0.03);
            ParryPair::new(capsule(forearm()), block)
                .with_offsets(Se3::IDENTITY, Se3::from_translation(center))
        });
    }

    /// Pins the quaternion order: liebe's `[w, x, y, z]` against glam's `[x, y, z, w]`.
    #[test]
    fn poses_round_trip_and_act_alike() {
        let g = Se3::exp(Vector([0.3, -0.2, 0.5, 0.9, -1.4, 0.6]));
        let p = parry_pose(&g);
        let [w, x, y, z] = g.rotation().quaternion();
        assert_eq!([p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w], [x, y, z, w]);
        assert!(se3_from_parry(&p).boxminus(&g).norm() < 1e-15);

        let q = v3(0.4, -1.0, 2.5);
        assert!((vec3_from_parry(p.transform_point(point(q))) - g * q).norm() < 1e-14);
    }

    #[test]
    fn composing_rotations_preserves_the_contact_between_two_balls() {
        let pair = ParryPair::new(SharedShape::ball(0.3), SharedShape::ball(0.4));
        let step = Se3::from_rotation(So3::exp(Vec3::unit(1) * 1.806));
        let a = (0..21).fold(Se3::IDENTITY, |pose, _| pose * step);
        let b = Se3::from_translation(Vec3::unit(0));
        let contact = pair.query(&a, &b, 2.0).unwrap();

        // Both centers are fixed. Allow roundoff in the local and world frame transforms.
        let tol = 16.0 * f64::EPSILON;
        assert!((contact.distance() - 0.3).abs() < tol, "{contact:?}");
        assert!((contact.normal() - Vec3::unit(0)).norm() < tol);
        assert!((contact.point_a() - Vec3::unit(0) * 0.3).norm() < tol);
        assert!((contact.point_b() - Vec3::unit(0) * 0.6).norm() < tol);
    }

    #[test]
    fn a_nonfinite_parry_query_propagates_to_the_contact_and_gradient() {
        let pair = ParryPair::new(SharedShape::ball(0.1), SharedShape::ball(0.1));
        let invalid_pose = Se3::from_translation(Vec3::new(f64::NAN, 0.0, 0.0));
        for (pose, limit) in [(invalid_pose, 1.0), (Se3::IDENTITY, f64::NAN)] {
            let contact = pair.query(&pose, &Se3::IDENTITY, limit).unwrap();
            assert!(contact.distance().is_nan());
            assert!(
                contact
                    .gradient(&Se3::IDENTITY, &Se3::IDENTITY)
                    .iter()
                    .all(|g| g.iter().all(|x| x.is_nan()))
            );
        }
    }

    #[test]
    fn parry_and_built_in_capsules_agree() {
        let a = Capsule::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 1.0), 0.1);
        let b = Capsule::new(v3(-0.5, 0.4, 0.5), v3(0.5, 0.4, 0.7), 0.05);
        let (ta, tb) = (Se3::exp(Vector([0.1, 0.0, 0.2, 0.3, 0.1, 0.0])), Se3::IDENTITY);
        let built_in = ShapePair::new(a, b).query(&ta, &tb, 10.0).unwrap();
        let parry = ParryPair::new(capsule(a), capsule(b)).query(&ta, &tb, 10.0).unwrap();
        assert!((built_in.distance() - parry.distance()).abs() < 1e-9, "{built_in:?} vs {parry:?}");
        assert!((built_in.normal() - parry.normal()).norm() < 1e-9);
        // parry's witnesses come out of an iterative support-map solve; they agree to its
        // ~1e-8 tolerance even though the distances agree to round-off.
        assert!((built_in.point_a() - parry.point_a()).norm() < 1e-7, "{built_in:?} vs {parry:?}");
    }
}
