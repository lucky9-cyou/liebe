//! Separation goals end to end: a 7-DoF arm reaches a target while its forearm keeps clear
//! of an obstacle placed exactly where the unconstrained solution puts it.

use liebe::kinematics::proximity::{Capsule, DistanceQuery, ShapePair};
use liebe::kinematics::{Chain, JointId, Screw};
use liebe_core::{Se3, So3, Vec3, Vector};
use liebe_solve::ik::{Anchor, IkProblem, IkSolution, Options};

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn translation(t: Vec3<f64>) -> Se3<f64> {
    Se3::from_rotation_translation(So3::IDENTITY, t)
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
    Chain::new(screws, translation(v3(0.0, 0.0, 1.2)))
}

/// The link the elbow joint moves. The chain's intermediate links sit at the identity at
/// `q = 0`, so the forearm capsule is the elbow-to-wrist segment in space coordinates.
const FOREARM: JointId = JointId(3);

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
    arm.tree().forward(&solution.q)[FOREARM.0]
}

/// Solves without the obstacle, builds it around the free solution's forearm midpoint
/// with `obstacle`, and solves again with a separation goal; checks both.
fn avoid<Q: DistanceQuery<f64> + 'static>(obstacle: impl Fn(Vec3<f64>) -> Q) {
    let arm = arm7();
    let target = arm.forward(&Vector(GENERATING));
    let reach = IkProblem::from(&arm).target(arm.end_effector(), target, 1.0);
    let options = Options { max_iterations: 300, ..Options::default() };

    let free = reach.clone().solve_multistart(starts(), &options);
    let [a, b] = forearm().ends().map(|p| forearm_pose(&arm, &free) * p);
    let midpoint = (a + b) * 0.5;
    let distance = |s: &IkSolution<f64>| {
        let contact =
            obstacle(midpoint).query(&forearm_pose(&arm, s), &Se3::IDENTITY, f64::INFINITY);
        contact.unwrap().distance
    };
    assert!(free.worst_error().0 < 1e-6, "{free:?}");
    assert!(distance(&free) < 0.0, "the obstacle must sit on the free solution's forearm");

    let constrained = reach
        .separation(FOREARM, Anchor::World, obstacle(midpoint), MARGIN)
        .solve_multistart(starts(), &options);
    let (translation, rotation) = constrained.worst_error();
    assert!(translation < 1e-6 && rotation < 1e-6, "{constrained:?}");
    assert!(distance(&constrained) >= MARGIN - 1e-6, "clearance {}", distance(&constrained));
    let reported = constrained.errors[1].distance.unwrap();
    assert!((reported - distance(&constrained)).abs() < 1e-12);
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
    use liebe_core::{LieGroup, Manifold};
    use liebe_solve::parry::{ParryPair, from_parry, pose_from_parry, to_parry};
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
                .with_offsets(Se3::IDENTITY, translation(center))
        });
    }

    /// Pins the quaternion order: liebe's `[w, x, y, z]` against glam's `[x, y, z, w]`.
    #[test]
    fn poses_round_trip_and_act_alike() {
        let g = Se3::exp(Vector([0.3, -0.2, 0.5, 0.9, -1.4, 0.6]));
        let p = to_parry(&g);
        let [w, x, y, z] = g.rotation().quaternion();
        assert_eq!([p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w], [x, y, z, w]);
        assert!(pose_from_parry(&p).boxminus(&g).norm() < 1e-15);

        let q = v3(0.4, -1.0, 2.5);
        assert!((from_parry(p.transform_point(point(q))) - g * q).norm() < 1e-14);
    }

    #[test]
    fn parry_and_built_in_capsules_agree() {
        let a = Capsule::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 1.0), 0.1);
        let b = Capsule::new(v3(-0.5, 0.4, 0.5), v3(0.5, 0.4, 0.7), 0.05);
        let (ta, tb) = (Se3::exp(Vector([0.1, 0.0, 0.2, 0.3, 0.1, 0.0])), Se3::IDENTITY);
        let built_in = ShapePair::new(a, b).query(&ta, &tb, 10.0).unwrap();
        let parry = ParryPair::new(capsule(a), capsule(b)).query(&ta, &tb, 10.0).unwrap();
        assert!((built_in.distance - parry.distance).abs() < 1e-9, "{built_in:?} vs {parry:?}");
        assert!((built_in.normal - parry.normal).norm() < 1e-9);
        // parry's witnesses come out of an iterative support-map solve; they agree to its
        // ~1e-8 tolerance even though the distances agree to round-off.
        assert!((built_in.point_a - parry.point_a).norm() < 1e-7, "{built_in:?} vs {parry:?}");
    }
}
