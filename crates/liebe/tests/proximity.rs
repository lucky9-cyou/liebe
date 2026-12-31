//! Sphere and capsule distances: brute-force minima, witnesses, gradients, degenerate cases.

use liebe::kinematics::proximity::{Capsule, Contact, DistanceQuery, ShapePair, Sphere};
use liebe::{LieGroup, Manifold, Se3, So3, Vec3, Vector};
use proptest::prelude::*;

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn translation(x: f64, y: f64, z: f64) -> Se3<f64> {
    Se3::from_rotation_translation(So3::IDENTITY, v3(x, y, z))
}

fn vector(r: f64) -> impl Strategy<Value = Vec3<f64>> {
    proptest::array::uniform3(-r..r).prop_map(Vector)
}

fn pose() -> impl Strategy<Value = Se3<f64>> {
    (proptest::array::uniform6(-2.0..2.0)).prop_map(|xi| Se3::exp(Vector(xi)))
}

fn capsule() -> impl Strategy<Value = Capsule<f64>> {
    (vector(1.0), vector(1.0), 0.0..0.3).prop_map(|(a, b, r)| Capsule::new(a, b, r))
}

/// The minimum of `‖p(s) − segment_b‖` over a fine grid in `s`, each point against segment `b`
/// in closed form, minus both radii: an upper bound within `|a| / steps` of the true distance.
fn brute_force(a: [Vec3<f64>; 2], ra: f64, b: [Vec3<f64>; 2], rb: f64, steps: usize) -> f64 {
    let to_segment = |p: Vec3<f64>| {
        let d = b[1] - b[0];
        let t = if d.norm_squared() > 0.0 {
            ((p - b[0]).dot(&d) / d.norm_squared()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p - (b[0] + d * t)).norm()
    };
    (0..=steps)
        .map(|i| to_segment(a[0] + (a[1] - a[0]) * (i as f64 / steps as f64)))
        .fold(f64::INFINITY, f64::min)
        - ra
        - rb
}

fn world(pose: &Se3<f64>, capsule: &Capsule<f64>) -> [Vec3<f64>; 2] {
    capsule.ends().map(|p| *pose * p)
}

/// One-sided differences of the distance along each twist direction of one pose.
fn differences(
    pair: &ShapePair<f64>,
    ta: &Se3<f64>,
    tb: &Se3<f64>,
    perturb_b: bool,
    h: f64,
) -> [(f64, f64); 6] {
    let d = |xi: Vector<f64, 6>| {
        let (a, b) = if perturb_b { (*ta, tb.boxplus(xi)) } else { (ta.boxplus(xi), *tb) };
        pair.contact(&a, &b).distance
    };
    let d0 = d(Vector::zeros());
    core::array::from_fn(|k| {
        let e = Vector::unit(k) * h;
        ((d(e) - d0) / h, (d0 - d(-e)) / h)
    })
}

proptest! {
    #[test]
    fn capsule_distance_matches_brute_force(
        (a, ta, b, tb) in (capsule(), pose(), capsule(), pose()),
    ) {
        let contact = ShapePair::new(a, b).contact(&ta, &tb);
        let (wa, wb) = (world(&ta, &a), world(&tb, &b));
        let steps = 4000;
        let sampled = brute_force(wa, a.radius(), wb, b.radius(), steps);
        let resolution = (wa[1] - wa[0]).norm() / steps as f64;
        // The exact minimum never exceeds a sampled one, and the grid misses it by at most
        // one step along segment a.
        prop_assert!(contact.distance <= sampled + 1e-12, "{contact:?} vs {sampled}");
        prop_assert!(contact.distance >= sampled - resolution - 1e-12, "{contact:?} vs {sampled}");
    }

    #[test]
    fn witnesses_lie_on_the_surfaces_along_the_normal(
        (a, ta, b, tb) in (capsule(), pose(), capsule(), pose()),
    ) {
        let c = ShapePair::new(a, b).contact(&ta, &tb);
        prop_assert!((c.normal.norm() - 1.0).abs() < 1e-12);
        // p_b − p_a = d n, so the witnesses certify the distance.
        prop_assert!((c.point_b - c.point_a - c.normal * c.distance).norm() < 1e-12);
    }

    #[test]
    fn gradient_matches_finite_differences_away_from_kinks(
        (a, ta, b, tb) in (capsule(), pose(), capsule(), pose()),
    ) {
        let pair = ShapePair::new(a, b);
        let c = pair.contact(&ta, &tb);
        // Near a touching core the distance has a cone singularity; skip it.
        prop_assume!(c.distance + a.radius() + b.radius() > 1e-3);
        let gradient = c.gradient(&ta, &tb);
        for (side, perturb_b) in [(0, false), (1, true)] {
            let h = 1e-6;
            for (k, (forward, backward)) in differences(&pair, &ta, &tb, perturb_b, h).into_iter().enumerate() {
                // A feature switch makes the two one-sided slopes differ; the gradient is
                // then one of them, and the check below is skipped.
                if (forward - backward).abs() > 1e-4 {
                    continue;
                }
                let central = 0.5 * (forward + backward);
                prop_assert!(
                    (gradient[side][k] - central).abs() < 1e-5,
                    "side {side}, direction {k}: {} vs {central}", gradient[side][k],
                );
            }
        }
    }
}

#[test]
fn spheres_are_a_closed_form() {
    let pair =
        ShapePair::new(Sphere::new(v3(0.0, 0.0, 0.0), 0.5), Sphere::new(v3(0.1, 0.0, 0.0), 0.25));
    let c = pair.contact(&translation(1.0, 2.0, 0.0), &translation(1.0, 4.0, 0.0));
    // Centers (1, 2, 0) and (1.1, 4, 0).
    let expected = (0.1f64.powi(2) + 4.0).sqrt() - 0.75;
    assert!((c.distance - expected).abs() < 1e-15);
}

#[test]
fn parallel_capsules_measure_their_offset() {
    let rod = Capsule::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), 0.1);
    let pair = ShapePair::new(rod, rod);
    let c = pair.contact(&Se3::IDENTITY, &translation(0.3, 0.5, 0.0));
    assert!((c.distance - 0.3).abs() < 1e-15, "{c:?}");
    assert!((c.normal - v3(0.0, 1.0, 0.0)).norm() < 1e-15);
    // Exactly parallel: sliding along the rods changes nothing, the offset changes d at unit rate.
    let [_, d_b] = c.gradient(&Se3::IDENTITY, &translation(0.3, 0.5, 0.0));
    assert!(d_b[0].abs() < 1e-15 && (d_b[1] - 1.0).abs() < 1e-15);
}

#[test]
fn collinear_capsules_meet_end_to_end() {
    let rod = Capsule::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), 0.1);
    let c = ShapePair::new(rod, rod).contact(&Se3::IDENTITY, &translation(1.5, 0.0, 0.0));
    assert!((c.distance - 0.3).abs() < 1e-15, "{c:?}");
    assert!((c.point_a - v3(1.1, 0.0, 0.0)).norm() < 1e-15);
}

#[test]
fn a_point_capsule_is_a_sphere() {
    let point = Capsule::new(v3(0.2, 0.0, 0.0), v3(0.2, 0.0, 0.0), 0.1);
    let sphere = Sphere::new(v3(0.2, 0.0, 0.0), 0.1);
    let other = Capsule::new(v3(-1.0, 1.0, 0.0), v3(1.0, 1.0, 0.0), 0.05);
    let tb = translation(0.0, 0.0, 0.3);
    let as_capsule = ShapePair::new(point, other).contact(&Se3::IDENTITY, &tb);
    let as_sphere = ShapePair::new(sphere, other).contact(&Se3::IDENTITY, &tb);
    assert_eq!(as_capsule, as_sphere);
}

#[test]
fn crossing_cores_report_minus_the_radii_without_nan() {
    let x = Capsule::new(v3(-1.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), 0.1);
    let y = Capsule::new(v3(0.0, -1.0, 0.0), v3(0.0, 1.0, 0.0), 0.2);
    let c = ShapePair::new(x, y).contact(&Se3::IDENTITY, &Se3::IDENTITY);
    assert!((c.distance + 0.3).abs() < 1e-15);
    assert!((c.normal.norm() - 1.0).abs() < 1e-15);
    let [ga, gb] = c.gradient(&Se3::IDENTITY, &Se3::IDENTITY);
    assert!(ga.iter().chain(gb.iter()).all(|g| g.is_finite()));
}

#[test]
fn query_respects_max_distance_and_keeps_nan() {
    let pair = ShapePair::new(Sphere::new(Vec3::zeros(), 0.1), Sphere::new(Vec3::zeros(), 0.1));
    let tb = translation(1.0, 0.0, 0.0);
    assert!(pair.query(&Se3::IDENTITY, &tb, 0.7).is_none());
    assert!((pair.query(&Se3::IDENTITY, &tb, 0.9).unwrap().distance - 0.8).abs() < 1e-15);
    // A NaN pose must not look like "far away".
    let nan = translation(f64::NAN, 0.0, 0.0);
    assert!(
        pair.query(&Se3::IDENTITY, &nan, 0.5).is_some_and(|c: Contact<f64>| c.distance.is_nan())
    );
}

#[test]
fn shapes_move_with_poses() {
    let capsule = Capsule::new(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 1.0), 0.1);
    let g = translation(1.0, 0.0, 0.0);
    assert_eq!((g * capsule).ends(), [v3(1.0, 0.0, 0.0), v3(1.0, 0.0, 1.0)]);
    let sphere = Sphere::new(v3(0.0, 1.0, 0.0), 0.2);
    assert_eq!((g * sphere).center(), v3(1.0, 1.0, 0.0));
}

#[test]
fn f32_capsules_agree_with_f64() {
    let a32 = Capsule::new(Vec3::new(0.0f32, 0.0, 0.0), Vec3::new(1.0, 0.2, 0.0), 0.1);
    let b32 = Capsule::new(Vec3::new(0.3f32, 1.0, -0.5), Vec3::new(0.4, 1.0, 0.5), 0.05);
    let pose32 = Se3::exp(Vector([0.1f32, -0.2, 0.3, 0.4, 0.1, -0.3]));
    let c32 = ShapePair::new(a32, b32).contact(&Se3::IDENTITY, &pose32);

    let a = Capsule::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.2, 0.0), 0.1);
    let b = Capsule::new(v3(0.3, 1.0, -0.5), v3(0.4, 1.0, 0.5), 0.05);
    let pose = Se3::exp(Vector([0.1, -0.2, 0.3, 0.4, 0.1, -0.3]));
    let c = ShapePair::new(a, b).contact(&Se3::IDENTITY, &pose);
    assert!((f64::from(c32.distance) - c.distance).abs() < 1e-6, "{c32:?} vs {c:?}");
}
