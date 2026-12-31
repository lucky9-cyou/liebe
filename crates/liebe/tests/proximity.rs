//! Sphere and capsule distances: brute-force minima, witnesses, gradients, degenerate cases.

use liebe::kinematics::proximity::{Capsule, Contact, DistanceQuery, ShapePair, Sphere};
use liebe::{LieGroup, Manifold, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;

// The axis-aligned examples only round a short sum of radii and offsets
// and a normalization, at unit length.
const AXIAL_ROUNDOFF: f64 = 4.0 * f64::EPSILON;

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn translation(x: f64, y: f64, z: f64) -> Se3<f64> {
    Se3::new(So3::IDENTITY, v3(x, y, z))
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
        .fold(f64::INFINITY, |nearest, d| if d.is_nan() || d < nearest { d } else { nearest })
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
        pair.contact(&a, &b).distance()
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
        // Each world endpoint has norm ≤ 3√3. Allow 64 ulps per
        // projection on the relative length scale and one grid step
        // in the direction where sampling can miss the true minimum.
        let roundoff = 2.0 * 64.0 * f64::EPSILON * 12.0;
        prop_assert!(contact.distance() <= sampled + roundoff, "{contact:?} vs {sampled}");
        prop_assert!(contact.distance() >= sampled - resolution - roundoff, "{contact:?} vs {sampled}");
    }

    #[test]
    fn witnesses_lie_on_the_surfaces_along_the_normal(
        (a, ta, b, tb) in (capsule(), pose(), capsule(), pose()),
    ) {
        let c = ShapePair::new(a, b).contact(&ta, &tb);
        // A three-component normalization followed by a second norm.
        assert_close!(c.normal().norm(), 1.0, 16.0 * f64::EPSILON);
        // p_b − p_a = d n. Each witness lies within 3√3 + 0.3 < 6
        // of the origin. Allow for subtracting both rounded offsets.
        let error = (c.point_b() - c.point_a() - c.normal() * c.distance()).norm();
        assert_close!(error, 0.0, 32.0 * f64::EPSILON * 12.0);
    }

    #[test]
    fn gradient_matches_finite_differences_away_from_kinks(
        (a, ta, b, tb) in (capsule(), pose(), capsule(), pose()),
    ) {
        let pair = ShapePair::new(a, b);
        let c = pair.contact(&ta, &tb);
        // The norm's third derivative grows as the inverse squared core gap.
        let min_gap = 1e-3;
        prop_assume!(c.distance() + a.radius() + b.radius() > min_gap);
        let gradient = c.gradient(&ta, &tb);
        for (side, perturb_b) in [(0, false), (1, true)] {
            let h = 1e-6_f64;
            // Second-order truncation on the closest admissible pair,
            // plus subtraction error at the scale of the two endpoints.
            let tolerance = 8.0 * ((h / min_gap).powi(2) + f64::EPSILON * 12.0 / h);
            let slopes = differences(&pair, &ta, &tb, perturb_b, h);
            for (k, (forward, backward)) in slopes.into_iter().enumerate() {
                // A slope jump above 100h can indicate a feature switch,
                // where a centered derivative need not match either side.
                if (forward - backward).abs() > 1e-4 {
                    continue;
                }
                let central = 0.5 * (forward + backward);
                assert_close!(gradient[side][k], central, tolerance, "side {side}, direction {k}");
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
    // Two ulps of the dominant separation cover translation and taking the norm.
    assert_close!(c.distance(), expected, 2.0 * f64::EPSILON * 2.0);
}

#[test]
fn parallel_capsules_measure_their_offset() {
    let rod = Capsule::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), 0.1);
    let pair = ShapePair::new(rod, rod);
    let c = pair.contact(&Se3::IDENTITY, &translation(0.3, 0.5, 0.0));
    assert_close!(c.distance(), 0.3, AXIAL_ROUNDOFF, "{c:?}");
    assert_close!((c.normal() - v3(0.0, 1.0, 0.0)).norm(), 0.0, AXIAL_ROUNDOFF);
    // Exactly parallel: sliding along the rods changes nothing, the offset changes d at unit rate.
    let [_, d_b] = c.gradient(&Se3::IDENTITY, &translation(0.3, 0.5, 0.0));
    assert_close!(d_b.segment(0), Vector([0.0, 1.0]), AXIAL_ROUNDOFF);
}

#[test]
fn collinear_capsules_meet_end_to_end() {
    let rod = Capsule::new(v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), 0.1);
    let c = ShapePair::new(rod, rod).contact(&Se3::IDENTITY, &translation(1.5, 0.0, 0.0));
    assert_close!(c.distance(), 0.3, AXIAL_ROUNDOFF, "{c:?}");
    assert_close!((c.point_a() - v3(1.1, 0.0, 0.0)).norm(), 0.0, AXIAL_ROUNDOFF);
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
    assert_close!(c.distance(), -0.3, AXIAL_ROUNDOFF);
    assert_close!(c.normal().norm(), 1.0, AXIAL_ROUNDOFF);
    let [ga, gb] = c.gradient(&Se3::IDENTITY, &Se3::IDENTITY);
    assert!(ga.iter().chain(gb.iter()).all(|g| g.is_finite()));
}

#[test]
fn query_respects_max_distance_and_keeps_nan() {
    let pair = ShapePair::new(Sphere::new(Vec3::zeros(), 0.1), Sphere::new(Vec3::zeros(), 0.1));
    let tb = translation(1.0, 0.0, 0.0);
    assert!(pair.query(&Se3::IDENTITY, &tb, 0.7).is_none());
    assert_close!(pair.query(&Se3::IDENTITY, &tb, 0.9).unwrap().distance(), 0.8, AXIAL_ROUNDOFF);
    // A NaN pose must not look like "far away".
    let nan = translation(f64::NAN, 0.0, 0.0);
    assert!(
        pair.query(&Se3::IDENTITY, &nan, 0.5).is_some_and(|c: Contact<f64>| c.distance().is_nan())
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
    // Single-precision exp, core projection and gap on metre-length rods.
    assert_close!(f64::from(c32.distance()), c.distance(), 8.0 * f32::EPSILON, "{c32:?} vs {c:?}");
}

#[test]
fn touching_cores_keep_a_unit_normal_at_extreme_scales() {
    fn check<S: liebe::Scalar>(length: S) {
        let origin = Vec3::zeros();
        let point = Sphere::new(origin, S::ZERO);
        let rod = Capsule::new(origin, Vec3::unit(0) * length, S::ZERO);
        let contact = ShapePair::new(rod, point).contact(&Se3::IDENTITY, &Se3::IDENTITY);
        assert_eq!(contact.normal(), Vec3::unit(2), "{contact:?}");
    }
    // Squaring the length produces zero, a rounded subnormal, or infinity.
    for length in [f64::from_bits(1), 2e-162, 1e200] {
        check(length);
    }
    for length in [f32::from_bits(1), 4e-23, 1e30] {
        check(length);
    }
}

#[test]
fn coincident_spheres_choose_a_deterministic_unit_normal() {
    let ball = Sphere::new(Vec3::zeros(), 0.5_f64);
    let contact = ShapePair::new(ball, ball).contact(&Se3::IDENTITY, &Se3::IDENTITY);
    assert_eq!(contact.normal(), Vec3::unit(0));
    assert_eq!(contact.distance(), -1.0);
}

#[test]
fn a_large_finite_gap_keeps_its_direction_and_length() {
    let point = Sphere::new(Vec3::zeros(), 0.0);
    let gap = Vec3::unit(1) * 1e200_f64;
    let contact = ShapePair::new(point, point).contact(&Se3::IDENTITY, &Se3::from_translation(gap));
    assert_eq!(contact.normal(), Vec3::unit(1));
    assert_eq!(contact.distance(), gap[1]);
}

#[test]
fn a_nan_query_limit_cannot_mean_clearance() {
    let point = Sphere::new(Vec3::zeros(), 0.0);
    let contact = ShapePair::new(point, point).query(&Se3::IDENTITY, &Se3::IDENTITY, f64::NAN);
    assert!(contact.is_some_and(|c| c.distance().is_nan()));
}

#[test]
fn external_contacts_preserve_the_signed_gap_and_witnesses() {
    let normal = v3(0.0, 3.0, 4.0).normalized();
    let a = v3(2.0, -1.0, 0.0);
    for distance in [-1.0, 0.0, 1.0] {
        let b = a + normal * distance;
        let contact = Contact::try_new(distance, a, b, normal).unwrap();
        assert_eq!(contact.distance(), distance);
        assert_eq!(contact.point_a(), a);
        assert_eq!(contact.point_b(), b);
        assert_eq!(contact.normal(), normal);
    }
}

#[test]
fn a_contact_rejects_nonunit_normals_and_nonfinite_witnesses() {
    let p = Vec3::<f64>::zeros();
    let x = Vec3::unit(0);
    for normal in [p, x * 0.5, x * 2.0, x * f64::MAX, v3(0.0, f64::NAN, 0.0)] {
        assert!(Contact::try_new(0.0, p, p, normal).is_none());
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let invalid = v3(value, 0.0, 0.0);
        assert!(Contact::try_new(value, p, p, x).is_none());
        assert!(Contact::try_new(0.0, invalid, p, x).is_none());
        assert!(Contact::try_new(0.0, p, invalid, x).is_none());
    }
}

#[test]
fn translating_a_capsule_and_a_ball_preserves_penetration() {
    let end = Vec3::unit(0) * 0.125_f32;
    let rod = Capsule::new(Vec3::zeros(), end, 0.01);
    let ball = Sphere::new(end + Vec3::unit(2) * 0.01, 0.01);
    let pair = ShapePair::new(rod, ball);
    for offset in [Vec3::zeros(), Vec3::unit(1) * 512.0, Vec3::unit(2) * 1e8] {
        let pose = Se3::from_translation(offset);
        let c = pair.query(&pose, &pose, 0.0).unwrap();
        assert_eq!(c.distance(), -0.01);
        assert_eq!(c.normal(), Vec3::unit(2));
        assert_eq!(c.point_b(), end + offset);
    }
}

#[test]
fn a_capsule_keeps_its_end_when_squaring_its_length_overflows_or_underflows() {
    for length in [1e200, 1e-200] {
        let end = v3(length, 0.0, 0.0);
        let radius = length * 1e-11;
        let ball = Sphere::new(end + Vec3::unit(1) * radius, radius);
        let rod = Capsule::new(Vec3::zeros(), end, radius);
        for pair in [ShapePair::new(rod, ball), ShapePair::new(ball, rod)] {
            let c = pair.query(&Se3::IDENTITY, &Se3::IDENTITY, 0.0).unwrap();
            assert_eq!(c.distance(), -radius);
            assert_eq!(c.normal()[1].abs(), 1.0);
        }
    }
}

#[test]
fn perpendicular_capsules_keep_their_interior_minimum_at_extreme_scales() {
    for (width, height) in [(1e200, 1e200), (1e-200, 1e-200), (1e200, 1.0)] {
        let x = v3(width, 0.0, 0.0);
        let y = v3(0.0, height, 0.0);
        let gap = v3(0.0, 0.0, height * 0.125);
        let a = Capsule::new(-x, x, gap[2]);
        let b = Capsule::new(gap - y, gap + y, gap[2]);
        for pair in [ShapePair::new(a, b), ShapePair::new(b, a)] {
            let c = pair.contact(&Se3::IDENTITY, &Se3::IDENTITY);
            assert_eq!(c.distance(), -gap[2], "{c:?}");
            assert_eq!(c.normal()[2].abs(), 1.0);
        }
    }
}

#[test]
fn nearly_parallel_capsules_can_cross_at_their_midpoints() {
    let slope = 1e-4_f32;
    let radius = slope * 0.25;
    let x = Vec3::unit(0);
    let y = Vec3::unit(1) * slope;
    let gap = Vec3::unit(2) * radius;
    let a = Capsule::new(-x, x, radius);
    let b = Capsule::new(gap - x - y, gap + x + y, radius);
    for pair in [ShapePair::new(a, b), ShapePair::new(b, a)] {
        let c = pair.query(&Se3::IDENTITY, &Se3::IDENTITY, 0.0).unwrap();
        assert_eq!(c.distance(), -radius);
        assert_eq!(c.normal()[2].abs(), 1.0);
    }
}

#[test]
fn a_nonzero_gap_keeps_its_direction_down_to_subnormal_lengths() {
    let origin = Sphere::new(Vec3::zeros(), 0.0);
    let tiny = f64::from_bits(1);
    for (gap, normal) in [
        (v3(0.0, 1e-17, 0.0), Vec3::unit(1)),
        (v3(tiny, tiny, 0.0), v3(1.0, 1.0, 0.0).normalized()),
    ] {
        let ball = Sphere::new(gap, 0.0);
        let c = ShapePair::new(origin, ball).contact(&Se3::IDENTITY, &Se3::IDENTITY);
        assert_eq!(c.distance(), gap.scaled_norm());
        assert_eq!(c.normal(), normal);
    }
}

#[test]
fn endpoint_interpolation_keeps_the_small_end_of_a_long_capsule() {
    let end = v3(1.0, 0.0, 0.0);
    let rod = Capsule::new(v3(1e20, 0.0, 0.0), end, 0.125);
    let ball = Sphere::new(end + Vec3::unit(1) * 0.125, 0.125);
    let c = ShapePair::new(rod, ball).contact(&Se3::IDENTITY, &Se3::IDENTITY);
    assert_eq!(c.distance(), -0.125);
    assert_eq!(c.point_b(), end);
}

#[test]
fn a_local_offset_can_cancel_its_pose_translation() {
    let shift = v3(1e20, 0.0, 0.0);
    let a = Sphere::new(-shift, 0.25);
    let b = Sphere::new(Vec3::zeros(), 0.25);
    let ta = Se3::from_translation(shift);
    let tb = translation(1.0, 0.0, 0.0);
    let c = ShapePair::new(a, b).contact(&ta, &tb);
    assert_eq!(c.distance(), 0.5);
    assert_eq!(c.point_a(), Vec3::unit(0) * 0.25);
    assert_eq!(c.point_b(), Vec3::unit(0) * 0.75);
    assert_eq!(ShapePair::new(b, a).contact(&tb, &ta).distance(), 0.5);
}

#[test]
fn diagonal_projection_does_not_overflow_near_the_scalar_limit() {
    let end = v3(1.6e308, 1.6e308, 0.0);
    let rod = Capsule::new(Vec3::zeros(), end, 0.125);
    let ball = Sphere::new(end * 0.75 + Vec3::unit(2) * 0.125, 0.125);
    let c = ShapePair::new(rod, ball).contact(&Se3::IDENTITY, &Se3::IDENTITY);
    assert_eq!(c.distance(), -0.125);
    assert_eq!(c.normal(), Vec3::unit(2));
}

#[test]
fn swapping_bodies_preserves_small_gaps_near_the_world_origin() {
    let t = Vec3::unit(0) * 2.0_f32.powi(23);
    let a = Sphere::new(-t * 2.0, 0.125);
    let b = Sphere::new(-t + Vec3::unit(0) * 0.5, 0.125);
    let ta = Se3::from_translation(t * 2.0);
    let tb = Se3::from_translation(t);
    for c in [ShapePair::new(a, b).contact(&ta, &tb), ShapePair::new(b, a).contact(&tb, &ta)] {
        assert_eq!(c.distance(), 0.25);
        assert_eq!(c.normal()[0].abs(), 1.0);
    }
}

#[test]
fn diagonal_capsules_keep_their_interior_crossing_near_the_scalar_limit() {
    let x = 1.6e308;
    let a = Capsule::new(Vec3::zeros(), v3(x, x, 0.0), 0.125);
    let b = Capsule::new(v3(x * 0.5, x, 0.125), v3(x, x * 0.5, 0.125), 0.125);
    let c = ShapePair::new(a, b).contact(&Se3::IDENTITY, &Se3::IDENTITY);
    assert_eq!(c.distance(), -0.125);
    assert_eq!(c.normal(), Vec3::unit(2));
}
