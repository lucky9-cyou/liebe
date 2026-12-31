//! Cumulative cubic B-splines on `SO(3)`.

use liebe::spline::CubicSpline;
use liebe_core::{LieGroup, Manifold, Matrix, So3, Vector};
use proptest::prelude::*;

type Rotation = So3<f64>;
type Spline = CubicSpline<Rotation, 3>;

/// `‖a − b‖∞` for vectors.
fn gap<const N: usize>(a: Vector<f64, N>, b: Vector<f64, N>) -> f64 {
    (0..N).map(|i| (a[i] - b[i]).abs()).fold(0.0, nan_max)
}

/// Geodesic distance between two rotations.
fn distance(a: &Rotation, b: &Rotation) -> f64 {
    a.boxminus(b).norm()
}

/// A rotation vector with norm at most `r`.
fn rotation_vector(r: f64) -> impl Strategy<Value = Vector<f64, 3>> {
    proptest::array::uniform3(-1.0..=1.0)
        .prop_map(Vector)
        .prop_filter("inside the ball", |v| v.norm() <= 1.0)
        .prop_map(move |v| v * r)
}

/// A random walk of `4..10` rotations, consecutive ones less than a radian apart.
fn control_points() -> impl Strategy<Value = Vec<Rotation>> {
    (rotation_vector(3.0), proptest::collection::vec(rotation_vector(1.0), 3..9)).prop_map(
        |(origin, steps)| {
            let first = Rotation::exp(origin);
            core::iter::once(first)
                .chain(steps.into_iter().scan(first, |pose, step| {
                    *pose = *pose * Rotation::exp(step);
                    Some(*pose)
                }))
                .collect()
        },
    )
}

/// A spline with random knots `start ∈ [−5, 5]`, `step ∈ [0.5, 2]`.
fn spline() -> impl Strategy<Value = Spline> {
    (-5.0..5.0, 0.5..2.0, control_points())
        .prop_map(|(start, step, points)| Spline::new(start, step, points))
}

/// A spline and an instant inside its domain, at least `margin` from either end.
fn spline_and_time(margin: f64) -> impl Strategy<Value = (Spline, f64)> {
    (spline(), 0.0..=1.0).prop_map(move |(spline, s)| {
        let (a, b) = (spline.start() + margin, spline.end() - margin);
        let t = a + s * (b - a);
        (spline, t)
    })
}

#[test]
fn constant_spline_stands_still() {
    let pose = Rotation::exp(Vector([0.3, -1.2, 0.7]));
    let spline = Spline::new(1.0, 0.25, vec![pose; 6]);
    for t in [1.0, 1.1, 1.5, 1.75] {
        let sample = spline.sample(t);
        assert!(distance(&sample.pose, &pose) < 1e-15);
        assert!(sample.velocity.norm() < 1e-15);
        assert!(sample.acceleration.norm() < 1e-15);
    }
}

#[test]
fn four_points_make_one_segment() {
    let points = (0..4).map(|k| Rotation::exp(Vector([0.2 * k as f64, 0.0, 0.1]))).collect();
    let spline = Spline::new(2.0, 0.5, points);
    assert_eq!(spline.end(), 2.5);
    assert!(distance(&spline.evaluate(2.5), &spline.evaluate(2.5 - 1e-12)) < 1e-10);
}

proptest! {
    #[test]
    fn evaluate_agrees_with_sample((spline, t) in spline_and_time(0.0)) {
        prop_assert!(distance(&spline.evaluate(t), &spline.sample(t).pose) < 1e-14);
    }

    #[test]
    fn trajectory_is_twice_continuously_differentiable_at_knots(spline in spline()) {
        let eps = 1e-9;
        for k in 1..spline.points().len() - 3 {
            let knot = spline.start() + spline.step() * k as f64;
            let (left, right) = (spline.sample(knot - eps), spline.sample(knot + eps));
            prop_assert!(distance(&left.pose, &right.pose) < 1e-7);
            prop_assert!(gap(left.velocity, right.velocity) < 1e-6);
            prop_assert!(gap(left.acceleration, right.acceleration) < 1e-6);
        }
    }

    #[test]
    fn velocity_matches_central_differences((spline, t) in spline_and_time(1e-3)) {
        let h = 1e-6;
        let numeric = spline.evaluate(t + h).boxminus(&spline.evaluate(t - h)) * (0.5 / h);
        prop_assert!(gap(spline.sample(t).velocity, numeric) < 1e-6);
    }

    #[test]
    fn acceleration_matches_central_differences((spline, t) in spline_and_time(1e-3)) {
        let h = 1e-6;
        let numeric = (spline.sample(t + h).velocity - spline.sample(t - h).velocity) * (0.5 / h);
        prop_assert!(gap(spline.sample(t).acceleration, numeric) < 1e-5);
    }

    #[test]
    fn control_point_jacobians_match_central_differences((spline, t) in spline_and_time(0.0)) {
        let h = 1e-6;
        let linear = spline.linearize(t);
        prop_assert!(distance(&linear.pose, &spline.evaluate(t)) < 1e-14);
        for (k, jacobian) in linear.jacobians.iter().enumerate() {
            let index = linear.first + k;
            let original = spline.points()[index];
            let numeric = Matrix::<f64, 3, 3>::from_fn(|row, column| {
                let delta = Vector::unit(column) * h;
                let moved = |delta: Vector<f64, 3>| {
                    let mut moved = spline.clone();
                    moved.set_point(index, original.boxplus(delta));
                    moved.evaluate(t).boxminus(&linear.pose)
                };
                (moved(delta) - moved(-delta))[row] * (0.5 / h)
            });
            prop_assert!((*jacobian - numeric).max_abs() < 1e-6, "k = {k}: {jacobian:?} vs {numeric:?}");
        }
    }

    #[test]
    fn f32_tracks_f64((spline, t) in spline_and_time(0.0)) {
        let points = spline.points().iter().map(|p| So3::<f32>::from_quaternion(p.quaternion().map(|x| x as f32))).collect();
        let narrow = CubicSpline::<So3<f32>, 3>::new(spline.start() as f32, spline.step() as f32, points);
        let (wide, narrow) = (spline.sample(t), narrow.sample(t as f32));
        let widened = Rotation::from_quaternion(narrow.pose.quaternion().map(f64::from));
        prop_assert!(distance(&wide.pose, &widened) < 1e-4);
        prop_assert!(gap(wide.velocity, Vector(narrow.velocity.0.map(f64::from))) < 1e-3);
    }
}

/// Recorded by the numerics review: `Knots::locate(NaN)` returned segment 0 with `u = 0` in
/// release builds (`max`/`min` ignore NaN), so `evaluate(NaN)` produced a finite pose. Debug
/// builds reject the out-of-domain query; release builds now propagate NaN.
#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "outside"))]
fn evaluating_at_nan_does_not_invent_a_pose() {
    let points = [0.0, 0.4, 0.9, 1.5, 2.0].map(|a| Rotation::exp(Vector([0.0, 0.0, a])));
    let spline = Spline::new(0.0, 1.0, points.to_vec());
    let knot = spline.knots().locate(f64::NAN);
    assert!(knot.u.is_nan(), "{knot:?}");
    assert!(spline.evaluate(f64::NAN).quaternion().iter().all(|x| x.is_nan()));
}

/// `max(m, x)` that keeps NaN: `f64::max` ignores it, which would let a NaN error pass a check.
fn nan_max(m: f64, x: f64) -> f64 {
    if x.is_nan() || x > m { x } else { m }
}

/// Outside the domain the plain queries clamp in release builds; the checked ones say so.
#[test]
fn checked_queries_reject_instants_outside_the_domain() {
    let points: Vec<_> =
        (0..6).map(|k| So3::exp(Vector([0.1 * k as f64, -0.05 * k as f64, 0.2]))).collect();
    let spline = CubicSpline::new(0.0, 0.5, points);
    let (start, end) = (spline.start(), spline.end());
    for t in [start, 0.5 * (start + end), end] {
        assert_eq!(spline.try_evaluate(t), Some(spline.evaluate(t)));
        assert!(spline.try_sample(t).is_some());
    }
    for t in [start - 1e-9, end + 1e-9, f64::NAN, f64::INFINITY] {
        assert_eq!(spline.try_evaluate(t), None, "t = {t}");
        assert!(spline.try_sample(t).is_none(), "t = {t}");
        assert!(spline.knots().try_locate(t).is_none(), "t = {t}");
    }
}
