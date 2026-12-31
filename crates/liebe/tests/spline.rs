//! Cumulative cubic B-splines on `SO(3)` and `SE(3)`.

use core::fmt::Debug;

use liebe::spline::{CubicSpline, Knots};
use liebe_core::numeric::central_difference;
use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Manifold, Se3, So3, Vector};
use proptest::prelude::*;

type Rotation = So3<f64>;

/// `‖a − b‖∞`, preserving NaNs.
fn gap<const D: usize>(a: Vector<f64, D>, b: Vector<f64, D>) -> f64 {
    (a - b).max_abs()
}

fn rotation_vector(radius: f64) -> impl Strategy<Value = Vector<f64, 3>> {
    proptest::array::uniform3(-1.0..=1.0)
        .prop_map(Vector)
        .prop_filter("inside the ball", |v| v.norm() <= 1.0)
        .prop_map(move |v| v * radius)
}

fn twist(reach: f64) -> impl Strategy<Value = Vector<f64, 6>> {
    (proptest::array::uniform3(-reach..=reach), proptest::array::uniform3(-0.5..=0.5f64))
        .prop_map(|([x, y, z], [a, b, c])| Vector([x, y, z, a, b, c]))
}

/// A walk of 4–9 control points with adjacent rotations at most one radian apart.
fn trajectory<G: LieGroup<D, Scalar = f64> + Debug, const D: usize>(
    origin: impl Strategy<Value = Vector<f64, D>>,
    increment: impl Strategy<Value = Vector<f64, D>>,
) -> impl Strategy<Value = CubicSpline<G, D>> {
    let increments = proptest::collection::vec(increment, 3..9);
    (-5.0..5.0, 0.5..2.0, origin, increments).prop_map(|(start, step, origin, increments)| {
        let first = G::exp(origin);
        let knots = Knots::new(start, step, increments.len() + 1);
        let points = core::iter::once(first)
            .chain(increments.into_iter().scan(first, |pose, delta| {
                *pose = pose.boxplus(delta);
                Some(*pose)
            }))
            .collect();
        CubicSpline::new(knots, points)
    })
}

fn rotations() -> impl Strategy<Value = CubicSpline<Rotation, 3>> {
    trajectory(rotation_vector(3.0), rotation_vector(1.0))
}

fn poses() -> impl Strategy<Value = CubicSpline<Se3<f64>, 6>> {
    trajectory(twist(5.0), twist(1.0))
}

/// The margin keeps centered differences inside the domain.
fn at_time<G: LieGroup<D, Scalar = f64> + Debug, const D: usize>(
    spline: impl Strategy<Value = CubicSpline<G, D>>,
    margin: f64,
) -> impl Strategy<Value = (CubicSpline<G, D>, f64)> {
    (spline, 0.0..=1.0).prop_map(move |(spline, s)| {
        let (a, b) = (spline.start() + margin, spline.end() - margin);
        (spline, a + s * (b - a))
    })
}

fn check_continuity<G: LieAlgebra<D, Scalar = f64>, const D: usize>(
    spline: &CubicSpline<G, D>,
    acceleration_tolerance: f64,
) {
    let eps = 1e-9;
    for k in 1..spline.knots().segment_count() {
        let knot = spline.start() + spline.step() * k as f64;
        let (left, right) = (spline.sample(knot - eps), spline.sample(knot + eps));
        assert!(left.pose().boxminus(&right.pose()).norm() < 1e-7);
        assert!(gap(left.velocity(), right.velocity()) < 1e-6);
        assert!(gap(left.acceleration(), right.acceleration()) < acceleration_tolerance);
    }
}

fn check_velocity<G: LieAlgebra<D, Scalar = f64>, const D: usize>(
    spline: &CubicSpline<G, D>,
    t: f64,
    tolerance: f64,
) {
    let numeric = central_difference(|Vector([dt])| spline.evaluate(t + dt), 1e-6);
    assert!(gap(spline.sample(t).velocity(), numeric.column(0)) < tolerance);
}

fn check_acceleration<G: LieAlgebra<D, Scalar = f64>, const D: usize>(
    spline: &CubicSpline<G, D>,
    t: f64,
    h: f64,
    tolerance: f64,
) {
    let numeric = central_difference(|Vector([dt])| spline.sample(t + dt).velocity(), h);
    assert!(gap(spline.sample(t).acceleration(), numeric.column(0)) < tolerance);
}

fn check_jacobians<G: LieJacobian<D, Scalar = f64>, const D: usize>(
    spline: &CubicSpline<G, D>,
    t: f64,
    tolerance: f64,
) {
    let linear = spline.linearize(t);
    assert!(linear.pose().boxminus(&spline.evaluate(t)).norm() < 1e-14);
    for (k, jacobian) in linear.pose_jacobians().iter().enumerate() {
        let index = linear.first() + k;
        let original = spline.points()[index];
        let numeric = central_difference(
            |delta| {
                let mut moved = spline.clone();
                moved.set_point(index, original.boxplus(delta));
                moved.evaluate(t).boxminus(&linear.pose())
            },
            1e-6,
        );
        assert!(
            (*jacobian - numeric).max_abs() < tolerance,
            "k = {k}: {jacobian:?} vs {numeric:?}"
        );
    }
}

proptest! {
    #[test]
    fn so3_is_twice_continuously_differentiable_at_knots(spline in rotations()) {
        check_continuity(&spline, 1e-6);
    }

    #[test]
    fn se3_is_twice_continuously_differentiable_at_knots(spline in poses()) {
        check_continuity(&spline, 1e-5);
    }

    #[test]
    fn so3_velocity_matches_central_differences((spline, t) in at_time(rotations(), 1e-3)) {
        check_velocity(&spline, t, 1e-6);
    }

    #[test]
    fn se3_velocity_matches_central_differences((spline, t) in at_time(poses(), 1e-3)) {
        check_velocity(&spline, t, 1e-5);
    }

    #[test]
    fn so3_acceleration_matches_central_differences((spline, t) in at_time(rotations(), 1e-3)) {
        check_acceleration(&spline, t, 1e-6, 1e-5);
    }

    #[test]
    fn se3_acceleration_matches_central_differences((spline, t) in at_time(poses(), 1e-3)) {
        check_acceleration(&spline, t, 1e-5, 1e-4);
    }

    #[test]
    fn so3_control_jacobians_match_central_differences((spline, t) in at_time(rotations(), 0.0)) {
        check_jacobians(&spline, t, 1e-6);
    }

    #[test]
    fn se3_control_jacobians_match_central_differences((spline, t) in at_time(poses(), 0.0)) {
        check_jacobians(&spline, t, 1e-5);
    }

    #[test]
    fn evaluate_agrees_with_sample((spline, t) in at_time(rotations(), 0.0)) {
        prop_assert!(spline.evaluate(t).boxminus(&spline.sample(t).pose()).norm() < 1e-14);
    }

    #[test]
    fn f32_tracks_f64((spline, t) in at_time(rotations(), 0.0)) {
        let points = spline.points().iter()
            .map(|p| So3::<f32>::from_quaternion(p.quaternion().map(|x| x as f32)))
            .collect::<Vec<_>>();
        let knots = Knots::new(spline.start() as f32, spline.step() as f32, points.len());
        let narrow = CubicSpline::<So3<f32>, 3>::new(knots, points);
        let (wide, narrow) = (spline.sample(t), narrow.sample(t as f32));
        let widened = Rotation::from_quaternion(narrow.pose().quaternion().map(f64::from));
        prop_assert!(wide.pose().boxminus(&widened).norm() < 1e-4);
        prop_assert!(gap(wide.velocity(), Vector(narrow.velocity().0.map(f64::from))) < 1e-3);
    }
}

#[test]
fn coincident_first_controls_preserve_the_jacobians() {
    let points = vec![
        Rotation::IDENTITY,
        Rotation::IDENTITY,
        Rotation::from_quaternion([0.946737141605623, 0.0, 0.0, -0.3220074295795279]),
        Rotation::from_quaternion([
            0.9184566246189197,
            0.07811638310780278,
            0.22967072950031342,
            -0.312388564762812,
        ]),
    ];
    let spline = CubicSpline::new(Knots::new(0.0, 0.5, points.len()), points);
    check_jacobians(&spline, 0.22655406207463344, 1e-6);
}

#[test]
fn constant_spline_stands_still() {
    let pose = Rotation::exp(Vector([0.3, -1.2, 0.7]));
    let spline = CubicSpline::new(Knots::new(1.0, 0.25, 6), vec![pose; 6]);
    for t in [1.0, 1.1, 1.5, 1.75] {
        let sample = spline.sample(t);
        assert!(sample.pose().boxminus(&pose).norm() < 1e-15);
        assert!(sample.velocity().norm() < 1e-15);
        assert!(sample.acceleration().norm() < 1e-15);
    }
}

#[test]
fn checked_knots_require_valid_inputs_and_finite_acceleration_weights() {
    assert_eq!(Knots::try_new(0.0, 1.0, 3), None);
    assert_eq!(Knots::try_new(f64::NAN, 1.0, 4), None);
    for step in [f64::NAN, f64::INFINITY, -1.0, 0.0, 1e-154] {
        assert_eq!(Knots::try_new(0.0, step, 4), None);
    }
    assert_eq!(Knots::try_new(0.0, 1.1e-154, 4), Some(Knots::new(0.0, 1.1e-154, 4)));
}

#[test]
fn four_points_make_one_segment() {
    let points = (0..4).map(|k| Rotation::exp(Vector([0.2 * k as f64, 0.0, 0.1]))).collect();
    let spline = CubicSpline::new(Knots::new(2.0, 0.5, 4), points);
    assert_eq!(spline.end(), 2.5);
    assert!(spline.evaluate(2.5).boxminus(&spline.evaluate(2.5 - 1e-12)).norm() < 1e-10);
}

/// Recorded by the numerics review: `Knots::locate(NaN)` returned segment 0 with `u = 0` in
/// release builds (`max`/`min` ignore NaN), so `evaluate(NaN)` produced a finite pose. Debug
/// builds reject the out-of-domain query; release builds now propagate NaN.
#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "outside"))]
fn evaluating_at_nan_does_not_invent_a_pose() {
    let points = [0.0, 0.4, 0.9, 1.5, 2.0].map(|a| Rotation::exp(Vector([0.0, 0.0, a])));
    let spline = CubicSpline::new(Knots::new(0.0, 1.0, points.len()), points.to_vec());
    let knot = spline.knots().locate(f64::NAN);
    assert!(knot.u().is_nan(), "{knot:?}");
    assert!(spline.evaluate(f64::NAN).quaternion().iter().all(|x| x.is_nan()));
}

/// Outside the domain the plain queries clamp in release builds. Checked ones reject.
#[test]
fn checked_queries_reject_instants_outside_the_domain() {
    let points: Vec<_> =
        (0..6).map(|k| So3::exp(Vector([0.1 * k as f64, -0.05 * k as f64, 0.2]))).collect();
    let spline = CubicSpline::new(Knots::new(0.0, 0.5, points.len()), points);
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
