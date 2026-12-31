//! Cumulative cubic B-splines on `SO(3)` and `SE(3)`.

#[path = "spline/difference.rs"]
mod difference;

use core::fmt::Debug;

use liebe::numeric::central_difference;
use liebe::spline::{CubicSpline, Knots};
use liebe::{LieAlgebra, LieGroup, LieJacobian, Manifold, Se3, So3, Vector, assert_close};
use proptest::prelude::*;

type Rotation = So3<f64>;

const EPS: f64 = f64::EPSILON;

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

fn check_continuity<G: LieAlgebra<D, Scalar = f64>, const D: usize>(spline: &CubicSpline<G, D>) {
    let step = spline.step();
    for k in 1..spline.knots().segment_count() {
        let knot = spline.start() + step * k as f64;
        // Check both a short interval and the two sides within a few ulps
        // of the knot. Each derivative adds an inverse power of the spacing.
        let roundoff = EPS * (1.0 + knot.abs());
        for dt in [1e-9, 8.0 * roundoff] {
            let (left, right) = (spline.sample(knot - dt), spline.sample(knot + dt));
            // In segment units each increment has norm ≤ 2. Include three
            // transports for velocity, then the bracket terms for acceleration.
            let tolerance = (dt + 16.0 * roundoff) / step;
            let gap = left.pose().boxminus(&right.pose()).norm();
            assert_close!(gap, 0.0, 16.0 * tolerance);
            assert_close!(left.velocity(), right.velocity(), 32.0 * tolerance / step);
            assert_close!(
                left.acceleration(),
                right.acceleration(),
                96.0 * tolerance / step.powi(2)
            );
        }
    }
}

fn check_velocity<G: LieAlgebra<D, Scalar = f64>, const D: usize>(
    spline: &CubicSpline<G, D>,
    t: f64,
) {
    // Balance O(δ²) and O(ε/δ) in segment units. The pose difference
    // composes two three-factor products and cancels their translations.
    let h = EPS.cbrt() * spline.step();
    let numeric = central_difference(|Vector([dt])| spline.evaluate(t + dt), h);
    let scale = 1.0 + spline.evaluate(t).log().norm();
    assert_close!(spline.sample(t).velocity(), numeric.column(0), 128.0 * EPS / h * scale);
}

fn check_acceleration<G: LieAlgebra<D, Scalar = f64>, const D: usize>(
    spline: &CubicSpline<G, D>,
    t: f64,
) {
    difference::check_acceleration(
        spline.knots(),
        t,
        |s| spline.sample(s).velocity(),
        spline.sample(t).acceleration(),
    );
}

fn check_jacobians<G: LieJacobian<D, Scalar = f64>, const D: usize>(
    spline: &CubicSpline<G, D>,
    t: f64,
) {
    let linear = spline.linearize(t);
    // A group difference after three products, with the same increments.
    assert_close!(linear.pose().boxminus(&spline.evaluate(t)).norm(), 0.0, 32.0 * EPS);
    // At h = ε^(1/3) the O(h²) and O(ε/h) errors balance. Include
    // recomputing the two adjacent increments and cancelling the base pose.
    let h = EPS.cbrt();
    let tolerance = 128.0 * EPS / h * (1.0 + linear.pose().log().norm());
    for (k, jacobian) in linear.pose_jacobians().iter().enumerate() {
        let index = linear.first() + k;
        let original = spline.points()[index];
        let numeric = central_difference(
            |delta| {
                let mut moved = spline.clone();
                moved.set_point(index, original.boxplus(delta));
                moved.evaluate(t).boxminus(&linear.pose())
            },
            h,
        );
        assert_close!(*jacobian, numeric, tolerance, "control {k}");
    }
}

proptest! {
    #[test]
    fn so3_is_twice_continuously_differentiable_at_knots(spline in rotations()) {
        check_continuity(&spline);
    }

    #[test]
    fn se3_is_twice_continuously_differentiable_at_knots(spline in poses()) {
        check_continuity(&spline);
    }

    #[test]
    fn so3_velocity_matches_central_differences((spline, t) in at_time(rotations(), 1e-3)) {
        check_velocity(&spline, t);
    }

    #[test]
    fn se3_velocity_matches_central_differences((spline, t) in at_time(poses(), 1e-3)) {
        check_velocity(&spline, t);
    }

    #[test]
    fn so3_acceleration_matches_central_differences((spline, t) in at_time(rotations(), 1e-3)) {
        check_acceleration(&spline, t);
    }

    #[test]
    fn se3_acceleration_matches_central_differences((spline, t) in at_time(poses(), 1e-3)) {
        check_acceleration(&spline, t);
    }

    #[test]
    fn so3_control_jacobians_match_central_differences((spline, t) in at_time(rotations(), 0.0)) {
        check_jacobians(&spline, t);
    }

    #[test]
    fn se3_control_jacobians_match_central_differences((spline, t) in at_time(poses(), 0.0)) {
        check_jacobians(&spline, t);
    }

    #[test]
    fn evaluate_agrees_with_sample((spline, t) in at_time(rotations(), 0.0)) {
        // The paths compose the same three rotations before the group difference.
        let gap = spline.evaluate(t).boxminus(&spline.sample(t).pose()).norm();
        assert_close!(gap, 0.0, 32.0 * EPS);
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
        // Narrowing t and the origin perturbs u by O(ε (|t| + |t₀|)/Δt).
        // The velocity also differentiates the weights and transports each term.
        let scale = 1.0 + (t.abs() + spline.start().abs()) / spline.step();
        let tolerance = 16.0 * f64::from(f32::EPSILON) * scale;
        assert_close!(wide.pose().boxminus(&widened).norm(), 0.0, tolerance);
        let velocity = Vector(narrow.velocity().0.map(f64::from));
        assert_close!(wide.velocity(), velocity, 4.0 * tolerance / spline.step());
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
    check_jacobians(&spline, 0.22655406207463344);
}

#[test]
fn constant_spline_stands_still() {
    let pose = Rotation::exp(Vector([0.3, -1.2, 0.7]));
    let spline = CubicSpline::new(Knots::new(1.0, 0.25, 6), vec![pose; 6]);
    for t in [1.0, 1.1, 1.5, 1.75] {
        let sample = spline.sample(t);
        // All three increments vanish. Only the relative quaternion product rounds.
        assert_close!(sample.pose().boxminus(&pose).norm(), 0.0, 4.0 * EPS);
        assert_close!(sample.velocity().norm(), 0.0, 4.0 * EPS);
        assert_close!(sample.acceleration().norm(), 0.0, 4.0 * EPS);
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
    // Adjacent rotations differ by ≤ 0.2 rad every 0.5 s.
    let dt = 1e-12;
    let gap = spline.evaluate(2.5).boxminus(&spline.evaluate(2.5 - dt)).norm();
    assert_close!(gap, 0.0, 0.4 * dt + 32.0 * EPS);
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
