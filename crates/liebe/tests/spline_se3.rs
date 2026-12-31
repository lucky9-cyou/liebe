//! Cumulative cubic B-splines on `SE(3)`: the coupled screw interpolant.

use liebe::spline::CubicSpline;
use liebe_core::{LieGroup, Manifold, Matrix, Se3, Vector};
use proptest::prelude::*;

type Pose = Se3<f64>;
type Spline = CubicSpline<Pose, 6>;

/// `‖a − b‖∞` for vectors.
fn gap<const N: usize>(a: Vector<f64, N>, b: Vector<f64, N>) -> f64 {
    (0..N).map(|i| (a[i] - b[i]).abs()).fold(0.0, nan_max)
}

/// `‖log(b⁻¹ a)‖`.
fn distance(a: &Pose, b: &Pose) -> f64 {
    a.boxminus(b).norm()
}

/// A twist with rotation below a radian and translation below `reach`.
fn step(reach: f64) -> impl Strategy<Value = Vector<f64, 6>> {
    (proptest::array::uniform3(-reach..=reach), proptest::array::uniform3(-0.5..=0.5f64))
        .prop_map(|(v, omega)| Vector([v[0], v[1], v[2], omega[0], omega[1], omega[2]]))
}

/// A random walk of `4..10` poses.
fn control_points() -> impl Strategy<Value = Vec<Pose>> {
    (step(5.0), proptest::collection::vec(step(1.0), 3..9)).prop_map(|(origin, steps)| {
        let first = Pose::exp(origin);
        core::iter::once(first)
            .chain(steps.into_iter().scan(first, |pose, step| {
                *pose = *pose * Pose::exp(step);
                Some(*pose)
            }))
            .collect()
    })
}

fn spline() -> impl Strategy<Value = Spline> {
    (-5.0..5.0, 0.5..2.0, control_points())
        .prop_map(|(start, step, points)| Spline::new(start, step, points))
}

fn spline_and_time(margin: f64) -> impl Strategy<Value = (Spline, f64)> {
    (spline(), 0.0..=1.0).prop_map(move |(spline, s)| {
        let (a, b) = (spline.start() + margin, spline.end() - margin);
        (spline, a + s * (b - a))
    })
}

proptest! {
    #[test]
    fn trajectory_is_twice_continuously_differentiable_at_knots(spline in spline()) {
        let eps = 1e-9;
        for k in 1..spline.points().len() - 3 {
            let knot = spline.start() + spline.step() * k as f64;
            let (left, right) = (spline.sample(knot - eps), spline.sample(knot + eps));
            prop_assert!(distance(&left.pose, &right.pose) < 1e-7);
            prop_assert!(gap(left.velocity, right.velocity) < 1e-6);
            prop_assert!(gap(left.acceleration, right.acceleration) < 1e-5);
        }
    }

    #[test]
    fn velocity_matches_central_differences((spline, t) in spline_and_time(1e-3)) {
        let h = 1e-6;
        let numeric = spline.evaluate(t + h).boxminus(&spline.evaluate(t - h)) * (0.5 / h);
        prop_assert!(gap(spline.sample(t).velocity, numeric) < 1e-5);
    }

    #[test]
    fn acceleration_matches_central_differences((spline, t) in spline_and_time(1e-3)) {
        let h = 1e-5;
        let numeric = (spline.sample(t + h).velocity - spline.sample(t - h).velocity) * (0.5 / h);
        prop_assert!(gap(spline.sample(t).acceleration, numeric) < 1e-4);
    }

    #[test]
    fn control_point_jacobians_match_central_differences((spline, t) in spline_and_time(0.0)) {
        let h = 1e-6;
        let linear = spline.linearize(t);
        for (k, jacobian) in linear.jacobians.iter().enumerate() {
            let index = linear.first + k;
            let original = spline.points()[index];
            let moved = |delta: Vector<f64, 6>| {
                let mut moved = spline.clone();
                moved.set_point(index, original.boxplus(delta));
                moved.evaluate(t).boxminus(&linear.pose)
            };
            let numeric = Matrix::<f64, 6, 6>::from_fn(|row, column| {
                let delta = Vector::unit(column) * h;
                (moved(delta) - moved(-delta))[row] * (0.5 / h)
            });
            prop_assert!((*jacobian - numeric).max_abs() < 1e-5, "k = {k}");
        }
    }
}

/// `max(m, x)` that keeps NaN: `f64::max` ignores it, which would let a NaN error pass a check.
fn nan_max(m: f64, x: f64) -> f64 {
    if x.is_nan() || x > m { x } else { m }
}
