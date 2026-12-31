//! Control-point Jacobians of body velocity and acceleration, on `SO(3)` and `SE(3)`.

use liebe::spline::Segment;
use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Manifold, Matrix, Se3, So3, Vector};
use proptest::prelude::*;

/// A tangent vector with entries in `[-r, r]`.
fn tangent<const DOF: usize>(r: f64) -> impl Strategy<Value = Vector<f64, DOF>> {
    proptest::array::uniform(-r..=r).prop_map(Vector)
}

/// Four control points, a random walk of steps below `reach`.
fn points<G: LieGroup<DOF, Scalar = f64> + core::fmt::Debug, const DOF: usize>(
    reach: f64,
) -> impl Strategy<Value = [G; 4]> {
    (tangent::<DOF>(2.0), proptest::array::uniform3(tangent::<DOF>(reach))).prop_map(
        |(origin, steps)| {
            let mut points = [G::exp(origin); 4];
            for k in 1..4 {
                points[k] = points[k - 1] * G::exp(steps[k - 1]);
            }
            points
        },
    )
}

/// The largest gap between the analytic velocity and acceleration Jacobians of a
/// segment and their central differences under `Tₖ ↦ Tₖ·exp(δ)`.
fn worst_motion_jacobian_error<G, const DOF: usize>(points: [G; 4], u: f64, step: f64) -> f64
where
    G: LieAlgebra<DOF, Scalar = f64> + LieJacobian<DOF>,
{
    let h = 1e-6;
    let linear = Segment::from_points(points).linearize_motion(u, step);
    let mut worst = 0.0f64;
    for k in 0..4 {
        let moved = |delta: Vector<f64, DOF>| {
            let mut moved = points;
            moved[k] = moved[k].boxplus(delta);
            Segment::from_points(moved).sample(u, step)
        };
        let numeric = |pick: fn(&liebe::spline::Sample<G, DOF>) -> Vector<f64, DOF>| {
            Matrix::<f64, DOF, DOF>::from_fn(|row, column| {
                let delta = Vector::unit(column) * h;
                (pick(&moved(delta)) - pick(&moved(-delta)))[row] * (0.5 / h)
            })
        };
        worst = worst
            .max((linear.velocity[k] - numeric(|s| s.velocity)).max_abs())
            .max((linear.acceleration[k] - numeric(|s| s.acceleration)).max_abs());
    }
    worst
}

proptest! {
    #[test]
    fn so3_motion_jacobians_match_central_differences(
        points in points::<So3<f64>, 3>(1.0), u in 0.0..=1.0, step in 0.2..2.0,
    ) {
        prop_assert!(worst_motion_jacobian_error(points, u, step) < 1e-5);
    }

    #[test]
    fn se3_motion_jacobians_match_central_differences(
        points in points::<Se3<f64>, 6>(1.0), u in 0.0..=1.0, step in 0.2..2.0,
    ) {
        prop_assert!(worst_motion_jacobian_error(points, u, step) < 1e-5);
    }

    #[test]
    fn segment_sample_agrees_with_motion_linearization(
        points in points::<Se3<f64>, 6>(1.0), u in 0.0..=1.0, step in 0.2..2.0,
    ) {
        let segment = Segment::from_points(points);
        let (sample, linear) = (segment.sample(u, step), segment.linearize_motion(u, step));
        prop_assert!((sample.velocity - linear.sample.velocity).norm() < 1e-14);
        prop_assert!((sample.acceleration - linear.sample.acceleration).norm() < 1e-13);
        prop_assert!(segment.evaluate(u).boxminus(&linear.sample.pose).norm() < 1e-14);
    }
}
