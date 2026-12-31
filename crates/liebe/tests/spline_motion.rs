//! Control-point Jacobians of body velocity and acceleration, on `SO(3)` and `SE(3)`.

use liebe::numeric::central_difference;
use liebe::spline::Segment;
use liebe::{LieAlgebra, LieGroup, LieJacobian, Manifold, Se3, So3, Vector, assert_close};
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

/// Compare each control block with central differences under `Tₖ ↦ Tₖ·exp(δ)`.
fn check_motion_jacobians<G, const DOF: usize>(points: [G; 4], u: f64, step: f64)
where
    G: LieAlgebra<DOF, Scalar = f64> + LieJacobian<DOF>,
{
    // At h = ε^(1/3), h² and ε/h balance. The walk starts within 2
    // units per coordinate and has three unit steps. Each time derivative
    // contributes 1/Δt, and acceleration adds three Lie brackets.
    let h = f64::EPSILON.cbrt();
    let tolerance = 128.0 * f64::EPSILON / h * 5.0 / step;
    let linear = Segment::from_points(points).linearize_motion(u, step);
    for k in 0..4 {
        let moved = |delta: Vector<f64, DOF>| {
            let mut moved = points;
            moved[k] = moved[k].boxplus(delta);
            Segment::from_points(moved).sample(u, step)
        };
        let velocity = central_difference(|delta| moved(delta).velocity(), h);
        let acceleration = central_difference(|delta| moved(delta).acceleration(), h);
        assert_close!(linear.velocity_jacobians()[k], velocity, tolerance, "control {k}");
        assert_close!(
            linear.acceleration_jacobians()[k],
            acceleration,
            4.0 * tolerance / step,
            "control {k}"
        );
    }
}

proptest! {
    #[test]
    fn so3_motion_jacobians_match_central_differences(
        points in points::<So3<f64>, 3>(1.0), u in 0.0..=1.0, step in 0.2..2.0,
    ) {
        check_motion_jacobians(points, u, step);
    }

    #[test]
    fn se3_motion_jacobians_match_central_differences(
        points in points::<Se3<f64>, 6>(1.0), u in 0.0..=1.0, step in 0.2..2.0,
    ) {
        check_motion_jacobians(points, u, step);
    }

    #[test]
    fn segment_sample_agrees_with_motion_linearization(
        points in points::<Se3<f64>, 6>(1.0), u in 0.0..=1.0, step in 0.2..2.0,
    ) {
        let segment = Segment::from_points(points);
        let (sample, linear) = (segment.sample(u, step), segment.linearize_motion(u, step));
        // Both paths use the same three transports. Acceleration additionally
        // rounds the bracket and scales twice by the inverse spacing.
        let tolerance = 8.0 * f64::EPSILON / step;
        let reference = linear.sample();
        let velocity = (sample.velocity() - reference.velocity()).norm();
        let acceleration = (sample.acceleration() - reference.acceleration()).norm();
        assert_close!(velocity, 0.0, tolerance);
        assert_close!(acceleration, 0.0, 2.0 * tolerance / step);
        let gap = segment.evaluate(u).boxminus(&reference.pose()).norm();
        assert_close!(gap, 0.0, 32.0 * f64::EPSILON);
    }
}
