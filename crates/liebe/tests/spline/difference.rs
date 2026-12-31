//! Time derivatives for both the cumulative and split spline tests.

use liebe::numeric::central_difference;
use liebe::spline::Knots;
use liebe::{Vector, assert_close};

/// Compare acceleration with a second-order finite difference of velocity.
pub(super) fn check_acceleration<const D: usize>(
    knots: Knots<f64>,
    t: f64,
    velocity: impl Fn(f64) -> Vector<f64, D>,
    actual: Vector<f64, D>,
) {
    // Work in segment units. At δ = ε^(1/3) the two errors δ² and ε/δ balance.
    let delta = f64::EPSILON.cbrt();
    let h = delta * knots.step();
    let reference = if knots.locate(t - h).segment() == knots.locate(t + h).segment() {
        central_difference(|Vector([dt])| velocity(t + dt), h).column(0)
    } else {
        // Jerk can jump at a knot, making a straddling stencil only first-order.
        // Use the quadratic through three samples in the same segment as t.
        let d = if knots.locate(t).u() < 0.5 { h } else { -h };
        let v = velocity(t);
        ((velocity(t + d) - v) * 4.0 - (velocity(t + 2.0 * d) - v)) * (0.5 / d)
    };
    // The split controls have norm below 9, the cumulative increments below 2.
    // Allow for the four weights, three transports and differencing the sum.
    // Each time derivative contributes a factor of 1/Δt.
    let tolerance = 128.0 * f64::EPSILON / delta * 9.0 / knots.step().powi(2);
    assert_close!((actual - reference).norm(), 0.0, tolerance, "t = {t}");
}
