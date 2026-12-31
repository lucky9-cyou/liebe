//! A continuous-time rotation trajectory: a cumulative cubic B-spline on `SO(3)`, sampled
//! at the asynchronous timestamps of three sensors running at different rates.
//!
//! Run with `cargo run -p liebe --example spline`.
//!
//! The spline is built directly from control points; fitting one to measurements is an
//! optimization problem and belongs to `liebe_solve::fit`.

use liebe::spline::{Knots, So3Spline};
use liebe::{LieGroup, Manifold, So3, Vec3};

/// Control points every 0.1 s of a tumbling motion: a steady spin about z plus a wobble.
fn control_points(step: f64, count: usize) -> Vec<So3<f64>> {
    (0..count)
        .map(|k| {
            let t = k as f64 * step;
            let spin = So3::exp(Vec3::new(0.0, 0.0, 2.0 * t));
            let wobble = So3::exp(Vec3::new(0.3 * (3.0 * t).sin(), 0.0, 0.0));
            spin * wobble
        })
        .collect()
}

fn main() {
    let step = 0.1;
    let knots = Knots::new(0.0, step, 24);
    let spline = So3Spline::new(knots, control_points(step, knots.point_count()));
    println!(
        "So3 spline: {} control points, Δt = {step} s, valid on [{:.2}, {:.2}] s",
        spline.points().len(),
        spline.start(),
        spline.end()
    );

    // Three sensors at 10, 30 and 60 Hz with their own phase offsets.
    let mut stamps: Vec<(&str, f64)> =
        [("cam 10 Hz", 10.0, 0.013), ("imu 60 Hz", 60.0, 0.0), ("lidar 30 Hz", 30.0, 0.021)]
            .into_iter()
            .flat_map(|(name, rate, phase)| {
                (0..).map(move |k| (name, phase + k as f64 / rate)).take_while(|&(_, t)| t < 0.6)
            })
            .collect();
    stamps.sort_by(|a, b| a.1.total_cmp(&b.1));

    println!(
        "\n  {:<12} {:>7}  {:>9}  {:>12}  {:>12}",
        "sensor", "t [s]", "angle", "‖ω_b‖ rad/s", "‖α_b‖ rad/s²"
    );
    for (sensor, t) in stamps.iter().filter(|(_, t)| (0.3..0.45).contains(t)) {
        let sample = spline.sample(*t);
        println!(
            "  {sensor:<12} {t:>7.4}  {:>9.4}  {:>12.4}  {:>12.4}",
            sample.pose().angle(),
            sample.velocity().norm(),
            sample.acceleration().norm()
        );
    }
    println!("  … {} timestamps in total across the three sensors", stamps.len());

    // C² at a knot: the differences across it shrink with the gap, so nothing jumps.
    let knot = spline.start() + 5.0 * step;
    println!("\nacross the knot at t = {knot:.2} s");
    println!(
        "  {:>8}  {:>10}  {:>10}  {:>12}",
        "gap [s]", "Δ pose", "Δ velocity", "Δ acceleration"
    );
    for gap in [1e-4, 1e-6, 1e-8] {
        let (left, right) = (spline.sample(knot - gap / 2.0), spline.sample(knot + gap / 2.0));
        println!(
            "  {gap:>8.0e}  {:>10.1e}  {:>10.1e}  {:>12.1e}",
            right.pose().boxminus(&left.pose()).norm(),
            (right.velocity() - left.velocity()).norm(),
            (right.acceleration() - left.acceleration()).norm()
        );
    }

    // The control-point Jacobians drive fitting: each sample touches four control points.
    let linearization = spline.linearize(0.37);
    println!(
        "\nlinearize(0.37) depends on control points {}..={}; ‖∂T/∂δ₀‖ = {:.4}",
        linearization.first(),
        linearization.first() + 3,
        linearization.pose_jacobians()[0].max_abs()
    );
}
