//! Move a telescoping arm while retracting its inner slide.
//!
//! Run with `cargo run -p liebe --example differential_ik`.

use liebe::kinematics::differential::{DifferentialError, DifferentialIk};
use liebe::kinematics::{Chain, Screw, task};
use liebe::{Se3, Vec3, Vector};

fn main() -> Result<(), DifferentialError> {
    // Both slides extend along x, so the tip speed is the sum of their rates.
    let x = Vec3::unit(0);
    let slide = Screw::prismatic(x);
    let arm = Chain::new([slide, slide], Se3::IDENTITY);
    let q = Vector([0.1_f64, 0.3]);
    let dt = 0.1;
    let step = DifferentialIk::new(&arm, &q, dt)
        .velocity_limits(Vector([-0.3; 2]), Vector([0.3; 2]))
        .damping(0.0);

    // At unit gain the 0.2 m gap asks for 0.2 m/s. The preferred posture
    // would transfer the whole extension to the outer slide and hold the tip still.
    let target = x * 0.6;
    let reach = step.at_tip(|pose| task::position(pose, target));
    let posture = step.linearize(&Vector([0.4, 0.0]));

    // One QP trades off the two tasks. In a hierarchy the second QP must
    // preserve the tip velocity achieved by the first, even at a speed limit.
    let (weighted, _) = step.solve(&[reach.objective(), posture.objective()])?;
    let (priority, report) =
        step.solve_hierarchy(&[&[reach.objective()], &[posture.objective()]])?;
    let tip_speed = |Vector([outer, inner])| outer + inner;
    println!("Slide and tip speeds (m/s)    outer    inner      tip");
    for (name, rate) in [("Equal weights", weighted), ("Tip first", priority)] {
        let Vector([outer, inner]) = rate;
        println!("{name:<27} {outer:>7.3}  {inner:>7.3}  {:>7.3}", tip_speed(rate));
    }

    let Vector([gap, _]) = report.task_residuals();
    let next = arm.forward(&(q + priority * dt));
    let remaining = (next.translation() - target).norm();
    println!("Tip gap with strict priority = {gap:.3} m before the step, {remaining:.3} m after");
    assert_eq!(report.active_count(), 1);
    assert!(tip_speed(weighted) < tip_speed(priority));
    // Allow for rounding in the two-variable QP and the sum of slide rates.
    assert!((tip_speed(priority) - 0.2).abs() < 16.0 * f64::EPSILON);
    Ok(())
}
