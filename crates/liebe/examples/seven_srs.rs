//! Swivel the elbow of a seven-axis arm while keeping the wrist pose fixed.
//!
//! Run with `cargo run -p liebe --example seven_srs`.

use core::f64::consts::FRAC_PI_3;

use liebe::kinematics::analytic::{SevenSrs, StructureError};
use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Se3, Vec3, Vector};

fn main() -> Result<(), StructureError> {
    // Three axes meet at each spherical joint. The two 0.4 m links point
    // straight up at home, with the tool frame centred on the wrist.
    let (y, z) = (Vec3::unit(1), Vec3::unit(2));
    let shoulder = Vec3::zeros();
    let elbow = z * 0.4;
    let wrist = z * 0.8;
    let axes = [
        Screw::revolute(z, shoulder),
        Screw::revolute(y, shoulder),
        Screw::revolute(z, shoulder),
        Screw::revolute(y, elbow),
        Screw::revolute(z, wrist),
        Screw::revolute(y, wrist),
        Screw::revolute(z, wrist),
    ];
    let limit = Vector([FRAC_PI_3; 7]);
    let arm = Chain::new(axes, Se3::from_translation(wrist)).with_limits(-limit, limit);
    let ik = SevenSrs::new(&arm)?;

    // The wrist drops 5 cm without rotating. The reach fixes the amount of
    // elbow bend, leaving a swivel ψ around the shoulder-to-wrist line.
    let target = Se3::from_translation(z * 0.75);
    let intervals = ik.feasible_psi(&target, arm.limits());
    let interval = intervals.first().expect("the bent arm can reach 0.75 m");
    let (lo, hi) = (interval.lo(), interval.hi());
    println!("Feasible swivel range = [{lo:.3}, {hi:.3}] rad");
    for psi in [lo, lo.midpoint(hi), hi] {
        let solutions = ik.solve_with_limits(&target, psi, arm.limits());
        println!("ψ = {psi:.3} rad");
        assert!(!solutions.is_empty());
        for q in solutions {
            let error = target.inverse() * arm.forward(&q);
            println!("  q (rad) = {:.3?}", q.0);
            // Seven joint transforms accumulate a few dozen rounding errors.
            assert!(error.translation().norm() < 64.0 * f64::EPSILON);
            assert!(error.rotation().angle() < 64.0 * f64::EPSILON);
        }
    }
    Ok(())
}
