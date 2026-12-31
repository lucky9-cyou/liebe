//! Estimate the speed of a lift from a 100 Hz IMU and one position fix per second.
//!
//! Run with `cargo run -p liebe --example inekf`.

use liebe::estimation::{FilterError, InEkf};
use liebe::{Mat3, Matrix, Se23, So3, Vec3};

fn main() -> Result<(), FilterError> {
    // The lift rises at 1 m/s, but our initial estimate is 0.8 m/s.
    let up = Vec3::<f64>::unit(2);
    let gravity = up * -9.81;
    let velocity = up * 1.0;
    let initial = Se23::new(So3::IDENTITY, up * 0.8, Vec3::zeros());

    // The prior uses [δv, δp, δθ] in world coordinates. Each component
    // starts with standard deviation 0.1 in its own units (m/s, m, rad).
    let prior = Matrix::identity() * 0.1_f64.powi(2);
    let mut filter = InEkf::try_new(initial, prior, gravity)?;

    // Per-sample standard deviations are 0.01 m/s², 0.01 rad/s and 0.02 m.
    let imu_noise = Matrix::identity() * 0.01_f64.powi(2);
    let fix_noise = Mat3::identity() * 0.02_f64.powi(2);

    // A level IMU at constant velocity reads f = −g and ω = 0. It cannot
    // detect the speed error. Position fixes can, because p integrates v.
    let imu_hz = 100;
    let dt = 1.0 / f64::from(imu_hz);
    println!("Time (s)   Predicted (m)   Fix (m)   Corrected (m)   Speed (m/s)");
    for second in 1..=4 {
        for _ in 0..imu_hz {
            filter.predict(-gravity, Vec3::zeros(), dt, imu_noise)?;
        }
        let predicted = filter.state().position();

        // Use ideal readings so the effect of the initial speed error is visible.
        let fix = velocity * f64::from(second);
        filter.update_position(fix, fix_noise)?;
        let corrected = filter.state();
        println!(
            "{second:>8}   {:>13.3}   {:>7.3}   {:>13.3}   {:>11.3}",
            predicted.dot(&up),
            fix.dot(&up),
            corrected.position().dot(&up),
            corrected.velocity().dot(&up),
        );
        assert!((corrected.position() - fix).norm() < (predicted - fix).norm());
    }
    assert!((filter.state().velocity() - velocity).norm() < (initial.velocity() - velocity).norm());
    Ok(())
}
