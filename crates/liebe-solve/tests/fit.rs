//! Spline fitting end to end: an SE(3) helix from three asynchronous sensors
//! with outliers, attitude from a gyroscope and sparse poses, a scale-drifting
//! Sim(3) trajectory, and the inertial split spline.

mod common;

use std::time::Instant;

use common::Rng;
use liebe::numeric::central_difference;
use liebe::spline::Knots;
use liebe::{LieGroup, Manifold, Matrix, Se3, Sim3, So3, Vec3, Vector};
use liebe_solve::fit::{SplineFitter, SplitSe3Fitter};
use liebe_solve::{LevenbergMarquardt, LmOptions, Loss, SparseLdlt};

/// A helix with a nodding attitude: `p = (r cos ωt, r sin ωt, ct)`,
/// `R = R_z(ωt) R_x(0.3 sin 2t)`.
fn helix(t: f64) -> Se3<f64> {
    let w = 0.8;
    let rotation =
        So3::exp(Vector([0.0, 0.0, w * t])) * So3::exp(Vector([0.3 * (2.0 * t).sin(), 0.0, 0.0]));
    let position = Vec3::new(2.0 * (w * t).cos(), 2.0 * (w * t).sin(), 0.5 * t);
    Se3::new(rotation, position)
}

/// Body velocity of `trajectory` at `t` by central differences.
fn body_velocity<G: LieGroup<DOF, Scalar = f64>, const DOF: usize>(
    trajectory: impl Fn(f64) -> G,
    t: f64,
) -> Vector<f64, DOF> {
    central_difference(|Vector([dt])| trajectory(t + dt), 1e-5).column(0)
}

/// `n + 1` instants evenly covering `[0, duration]`.
fn instants(rate: f64, duration: f64) -> impl Iterator<Item = f64> {
    let n = (rate * duration).round() as usize;
    (0..=n).map(move |i| duration * i as f64 / n as f64)
}

/// RMS of `error(t)` over a dense grid.
fn rms(duration: f64, error: impl Fn(f64) -> f64) -> f64 {
    let grid: Vec<f64> = instants(200.0, duration).collect();
    (grid.iter().map(|&t| error(t).powi(2)).sum::<f64>() / grid.len() as f64).sqrt()
}

/// `σ⁻¹ I`.
fn whitening<const N: usize>(sigma: f64) -> Matrix<f64, N, N> {
    Matrix::identity() * (1.0 / sigma)
}

#[test]
fn smoothness_uses_local_midpoints_in_each_segment_at_large_times() {
    let knots = Knots::new(2.0_f64.powi(53), 2.0, 5);
    let mut coupled = SplineFitter::<Se3<f64>, 6>::new(knots);
    let mut split = SplitSe3Fitter::new(knots);
    // The poses initialize x = [0, 0, 0, 1, 1] without contributing to the cost.
    for (t, x) in [(knots.start(), 0.0), (knots.center(2), 0.0), (knots.end(), 1.0)] {
        let pose = Se3::from_translation(Vec3::new(x, 0.0, 0.0));
        coupled.add_pose(t, pose, Matrix::zeros(), Loss::Squared);
        split.add_pose(t, pose, Matrix::zeros(), Loss::Squared);
    }
    coupled.initialize_from_poses();
    split.initialize_from_poses();
    coupled.add_smoothness(4.0, 2);
    split.add_smoothness(4.0, 2);
    // x'' = u/4 then (1 − 2u)/4. With u = 1/4, 3/4, ½ Σ 4 x''² = 9/64.
    assert_eq!(coupled.problem_mut().cost(), 9.0 / 64.0);
    assert_eq!(split.problem_mut().cost(), 9.0 / 64.0);
}

/// Position and attitude RMS of the SE(3) helix fitted from two pose sensors
/// (10 Hz and 15 Hz) and a 30 Hz gyroscope, all with noise `σ`. With `outliers`,
/// one in ten readings of the 15 Hz sensor is off by `50σ`.
fn fit_helix(outliers: bool, loss: Loss<f64>) -> (f64, f64) {
    let (duration, sigma) = (4.0, 0.01);
    let mut rng = Rng::new(7);
    let mut fitter = SplineFitter::<Se3<f64>, 6>::new(Knots::covering(0.0, duration, 0.1));

    for t in instants(10.0, duration) {
        let noisy = helix(t).boxplus(rng.gaussian::<6>(sigma));
        fitter.add_pose(t, noisy, whitening(sigma), loss);
    }
    for (i, t) in instants(15.0, duration).enumerate() {
        let wild = outliers && i % 10 == 3;
        let error = rng.gaussian::<6>(if wild { 50.0 * sigma } else { sigma });
        fitter.add_pose(t, helix(t).boxplus(error), whitening(sigma), loss);
    }
    // The gyroscope reads the angular rows of the body velocity.
    let angular = Matrix::<f64, 3, 6>::from_fn(|r, c| f64::from(u8::from(c == r + 3)) / sigma);
    for t in instants(30.0, duration) {
        let omega = body_velocity(helix, t).segment::<3>(3) + rng.gaussian::<3>(sigma);
        fitter.add_velocity(t, angular, omega * (1.0 / sigma), Loss::Squared);
    }
    fitter.add_smoothness(1e-4, 4);

    let (spline, summary) = fitter.solve(&mut LevenbergMarquardt::default());
    assert!(summary.converged(), "{summary:?}");
    let position =
        rms(duration, |t| (spline.evaluate(t).translation() - helix(t).translation()).norm());
    let attitude =
        rms(duration, |t| spline.evaluate(t).rotation().boxminus(&helix(t).rotation()).norm());
    (position, attitude)
}

#[test]
fn se3_helix_from_three_asynchronous_sensors_with_outliers() {
    let sigma = 0.01;
    let clean = fit_helix(false, Loss::Squared);
    let robust = fit_helix(true, Loss::Huber(2.0));
    let naive = fit_helix(true, Loss::Squared);
    for (name, (position, attitude)) in [("clean", clean), ("Huber", robust), ("squared", naive)] {
        println!("helix {name:>7}: position rms {position:.2e} m, attitude rms {attitude:.2e} rad");
    }

    // A single pose reading is off by about σ√3 in position and in attitude;
    // fusing all three sensors must do clearly better.
    let reading = sigma * 3f64.sqrt();
    assert!(clean.0 < 0.8 * reading && clean.1 < 0.5 * reading, "clean {clean:?}");
    // Huber with 10% wild readings stays at the outlier-free noise floor ...
    assert!(robust.0 < 1.2 * clean.0 && robust.1 < 1.2 * clean.1, "Huber {robust:?}");
    // ... while plain least squares is dragged off by them.
    assert!(naive.0 > 3.0 * clean.0, "squared {naive:?}");
}

#[test]
fn attitude_from_a_gyroscope_and_sparse_poses() {
    let (duration, sigma_gyro, sigma_pose) = (5.0, 0.01, 0.005);
    let truth = |t: f64| So3::exp(Vector([0.6 * t.sin(), 0.4 * (1.3 * t).cos(), 1.1 * t]));
    let mut rng = Rng::new(11);
    let mut fitter = SplineFitter::<So3<f64>, 3>::new(Knots::covering(0.0, duration, 0.1));
    for t in instants(1.0, duration) {
        let noisy = truth(t).boxplus(rng.gaussian::<3>(sigma_pose));
        fitter.add_pose(t, noisy, whitening(sigma_pose), Loss::Squared);
    }
    for t in instants(100.0, duration) {
        let omega = body_velocity(truth, t) + rng.gaussian::<3>(sigma_gyro);
        fitter.add_velocity(t, whitening(sigma_gyro), omega * (1.0 / sigma_gyro), Loss::Squared);
    }

    let (spline, summary) = fitter.solve(&mut LevenbergMarquardt::default());
    assert!(summary.converged(), "{summary:?}");
    let attitude = rms(duration, |t| spline.evaluate(t).boxminus(&truth(t)).norm());
    // Only six poses: between them the attitude is the integrated gyroscope.
    println!("gyro + 1 Hz poses: attitude rms {attitude:.2e} rad, {summary:?}");
    assert!(attitude < sigma_pose, "attitude rms {attitude}");
}

#[test]
fn sim3_trajectory_with_drifting_scale() {
    let (duration, sigma) = (3.0, 0.01);
    let truth = |t: f64| {
        Sim3::exp(Vector([0.8 * t, 0.3 * t.sin(), 0.1 * t, 0.2 * t, -0.5 * t, 0.3 * t, 0.25 * t]))
    };
    let mut rng = Rng::new(5);
    let mut fitter = SplineFitter::<Sim3<f64>, 7>::new(Knots::covering(0.0, duration, 0.2));
    for t in instants(20.0, duration) {
        let noisy = truth(t).boxplus(rng.gaussian::<7>(sigma));
        fitter.add_pose(t, noisy, whitening(sigma), Loss::Squared);
    }

    let (spline, summary) = fitter.solve(&mut LevenbergMarquardt::default());
    assert!(summary.converged(), "{summary:?}");
    let scale = rms(duration, |t| (spline.evaluate(t).scale() / truth(t).scale()).ln());
    let pose = rms(duration, |t| spline.evaluate(t).boxminus(&truth(t)).norm());
    println!("sim3: log-scale rms {scale:.2e}, pose rms {pose:.2e}, {summary:?}");
    // The scale grows by e^0.75 ≈ 2.1× over the run; a single reading is off
    // by σ in log-scale and by σ√7 overall.
    assert!(scale < 0.6 * sigma, "log-scale rms {scale}");
    assert!(pose < 0.6 * sigma * 7f64.sqrt(), "pose rms {pose}");
}

#[test]
fn split_helix_from_poses_gyroscope_and_accelerometer() {
    let (duration, sigma) = (4.0, 0.01);
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let mut rng = Rng::new(3);
    let mut fitter = SplitSe3Fitter::new(Knots::covering(0.0, duration, 0.1));

    for (i, t) in instants(10.0, duration).enumerate() {
        let error = if i % 10 == 5 { rng.gaussian::<6>(0.5) } else { rng.gaussian::<6>(sigma) };
        fitter.add_pose(t, helix(t).boxplus(error), whitening(sigma), Loss::Huber(2.0));
    }
    for t in instants(30.0, duration) {
        // Acceleration needs a second derivative. In this three-point stencil
        // h ≈ ε^(1/4) balances O(h²) truncation with O(ε/h²) cancellation.
        let h = 1e-4;
        let p = |t: f64| helix(t).translation();
        let acceleration = (p(t + h) - p(t) * 2.0 + p(t - h)) * (1.0 / (h * h));
        let force = helix(t).rotation().inverse() * (acceleration - gravity);
        let omega = body_velocity(helix, t).segment::<3>(3);
        let gyro = omega + rng.gaussian::<3>(sigma);
        let accel = force + rng.gaussian::<3>(10.0 * sigma);
        fitter.add_gyroscope(t, gyro, whitening(sigma), Loss::Squared);
        fitter.add_accelerometer(t, accel, gravity, whitening(10.0 * sigma), Loss::Squared);
    }
    fitter.add_smoothness(1e-4, 4);

    let (spline, summary) = fitter.solve(&mut LevenbergMarquardt::default());
    assert!(summary.converged(), "{summary:?}");
    let position =
        rms(duration, |t| (spline.evaluate(t).translation() - helix(t).translation()).norm());
    let attitude =
        rms(duration, |t| spline.evaluate(t).rotation().boxminus(&helix(t).rotation()).norm());
    println!(
        "split helix: position rms {position:.2e} m, attitude rms {attitude:.2e} rad, {summary:?}"
    );
    assert!(position < sigma, "position rms {position}");
    assert!(attitude < sigma, "attitude rms {attitude}");
}

#[test]
fn sparse_and_dense_solvers_fit_the_same_spline() {
    let duration = 3.0;
    let mut fitters =
        [0, 1].map(|_| SplineFitter::<Se3<f64>, 6>::new(Knots::covering(0.0, duration, 0.1)));
    let mut rng = Rng::new(9);
    for t in instants(20.0, duration) {
        let noisy = helix(t).boxplus(rng.gaussian::<6>(0.01));
        for fitter in &mut fitters {
            fitter.add_pose(t, noisy, whitening(0.01), Loss::Squared);
        }
    }
    let [dense, sparse] = fitters;
    let (dense, _) = dense.solve(&mut LevenbergMarquardt::default());
    let (sparse, _) =
        sparse.solve(&mut LevenbergMarquardt::with_solver(LmOptions::default(), SparseLdlt::new()));
    for (a, b) in dense.points().iter().zip(sparse.points()) {
        assert!(a.boxminus(b).norm() < 1e-8);
    }
}

/// Solver scaling on long splines; run with
/// `cargo test --release -p liebe-solve --test fit -- --ignored --nocapture`.
#[test]
#[ignore = "timing report"]
fn long_spline_solver_timing() {
    for duration in [10.0, 30.0, 60.0] {
        let build = || {
            let mut rng = Rng::new(1);
            let mut fitter = SplineFitter::<Se3<f64>, 6>::new(Knots::covering(0.0, duration, 0.1));
            for t in instants(20.0, duration) {
                fitter.add_pose(
                    t,
                    helix(t).boxplus(rng.gaussian::<6>(0.01)),
                    whitening(0.01),
                    Loss::Squared,
                );
            }
            fitter.add_smoothness(1e-4, 2);
            fitter
        };
        let sparse_start = Instant::now();
        let (_, summary) = build()
            .solve(&mut LevenbergMarquardt::with_solver(LmOptions::default(), SparseLdlt::new()));
        let sparse = sparse_start.elapsed().as_secs_f64() / summary.iterations() as f64;
        let dense = (duration <= 30.0).then(|| {
            let start = Instant::now();
            let (_, summary) = build().solve(&mut LevenbergMarquardt::default());
            start.elapsed().as_secs_f64() / summary.iterations() as f64
        });
        let unknowns = 6 * Knots::covering(0.0, duration, 0.1).point_count();
        println!(
            "{duration:>4} s ({unknowns} unknowns): sparse {:.2} ms/iter, dense {}",
            sparse * 1e3,
            dense.map_or("skipped".into(), |d| format!("{:.2} ms/iter", d * 1e3)),
        );
    }
}
