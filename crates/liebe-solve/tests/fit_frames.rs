//! Optimizing a typed trajectory must use the same right perturbations as the untyped fit.

use liebe::frames::{In, Transform, frames};
use liebe::spline::Knots;
use liebe::{LieGroup, Matrix, Se3, Vec3, Vector};
use liebe_solve::fit::{SplineFitter, SplitSe3Fitter};
use liebe_solve::{LevenbergMarquardt, Loss};

frames!(World, Imu);

fn pose(t: f64) -> Se3<f64> {
    Se3::exp(Vector([t.cos(), t, t * t, 0.1 * t, 0.25 * t * t, 0.4 * t]))
}

#[test]
fn optimizing_typed_control_points_agrees_with_the_untyped_fit() {
    let knots = Knots::new(0.0, 0.25, 7);
    let mut tagged = SplineFitter::new(knots);
    let mut plain = SplineFitter::new(knots);
    for k in 0..=20 {
        let t = f64::from(k) * 0.05;
        let measured = Transform::<World, Imu>::new(pose(t));
        tagged.add_pose(t, measured, Matrix::identity(), Loss::Squared);
        plain.add_pose(t, pose(t), Matrix::identity(), Loss::Squared);
    }
    tagged.add_smoothness(1e-5, 3);
    plain.add_smoothness(1e-5, 3);
    let (actual, report) = tagged.solve(&mut LevenbergMarquardt::default());
    let (expected, reference) = plain.solve(&mut LevenbergMarquardt::default());
    assert!(report.converged() && reference.converged());
    for k in 0..knots.point_count() {
        assert_eq!(actual.points()[k].get(), &expected.points()[k]);
    }
    assert_eq!(actual.sample(0.3).velocity(), In::<Imu, _>::new(expected.sample(0.3).velocity()));
}

#[test]
fn split_fit_uses_body_measurements_and_world_gravity() {
    let knots = Knots::new(0.0, 0.25, 7);
    let mut tagged = SplitSe3Fitter::new(knots);
    let mut plain = SplitSe3Fitter::new(knots);
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    for k in 0..=20 {
        let t = f64::from(k) * 0.05;
        let measurement = Transform::<World, Imu>::new(pose(t));
        tagged.add_pose(t, measurement, Matrix::identity(), Loss::Squared);
        plain.add_pose(t, pose(t), Matrix::identity(), Loss::Squared);

        let omega = Vec3::new(0.1, 0.5 * t, 0.4);
        let force = pose(t).rotation().inverse() * (Vec3::new(-t.cos(), 0.0, 2.0) - gravity);
        tagged.add_gyroscope(t, In::<Imu, _>::new(omega), Matrix::identity(), Loss::Squared);
        plain.add_gyroscope(t, omega, Matrix::identity(), Loss::Squared);
        tagged.add_accelerometer(
            t,
            In::<Imu, _>::new(force),
            In::<World, _>::new(gravity),
            Matrix::identity(),
            Loss::Squared,
        );
        plain.add_accelerometer(t, force, gravity, Matrix::identity(), Loss::Squared);
    }
    let (actual, report) = tagged.solve(&mut LevenbergMarquardt::default());
    let (expected, reference) = plain.solve(&mut LevenbergMarquardt::default());
    assert!(report.converged() && reference.converged());
    for k in 0..knots.point_count() {
        assert_eq!(actual.attitude().points()[k].get(), &expected.attitude().points()[k]);
        assert_eq!(actual.positions()[k].get(), &expected.positions()[k]);
    }
}
