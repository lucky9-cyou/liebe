//! Independent Brown–Conrady projection, Jacobian checks and multi-view calibration.

use liebe::frames::{Transform, frames};
use liebe::{LieGroup, Manifold, Matrix, Se3, So3, Vec3, Vector};
use liebe_solve::calibration::camera::{CameraError, Pinhole, Reprojection};
use liebe_solve::check::max_jacobian_error;
use liebe_solve::{Factor, LevenbergMarquardt, LmTermination, Loss, Problem};
use proptest::prelude::*;

fn camera() -> Pinhole<f64> {
    Pinhole::try_new(684.0, 731.0, 327.0, 243.0)
        .unwrap()
        .try_with_distortion(Vec3::new(-0.18, 0.08, -0.01), Vector([0.003, -0.002]))
        .unwrap()
}

/// Component form, independent of the vector formula and parameter accessors.
fn pixel(point: Vec3<f64>) -> Vector<f64, 2> {
    let [x, y, z] = point.0;
    let (x, y) = (x / z, y / z);
    let r2 = x * x + y * y;
    let radial = 1.0 - 0.18 * r2 + 0.08 * r2.powi(2) - 0.01 * r2.powi(3);
    let u = x * radial + 0.006 * x * y - 0.002 * (r2 + 2.0 * x * x);
    let v = y * radial + 0.003 * (r2 + 2.0 * y * y) - 0.004 * x * y;
    Vector([684.0 * u + 327.0, 731.0 * v + 243.0])
}

proptest! {
    #[test]
    fn projection_matches_component_equations_at_any_scale(
        x in -1.0..1.0, y in -1.0..1.0, exponent in -1022..1024_i32
    ) {
        let point = Vec3::new(x, y, 1.0) * 2.0_f64.powi(exponent);
        let error = (camera().project(point).unwrap() - pixel(point)).norm();
        // Two evaluations of a seventh-degree polynomial at a scale of 1024 pixels.
        prop_assert!(error < 16.0 * f64::EPSILON * 1024.0, "{error:e}");
    }

    #[test]
    fn intrinsics_retraction_preserves_positive_focal_lengths_and_roundtrips(
        step in proptest::array::uniform9(-0.2..0.2_f64)
    ) {
        let delta = Vector(step);
        let moved = camera().boxplus(delta);
        prop_assert!(moved.focal_lengths().iter().all(|&f| f > 0.0));
        // The two principal point increments lose at most half an ulp each.
        prop_assert!((moved.boxminus(&camera()) - delta).norm() < 327.0 * f64::EPSILON);
    }

    #[test]
    fn every_whitened_block_matches_central_differences(
        x in -0.8..0.8, y in -0.8..0.8, z in 1.0..5.0
    ) {
        frames!(Camera, World);
        let pose = Se3::exp(Vector([0.1, -0.4, 0.3, 0.4, 0.5, -0.2]));
        let world_point = pose.inverse() * Vec3::new(x * z, y * z, z);
        let mut problem = Problem::new();
        let camera = problem.add_variable(camera());
        let camera_from_world = problem.add_variable(Transform::<Camera, World>::new(pose));
        let point = problem.add_variable(world_point);
        let factor = Reprojection::try_new(camera, camera_from_world, point, Vector([245.0, 311.0]))
            .unwrap()
            .try_with_sqrt_information(Matrix([[1.1, -0.2], [0.3, 0.8]]))
            .unwrap();
        let h = f64::EPSILON.cbrt();
        let error = max_jacobian_error(&factor, problem.values(), h);
        // O(ε/h + h²) at pixel scale, including normalization, rotation and distortion.
        prop_assert!(error < 32.0 * 1024.0 * h * h, "{error:e}");
    }
}

#[test]
fn intrinsic_tangent_orders_log_focals_center_radial_and_tangential_blocks() {
    let model = Pinhole::try_new(1.0, 1.0, 0.0, 0.0).unwrap();
    let step = Vector([0.2_f64, -0.4, 5.0, 6.0, 0.07, -0.08, 0.009, 0.01, -0.02]);
    let camera = model.boxplus(step);
    assert_eq!(camera.focal_lengths(), Vector([0.2_f64.exp(), (-0.4_f64).exp()]));
    assert_eq!(camera.principal_point(), Vector([5.0, 6.0]));
    assert_eq!(camera.radial(), Vec3::new(0.07, -0.08, 0.009));
    assert_eq!(camera.tangential(), Vector([0.01, -0.02]));
}

#[test]
fn undistorted_rays_do_not_require_a_representable_squared_radius() {
    let model = Pinhole::try_new(1.0, 1.0, 0.0, 0.0).unwrap();
    let ray = Vec3::new(f64::MAX, 0.0, 1.0);
    assert_eq!(model.project(ray).unwrap(), Vector([f64::MAX, 0.0]));
    // The derivative with respect to the first radial coefficient grows cubically.
    assert_eq!(model.linearize(ray), Err(CameraError::NonFinite));
}

#[test]
fn undistorted_projection_and_jacobians_on_axis_are_exact() {
    let camera = Pinhole::try_new(600.0, 640.0, 320.0, 240.0).unwrap();
    assert_eq!(camera.project(Vec3::new(2.0, -1.0, 4.0)).unwrap(), Vector([620.0, 80.0]));
    let projection = camera.linearize(Vec3::new(0.0, 0.0, 2.0)).unwrap();
    assert_eq!(projection.pixel(), camera.principal_point());
    assert_eq!(projection.point_jacobian(), Matrix([[300.0, 0.0, 0.0], [0.0, 320.0, 0.0]]));
    let mut intrinsics = Matrix::zeros();
    intrinsics.set_block(0, 2, &Matrix::<_, 2, 2>::identity());
    assert_eq!(projection.intrinsics_jacobian(), intrinsics);
}

#[test]
fn single_precision_residual_is_the_whitened_pixel_difference() {
    let mut problem = Problem::new();
    let model = Pinhole::try_new(500_f32, 512.0, 320.0, 240.0).unwrap();
    let camera = problem.add_variable(model);
    let pose = problem.add_variable(Se3::from_translation(Vec3::new(0.0, 0.0, 1.0)));
    let point = problem.add_variable(Vec3::new(1.0, -1.0, 1.0));
    let measured = Vector([569.0, -14.0]);
    let factor = Reprojection::try_new(camera, pose, point, measured)
        .unwrap()
        .try_with_sqrt_information(Matrix([[1.0, 0.5], [0.0, 2.0]]))
        .unwrap();
    assert_eq!(factor.residual(problem.values()), Vector([0.0, -4.0]));
    let h = f32::EPSILON.cbrt();
    let error = max_jacobian_error(&factor, problem.values(), h);
    // The differenced pixels and their derivatives have size at most 1024.
    assert!(error < 8.0 * 1024.0 * h * h, "{error:e}");
}

#[test]
fn projection_distinguishes_invalid_depth_from_overflow() {
    let camera = camera();
    for z in [0.0, -0.0, -1.0] {
        assert_eq!(camera.project(Vec3::new(0.0, 0.0, z)), Err(CameraError::NonPositiveDepth));
    }
    for point in [
        Vec3::new(0.0, 0.0, f64::INFINITY),
        Vec3::new(f64::NAN, 0.0, 1.0),
        Vec3::new(0.0, f64::MAX, 1.0),
    ] {
        assert_eq!(camera.project(point), Err(CameraError::NonFinite));
    }
    // X/Z is representable even when 1/Z and the Jacobian overflow.
    let tiny = f64::from_bits(1);
    let point = Vec3::new(tiny, -tiny, tiny);
    assert_eq!(camera.project(point), camera.project(Vec3::new(1.0, -1.0, 1.0)));
    assert_eq!(camera.linearize(point), Err(CameraError::NonFinite));
}

#[test]
fn invalid_intrinsics_and_measurements_are_rejected() {
    for focal in [0.0, -1.0, f64::from_bits(1), f64::NAN, f64::INFINITY] {
        assert_eq!(Pinhole::try_new(1.0, focal, 0.0, 0.0), Err(CameraError::InvalidFocalLength));
    }
    assert_eq!(Pinhole::try_new(1.0, 1.0, f64::NAN, 0.0), Err(CameraError::NonFinite));
    assert_eq!(
        camera().try_with_distortion(Vec3::zeros(), Vector([0.0, f64::INFINITY])),
        Err(CameraError::NonFinite)
    );
    let mut problem = Problem::new();
    let camera = problem.add_variable(camera());
    let pose = problem.add_variable(Se3::IDENTITY);
    let point = problem.add_variable(Vec3::unit(2));
    let invalid = Reprojection::try_new(camera, pose, point, Vector([0.0, f64::NAN]));
    assert_eq!(invalid.unwrap_err(), CameraError::NonFinite);
    let valid = Reprojection::try_new(camera, pose, point, Vector::zeros()).unwrap();
    let invalid = valid.try_with_sqrt_information(Matrix([[1.0, 0.0], [0.0, f64::NAN]]));
    assert_eq!(invalid.unwrap_err(), CameraError::NonFinite);
}

#[test]
fn an_overflowing_jacobian_cannot_report_convergence_at_a_finite_pixel() {
    let mut problem = Problem::new();
    let camera = problem.add_variable(camera());
    let pose = problem.add_variable(Se3::IDENTITY);
    let point = problem.add_variable(Vec3::new(0.0, 0.0, f64::MIN_POSITIVE));
    let measured = problem[camera].principal_point();
    problem.add_factor(Reprojection::try_new(camera, pose, point, measured).unwrap());
    let report = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(report.initial_cost(), 0.0);
    assert_eq!(report.termination(), LmTermination::NonFinite);
}

#[test]
fn a_landmark_behind_the_camera_cannot_satisfy_a_robust_observation() {
    let mut problem = Problem::new();
    let camera = problem.add_variable(camera());
    let pose = problem.add_variable(Se3::IDENTITY);
    let point = problem.add_variable(-Vec3::unit(2));
    let measurement = problem[camera].principal_point();
    let factor = Reprojection::try_new(camera, pose, point, measurement).unwrap();
    assert_eq!(factor.try_residual(problem.values()), Err(CameraError::NonPositiveDepth));
    problem.add_robust_factor(factor, Loss::Cauchy(1.0));
    let report = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(report.termination(), LmTermination::NonFinite);
    assert!(report.final_cost().is_nan());
}

#[test]
fn stereo_triangulation_rejects_steps_behind_the_cameras() {
    let mut problem = Problem::new();
    let camera = problem.add_variable(Pinhole::try_new(300.0, 300.0, 0.0, 0.0).unwrap());
    problem.fix(camera);
    // Disparity is proportional to 1/Z. At Z=3 the first Newton step to Z=1 lands at −3.
    let point = problem.add_variable(Vec3::<f64>::unit(2) * 3.0);
    for x in [-0.5, 0.5] {
        let pose = problem.add_variable(Se3::from_translation(Vec3::unit(0) * x));
        problem.fix(pose);
        let measured = Vector([300.0 * x, 0.0]);
        problem.add_factor(Reprojection::try_new(camera, pose, point, measured).unwrap());
    }
    let report = LevenbergMarquardt::default().solve(&mut problem);
    assert!(report.converged() && report.successful_steps() < report.iterations(), "{report:?}");
    assert!((problem[point] - Vec3::unit(2)).norm() < 1e-12);
}

#[test]
fn tilted_board_views_recover_shared_intrinsics_each_pose_and_a_free_landmark() {
    let mut problem = Problem::new();
    let intrinsics = problem.add_variable(Pinhole::try_new(645.0, 718.0, 320.0, 240.0).unwrap());
    let mut observations = Vec::new();
    for row in -2..=2 {
        for col in -3..=3 {
            let corner = Vec3::new(0.25 * f64::from(col), 0.25 * f64::from(row), 0.0);
            let id = problem.add_variable(corner);
            problem.fix(id);
            observations.push((id, corner));
        }
    }
    let landmark = Vec3::new(0.18, -0.12, 0.3);
    let point = problem.add_variable(landmark + Vec3::new(0.05, -0.03, 0.02));
    observations.push((point, landmark));

    let views = [
        (Vec3::new(-0.2, 0.3, 0.1), Vec3::new(-0.2, 0.1, 1.7)),
        (Vec3::new(0.4, -0.2, -0.3), Vec3::new(0.3, 0.1, 1.9)),
        (Vec3::new(0.1, -0.5, 0.6), Vec3::new(-0.1, -0.3, 1.6)),
        (Vec3::new(-0.5, -0.1, 0.2), Vec3::new(0.25, -0.2, 1.4)),
    ];
    let poses = views.map(|(omega, translation)| {
        let target = Se3::new(So3::exp(omega), translation);
        let start = target.boxplus(Vector([0.04, 0.06, -0.05, -0.04, 0.02, 0.07]));
        let pose = problem.add_variable(start);
        for &(id, corner) in &observations {
            let measured = pixel(target * corner);
            problem.add_factor(Reprojection::try_new(intrinsics, pose, id, measured).unwrap());
        }
        (pose, target)
    });
    let report = LevenbergMarquardt::default().solve(&mut problem);
    assert!(report.converged(), "{report:?}");
    // 144 exact observations. RMS pixel error < 1e−10, allowing a larger
    // uncertainty in recovered parameters from conditioning of the joint fit.
    assert!(report.final_cost() < 72.0 * 1e-20, "{report:?}");
    assert!((problem[point] - landmark).norm() < 1e-10);
    assert!(problem[intrinsics].boxminus(&camera()).norm() < 1e-8);
    for (id, target) in poses {
        assert!(problem[id].boxminus(&target).norm() < 1e-10);
    }
}

#[test]
fn pixels_can_be_representable_even_when_the_ray_is_not() {
    fn check<S: liebe::Scalar>(small: S, large: S) {
        let narrow = Pinhole::try_new(large, large, S::ZERO, S::ZERO).unwrap();
        let point = Vec3::new(small, -small, large);
        let expected = Vector([small, -small]);
        assert_eq!(narrow.project(point).unwrap(), expected);
        let projection = narrow.linearize(point).unwrap();
        assert_eq!(projection.pixel(), expected);
        assert_eq!(projection.intrinsics_jacobian()[0][0], small);
        assert_eq!(projection.point_jacobian()[0][0], S::ONE);

        let wide = Pinhole::try_new(small, small, S::ZERO, S::ZERO).unwrap();
        let point = Vec3::new(large, -large, small);
        assert_eq!(wide.project(point).unwrap(), Vector([large, -large]));
        // The derivative with respect to k₃ grows as the seventh power of the ray.
        assert_eq!(wide.linearize(point), Err(CameraError::NonFinite));
    }
    check(2.0_f32.powi(-80), 2.0_f32.powi(80));
    check(2.0_f64.powi(-600), 2.0_f64.powi(600));
}

#[test]
fn tangential_distortion_survives_an_underflowing_squared_radius() {
    let f = 2.0_f32.powi(40);
    let p2 = 2.0_f32.powi(120);
    let camera = Pinhole::try_new(f, 1.0, 0.0, 0.0)
        .unwrap()
        .try_with_distortion(Vec3::zeros(), Vector([0.0, p2]))
        .unwrap();
    let point = Vec3::new(2.0_f32.powi(-80), 0.0, 1.0);
    // f x rounds away, but f p₂ x² = 1 exactly.
    assert_eq!(camera.project(point).unwrap(), Vector([3.0, 0.0]));
    let projection = camera.linearize(point).unwrap();
    assert_eq!(projection.point_jacobian()[0], [6.0 / point[0], 0.0, -6.0]);
    assert_eq!(projection.intrinsics_jacobian()[0][8], 3.0 / p2);
}

#[test]
fn radial_derivatives_include_the_focal_length_before_rounding() {
    for exponent in [-160, 160] {
        let f = 2.0_f64.powi(-2 * exponent);
        let x = 2.0_f64.powi(exponent);
        let camera = Pinhole::try_new(f, 1.0, 0.0, 0.0).unwrap();
        let projection = camera.linearize(Vec3::new(x, 0.0, 1.0)).unwrap();
        assert_eq!(projection.intrinsics_jacobian()[0][6], 2.0_f64.powi(5 * exponent));
    }
}

#[test]
fn large_radial_coefficients_leave_the_optical_axis_unchanged() {
    let camera = Pinhole::try_new(1.0_f32, 1.0, 0.0, 0.0).unwrap();
    let distorted =
        camera.try_with_distortion(Vec3::new(0.0, f32::MAX, 0.0), Vector::zeros()).unwrap();
    assert_eq!(distorted.linearize(Vec3::unit(2)), camera.linearize(Vec3::unit(2)));
}

#[test]
fn overflow_in_a_fixed_camera_block_leaves_the_point_jacobian_usable() {
    let mut problem = Problem::new();
    let camera = problem.add_variable(Pinhole::try_new(600.0_f32, 600.0, 0.0, 0.0).unwrap());
    let point = problem.add_variable(Vec3::new(1e6, 0.0, 1.0));
    let pose = problem.add_variable(Se3::IDENTITY);
    problem.fix(camera);
    problem.fix(pose);
    problem.add_factor(Reprojection::try_new(camera, pose, point, Vector([6e8, 0.0])).unwrap());
    assert!(LevenbergMarquardt::default().solve(&mut problem).converged());
}

#[test]
fn overflow_in_fixed_geometry_leaves_the_camera_jacobian_usable() {
    let mut problem = Problem::new();
    let camera = problem.add_variable(camera());
    let point = problem.add_variable(Vec3::new(0.0, 0.0, f64::MIN_POSITIVE));
    let pose = problem.add_variable(Se3::IDENTITY);
    problem.fix(point);
    problem.fix(pose);
    let measured = problem[camera].principal_point();
    problem.add_factor(Reprojection::try_new(camera, pose, point, measured).unwrap());
    assert!(LevenbergMarquardt::default().solve(&mut problem).converged());
}

#[test]
fn a_subpixel_offset_remains_visible_in_the_residual_and_gradient() {
    let mut problem = Problem::new();
    let model = Pinhole::try_new(4096.0_f32, 4096.0, 4096.0, 0.0).unwrap();
    let camera = problem.add_variable(model);
    let pose = problem.add_variable(Se3::IDENTITY);
    let point = problem.add_variable(Vec3::new(2.0_f32.powi(-25), 0.0, 1.0));
    problem.fix(camera);
    problem.fix(pose);
    let measured = model.principal_point();
    let factor = Reprojection::try_new(camera, pose, point, measured).unwrap();
    // The offset is a quarter ulp of the principal point. Jᵀr has first entry ½.
    assert_eq!(model.project(problem[point]).unwrap(), measured);
    assert_eq!(factor.try_residual(problem.values()).unwrap(), Vector([2.0_f32.powi(-13), 0.0]));
    problem.add_factor(factor);
    let report = LevenbergMarquardt::default().solve(&mut problem);
    assert!(report.converged() && report.successful_steps() > 0, "{report:?}");
}

#[test]
fn a_small_principal_point_remains_visible_beside_a_large_offset() {
    let mut problem = Problem::new();
    let camera = problem.add_variable(Pinhole::try_new(1.0_f64, 1.0, 1.0, 0.0).unwrap());
    let pose = problem.add_variable(Se3::IDENTITY);
    let x = 2.0_f64.powi(55);
    let point = problem.add_variable(Vec3::new(x, 0.0, 1.0));
    let factor = Reprojection::try_new(camera, pose, point, Vector([x, 0.0])).unwrap();
    assert_eq!(factor.try_residual(problem.values()).unwrap(), Vector([1.0, 0.0]));
}

#[test]
fn reprojection_preserves_depth_across_a_large_translation() {
    fn check<S: liebe::Scalar>(distance: S) {
        let mut problem = Problem::new();
        let camera =
            problem.add_variable(Pinhole::try_new(S::ONE, S::ONE, S::ZERO, S::ZERO).unwrap());
        // R cycles (X,Y,Z) to (Z,X,Y). The translated point is exactly (0,0,1).
        let rotation = So3::from_quaternion([S::HALF; 4]);
        let pose = problem.add_variable(Se3::new(rotation, Vec3::new(S::ZERO, -distance, S::ZERO)));
        let point = problem.add_variable(Vec3::new(distance, S::ONE, S::ZERO));
        let factor = Reprojection::try_new(camera, pose, point, Vector::zeros()).unwrap();
        assert_eq!(factor.try_residual(problem.values()), Ok(Vector::zeros()));
        problem.add_factor(factor);
        // A different depth in the Jacobian would invalidate this exact fit.
        let report = LevenbergMarquardt::default().solve(&mut problem);
        assert!(report.converged(), "{report:?}");
    }
    check(1e17_f64);
    check(1e8_f32);
}

#[test]
fn reprojection_preserves_a_coordinate_when_large_rotated_terms_cancel() {
    let mut problem = Problem::new();
    let distance = 2.0_f64.powi(60);
    let camera = problem.add_variable(Pinhole::try_new(distance, 1.0, 0.0, 0.0).unwrap());
    let rotation = So3::from_quaternion([0.0, 1.0, 1.0, 1.0]);
    let pose = problem.add_variable(Se3::from_rotation(rotation));
    let point = problem.add_variable(Vec3::new(1.0, distance, -distance));
    let factor = Reprojection::try_new(camera, pose, point, Vector::zeros()).unwrap();
    let residual = factor.try_residual(problem.values()).unwrap();
    // A half turn around (1,1,1) gives X = −1/3 and Z = distance + 2/3.
    // The depth correction is below 1 ulp. Allow rounding of R and the ratio.
    assert!((residual[0] + 1.0 / 3.0).abs() < 4.0 * f64::EPSILON, "{residual:?}");
}

#[test]
fn a_ray_that_rounds_to_zero_can_still_move_the_pixel() {
    fn check<S: liebe::Scalar>() {
        let camera = Pinhole::try_new(S::TWO, S::TWO, S::ZERO, S::ZERO).unwrap();
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let point = Vec3::new(tiny, -tiny, S::TWO);
        // Dividing by Z first would round both coordinates to zero.
        assert_eq!(camera.project(point).unwrap(), Vector([tiny, -tiny]));
        assert_eq!(camera.linearize(point).unwrap().intrinsics_jacobian()[0][0], tiny);
    }
    check::<f32>();
    check::<f64>();
}
