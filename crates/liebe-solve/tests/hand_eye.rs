//! Independent pose and motion measurements for hand–eye calibration.

mod common;

use common::Rng;
use liebe::{LieGroup, Manifold, Matrix, Scalar, Se3, So3, Vec3, Vector};
use liebe_solve::calibration::{HandEye, HandEyeError, HandEyeFactor};
use liebe_solve::check::max_jacobian_error;
use liebe_solve::{Factor, LmOptions, LmTermination, Problem};
use proptest::prelude::*;

type Pair = (Se3<f64>, Se3<f64>);

fn transforms() -> Pair {
    let hand_from_camera =
        Se3::new(So3::exp(Vec3::new(1.2, -0.6, 0.4)), Vec3::new(0.08, -0.05, 0.12));
    let base_from_world = Se3::new(So3::exp(Vec3::new(0.4, 1.5, -1.9)), Vec3::new(0.4, 0.2, -0.3));
    (hand_from_camera, base_from_world)
}

fn in_precision<S: Scalar>(pose: Se3<f64>) -> Se3<S> {
    Se3::from_matrix(&Matrix(pose.to_matrix().0.map(|row| row.map(S::lit))))
}

/// The two instruments receive independent body-frame noise on every reading.
fn measurements(rng: &mut Rng, x: Se3<f64>, y: Se3<f64>, sigma: f64) -> Vec<Pair> {
    (0..100)
        .map(|_| {
            let a = Se3::new(rng.rotation(), rng.gaussian(0.4));
            let b = y.inverse() * a * x;
            (a.boxplus(rng.gaussian(sigma)), b.boxplus(rng.gaussian(sigma)))
        })
        .collect()
}

/// Translation and rotation are both O(1). Compare matrices independently of the LM log.
fn check_pose<S: Scalar>(actual: Se3<S>, expected: Se3<S>, tolerance: S) {
    let error = (actual.to_matrix() - expected.to_matrix()).max_abs();
    assert!(error <= tolerance, "{error:?} > {tolerance:?}");
}

#[test]
fn minimal_pairs_recover_both_equations_in_both_precisions() {
    fn check<S: Scalar>() {
        let (x, y) = transforms();
        let [x, y] = [x, y].map(in_precision::<S>);
        let a = Se3::from_rotation(So3::exp(Vec3::unit(0)));
        let b = Se3::from_rotation(So3::exp(Vec3::unit(1) * S::lit(1.4)));
        let motions = [a, b].map(|motion| (motion, x.inverse() * motion * x));
        let poses = [Se3::IDENTITY, a, b].map(|pose| (pose, y.inverse() * pose * x));
        let mut relative = HandEye::ax_xb(&motions).unwrap();
        let mut absolute = HandEye::ax_yb(&poses).unwrap();
        // A few dozen ulp for products, the 9 × 9 eigenproblem and polar projections.
        let tolerance = S::lit(64.0) * S::EPSILON;
        check_pose(relative.x(), x, tolerance);
        assert!(relative.y().is_none());
        check_pose(absolute.x(), x, tolerance);
        check_pose(absolute.y().unwrap(), y, tolerance);
        assert!(relative.refine(&LmOptions::default()).converged());
        assert!(absolute.refine(&LmOptions::default()).converged());
    }
    check::<f64>();
    check::<f32>();
}

proptest! {
    #[test]
    fn exact_absolute_and_relative_measurements_agree(seed in any::<u64>()) {
        let mut rng = Rng::new(seed);
        let x = Se3::new(rng.rotation(), rng.gaussian(0.3));
        let y = Se3::new(rng.rotation(), rng.gaussian(0.5));
        let poses = measurements(&mut rng, x, y, 0.0);
        let motions: Vec<_> = poses.windows(2).map(|pair| {
            let ((a, b), (c, d)) = (pair[0], pair[1]);
            (a.inverse() * c, b.inverse() * d)
        }).collect();
        let relative = HandEye::ax_xb(&motions).unwrap();
        let absolute = HandEye::ax_yb(&poses).unwrap();
        // The moments sum 100 independent products before the two decompositions.
        let tolerance = 128.0 * f64::EPSILON;
        check_pose(relative.x(), x, tolerance);
        check_pose(absolute.x(), x, tolerance);
        check_pose(absolute.y().unwrap(), y, tolerance);
    }
}

#[test]
fn half_turns_and_independent_motor_signs_preserve_the_estimate() {
    let (x, y) = transforms();
    let turns = [
        So3::from_quaternion([0.0, -1.0, 0.0, 0.0]),
        So3::from_quaternion([0.0, 0.0, 1.0, 1.0]),
        So3::from_quaternion([0.0, 1.0, -2.0, 0.5]),
        So3::exp(Vec3::unit(2) * (core::f64::consts::PI - f64::EPSILON)),
    ];
    let motions = turns.map(|turn| {
        let a = Se3::new(turn, Vec3::new(0.1, 0.2, 0.3));
        (a, Se3::try_from_motor(-(x.inverse() * a * x).motor()).unwrap())
    });
    let mut poses = vec![(Se3::IDENTITY, y.inverse() * x)];
    poses.extend(
        motions.map(|(a, _)| (Se3::try_from_motor(-a.motor()).unwrap(), y.inverse() * a * x)),
    );
    let relative = HandEye::ax_xb(&motions).unwrap();
    let absolute = HandEye::ax_yb(&poses).unwrap();
    let tolerance = 128.0 * f64::EPSILON;
    check_pose(relative.x(), x, tolerance);
    check_pose(absolute.x(), x, tolerance);
    check_pose(absolute.y().unwrap(), y, tolerance);
}

fn cost(pairs: &[Pair], x: Se3<f64>, y: Se3<f64>) -> f64 {
    pairs.iter().map(|&(a, b)| (a * x).boxminus(&(y * b)).norm_squared()).sum::<f64>() * 0.5
}

#[test]
fn refinement_decreases_the_measured_cost_with_noise_on_both_instruments() {
    let (x, y) = transforms();
    let sigma = 0.003;
    for seed in 1..=10 {
        let mut rng = Rng::new(seed);
        let motions = measurements(&mut rng, x, x, sigma);
        let poses = measurements(&mut rng, x, y, sigma);
        let relative = HandEye::ax_xb(&motions).unwrap();
        let absolute = HandEye::ax_yb(&poses).unwrap();
        for (pairs, mut estimate) in [(&motions, relative), (&poses, absolute)] {
            let initial = cost(pairs, estimate.x(), estimate.y().unwrap_or(estimate.x()));
            let report = estimate.refine(&LmOptions::default());
            let final_cost = cost(pairs, estimate.x(), estimate.y().unwrap_or(estimate.x()));
            assert!(report.converged(), "seed {seed}, {report:?}");
            assert!(report.successful_steps > 0);
            assert!(final_cost < initial);
            assert_eq!(report.initial_cost, initial);
            assert_eq!(report.final_cost, final_cost);
            // Two independent sensors, 100 samples and a unit-scale lever arm.
            let tolerance = 6.0 * 2.0_f64.sqrt() * sigma / 100.0_f64.sqrt();
            check_pose(estimate.x(), x, tolerance);
            if let Some(base_from_world) = estimate.y() {
                check_pose(base_from_world, y, tolerance);
            }
        }
    }
}

#[test]
fn single_precision_refinement_takes_steps_on_noisy_measurements() {
    let (x, y) = transforms();
    let mut rng = Rng::new(24);
    let sigma = 0.01;
    let mut noisy = |right| {
        measurements(&mut rng, x, right, sigma)
            .into_iter()
            .map(|(a, b)| (in_precision::<f32>(a), in_precision::<f32>(b)))
            .collect::<Vec<_>>()
    };
    let motions = noisy(x);
    let poses = noisy(y);
    let relative = HandEye::ax_xb(&motions).unwrap();
    let absolute = HandEye::ax_yb(&poses).unwrap();
    for mut estimate in [relative, absolute] {
        let report = estimate.refine(&LmOptions::default());
        assert!(report.converged(), "{report:?}");
        assert!(report.successful_steps > 0);
        assert!(report.final_cost < report.initial_cost);
        let tolerance = 6.0 * 2.0_f32.sqrt() * f32::lit(sigma) / 100.0_f32.sqrt();
        check_pose(estimate.x(), in_precision(x), tolerance);
        if let Some(base_from_world) = estimate.y() {
            check_pose(base_from_world, in_precision(y), tolerance);
        }
    }
}

#[test]
fn zero_iteration_budget_keeps_the_closed_form_estimate() {
    let (x, y) = transforms();
    let poses = measurements(&mut Rng::new(17), x, y, 0.005);
    let mut estimate = HandEye::ax_yb(&poses).unwrap();
    let initial = estimate;
    let options = LmOptions { max_iterations: 0, ..LmOptions::default() };
    let report = estimate.refine(&options);
    assert_eq!(report.termination, LmTermination::MaxIterations);
    assert_eq!(estimate, initial);
}

#[test]
fn both_jacobians_and_their_shared_variable_sum_match_central_differences() {
    let (x, y) = transforms();
    let mut problem = Problem::new();
    let (x_id, y_id) = (problem.add_variable(x), problem.add_variable(y));
    let a = Se3::exp(Vector([0.3, -0.2, 0.5, -0.8, 0.6, 1.1]));
    // The truncation and roundoff terms are O(h² + ε/h) for unit-scale poses.
    let h = f64::EPSILON.cbrt();
    for (id, right) in [(x_id, x), (y_id, y)] {
        for angle in [0.0, 1.2, core::f64::consts::PI - 0.001] {
            let residual = Vector([0.3, -0.1, 0.5, angle, 0.0, 0.0]);
            let b = right.inverse() * a * x * Se3::exp(-residual);
            let factor = HandEyeFactor::new(x_id, id, a, b);
            assert!((factor.residual(problem.values()) - residual).norm() < 64.0 * f64::EPSILON);
            let error = max_jacobian_error(&factor, problem.values(), h);
            assert!(error < 32.0 * h * h, "angle {angle}, error {error}");
        }
    }
}

#[test]
fn too_few_measurements_are_distinct_from_unobservable_motion() {
    let pairs = [(Se3::<f64>::IDENTITY, Se3::IDENTITY); 2];
    assert_eq!(HandEye::ax_xb(&pairs[..1]), Err(HandEyeError::TooFewPairs));
    assert_eq!(HandEye::ax_yb(&pairs), Err(HandEyeError::TooFewPairs));
    assert_eq!(HandEye::ax_xb(&pairs), Err(HandEyeError::Degenerate));
}

#[test]
fn translations_and_rotations_about_a_common_axis_leave_a_free_translation() {
    let (x, y) = transforms();
    let axis = Vec3::new(-0.2, 0.4, 0.7);
    for scale in [0.0, 1.0] {
        let samples = [0.1, -0.7, 1.2, 2.1].map(|angle| {
            Se3::new(So3::exp(axis * (scale * angle)), Vec3::new(angle, 1.0, -2.0 * angle))
        });
        let motions = samples.map(|a| (a, x.inverse() * a * x));
        let poses = samples.map(|a| (a, y.inverse() * a * x));
        assert_eq!(HandEye::ax_xb(&motions), Err(HandEyeError::Degenerate));
        assert_eq!(HandEye::ax_yb(&poses), Err(HandEyeError::Degenerate));
    }
}

#[test]
fn repeating_one_pose_does_not_supply_excitation() {
    let poses = vec![transforms(); 32_768];
    assert!(matches!(HandEye::ax_yb(&poses), Err(HandEyeError::Degenerate)));
}

#[test]
fn rank_tests_distinguish_weak_but_independent_motion_from_nearly_parallel_axes() {
    let (x, y) = transforms();
    let samples = |first: Vec3<f64>, second: Vec3<f64>| {
        [Vec3::zeros(), first, second].map(|omega| Se3::from_rotation(So3::exp(omega)))
    };
    let z = Vec3::unit(2);
    let u = Vec3::unit(0);
    let nearly_parallel = samples(z, z + u * 1e-6);
    let motions = nearly_parallel.map(|a| (a, x.inverse() * a * x));
    let poses = nearly_parallel.map(|a| (a, y.inverse() * a * x));
    assert_eq!(HandEye::ax_xb(&motions), Err(HandEyeError::Degenerate));
    assert_eq!(HandEye::ax_yb(&poses), Err(HandEyeError::Degenerate));

    // The centered operator and translation system both scale with the motion.
    // A difference of O(1) translations loses roughly ε / amplitude per solve.
    let amplitude = 1e-5;
    let independent = samples(z * amplitude, u * amplitude);
    let motions = independent.map(|a| (a, x.inverse() * a * x));
    let poses = independent.map(|a| (a, y.inverse() * a * x));
    let relative = HandEye::ax_xb(&motions).unwrap();
    let absolute = HandEye::ax_yb(&poses).unwrap();
    let tolerance = 64.0 * f64::EPSILON / amplitude;
    check_pose(relative.x(), x, tolerance);
    check_pose(absolute.x(), x, tolerance);
    check_pose(absolute.y().unwrap(), y, tolerance);
}

#[test]
fn two_orthogonal_half_turns_have_multiple_rotational_solutions() {
    let half_turns =
        [So3::from_quaternion([0.0, 1.0, 0.0, 0.0]), So3::from_quaternion([0.0, 0.0, 1.0, 0.0])];
    let motions = half_turns.map(|r| (Se3::from_rotation(r), Se3::from_rotation(r)));
    assert_eq!(HandEye::ax_xb(&motions), Err(HandEyeError::Degenerate));
}

#[test]
fn nonfinite_readings_on_either_side_are_rejected() {
    let (x, y) = transforms();
    for invalid in [
        Se3::from_translation(Vec3::new(f64::NAN, 0.0, 0.0)),
        Se3::from_rotation(So3::exp(Vec3::new(f64::INFINITY, 0.0, 0.0))),
    ] {
        for pair in [(invalid, y), (x, invalid)] {
            let poses = [(x, y), pair, (y, x)];
            assert_eq!(HandEye::ax_xb(&poses), Err(HandEyeError::NonFinite));
            assert_eq!(HandEye::ax_yb(&poses), Err(HandEyeError::NonFinite));
        }
    }
}
