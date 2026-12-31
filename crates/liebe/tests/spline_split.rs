//! The split `SO(3) × ℝ³` spline.

#[path = "spline/difference.rs"]
mod difference;

use liebe::numeric::central_difference;
use liebe::spline::{CubicSpline, Knots, SplitSe3Spline, SplitSegment};
use liebe::{LieGroup, Manifold, Matrix, Scalar, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;

const EPS: f64 = f64::EPSILON;

/// A vector with entries in `[-r, r]`.
fn vector<const N: usize>(r: f64) -> impl Strategy<Value = Vector<f64, N>> {
    proptest::array::uniform(-r..=r).prop_map(Vector)
}

/// `n` rotations, each within a radian of the previous one.
fn rotations(n: usize) -> impl Strategy<Value = Vec<So3<f64>>> {
    (vector::<3>(2.0), proptest::collection::vec(vector::<3>(0.5), n - 1)).prop_map(
        |(origin, steps)| {
            let first = So3::exp(origin);
            core::iter::once(first)
                .chain(steps.into_iter().scan(first, |r, step| {
                    *r = *r * So3::exp(step);
                    Some(*r)
                }))
                .collect()
        },
    )
}

fn spline() -> impl Strategy<Value = SplitSe3Spline<f64>> {
    (4usize..9).prop_flat_map(|n| {
        (-3.0..3.0, 0.3..1.5, rotations(n), proptest::collection::vec(vector::<3>(5.0), n))
            .prop_map(|(start, step, r, p)| {
                SplitSe3Spline::new(Knots::new(start, step, r.len()), r, p)
            })
    })
}

fn spline_and_time(margin: f64) -> impl Strategy<Value = (SplitSe3Spline<f64>, f64)> {
    (spline(), 0.0..=1.0).prop_map(move |(spline, s)| {
        let knots = spline.knots();
        let (a, b) = (knots.start() + margin, knots.end() - margin);
        (spline, a + s * (b - a))
    })
}

// At u = 0 the second control has weight −2/h². Here 1/h² is still finite.
#[test]
#[should_panic(expected = "acceleration")]
fn knots_reject_overflowing_acceleration_weights() {
    let _ = Knots::new(0.0, 1e-154_f64, 4);
}

#[test]
#[should_panic(expected = "acceleration")]
fn covering_rejects_overflowing_acceleration_weights_in_f32() {
    let _ = Knots::covering(0.0, 6e-20_f32, 6e-20);
}

fn check_acceleration(spline: &SplitSe3Spline<f64>, t: f64) {
    difference::check_acceleration(
        spline.knots(),
        t,
        |s| spline.sample(s).linear_velocity(),
        spline.sample(t).linear_acceleration(),
    );
}

#[test]
fn acceleration_at_the_turning_knot_matches_differences() {
    // Across this knot the jerk changes sign. A centered stencil that
    // straddles it returns −8 + 12h, even for an exact velocity.
    let positions = [0.0, 0.0, 1.0, 0.0, 0.0].map(|x| Vec3::unit(0) * x);
    let spline =
        SplitSe3Spline::new(Knots::new(0.0, 0.5, 5), vec![So3::IDENTITY; 5], positions.to_vec());
    assert_eq!(spline.sample(0.5).linear_acceleration(), -Vec3::unit(0) * 8.0);
    // Include both directions of the one-sided stencil.
    let offset = 0.25 * EPS.cbrt() * spline.knots().step();
    for t in [0.5 - offset, 0.5, 0.5 + offset] {
        check_acceleration(&spline, t);
    }
}

fn check_stationary<S: Scalar>(distance: S, step: S, time: S) {
    let position = Vec3::unit(0) * distance;
    let path = SplitSe3Spline::new(
        Knots::new(S::ZERO, step, 4),
        vec![So3::IDENTITY; 4],
        vec![position; 4],
    );
    let gravity = Vec3::unit(2) * S::lit(-9.81);
    for t in [time, S::ZERO, step] {
        for sample in [path.sample(t), *path.linearize(t).sample()] {
            assert_eq!(sample.linear_acceleration(), Vec3::zeros());
            assert_eq!(sample.linear_velocity(), Vec3::zeros());
            assert_eq!(sample.specific_force(gravity), -gravity);
        }
    }
}

#[test]
fn arbitrary_weights_preserve_small_terms_that_round_out_of_derivative_stencils() {
    let x = Vec3::<f64>::unit(0);
    let positions = [0.0, 1.0, 2.0, 3.0].map(|k| x * k);
    let segment = SplitSegment::from_points([So3::IDENTITY; 4], positions);
    // Rounding hides this coefficient in 1 − 2δ, but Δ²p = 0 cannot account for 3δ.
    let delta = f64::EPSILON / 8.0;
    assert_eq!(segment.weighted_position(Vector([1.0, -2.0, 1.0, delta])), x * (3.0 * delta));

    let zero = Vec3::zeros();
    let segment = SplitSegment::from_points([So3::IDENTITY; 4], [zero, x, zero, zero]);
    // Here 1 + δ rounds to 1 exactly.
    assert_eq!(segment.weighted_position(Vector([1.0, delta, -1.0, 0.0])), x * delta);
}

#[test]
fn stationary_single_precision_sensor_measures_only_gravity_far_from_the_origin() {
    check_stationary(1e4_f32, 0.01, 0.001);
}

#[test]
fn stationary_acceleration_is_zero_even_when_weight_times_position_overflows() {
    check_stationary(2.0_f64, 1.1e-154, 0.0);
}

#[test]
fn unrepresentable_control_differences_can_give_finite_derivatives() {
    let distance = 0.75 * f64::MAX;
    let positions = [-distance, distance, distance, -distance].map(|x| Vec3::unit(0) * x);
    let knots = Knots::new(0.0, 4.0, 4);
    let path = SplitSe3Spline::new(knots, vec![So3::IDENTITY; 4], positions.to_vec());
    // At u = 1/2 the opposite first differences cancel and p̈ = −2 distance / h².
    let sample = path.sample(2.0);
    assert_eq!(sample.linear_velocity(), Vec3::zeros());
    assert_eq!(sample.linear_acceleration(), Vec3::unit(0) * (-distance / 8.0));
}

#[test]
fn equally_spaced_controls_give_zero_acceleration_throughout_the_segment() {
    let knots = Knots::new(0.0_f32, 0.01, 4);
    let displacement = Vec3::new(1.0, -0.5, 0.25);
    let positions = [0.0, 1.0, 2.0, 3.0].map(|k| displacement * (1e4 + k));
    let path = SplitSe3Spline::new(knots, vec![So3::IDENTITY; 4], positions.to_vec());
    let velocity = displacement * (1.0 / knots.step());
    for t in [0.0, 0.001, 0.003, 0.009, 0.01] {
        let sample = path.sample(t);
        assert_eq!(sample.linear_acceleration(), Vec3::zeros());
        // The three quadratic basis weights sum to 1/h up to rounding.
        assert!(
            (sample.linear_velocity() - velocity).max_abs()
                <= 4.0 * f32::EPSILON * velocity.max_abs()
        );
    }
}

proptest! {
    #[test]
    fn position_derivatives_match_central_differences((spline, t) in spline_and_time(1e-3)) {
        // Balance O(h²) against ε/h in segment units. The weighted sum
        // has four three-vector terms of norm at most 5√3 < 9.
        let h = EPS.cbrt() * spline.knots().step();
        let position = |Vector([dt])| spline.sample(t + dt).pose().translation();
        let velocity = central_difference(position, h).column(0);
        let gap = (spline.sample(t).linear_velocity() - velocity).norm();
        assert_close!(gap, 0.0, 32.0 * EPS / h * 9.0);
        check_acceleration(&spline, t);
    }

    #[test]
    fn attitude_is_the_rotation_spline((spline, t) in spline_and_time(0.0)) {
        let sample = spline.sample(t);
        let rotation = spline.attitude().sample(t);
        // Three rotation products and a relative log. The SE(3) comparison
        // additionally cancels a translation of norm at most 5√3 < 9.
        let tolerance = 32.0 * EPS;
        let angle = sample.pose().rotation().boxminus(&rotation.pose()).norm();
        assert_close!(angle, 0.0, tolerance);
        assert_close!((sample.angular_velocity() - rotation.velocity()).norm(), 0.0, tolerance);
        let gap = spline.evaluate(t).boxminus(&sample.pose()).norm();
        assert_close!(gap, 0.0, 9.0 * tolerance);
    }

    #[test]
    fn specific_force_removes_gravity_in_the_body_frame((spline, t) in spline_and_time(0.0)) {
        let gravity = Vec3::new(0.0, 0.0, -9.81);
        let sample = spline.sample(t);
        let f = sample.specific_force(gravity);
        let acceleration = sample.pose().rotation() * f + gravity;
        // Two quaternion actions on p̈ − g. The four acceleration
        // weights have absolute sum at most 4/Δt².
        let scale = 4.0 * 9.0 / spline.knots().step().powi(2) + gravity.norm();
        let gap = (acceleration - sample.linear_acceleration()).norm();
        assert_close!(gap, 0.0, 10.0 * EPS * scale);
    }

    #[test]
    fn linearization_matches_central_differences((spline, t) in spline_and_time(0.0)) {
        // Balance h² against ε/h. Three rotations and a logarithm
        // contribute a few dozen roundings before differencing.
        let h = EPS.cbrt();
        let tolerance = 64.0 * EPS / h;
        let gravity = Vec3::new(0.1, -0.2, -9.81);
        let linear = spline.linearize(t);
        let knots = spline.knots();
        let rotations = spline.attitude().points().to_vec();
        let positions = spline.positions().to_vec();
        for k in 0..4 {
            let index = linear.first() + k;
            let rotated = |delta: Vector<f64, 3>| {
                let mut r = rotations.clone();
                r[index] = r[index].boxplus(delta);
                SplitSe3Spline::new(knots, r, positions.clone()).sample(t)
            };
            let attitude = central_difference(
                |d| rotated(d).pose().rotation().boxminus(&linear.sample().pose().rotation()), h,
            );
            let gyro = central_difference(|d| rotated(d).angular_velocity(), h);
            assert_close!(linear.rotation_jacobians()[k], attitude, tolerance);
            let rate = linear.angular().velocity_jacobians()[k];
            assert_close!(rate, gyro, tolerance / knots.step());

            let moved = |delta: Vector<f64, 3>| {
                let mut p = positions.clone();
                p[index] += delta;
                SplitSe3Spline::new(knots, rotations.clone(), p).sample(t)
            };
            let w = linear.weights();
            let force = central_difference(|d| moved(d).specific_force(gravity), h);
            let position = central_difference(|d| moved(d).pose().translation(), h);
            let expected = linear.sample().pose().rotation().to_matrix().transpose()
                * w.acceleration()[k];
            // Each coordinate is ≤ 5. The force also includes gravity
            // and acceleration weights with 1-norm at most 4/Δt².
            let scale = gravity.norm() + 4.0 * 9.0 / knots.step().powi(2);
            assert_close!(position, Matrix::identity() * w.position()[k], 5.0 * tolerance);
            assert_close!(force, expected, scale * tolerance);
        }
    }
}

#[test]
fn pure_translation_agrees_with_the_coupled_spline() {
    // With constant attitude the screw interpolant degenerates to the Euclidean one.
    let attitude = So3::exp(Vector([0.3, -0.2, 0.9]));
    let positions = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.5, -0.2),
        Vec3::new(1.5, 2.0, 0.3),
        Vec3::new(3.0, 1.0, 1.0),
        Vec3::new(4.0, 0.0, 2.0),
    ];
    let split = SplitSe3Spline::new(Knots::new(0.0, 0.5, 5), vec![attitude; 5], positions.to_vec());
    let coupled = CubicSpline::<Se3<f64>, 6>::new(
        split.knots(),
        positions.iter().map(|&p| Se3::new(attitude, p)).collect(),
    );
    for i in 0..=20 {
        let t = 1.0 * f64::from(i) / 20.0;
        // The three motor products and the log cancel a translation of norm < 5.
        let gap = split.evaluate(t).boxminus(&coupled.evaluate(t)).norm();
        assert_close!(gap, 0.0, 64.0 * EPS * 5.0, "t = {t}");
    }
}

#[test]
fn pure_rotation_agrees_with_the_coupled_spline() {
    let rotations: Vec<_> =
        (0..5).map(|k| So3::exp(Vector([0.4, 0.1, -0.3]) * f64::from(k))).collect();
    let origin = vec![Vec3::zeros(); 5];
    let split = SplitSe3Spline::new(Knots::new(0.0, 0.5, 5), rotations.clone(), origin);
    let coupled = CubicSpline::<Se3<f64>, 6>::new(
        split.knots(),
        rotations.iter().map(|&r| Se3::new(r, Vec3::zeros())).collect(),
    );
    for i in 0..=20 {
        let t = 1.0 * f64::from(i) / 20.0;
        let (a, b) = (split.sample(t), coupled.sample(t));
        // Three rotation products, with an additional 1/Δt in the rate.
        let gap = (a.angular_velocity() - b.velocity().segment::<3>(3)).norm();
        assert_close!(a.pose().boxminus(&b.pose()).norm(), 0.0, 32.0 * EPS, "t = {t}");
        assert_close!(gap, 0.0, 32.0 * EPS / split.knots().step(), "t = {t}");
    }
}

#[test]
fn split_checked_queries_reject_instants_outside_the_domain() {
    let rotations: Vec<_> = (0..5).map(|k| So3::exp(Vector([0.1 * k as f64, 0.2, -0.1]))).collect();
    let positions: Vec<_> = (0..5).map(|k| Vec3::new(k as f64, 0.5, -0.25)).collect();
    let spline = SplitSe3Spline::new(Knots::new(1.0, 0.25, 5), rotations, positions);
    let (start, end) = (spline.knots().start(), spline.knots().end());
    assert_eq!(spline.try_evaluate(start), Some(spline.evaluate(start)));
    assert!(spline.try_sample(end).is_some());
    for t in [start - 1e-9, end + 1e-9, f64::NAN] {
        assert_eq!(spline.try_evaluate(t), None, "t = {t}");
        assert!(spline.try_sample(t).is_none(), "t = {t}");
    }
}
