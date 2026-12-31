//! The split `SO(3) × ℝ³` spline.

use liebe::spline::{CubicSpline, Knots, SplitSe3Spline};
use liebe_core::numeric::central_difference;
use liebe_core::{LieGroup, Manifold, Matrix, Se3, So3, Vec3, Vector};
use proptest::prelude::*;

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

proptest! {
    #[test]
    fn position_derivatives_match_central_differences((spline, t) in spline_and_time(1e-3)) {
        let h = 1e-5;
        let at = |t: f64| spline.sample(t);
        let velocity =
            central_difference(|Vector([dt])| at(t + dt).pose().translation(), h).column(0);
        let acceleration =
            central_difference(|Vector([dt])| at(t + dt).linear_velocity(), h).column(0);
        prop_assert!((at(t).linear_velocity() - velocity).norm() < 1e-6);
        prop_assert!((at(t).linear_acceleration() - acceleration).norm() < 1e-5);
    }

    #[test]
    fn attitude_is_the_rotation_spline((spline, t) in spline_and_time(0.0)) {
        let sample = spline.sample(t);
        let rotation = spline.attitude().sample(t);
        prop_assert!(sample.pose().rotation().boxminus(&rotation.pose()).norm() < 1e-14);
        prop_assert!((sample.angular_velocity() - rotation.velocity()).norm() < 1e-14);
        prop_assert!(spline.evaluate(t).boxminus(&sample.pose()).norm() < 1e-13);
    }

    #[test]
    fn specific_force_removes_gravity_in_the_body_frame((spline, t) in spline_and_time(0.0)) {
        let gravity = Vec3::new(0.0, 0.0, -9.81);
        let sample = spline.sample(t);
        let f = sample.specific_force(gravity);
        let acceleration = sample.pose().rotation() * f + gravity;
        prop_assert!((acceleration - sample.linear_acceleration()).norm() < 1e-12);
    }

    #[test]
    fn linearization_matches_central_differences((spline, t) in spline_and_time(0.0)) {
        let h = 1e-6;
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
            prop_assert!((linear.rotation_jacobians()[k] - attitude).max_abs() < 1e-5);
            prop_assert!((linear.angular().velocity_jacobians()[k] - gyro).max_abs() < 1e-5);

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
            prop_assert!((position - Matrix::identity() * w.position()[k]).max_abs() < 1e-6);
            prop_assert!((force - expected).max_abs() < 1e-5);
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
        assert!(split.evaluate(t).boxminus(&coupled.evaluate(t)).norm() < 1e-12, "t = {t}");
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
        assert!(a.pose().boxminus(&b.pose()).norm() < 1e-12, "t = {t}");
        assert!((a.angular_velocity() - b.velocity().segment::<3>(3)).norm() < 1e-12, "t = {t}");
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
