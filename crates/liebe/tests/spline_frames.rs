//! Frame tags follow both the pose and its derivatives through a spline.

use liebe::frames::{In, Transform, frames};
use liebe::spline::{CubicSpline, Knots, Se3Spline, Sim3Spline, SplitSe3Spline, SplitSegment};
use liebe::{LieGroup, Manifold, Se3, Sim3, So3, Vec3, Vector};

frames!(World, Imu);

#[test]
fn control_points_and_updates_preserve_frames_and_numerics() {
    let knots = Knots::new(-0.25, 0.25, 7);
    let origin = Vector([1.0, 2.0, -1.0, 0.1, -0.2, 0.3]);
    let controls: Vec<_> =
        (0..knots.point_count()).map(|k| Se3::exp(origin * (k as f64 * 0.2))).collect();
    let poses = controls.iter().copied().map(Transform::<World, Imu>::new).collect();
    let mut tagged = CubicSpline::new(knots, poses);
    let mut plain = Se3Spline::new(knots, controls);
    let delta = Vector([0.3, 0.25, 0.5, 0.1, 0.3, 0.04]);
    for k in [0, 3, 6] {
        tagged.set_point(k, tagged.points()[k].boxplus(In::<Imu, _>::new(delta)));
        plain.set_point(k, plain.points()[k].boxplus(delta));
    }

    // A frame adds no arithmetic, so even the final bits must match.
    for t in [knots.start(), 0.13, 0.25, knots.end()] {
        let pose: Transform<World, Imu> = tagged.evaluate(t);
        assert_eq!(pose.get(), &plain.evaluate(t));
        let tagged_pose = tagged.linearize(t);
        assert_eq!(tagged_pose.pose(), pose);
        assert_eq!(tagged_pose.pose_jacobians(), plain.linearize(t).pose_jacobians());
        let motion = tagged.linearize_motion(t);
        let reference = plain.linearize_motion(t);
        assert_eq!(motion.first(), reference.first());
        assert_eq!(motion.sample().velocity(), In::<Imu, _>::new(reference.sample().velocity()));
        assert_eq!(
            motion.sample().acceleration(),
            In::<Imu, _>::new(reference.sample().acceleration())
        );
        assert_eq!(motion.velocity_jacobians(), reference.velocity_jacobians());
        assert_eq!(motion.acceleration_jacobians(), reference.acceleration_jacobians());
    }
}

#[test]
fn split_segment_matches_cached_spline_at_knots_and_inside_segments() {
    let knots = Knots::new(-0.25, 0.25, 6);
    let attitudes: Vec<_> = (0..knots.point_count())
        .map(|k| Transform::<World, Imu, _>::new(So3::exp(Vec3::new(0.3, 0.2 * k as f64, -0.5))))
        .collect();
    let positions = (0..knots.point_count())
        .map(|k| In::<World, _>::new(Vec3::new(0.1, 0.3 * (k * k) as f64, k as f64)))
        .collect();
    let path = SplitSe3Spline::new(knots, attitudes, positions);
    for t in [knots.start(), 0.0, 0.15, 0.25, knots.end()] {
        let time = knots.locate(t);
        let (segment, u) = (time.segment(), time.u());
        let window = SplitSegment::from_points(
            core::array::from_fn(|k| path.attitude().points()[segment + k]),
            core::array::from_fn(|k| path.positions()[segment + k]),
        );
        let linear = path.linearize(t);
        let local = window.linearize(u, knots.step());
        assert_eq!(local.first(), 0);
        assert_eq!(linear.first(), segment);
        assert_eq!(local.first(), local.angular().first());
        assert_eq!(linear.first(), linear.angular().first());
        let pose: Transform<World, Imu> = window.evaluate(u);
        assert_eq!(pose, path.evaluate(t));
        assert_eq!(pose, local.sample().pose());
        assert_eq!(local.rotation_jacobians(), linear.rotation_jacobians());
        assert_eq!(local.angular().velocity_jacobians(), linear.angular().velocity_jacobians());
        assert_eq!(
            local.angular().acceleration_jacobians(),
            linear.angular().acceleration_jacobians()
        );
        let velocity: In<World, _> = window.weighted_position(local.weights().velocity());
        assert_eq!(velocity, linear.sample().linear_velocity());
        assert_eq!(
            window.weighted_position(local.weights().acceleration()),
            linear.sample().linear_acceleration()
        );
        let omega: In<Imu, _> = window.sample(u, knots.step()).angular_velocity();
        assert_eq!(omega, linear.sample().angular_velocity());
    }
}

#[test]
fn local_midpoints_keep_their_fraction_when_absolute_times_round_to_knots() {
    let knots = Knots::new(2.0_f64.powi(53), 2.0, 5);
    let points = knots.midpoints(2).map(|time| (time.segment(), time.u()));
    assert!(points.eq([(0, 0.25), (0, 0.75), (1, 0.25), (1, 0.75)]));
    assert_eq!(knots.midpoints(0).next(), None);
}

#[test]
fn last_knot_uses_the_last_segment() {
    let knots = Knots::new(0.0_f32, 0.5, 6);
    let path = Sim3Spline::new(knots, vec![Sim3::IDENTITY; knots.point_count()]);
    assert_eq!(path.knots().segment_count(), 3);
    let time = knots.try_locate(path.end());
    assert_eq!(time.map(|t| (t.segment(), t.u())), Some((2, 1.0)));
    assert_eq!(path.try_evaluate(path.end()), Some(Sim3::IDENTITY));
}

#[test]
fn rounded_end_is_exactly_the_end_of_the_last_segment() {
    let knots = Knots::new(2.0_f32.powi(24), 2.5, 4);
    assert_eq!(knots.end() - knots.start(), 2.0);
    let time = knots.try_locate(knots.end());
    assert_eq!(time.map(|t| (t.segment(), t.u())), Some((0, 1.0)));
}

#[test]
fn rounded_interior_knots_start_the_segment_on_the_right() {
    let start = 2.0_f64.powi(53);
    let knots = Knots::new(start, 2.5, 8);
    // Offsets 2.5, 5, 7.5 and 10 round to 2, 4, 8 and 10 at this origin.
    for segment in 1..knots.segment_count() {
        let t = knots.center(segment + 1);
        let time = knots.locate(t);
        assert_eq!((time.segment(), time.u()), (segment, 0.0));
    }
    // Offset 6 is between knots. Its normalized time still uses the uniform spacing.
    let time = knots.locate(start + 6.0);
    assert_eq!((time.segment(), time.u()), (2, 6.0 / 2.5 - 2.0));
}

#[test]
fn time_before_a_knot_stays_in_the_left_segment_after_rounding() {
    let knots = Knots::new(-1.0, 1.0, 5);
    // Subtracting the origin rounds this instant up to the knot at zero.
    let t = -f64::EPSILON / 4.0;
    assert_eq!(knots.locate(t).segment(), 0);
}

#[test]
fn last_center_in_the_domain_matches_the_end_even_at_the_integer_precision_limit() {
    let segments = 1 << 24;
    let knots = Knots::new(0.0_f32, 1.0, segments + 3);
    assert_eq!(knots.center(segments + 1), knots.end());
}

#[test]
#[should_panic(expected = "invalid time interval")]
fn covering_rejects_nan_end_time() {
    let _ = Knots::covering(0.0, f64::NAN, 0.1);
}
