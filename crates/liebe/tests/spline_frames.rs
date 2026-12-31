//! Frame tags follow both the pose and its derivatives through a spline.

use liebe::frames::{In, Transform, frames};
use liebe::spline::{
    CubicSpline, Knots, Se3Spline, SegmentTime, Sim3Spline, SplitSe3Spline, SplitSegment,
};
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
        assert_eq!(tagged_pose.pose, pose);
        assert_eq!(tagged_pose.pose_jacobians, plain.linearize(t).pose_jacobians);
        let motion = tagged.linearize_motion(t);
        let reference = plain.linearize_motion(t);
        assert_eq!(motion.first, reference.first);
        assert_eq!(motion.sample.velocity, In::<Imu, _>::new(reference.sample.velocity));
        assert_eq!(motion.sample.acceleration, In::<Imu, _>::new(reference.sample.acceleration));
        assert_eq!(motion.velocity_jacobians, reference.velocity_jacobians);
        assert_eq!(motion.acceleration_jacobians, reference.acceleration_jacobians);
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
        let SegmentTime { segment, u } = knots.locate(t);
        let window = SplitSegment::from_points(
            core::array::from_fn(|k| path.attitude().points()[segment + k]),
            core::array::from_fn(|k| path.positions()[segment + k]),
        );
        let linear = path.linearize(t);
        let local = window.linearize(u, knots.step());
        assert_eq!(local.first, 0);
        assert_eq!(linear.first, segment);
        let pose: Transform<World, Imu> = window.evaluate(u);
        assert_eq!(pose, path.evaluate(t));
        assert_eq!(pose, local.sample.pose);
        assert_eq!(local.rotation_jacobians, linear.rotation_jacobians);
        assert_eq!(local.angular.velocity_jacobians, linear.angular.velocity_jacobians);
        assert_eq!(local.angular.acceleration_jacobians, linear.angular.acceleration_jacobians);
        let velocity: In<World, _> = window.weighted_position(local.weights.velocity);
        assert_eq!(velocity, linear.sample.linear_velocity);
        assert_eq!(
            window.weighted_position(local.weights.acceleration),
            linear.sample.linear_acceleration
        );
        let omega: In<Imu, _> = window.sample(u, knots.step()).angular_velocity;
        assert_eq!(omega, linear.sample.angular_velocity);
    }
}

#[test]
fn last_knot_uses_the_last_segment() {
    let knots = Knots::new(0.0_f32, 0.5, 6);
    let path = Sim3Spline::new(knots, vec![Sim3::IDENTITY; knots.point_count()]);
    assert_eq!(path.knots().segment_count(), 3);
    assert_eq!(knots.try_locate(path.end()), Some(SegmentTime { segment: 2, u: 1.0 }));
    assert_eq!(path.try_evaluate(path.end()), Some(Sim3::IDENTITY));
}

#[test]
#[should_panic(expected = "invalid time interval")]
fn covering_rejects_nan_end_time() {
    let _ = Knots::covering(0.0, f64::NAN, 0.1);
}
