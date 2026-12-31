//! Batch kernels agree with the scalar types: bit for bit element-wise, to a few
//! ulp through a shared matrix. Lengths run past several SIMD widths so every
//! kernel also exercises its scalar tail.
#![cfg(feature = "alloc")]

mod common;

use common::{any_vector, rotation_vector, stress_angle, unit_quaternion};
use liebe_core::batch::{BatchScalar, MotorBatch, So3Batch, Vec3Batch};
use liebe_core::{LieGroup, Motor, Point, Scalar, So3, Vec3, Vector};
use proptest::collection::vec;
use proptest::prelude::*;

const MAX_LEN: usize = 41;

fn rotation() -> impl Strategy<Value = So3<f64>> {
    rotation_vector(stress_angle()).prop_map(So3::exp)
}

fn point() -> impl Strategy<Value = Vec3<f64>> {
    any_vector::<3>(10.0)
}

fn motor() -> impl Strategy<Value = Motor<f64>> {
    (rotation(), point()).prop_map(|(r, t)| Motor::new(r, t))
}

fn batch_of<T: Clone + core::fmt::Debug>(
    element: impl Strategy<Value = T>,
) -> impl Strategy<Value = Vec<T>> {
    vec(element, 0..MAX_LEN)
}

/// Quaternions on both hemispheres, including the `w = 0` tie-break cases.
fn any_quaternion() -> impl Strategy<Value = [f64; 4]> {
    prop_oneof![
        4 => unit_quaternion(),
        1 => unit_quaternion().prop_map(|[_, x, y, z]| Vector([0.0, x, y, z]).normalized().0),
        1 => Just([0.0, 0.0, -1.0, 0.0]),
        1 => Just([0.0, 0.0, 0.0, -1.0]),
        1 => Just([1.0, 0.0, 0.0, 0.0]),
    ]
}

/// `‖a − b‖∞ ≤ ulps · ε · scale`, where `scale` bounds the magnitude of the inputs:
/// rounding is relative to them, not to a result that may have cancelled.
fn assert_ulps(a: Vec3<f64>, b: Vec3<f64>, ulps: f64, scale: f64) {
    common::assert_close!(a, b, ulps * f64::EPSILON * scale);
}

proptest! {
    #[test]
    fn rotate_each_is_bitwise_scalar(pairs in batch_of((rotation(), point()))) {
        let rotations: So3Batch<f64> = pairs.iter().map(|&(r, _)| r).collect();
        let mut points: Vec3Batch<f64> = pairs.iter().map(|&(_, p)| p).collect();
        points.rotate_each(&rotations);
        for (i, &(r, p)) in pairs.iter().enumerate() {
            prop_assert_eq!(points.get(i), r * p);
        }
    }

    #[test]
    fn rotate_matches_scalar_to_a_few_ulp(r in rotation(), ps in batch_of(point())) {
        let mut points: Vec3Batch<f64> = ps.iter().copied().collect();
        points.rotate(r);
        for (i, &p) in ps.iter().enumerate() {
            assert_ulps(points.get(i), r * p, 8.0, p.max_abs());
        }
    }

    #[test]
    fn compose_is_bitwise_scalar(pairs in batch_of((rotation(), rotation()))) {
        let lhs: So3Batch<f64> = pairs.iter().map(|&(a, _)| a).collect();
        let rhs: So3Batch<f64> = pairs.iter().map(|&(_, b)| b).collect();
        let product = &lhs * &rhs;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            prop_assert_eq!(product.quaternion(i), (a * b).quaternion());
        }
    }

    #[test]
    fn exp_is_bitwise_scalar(omegas in batch_of(rotation_vector(stress_angle()))) {
        let batch = So3Batch::exp(&omegas.iter().copied().collect());
        for (i, &omega) in omegas.iter().enumerate() {
            prop_assert_eq!(batch.quaternion(i), So3::exp(omega).quaternion());
        }
    }

    #[test]
    fn log_is_bitwise_scalar(quaternions in batch_of(any_quaternion())) {
        let rotations: Vec<So3<f64>> = quaternions.iter().map(|&q| So3::from_quaternion(q)).collect();
        let logs = rotations.iter().copied().collect::<So3Batch<f64>>().log();
        for (i, r) in rotations.iter().enumerate() {
            prop_assert_eq!(logs.get(i), r.log());
        }
    }

    #[test]
    fn transform_each_is_bitwise_scalar(pairs in batch_of((motor(), point()))) {
        let motors: MotorBatch<f64> = pairs.iter().map(|&(m, _)| m).collect();
        let mut points: Vec3Batch<f64> = pairs.iter().map(|&(_, p)| p).collect();
        points.transform_each(&motors);
        for (i, &(m, p)) in pairs.iter().enumerate() {
            let expected = (m * Point::new(p[0], p[1], p[2])).parts().0;
            prop_assert_eq!(points.get(i), expected);
        }
    }

    #[test]
    fn transform_matches_scalar_to_a_few_ulp(m in motor(), ps in batch_of(point())) {
        let mut points: Vec3Batch<f64> = ps.iter().copied().collect();
        points.transform(m);
        for (i, &p) in ps.iter().enumerate() {
            let expected = (m * Point::new(p[0], p[1], p[2])).parts().0;
            assert_ulps(points.get(i), expected, 16.0, p.max_abs() + m.translation().max_abs());
        }
    }

    #[test]
    fn inverse_undoes_rotation(pairs in batch_of((rotation(), point()))) {
        let rotations: So3Batch<f64> = pairs.iter().map(|&(r, _)| r).collect();
        let mut points: Vec3Batch<f64> = pairs.iter().map(|&(_, p)| p).collect();
        points.rotate_each(&rotations);
        points.rotate_each(&rotations.inverse());
        for (i, &(_, p)) in pairs.iter().enumerate() {
            // Two quaternion rotations, each with two cross products.
            assert_ulps(points.get(i), p, 32.0, p.max_abs());
        }
    }

    #[test]
    fn aos_roundtrips(xs in vec(-10.0..10.0f64, 0..(3 * MAX_LEN)).prop_map(|mut v| { v.truncate(v.len() / 24 * 24); v })) {
        prop_assert_eq!(Vec3Batch::from_aos(&xs).to_aos(), xs.clone());
        prop_assert_eq!(MotorBatch::from_aos(&xs).to_aos(), xs);
    }
}

#[test]
fn collecting_filtered_rows_preserves_order_and_quaternion_signs() {
    let axes = [Vec3::<f64>::unit(0), Vec3::unit(1), Vec3::unit(2)];
    let rotations = axes.map(|Vector([x, y, z])| So3::from_quaternion([-0.0, -x, -y, -z]));
    let motors = [0, 1, 2].map(|i| Motor::new(rotations[i], axes[i]));
    let selected = || (0..3).rev().filter(|&i| i != 1);
    let vectors: Vec3Batch<_> = selected().map(|i| axes[i]).collect();
    let turns: So3Batch<_> = selected().map(|i| rotations[i]).collect();
    let motions: MotorBatch<_> = selected().map(|i| motors[i]).collect();
    assert_eq!((vectors.len(), turns.len(), motions.len()), (2, 2, 2));
    for (row, i) in [2, 0].into_iter().enumerate() {
        assert_eq!(vectors.get(row), axes[i]);
        assert_eq!(
            turns.quaternion(row).map(f64::to_bits),
            rotations[i].quaternion().map(f64::to_bits)
        );
        assert_eq!(
            motions.get(row).to_array().map(f64::to_bits),
            motors[i].to_array().map(f64::to_bits)
        );
    }
}

#[test]
fn motor_batch_preserves_raw_blade_coefficients() {
    let coefficients = [
        [2.0_f32, -0.0, 3.0, 4.0, -1.0, 6.0, 7.0, 8.0],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, f32::NAN],
    ];
    let motors: MotorBatch<_> = coefficients.into_iter().map(Motor::from_array).collect();
    for (i, expected) in coefficients.iter().enumerate() {
        assert_eq!(motors.get(i).to_array().map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
fn quaternion_aos_is_normalized_like_from_quaternion() {
    let aos = [2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0];
    let batch = So3Batch::from_aos(&aos);
    assert_eq!(batch.quaternion(0), So3::from_quaternion([2.0, 0.0, 0.0, 0.0]).quaternion());
    assert_eq!(batch.quaternion(1), So3::from_quaternion([0.0, 3.0, 4.0, 0.0]).quaternion());
    assert_eq!(batch.to_aos().len(), 8);
}

#[test]
fn half_turns_and_identity_are_bitwise_scalar() {
    use core::f64::consts::PI;
    let omegas = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(PI, 0.0, 0.0),
        Vec3::new(0.0, -PI, 0.0),
        Vec3::new(1e-300, 0.0, 0.0),
        Vec3::new(PI - 1e-12, 0.0, 0.0),
    ];
    let batch = So3Batch::exp(&omegas.iter().copied().collect());
    let logs = batch.log();
    for (i, &omega) in omegas.iter().enumerate() {
        let r = So3::exp(omega);
        assert_eq!(batch.quaternion(i), r.quaternion());
        assert_eq!(logs.get(i), r.log());
    }
}

#[test]
fn f32_kernels_are_bitwise_scalar() {
    let omegas: Vec<Vec3<f32>> =
        (0..37).map(|i| Vec3::new(0.1 * i as f32, -0.05 * i as f32, 0.3)).collect();
    let rotations: Vec<So3<f32>> = omegas.iter().map(|&w| So3::exp(w)).collect();
    let batch = So3Batch::exp(&omegas.iter().copied().collect());
    let logs = batch.log();
    let mut points: Vec3Batch<f32> = omegas.iter().map(|&w| w * 3.0).collect();
    points.rotate_each(&batch);
    for (i, r) in rotations.iter().enumerate() {
        assert_eq!(batch.quaternion(i), r.quaternion());
        assert_eq!(logs.get(i), r.log());
        assert_eq!(points.get(i), *r * (omegas[i] * 3.0));
    }
}

#[test]
fn transform_each_preserves_the_raw_sandwich_and_signed_zeros() {
    let rotation = So3::from_quaternion([-0.0, 0.0, -1.0, 0.0]);
    let rigid = Motor::new(rotation, Vec3::new(4.0, -2.0, 8.0));
    let scaled = Motor::from_array(rigid.to_array().map(|x| -2.0 * x));
    let motors = [Motor::IDENTITY, -rigid, rigid, scaled, -scaled];
    let p = Vec3::new(-0.0, 3.0, -4.0);
    let mut batch: Vec3Batch<_> = [p; 5].into_iter().collect();
    batch.transform_each(&motors.into_iter().collect());
    for (i, motor) in motors.into_iter().enumerate() {
        let Vector(expected) = (motor * Point::new(-0.0, 3.0, -4.0)).parts().0;
        assert_eq!(batch.get(i).0.map(f64::to_bits), expected.map(f64::to_bits));
    }
}

#[test]
fn f32_transform_each_matches_scalar_bits_including_the_tail() {
    let points: Vec<_> = (0..37).map(|i| Vec3::new(0.17 * i as f32, -0.31, -0.0)).collect();
    let motors: MotorBatch<_> =
        points.iter().map(|&p| Motor::new(So3::exp(Vec3::new(0.5, p[0], 0.3)), p)).collect();
    let mut batch: Vec3Batch<_> = points.iter().copied().collect();
    batch.transform_each(&motors);
    for (i, Vector([x, y, z])) in points.into_iter().enumerate() {
        let Vector(expected) = (motors.get(i) * Point::new(x, y, z)).parts().0;
        assert_eq!(batch.get(i).0.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
fn exp_preserves_signed_zeros_and_scalar_bits_across_the_sinc_switch() {
    fn check<S: BatchScalar, Bits: Eq + core::fmt::Debug>(
        switch: [S; 3],
        bits: impl Copy + Fn(S) -> Bits,
    ) {
        let [below, at, above] = switch;
        let half_angles = [S::ZERO, below, at, above, S::PI * S::HALF, S::PI, S::ONE, -at, -below];
        let omegas = half_angles.map(|half| Vec3::new(half * S::TWO, -S::ZERO, S::ZERO));
        let rotations = So3Batch::exp(&omegas.into_iter().collect());
        for (i, omega) in omegas.into_iter().enumerate() {
            let expected = So3::exp(omega).quaternion();
            assert_eq!(rotations.quaternion(i).map(bits), expected.map(bits), "{omega:?}");
        }
    }

    let low = f32::SMALL_EPS_LOW;
    check([low.next_down(), low, low.next_up()], f32::to_bits);
    let low = f64::SMALL_EPS_LOW;
    check([low.next_down(), low, low.next_up()], f64::to_bits);
}

#[test]
fn log_preserves_scalar_bits_across_hemispheres_and_the_atan2_switch() {
    fn check<S: BatchScalar, Bits: Eq + core::fmt::Debug>(
        switch: [S; 3],
        bits: impl Copy + Fn(S) -> Bits,
    ) {
        let [below, at, above] = switch;
        let zero = S::ZERO;
        let one = S::ONE;
        let rotations = [
            [one, zero, -zero, zero],
            [one, below, zero, -zero],
            [one, at, -zero, zero],
            [-one, -above, -zero, zero],
            [zero, -one, zero, -zero],
            [-zero, zero, -one, zero],
            [-zero, -zero, zero, -one],
            [-one, one, one, -one],
            [-one, -zero, zero, -zero],
        ]
        .map(So3::from_quaternion);
        let logs = rotations.into_iter().collect::<So3Batch<_>>().log();
        for (i, rotation) in rotations.into_iter().enumerate() {
            assert_eq!(logs.get(i).0.map(bits), rotation.log().0.map(bits), "{rotation:?}");
        }
    }

    let low = f32::SMALL_EPS_LOW;
    check([low.next_down(), low, low.next_up()], f32::to_bits);
    let low = f64::SMALL_EPS_LOW;
    check([low.next_down(), low, low.next_up()], f64::to_bits);
}

#[test]
fn exp_and_log_keep_nonfinite_inputs_in_their_own_lanes() {
    let angles = [0.0_f32, f32::NAN, -2.0, 1e10, f32::INFINITY, 4.0, -0.0, 3.0, f32::NEG_INFINITY];
    let omegas = angles.map(|theta| Vec3::new(theta, -0.0, 0.25));
    let rotations = So3Batch::exp(&omegas.into_iter().collect());
    let logs = rotations.log();
    for (i, omega) in omegas.into_iter().enumerate() {
        if angles[i].is_finite() {
            let rotation = So3::exp(omega);
            assert_eq!(
                rotations.quaternion(i).map(f32::to_bits),
                rotation.quaternion().map(f32::to_bits)
            );
            assert_eq!(logs.get(i).0.map(f32::to_bits), rotation.log().0.map(f32::to_bits));
        } else {
            assert!(rotations.quaternion(i).into_iter().all(f32::is_nan));
            assert!(logs.get(i).0.into_iter().all(f32::is_nan));
        }
    }
}
