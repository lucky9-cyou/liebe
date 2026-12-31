//! Checked input boundaries for rotations, rigid motions and similarities.

mod common;

use common::{any_vector, assert_close, unit_quaternion};
use liebe_core::{LieGroup, Motor, Scalar, Se3, Sim3, So3, Vec3, Vector};
use proptest::prelude::*;

proptest! {
    #[test]
    fn checked_quaternion_preserves_direction_across_scales(
        q in unit_quaternion(),
        exponent in -1022i32..=1023,
    ) {
        let scale = 2.0_f64.powi(exponent);
        let rotation = So3::try_from_quaternion(q.map(|x| x * scale)).expect("finite nonzero q");
        // Allow for scaling, the four-term dot product and both normalizations.
        assert_close!(Vector(rotation.quaternion()), Vector(q), 8.0 * f64::EPSILON);
    }

    #[test]
    fn checked_motor_round_trip_preserves_the_representative(xi in any_vector::<6>(1.0)) {
        let motion = Se3::exp(xi);
        assert_eq!(Se3::try_from_motor(motion.motor()), Some(motion));
    }
}

#[test]
fn quaternion_normalization_spans_the_full_exponent_range() {
    fn check<S: Scalar>() {
        let smallest = S::MIN_POSITIVE * S::EPSILON;
        for x in [smallest, S::MIN_POSITIVE, S::ONE, S::MAX] {
            // All ratios and the resulting unit quaternion are exact in binary.
            let rotation = So3::try_from_quaternion([-x, x, -x, x]).expect("finite nonzero q");
            assert_eq!(rotation.quaternion(), [-S::HALF, S::HALF, -S::HALF, S::HALF]);
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn checked_quaternion_keeps_the_direct_normalization_bits() {
    // Dividing by seven first would introduce a second rounding step.
    let q = [1.0, 3.0, 5.0, -7.0];
    for scale in [1.0_f64, 1e-150, 1e150] {
        let q = q.map(|x| x * scale);
        let checked = So3::try_from_quaternion(q).expect("finite nonzero q");
        assert_eq!(
            checked.quaternion().map(f64::to_bits),
            So3::from_quaternion(q).quaternion().map(f64::to_bits)
        );
    }
    for scale in [1.0_f32, 1e-18, 1e18] {
        let q = [1.0, 3.0, 5.0, -7.0].map(|x| x * scale);
        let checked = So3::try_from_quaternion(q).expect("finite nonzero q");
        assert_eq!(
            checked.quaternion().map(f32::to_bits),
            So3::from_quaternion(q).quaternion().map(f32::to_bits)
        );
    }
}

#[test]
fn quaternion_rejects_zero_and_nonfinite_components() {
    fn check<S: Scalar>() {
        assert!(So3::try_from_quaternion([S::ZERO; 4]).is_none());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for i in 0..4 {
                let mut q = [S::ONE; 4];
                q[i] = S::lit(invalid);
                assert!(So3::try_from_quaternion(q).is_none());
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn motor_checks_both_study_residuals_without_projecting() {
    fn check<S: Scalar>() {
        let motor = |s, c| Motor::from_parts(s, Vec3::zeros(), c, Vec3::unit(0));
        for beta in [-S::STUDY_TOL, S::STUDY_TOL] {
            let m = motor(S::ONE, beta);
            assert_eq!(Se3::try_from_motor(m).map(|g| g.motor()), Some(m));
            assert!(Se3::try_from_motor(motor(S::ONE, S::TWO * beta)).is_none());
            assert!(Se3::try_from_motor(motor(S::ONE + beta, S::ZERO)).is_none());
        }
        assert!(Se3::try_from_motor(motor(S::ZERO, S::ZERO)).is_none());
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn study_check_retains_small_terms_between_cancelling_products() {
    fn check<S: Scalar>(large: S) {
        let b = Vector([-S::HALF; 3]);
        let m = Vec3::new(large, S::ONE, -large);
        // With q = (½, ½, ½, ½) the two large terms cancel, leaving β = (c + 1)/2.
        let invalid = Motor::from_parts(S::HALF, b, S::ZERO, m);
        assert!(Se3::try_from_motor(invalid).is_none());
        assert_eq!(invalid.study_residuals(), [S::ZERO, S::HALF]);

        let valid = Motor::from_parts(S::HALF, b, -S::ONE, m);
        assert_eq!(valid.study_residuals(), [S::ZERO; 2]);
        assert_eq!(Se3::try_from_motor(valid).map(|g| g.motor()), Some(valid));
    }
    check(1e8_f32);
    check(1e16_f64);
}

#[test]
fn study_projection_and_inverse_preserve_exact_cancellation() {
    fn check<S: Scalar>(large: S) {
        let unit = Motor::from_parts(
            S::HALF,
            Vector([-S::HALF; 3]),
            -S::ONE,
            Vec3::new(large, S::ONE, -large),
        );
        // β = (−1 + L + 1 − L)/2 = 0. At scale ε, n² is lost in n² − 1.
        for scale in [S::ONE, S::EPSILON] {
            let motor = Motor::from_array(unit.to_array().map(|x| x * scale));
            let inverse = Motor::from_array(unit.reverse().to_array().map(|x| x / scale));
            assert_eq!((motor.normalized(), motor.inverse()), (unit, inverse));
        }
    }
    check(1e8_f32);
    check(1e16_f64);
}

#[test]
fn study_check_retains_the_roundoff_of_a_product() {
    fn check<S: Scalar>() {
        let epsilon = S::EPSILON;
        let scale = S::ONE / epsilon.squared();
        // β = ((1 + ε)(1 − ε) − 1)/(2ε²) = −½ even though (1 + ε)(1 − ε) rounds to one.
        let motor = Motor::from_parts(
            S::HALF * (S::ONE + epsilon),
            Vector([-S::HALF; 3]),
            (S::ONE - epsilon) * scale,
            Vec3::new(-scale, S::ZERO, S::ZERO),
        );
        assert!(Se3::try_from_motor(motor).is_none());
        let [_, beta] = motor.study_residuals();
        assert_eq!(beta, -S::HALF);
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn study_check_keeps_small_terms_when_product_errors_also_cancel() {
    // The equal products 0.7 × 10⁸⁰ also have equal rounding errors much larger than 0.1.
    let motor =
        Motor::from_parts(0.7_f64, Vec3::new(0.1, 0.7, 0.1), 1e80, Vec3::new(1.0, 1e80, 0.0));
    assert!(Se3::try_from_motor(motor).is_none());
    let [_, beta] = motor.study_residuals();
    assert_eq!(beta, -0.1);
}

#[test]
fn motor_requires_finite_representable_motion() {
    fn check<S: Scalar>() {
        let motor =
            |x| Motor::from_parts(S::ONE, Vec3::zeros(), S::ZERO, Vec3::new(x, S::ZERO, S::ZERO));
        for x in [S::lit(f64::NAN), S::lit(f64::INFINITY), S::MAX] {
            assert!(Se3::try_from_motor(motor(x)).is_none());
        }
        let motion = Se3::try_from_motor(motor(-S::MAX * S::HALF)).expect("finite translation");
        assert_eq!(motion.translation(), Vec3::new(S::MAX, S::ZERO, S::ZERO));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn similarity_accepts_exactly_positive_finite_scales() {
    fn check<S: Scalar>() {
        let rotation = So3::IDENTITY;
        let translation = Vec3::unit(0);
        for scale in [S::MIN_POSITIVE * S::EPSILON, S::ONE, S::MAX] {
            assert_eq!(
                Sim3::try_new(rotation, translation, scale),
                Some(Sim3::new(rotation, translation, scale))
            );
        }
        for scale in [S::ZERO, -S::ONE, S::lit(f64::NAN), S::lit(f64::INFINITY)] {
            assert!(Sim3::try_new(rotation, translation, scale).is_none());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn similarity_rejects_nonfinite_rotation_and_translation() {
    fn check<S: Scalar>() {
        for x in [S::lit(f64::NAN), S::lit(f64::INFINITY)] {
            let v = Vec3::new(S::ONE, x, S::ZERO);
            assert!(Sim3::try_new(So3::IDENTITY, v, S::ONE).is_none());
            assert!(Sim3::try_new(So3::exp(v), Vec3::zeros(), S::ONE).is_none());
        }
    }
    check::<f32>();
    check::<f64>();
}
