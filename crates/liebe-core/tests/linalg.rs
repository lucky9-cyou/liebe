//! Finite checks and scale-independent vector norms.

use liebe_core::linalg::max_abs;
use liebe_core::{Matrix, Scalar, Vector};

#[test]
fn any_nan_poisons_a_maximum_even_beside_infinity() {
    for nan in 0..3 {
        let mut x = Vector([1.0, -3.0, f64::INFINITY]);
        x[nan] = f64::NAN;
        assert!(!x.is_finite());
        assert!(x.max_abs().is_nan());
        assert!(x.scaled_norm().is_nan());
        assert!(Matrix([x.0]).max_abs().is_nan());
        assert!(max_abs(x.0).is_nan());
    }
}

#[test]
fn the_empty_vector_has_zero_norm() {
    let empty = Vector::<f32, 0>::zeros();
    assert!(empty.is_finite());
    assert_eq!(empty.max_abs(), 0.0);
    assert_eq!(empty.scaled_norm(), 0.0);
}

#[test]
fn the_scaled_norm_preserves_infinite_magnitude() {
    let x = Vector([f64::NEG_INFINITY, 1.0]);
    assert!(!x.is_finite());
    assert_eq!(x.max_abs(), f64::INFINITY);
    assert_eq!(x.scaled_norm(), f64::INFINITY);
}

#[test]
fn the_scaled_norm_preserves_pythagorean_triples_across_the_exponent_range() {
    fn check<S: Scalar>() {
        let three = S::lit(3.0);
        let four = S::lit(4.0);
        let five = S::lit(5.0);
        // Multiplying the triple by a binary power makes both ratios exact.
        for scale in
            [S::ZERO, S::MIN_POSITIVE * S::EPSILON, S::ONE, S::ONE / S::MIN_POSITIVE * S::HALF]
        {
            let v = Vector([three, -four]) * scale;
            assert!(v.is_finite());
            assert_eq!(v.max_abs(), four * scale);
            assert_eq!(v.scaled_norm(), five * scale);
        }
    }
    check::<f32>();
    check::<f64>();
}
