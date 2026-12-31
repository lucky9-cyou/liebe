//! Fixed-size vector and matrix operations over both scalar precisions.

use liebe_core::linalg::max_abs;
use liebe_core::{Matrix, Scalar, Vec3, Vector};
use proptest::prelude::*;

proptest! {
    #[test]
    fn segments_recover_both_inputs_bit_for_bit(a in any::<[u32; 3]>(), b in any::<[u32; 4]>()) {
        let v: Vector<f32, 7> =
            Vector::concat(Vector(a.map(f32::from_bits)), Vector(b.map(f32::from_bits)));
        prop_assert_eq!(v.segment::<3>(0).0.map(f32::to_bits), a);
        prop_assert_eq!(v.segment::<4>(3).0.map(f32::to_bits), b);
    }

    #[test]
    fn set_column_changes_only_the_requested_column(
        entries in any::<[[u64; 3]; 5]>(), column in any::<[u64; 5]>(), j in 0..3usize,
    ) {
        let mut m = Matrix(entries.map(|row| row.map(f64::from_bits)));
        let v = Vector(column.map(f64::from_bits));
        m.set_column(j, &v);
        prop_assert_eq!(v.to_column().column(0).0.map(f64::to_bits), column);
        for k in 0..3 {
            let expected = if k == j { column } else { entries.map(|row| row[k]) };
            prop_assert_eq!(m.column(k).0.map(f64::to_bits), expected);
        }
    }
}

#[test]
fn concatenating_empty_vectors_preserves_the_other_operand() {
    const EMPTY: Vector<f32, 0> = Vector::zeros();
    let a = Vector([1.0, -2.0]);
    assert_eq!(Vector::concat(EMPTY, a), a);
    assert_eq!(Vector::concat(a, EMPTY), a);
    assert_eq!(Vector::concat(EMPTY, EMPTY), EMPTY);
    assert_eq!(EMPTY.to_column().column(0), EMPTY);
}

#[test]
fn any_perpendicular_is_unit_and_orthogonal_at_every_scale() {
    fn check<S: Scalar>() {
        assert_eq!(Vec3::<S>::zeros().any_perpendicular(), Vec3::unit(0));
        for d in [
            Vec3::unit(0),
            -Vec3::unit(1),
            Vec3::unit(2),
            Vec3::new(S::ONE, -S::ONE, S::ONE),
            Vec3::new(S::HALF, S::ONE, -S::ONE),
            Vec3::new(-S::ONE, S::HALF, S::ONE),
            Vec3::new(S::ONE, -S::ONE, S::HALF),
        ] {
            for scale in [S::TWO * S::MIN_POSITIVE * S::EPSILON, S::ONE, S::MAX] {
                let p = (d * scale).any_perpendicular();
                // Two nonzero components contribute to each dot product.
                let tolerance = S::lit(4.0) * S::EPSILON;
                assert!(d.dot(&p).abs() <= tolerance);
                assert!((p.norm() - S::ONE).abs() <= tolerance);
            }
        }
        for x in [S::INFINITY, S::lit(f64::NAN)] {
            assert!(!Vec3::new(x, S::ONE, S::ZERO).any_perpendicular().is_finite());
        }
    }
    check::<f32>();
    check::<f64>();
}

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
