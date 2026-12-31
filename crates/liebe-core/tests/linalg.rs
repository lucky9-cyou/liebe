//! Fixed-size vector and matrix operations over both scalar precisions.

use liebe_core::linalg::max_abs;
use liebe_core::{Mat3, Matrix, Scalar, Vec3, Vector};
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
    const TAIL: Vector<f32, 0> = EMPTY.segment(usize::MAX);
    let a = Vector([1.0, -2.0]);
    assert_eq!(Vector::concat(EMPTY, a), a);
    assert_eq!(Vector::concat(a, EMPTY), a);
    assert_eq!(Vector::concat(EMPTY, EMPTY), EMPTY);
    assert_eq!(TAIL, EMPTY);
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

fn matrix<S: Scalar>(rows: [[f64; 3]; 3]) -> Mat3<S> {
    Matrix(rows.map(|row| row.map(S::lit)))
}

#[test]
fn inverse_and_solve_agree_with_pivoted_lu() {
    fn check<S: Scalar>() {
        // Nonsymmetric with a zero leading diagonal and negative determinant.
        let a = Matrix([[0., 2., 1.], [3., -1., 1.], [1., 1., 4.]]);
        let b = Vector([2., 3., -1.]);
        let lu = nalgebra::Matrix3::from_fn(|i, j| a[i][j]).lu();
        let reference = lu.try_inverse().unwrap();
        let rhs = nalgebra::Vector3::from(b.0);
        let solution = lu.solve(&rhs).unwrap();
        let (a, b) = (matrix::<S>(a.0), Vector(b.0.map(S::lit)));
        let inverse = a.try_inverse().unwrap();
        let x = a.solve(b).unwrap();
        // The inverse and solution have magnitude below two. Allow eight
        // rounding errors each for the reference and the scaled cofactors.
        let tolerance = S::lit(16.) * S::EPSILON;
        assert!(
            (inverse - Matrix::from_fn(|i, j| S::lit(reference[(i, j)]))).max_abs() <= tolerance
        );
        assert!((x - Vector::from_fn(|i| S::lit(solution[i]))).max_abs() <= tolerance);
        assert!((a * inverse - Matrix::identity()).max_abs() <= tolerance);
        assert!((inverse * a - Matrix::identity()).max_abs() <= tolerance);
        assert!((a * x - b).max_abs() <= tolerance);
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn cramer_handles_independent_row_scales() {
    fn check<S: Scalar>() {
        let small = S::MIN_POSITIVE;
        let large = S::ONE / small;
        let x = Vector([S::ONE, -S::ONE, S::HALF]);
        let a = matrix::<S>([[1., 1., 0.], [0., 1., 1.], [1., 0., 1.]]);
        for scales in [[small; 3], [large; 3], [small, S::ONE, large]] {
            let m = Matrix::diagonal(&Vector(scales)) * a;
            // All entries and the inverse are exact binary fractions.
            assert_eq!(m.solve(m * x), Some(x));
            assert_eq!(m.try_inverse().unwrap() * m, Matrix::identity());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn a_solution_can_fit_when_the_inverse_overflows() {
    fn check<S: Scalar>() {
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let a = Mat3::identity() * tiny;
        assert!(a.try_inverse().is_none());
        assert_eq!(a.solve(Vector([tiny; 3])), Some(Vector([S::ONE; 3])));
        assert!(a.solve(Vector::unit(1)).is_none());
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn cramer_rejects_singular_and_non_finite_inputs() {
    fn check<S: Scalar>() {
        let x = Vector::unit(1);
        for a in [
            Matrix::zeros(),
            matrix::<S>([[0.2, -0.8, 0.4], [2.5, 0.7, 3.5], [0.2, -0.8, 0.4]]),
            matrix::<S>([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]),
        ] {
            assert!(a.try_inverse().is_none());
            assert!(a.solve(x).is_none());
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut m = Matrix::identity();
            m[1][2] = S::lit(bad);
            assert!(m.try_inverse().is_none());
            assert!(m.solve(x).is_none());
            assert!(Matrix::identity().solve(Vector([S::lit(bad); 3])).is_none());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn two_small_singular_values_remain_resolvable() {
    fn check<S: Scalar>() {
        // det = δ², lost in the rounded cofactor (1 + δ)² − 1.
        let delta = S::lit(64.) * S::EPSILON;
        let mut a = Matrix([[S::ONE; 3]; 3]);
        a[1][1] += delta;
        a[2][2] += delta;
        let inverse = a.try_inverse().unwrap();
        assert_eq!(inverse * a, Matrix::identity());
        assert_eq!(a.solve(a.column(0)), Some(Vector::unit(0)));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn cramer_resolves_nearly_parallel_rows_above_the_determinant_roundoff_scale() {
    fn check<S: Scalar>() {
        // det = δ² ≈ 18.5ε. Rounding (1 + δ)² before subtracting 1
        // loses nearly half an ulp of that product.
        let mut a = Matrix([[S::ONE; 3]; 3]);
        let delta = S::lit(4.3) * S::EPSILON.sqrt();
        a[1][1] += delta;
        a[2][2] += delta;
        let delta = a[1][1] - S::ONE;
        // κ∞ = (3 + δ)(1 + 4/δ). Check the solve and the exact inverse
        // entry 1/δ to within the scale of the amplified input rounding.
        let bound = S::lit(16.) * S::EPSILON / delta;
        let x = a.solve(a.column(1)).unwrap();
        assert!((x - Vector::unit(1)).max_abs() <= bound, "solution {x:?}, bound {bound:?}");
        let inverse = a.try_inverse().unwrap();
        assert!((inverse[1][1] * delta - S::ONE).abs() <= bound);
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn scaling_a_large_rhs_keeps_the_small_equations_intact() {
    fn check<S: Scalar>() {
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let a = Mat3::diagonal(&Vector([S::lit(0.75), S::MIN_POSITIVE, S::ONE]));
        let b = Vector([S::lit(0.625) * S::MAX, tiny, tiny]);
        // D b overflows in the first row, while the last two rows are exact.
        let [large, small, least] = a.solve(b).unwrap().0;
        assert!((large * S::lit(0.75) - b[0]).abs() <= b[0] * S::EPSILON);
        assert_eq!(small, S::EPSILON);
        assert_eq!(least, tiny);
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn cancellation_after_an_overflowing_partial_dot_product() {
    fn check<S: Scalar>() {
        let a = matrix::<S>([[1., 1., 0.], [0., 1., 1.], [0., 0., 1.]]);
        let b = Vector([S::MAX, -S::MAX, -S::MAX]);
        // The first row of the inverse gives MAX + MAX − MAX.
        assert_eq!(a.solve(b), Some(Vector([S::MAX, S::ZERO, -S::MAX])));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn tiny_numerators_do_not_erase_a_representable_solution() {
    fn check<S: Scalar>() {
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let a = Mat3::diagonal(&Vector([tiny, S::ONE, S::ONE]));
        // The last two Cramer numerators underflow before division.
        let b = Vector([tiny, tiny, -tiny]);
        assert_eq!(a.solve(b), Some(Vector([S::ONE, tiny, -tiny])));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn tangent_basis_is_right_handed_at_both_poles_and_the_seam() {
    let x = Vector::<f64, 3>::unit(0);
    let z = Vector::unit(2);
    for normal in [z, -z, x, -x, Vector([1.0, -2.0, 3.0]).normalized()] {
        let basis = normal.tangent_basis();
        // Allow for the two products in each entry and the final dot or cross product.
        assert!((basis.transpose() * basis - Matrix::identity()).max_abs() <= 8.0 * f64::EPSILON);
        assert!((basis.column(0).cross(&basis.column(1)) - normal).max_abs() <= 8.0 * f64::EPSILON);
    }
}

#[test]
fn tangent_basis_checks_the_unit_normal_in_debug_builds() {
    for z in [0.0, 2.0, f64::INFINITY, f64::NAN] {
        let normal = Vector([0.0, 0.0, z]);
        let result = std::panic::catch_unwind(|| normal.tangent_basis());
        assert_eq!(result.is_err(), cfg!(debug_assertions), "normal = {normal:?}");
    }
}

#[test]
fn unit_norm_allows_only_roundoff_in_the_squared_length() {
    fn check<S: Scalar>() {
        let z = Vector::<S, 3>::unit(2);
        for sign in [-S::ONE, S::ONE] {
            assert!((z * (S::ONE + sign * S::lit(16.0) * S::EPSILON)).is_unit());
            assert!(!(z * (S::ONE + sign * S::lit(17.0) * S::EPSILON)).is_unit());
        }
        assert!(!(z * S::lit(f64::NAN)).is_unit());
        assert!(!(z * S::MAX).is_unit());
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn a_small_entry_survives_scaling_beside_a_large_pivot() {
    fn check<S: Scalar>() {
        let m = S::MIN_POSITIVE;
        let (o, z) = (S::ONE, S::ZERO);
        // Scaling the first row by 1/h would erase its second entry.
        // The larger pivot also makes the scale itself subnormal.
        for h in [o / m, S::TWO / m] {
            let a = Matrix([[h, m, z], [z, m, z], [z, z, o]]);
            let inverse = Matrix([[o / h, -o / h, z], [z, o / m, z], [z, z, o]]);
            assert_eq!(a.try_inverse(), Some(inverse));
            assert_eq!(a.solve(Vector::unit(1)), Some(inverse.column(1)));
            assert_eq!(a * inverse, Mat3::identity());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn a_tiny_cofactor_can_give_a_normal_inverse_entry() {
    fn check<S: Scalar>() {
        let m = S::MIN_POSITIVE;
        let h = S::ONE / m;
        let (o, z) = (S::ONE, S::ZERO);
        // The top right entry of adj(D A) is m². Its column scale 1/m
        // brings the inverse entry back into the normal range.
        let a = Matrix([[h, o, z], [z, o, m], [z, z, m]]);
        let inverse = Matrix([[m, -m, m], [z, o, -o], [z, z, h]]);
        assert_eq!(a.try_inverse(), Some(inverse));
        assert_eq!(a.solve(Vector::unit(2)), Some(inverse.column(2)));
        assert_eq!(a * inverse, Mat3::identity());
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn scaling_the_rhs_preserves_odd_subnormal_multiples() {
    fn check<S: Scalar>() {
        let a = matrix::<S>([[2., 1., 0.], [1., 1., 0.], [0., 0., 1.]]);
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        // Multiplying by the row scale 1/2 rounds both odd multiples.
        for t in [tiny, S::lit(3.) * tiny] {
            let b = Vector([t, S::ZERO, S::ZERO]);
            assert_eq!(a.solve(b), Some(Vector([t, -t, S::ZERO])));
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn normalization_returns_a_unit_direction_even_if_the_norm_is_unrepresentable() {
    fn check<S: Scalar>() {
        let least = S::MIN_POSITIVE * S::EPSILON;
        let unit = S::ONE / S::TWO.sqrt();
        for s in [least, least.sqrt() * S::lit(1.25), S::MAX] {
            assert_eq!(Vector([s, -s]).normalized(), Vector([unit, -unit]));
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn cancelling_large_terms_preserves_a_small_remainder() {
    fn check<S: Scalar>() {
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let a = matrix::<S>([[1., 1., 0.], [0., 1., 1.], [0., 0., 1.]]);
        // x₀ = b₀ − b₁ + b₂, with all three terms exactly representable.
        for t in [tiny, S::ONE] {
            let b = Vector([S::MAX, S::MAX, t]);
            assert_eq!(a.solve(b), Some(Vector([t, S::MAX, t])));
            let b = Vector([t, S::MAX, S::MAX]);
            assert_eq!(a.solve(b), Some(Vector([t, S::ZERO, S::MAX])));
        }
    }
    check::<f32>();
    check::<f64>();
}
