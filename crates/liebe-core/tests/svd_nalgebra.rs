//! `Mat3::svd` (one-sided Jacobi) against nalgebra's bidiagonal SVD.
//!
//! A backward-stable SVD perturbs each singular value by at most `c ε σ₁`, so singular
//! values are compared relative to `σ₁`, never relative to the small ones.

mod common;
pub mod reference;

use common::assert_close;
use liebe_core::{Mat3, Matrix, Vector};
use proptest::prelude::*;
use reference::*;

/// Matrices that stress an SVD: generic, rank 2/1/0, repeated singular values, and
/// entries spanning twelve decades.
fn matrix() -> impl Strategy<Value = Mat3<f64>> {
    let generic = (proptest::array::uniform9(-1.0..=1.0f64), magnitude())
        .prop_map(|(e, r)| Matrix::from_fn(|i, j| e[3 * i + j] * r));
    // A diag(σ) B with rotations A, B and the last `rank_drop` singular values zeroed.
    let deficient =
        (quaternion(), quaternion(), proptest::array::uniform3(0.1..=1.0f64), 1usize..=3).prop_map(
            |(a, b, sigma, rank_drop)| {
                let sigma = Vector::from_fn(|k| if k + rank_drop >= 3 { 0.0 } else { sigma[k] });
                rotation(a) * Matrix::diagonal(&sigma) * rotation(b)
            },
        );
    let repeated = (quaternion(), quaternion(), magnitude(), prop_oneof![Just(1.0), Just(-1.0)])
        .prop_map(|(a, b, c, sign)| {
            let (ra, rb) = (rotation(a), rotation(b));
            ra * Matrix::diagonal(&Vector([c, c, sign * c])) * rb
        });
    prop_oneof![generic, deficient, repeated, Just(Matrix::zeros())]
}

fn rotation(q: [f64; 4]) -> Mat3<f64> {
    mat(na_quaternion(q).to_rotation_matrix().matrix())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// Singular values agree with nalgebra's, relative to `σ₁`.
    #[test]
    fn singular_values_match_nalgebra_relative_to_the_largest(m in matrix()) {
        let ours = m.svd().sigma();
        let mut reference: [f64; 3] = na_mat(&m).singular_values().into();
        reference.sort_by(|a, b| b.total_cmp(a));
        let sigma1 = Vector([reference[0], f64::MIN_POSITIVE]).max_abs();
        assert_close!(ours.map(|s| s / sigma1), Vector(reference).map(|s| s / sigma1), ulps(32.0));
    }

    /// `U diag(σ) Vᵀ` reconstructs `M` to working precision relative to `σ₁`.
    #[test]
    fn decomposition_reconstructs_the_input_matrix(m in matrix()) {
        let svd = m.svd();
        let rebuilt = svd.u() * Matrix::diagonal(&svd.sigma()) * svd.v().transpose();
        let sigma1 = Vector([svd.sigma()[0], f64::MIN_POSITIVE]).max_abs();
        assert_close!((rebuilt - m) * (1.0 / sigma1), Mat3::zeros(), ulps(32.0));
    }

    /// `U` and `V` are orthogonal, also for rank-deficient and zero matrices.
    #[test]
    fn factors_are_orthogonal(m in matrix()) {
        let svd = m.svd();
        for f in [svd.u(), svd.v()] {
            assert_close!(f.transpose() * f, Mat3::identity(), ulps(32.0));
        }
    }

    /// Singular values are sorted and non-negative.
    #[test]
    fn singular_values_are_nonnegative_and_descending(m in matrix()) {
        let [a, b, c] = m.svd().sigma().0;
        prop_assert!(a >= b && b >= c && c >= 0.0, "σ = {:?}", [a, b, c]);
    }
}

#[test]
fn jacobi_ratio_overflow_keeps_the_resolved_singular_values() {
    fn check<S: liebe_core::Scalar>(small: S) {
        let second = S::lit(0.1);
        let matrix =
            Matrix([[S::ONE, S::ZERO, S::ZERO], [S::ZERO, second, small], [S::ZERO, small, small]]);
        let svd = matrix.svd();
        let recovered = svd.u() * Matrix::diagonal(&svd.sigma()) * svd.v().transpose();
        // A perturbation of one ulp at σ₁ = 1 can erase σ₃ altogether in both
        // precisions. The reported singular value must still be nonnegative.
        assert!((recovered - matrix).max_abs() <= S::EPSILON);
        assert_eq!(svd.sigma()[0], S::ONE);
        assert!((svd.sigma()[1] - second).abs() <= S::EPSILON);
        assert!(S::ZERO <= svd.sigma()[2] && svd.sigma()[2] <= S::EPSILON);
    }
    check(1e-311_f64);
    check(1e-42_f32);
}
