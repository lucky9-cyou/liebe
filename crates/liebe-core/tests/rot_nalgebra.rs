//! `Rot6D` / `Rot9D` against reference projections built from nalgebra.

mod common;
pub mod reference;

use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{Mat3, Matrix};
use nalgebra as na;
use proptest::prelude::*;
use reference::*;

/// Classical Gram–Schmidt in nalgebra: `[b₁, b₂, b₁ × b₂]`.
fn gram_schmidt(a1: na::Vector3<f64>, a2: na::Vector3<f64>) -> na::Matrix3<f64> {
    let b1 = a1.normalize();
    let b2 = (a2 - b1 * b1.dot(&a2)).normalize();
    na::Matrix3::from_columns(&[b1, b2, b1.cross(&b2)])
}

/// The closest rotation to `m` in Frobenius norm, from nalgebra's SVD.
fn closest_rotation(m: &na::Matrix3<f64>) -> na::Matrix3<f64> {
    let svd = m.svd(true, true);
    let (u, v_t) = (svd.u.unwrap(), svd.v_t.unwrap());
    let d = (u * v_t).determinant().signum();
    u * na::Matrix3::from_diagonal(&na::Vector3::new(1.0, 1.0, d)) * v_t
}

/// Two well-separated columns (`|sin ∠(a₁, a₂)| ≥ 0.1`) at wide magnitudes.
fn columns() -> impl Strategy<Value = (na::Vector3<f64>, na::Vector3<f64>)> {
    (wide_vector(), wide_vector())
        .prop_map(|(a, b)| (na_vec(a), na_vec(b)))
        .prop_filter("separated", |(a, b)| a.cross(b).norm() >= 0.1 * a.norm() * b.norm())
}

/// Generic matrices with a clear gap `σ₂ + d σ₃ ≥ 0.1 σ₁`, so the projection is unique.
fn projectable() -> impl Strategy<Value = Mat3<f64>> {
    (proptest::array::uniform9(-1.0..=1.0f64), magnitude())
        .prop_map(|(e, r)| Matrix::from_fn(|i, j| e[3 * i + j] * r))
        .prop_filter("well-separated", |m| {
            let svd = na_mat(m).svd(false, false);
            let mut s: [f64; 3] = svd.singular_values.into();
            s.sort_by(|a, b| b.total_cmp(a));
            let d = na_mat(m).determinant().signum();
            s[1] + d * s[2] >= 0.1 * s[0]
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// `Rot6D` agrees with textbook Gram–Schmidt on well-conditioned inputs.
    #[test]
    fn rot6d_matches_gram_schmidt((a1, a2) in columns()) {
        let ours = Rot6D::new(vec(&a1), vec(&a2)).to_matrix();
        assert_close(flat(&ours), flat(&mat(&gram_schmidt(a1, a2))), ulps(64.0));
    }

    /// `Rot9D` agrees with the nalgebra-SVD closest rotation. The projection amplifies
    /// rounding by `σ₁/(σ₂ + dσ₃) ≤ 10`, so each side may be off by ~10× its SVD's ulps.
    #[test]
    fn rot9d_matches_closest_rotation(m in projectable()) {
        let ours = Rot9D(m).to_matrix();
        assert_close(flat(&ours), flat(&mat(&closest_rotation(&na_mat(&m)))), ulps(256.0));
    }

    /// `Rot6D::from_matrix` followed by `to_matrix` is the identity on rotations.
    #[test]
    fn rot6d_roundtrips_rotations(q in quaternion()) {
        let r = mat(unit_quaternion(q).to_rotation_matrix().matrix());
        assert_close(flat(&Rot6D::from_matrix(&r).to_matrix()), flat(&r), ulps(8.0));
    }
}
