//! `So3` against nalgebra's `UnitQuaternion`/`Rotation3` and against independent formulas.
//!
//! Tolerances are in ulps at magnitude 1. Both libraries round each operation once,
//! so a handful of ulps covers honest differences; anything beyond is a real disagreement.

mod common;
pub mod reference;

use common::assert_close;
use liebe_core::{LieGroup, LieJacobian, So3, Vector};
use nalgebra as na;
use proptest::prelude::*;
use reference::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// `exp` agrees with nalgebra's `from_scaled_axis` (`(cos θ/2, sin θ/2 · axis)`).
    #[test]
    fn exp_matches_from_scaled_axis(omega in stress_rotation_vector()) {
        let reference = na::UnitQuaternion::from_scaled_axis(na_vec(omega));
        assert_same_rotation(So3::exp(omega).quaternion(), wxyz(&reference), ulps(8.0));
    }

    /// `exp` agrees with the Padé matrix exponential of `[ω]×`, an independent algorithm.
    #[test]
    fn exp_matches_the_matrix_exponential(omega in stress_rotation_vector()) {
        let reference = mat(&hat(&na_vec(omega)).exp());
        assert_close!(So3::exp(omega).to_matrix(), reference, ulps(32.0));
    }

    /// `log` agrees with nalgebra's `scaled_axis` (atan2-based, like liebe) off the half turn.
    #[test]
    fn log_matches_scaled_axis(q in quaternion()) {
        if q[0].abs() <= 1e-9 {
            return Ok(()); // the half turn has its own test below
        }
        let reference = vec(&na_quaternion(q).scaled_axis());
        assert_close!(So3::from_quaternion(q).log(), reference, ulps(16.0));
    }

    /// At (and within rounding of) the half turn the two libraries may pick opposite axis
    /// signs — both are valid logarithms — but must agree up to that sign.
    #[test]
    fn log_matches_scaled_axis_up_to_sign_at_half_turn(q in half_turn_quaternion()) {
        let ours = So3::from_quaternion(q).log();
        let reference = vec(&na_quaternion(q).scaled_axis());
        let reference = if ours.dot(&reference) < 0.0 { -reference } else { reference };
        assert_close!(ours, reference, ulps(16.0));
    }

    /// Near the identity `log(exp(ω))` keeps full *relative* accuracy (nalgebra only
    /// guarantees absolute accuracy here, so compare against ω itself).
    #[test]
    fn log_is_relatively_exact_near_identity(axis in unit_axis(), theta in 1e-300..1e-4f64) {
        let omega = axis * theta;
        let back = So3::exp(omega).log();
        assert_close!((back - omega).map(|x| x / theta), Vector::zeros(), ulps(8.0));
    }

    /// The Hamilton product agrees with nalgebra's.
    #[test]
    fn composition_matches_the_nalgebra_hamilton_product(a in quaternion(), b in quaternion()) {
        let ours = (So3::from_quaternion(a) * So3::from_quaternion(b)).quaternion();
        assert_same_rotation(ours, wxyz(&(na_quaternion(a) * na_quaternion(b))), ulps(8.0));
    }

    /// Rotating a vector agrees with nalgebra, relative to the vector's length.
    #[test]
    fn vector_rotation_matches_nalgebra(q in quaternion(), v in wide_vector()) {
        let reference = vec(&(na_quaternion(q) * na_vec(v)));
        assert_relative(So3::from_quaternion(q) * v, reference, v.norm(), ulps(16.0));
    }

    /// `to_matrix()` agrees with nalgebra's `to_rotation_matrix`.
    #[test]
    fn matrix_matches_rotation3(q in quaternion()) {
        let reference = mat(na_quaternion(q).to_rotation_matrix().matrix());
        assert_close!(So3::from_quaternion(q).to_matrix(), reference, ulps(8.0));
    }

    /// Shepperd's `from_matrix` agrees with nalgebra's `from_rotation_matrix`.
    #[test]
    fn from_matrix_matches_nalgebra_unit_quaternion(q in quaternion()) {
        let rotation = na_quaternion(q).to_rotation_matrix();
        let reference = na::UnitQuaternion::from_rotation_matrix(&rotation);
        let ours = So3::from_matrix(&mat(rotation.matrix())).quaternion();
        assert_same_rotation(ours, wxyz(&reference), ulps(16.0));
    }

    /// `J_l` equals the power series `Σ [ω]×ⁿ/(n+1)!`, which shares no coefficient code.
    #[test]
    fn left_jacobian_matches_its_power_series(omega in stress_rotation_vector()) {
        let reference = mat(&left_jacobian_series(&na_vec(omega)));
        assert_close!(So3::left_jacobian(omega), reference, ulps(16.0));
    }

    /// `J_r(ω) = J_l(−ω)` equals the series in `−[ω]×`.
    #[test]
    fn right_jacobian_matches_its_power_series(omega in stress_rotation_vector()) {
        let reference = mat(&left_jacobian_series(&-na_vec(omega)));
        assert_close!(So3::right_jacobian(omega), reference, ulps(16.0));
    }

    /// `J_l⁻¹` equals nalgebra's LU inverse of the series. The condition number of `J_l`
    /// stays below ~3 for `θ ≤ π`, so the inverse loses at most a couple of ulps more.
    #[test]
    fn left_jacobian_inverse_matches_inverted_series(omega in stress_rotation_vector()) {
        let reference = left_jacobian_series(&na_vec(omega)).try_inverse().unwrap();
        assert_close!(So3::left_jacobian_inv(omega), mat(&reference), ulps(64.0));
    }
}

/// Exact half turn about each axis: both libraries agree on the rotation matrix.
#[test]
fn coordinate_half_turns_match_the_matrix_exponential() {
    for k in 0..3 {
        let omega = Vector::unit(k) * core::f64::consts::PI;
        let reference = mat(&hat(&na_vec(omega)).exp());
        assert_close!(So3::exp(omega).to_matrix(), reference, ulps(32.0));
    }
}
