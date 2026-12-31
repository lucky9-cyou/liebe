//! `So3<f32>` and `So3<f64>` against glam's `Quat` / `DQuat`.
//!
//! In f32 both libraries are also measured against an f64 reference: liebe must stay within
//! a few f32 ulps of the truth, which is a stronger statement than agreeing with glam.

mod common;
pub mod reference;

use common::assert_close;
use glam::{DQuat, DVec3, Mat3 as GMat3, Quat, Vec3 as GVec3};
use liebe_core::{LieGroup, Mat3, Matrix, So3, Vector};
use proptest::prelude::*;
use reference::*;

/// `k` f32 ulps at magnitude 1, as an f64.
fn ulps32(k: f64) -> f64 {
    k * f64::from(f32::EPSILON)
}

const fn quat([w, x, y, z]: [f32; 4]) -> Quat {
    Quat::from_xyzw(x, y, z, w)
}

const fn dquat([w, x, y, z]: [f64; 4]) -> DQuat {
    DQuat::from_xyzw(x, y, z, w)
}

fn widen<const N: usize>(a: [f32; N]) -> [f64; N] {
    a.map(f64::from)
}

fn narrow<const N: usize>(a: [f64; N]) -> [f32; N] {
    a.map(|x| x as f32)
}

fn gwxyz(q: Quat) -> [f64; 4] {
    widen([q.w, q.x, q.y, q.z])
}

const fn dwxyz(q: DQuat) -> [f64; 4] {
    [q.w, q.x, q.y, q.z]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// f32 `exp` is within 4 f32 ulps of the f64 truth, and agrees with glam.
    #[test]
    fn f32_exp_is_within_four_ulps_of_f64(omega in stress_rotation_vector()) {
        let omega32 = narrow(omega.0);
        let truth = So3::<f64>::exp(Vector(widen(omega32))).quaternion();
        let ours = widen(So3::<f32>::exp(Vector(omega32)).quaternion());
        let theirs = gwxyz(Quat::from_scaled_axis(GVec3::from_array(omega32)));
        assert_same_rotation(ours, truth, ulps32(4.0));
        assert_same_rotation(ours, theirs, ulps32(8.0));
    }

    /// f32 `log` is within a few f32 ulps of the f64 truth (relative to `θ`), and agrees
    /// with glam where glam is accurate: `w ≥ 0` (glam returns `θ > π` otherwise) and
    /// `‖u‖ ≥ 1e-6` (glam snaps smaller rotations to zero).
    #[test]
    fn f32_log_tracks_f64_relative_to_the_rotation_angle(q in quaternion()) {
        check_log(q);
    }

    /// f32 composition and action agree with glam and with the f64 truth.
    #[test]
    fn f32_products_and_vector_rotations_match_glam_and_f64(
        a in quaternion(),
        b in quaternion(),
        v in proptest::array::uniform3(-1.0..=1.0f64),
    ) {
        let (a32, b32, v32) = (narrow(a), narrow(b), narrow(v));
        let (ra, rb) = (So3::<f32>::from_quaternion(a32), So3::<f32>::from_quaternion(b32));
        let (ta, tb) = (So3::<f64>::from_quaternion(widen(a32)), So3::<f64>::from_quaternion(widen(b32)));
        assert_same_rotation(widen((ra * rb).quaternion()), (ta * tb).quaternion(), ulps32(8.0));
        assert_same_rotation(widen((ra * rb).quaternion()), gwxyz(quat(a32) * quat(b32)), ulps32(8.0));
        let ours = Vector(widen((ra * Vector(v32)).0));
        assert_close!(ours, ta * Vector(widen(v32)), ulps32(8.0));
        assert_close!(ours, Vector(widen((quat(a32) * GVec3::from_array(v32)).to_array())), ulps32(16.0));
    }

    /// f32 `to_matrix()` and `from_matrix` agree with glam's `Mat3::from_quat` / `Quat::from_mat3`.
    #[test]
    fn f32_matrix_conversions_match_glam(q in quaternion()) {
        let q32 = narrow(q);
        let ours = So3::<f32>::from_quaternion(q32).to_matrix();
        let theirs = GMat3::from_quat(quat(q32));
        let theirs = Matrix::from_fn(|i, j| theirs.col(j)[i]);
        assert_close!(wide_matrix(ours), wide_matrix(theirs), ulps32(8.0));
        let back = So3::<f32>::from_matrix(&ours).quaternion();
        let glam_back = Quat::from_mat3(&GMat3::from_quat(quat(q32)));
        assert_same_rotation(widen(back), gwxyz(glam_back), ulps32(16.0));
    }

    /// f64 `exp`, composition and action agree with `DQuat`.
    #[test]
    fn f64_exp_products_and_vector_rotations_match_glam_dquat(
        omega in stress_rotation_vector(),
        b in quaternion(),
        v in wide_vector(),
    ) {
        let a = So3::<f64>::exp(omega);
        let da = DQuat::from_scaled_axis(DVec3::from_array(omega.0));
        assert_same_rotation(a.quaternion(), dwxyz(da), ulps(8.0));
        let rb = So3::<f64>::from_quaternion(b);
        assert_same_rotation((a * rb).quaternion(), dwxyz(da * dquat(rb.quaternion())), ulps(8.0));
        let theirs = Vector((da * DVec3::from_array(v.0)).to_array());
        assert_relative(a * v, theirs, v.norm(), ulps(16.0));
    }
}

/// Angles around the f32 series switches (`1e-2`, `0.5`) plus the generic range.
fn f32_stress_angle() -> impl Strategy<Value = f64> {
    prop_oneof![9e-3..1.1e-2, 0.45..0.55, 0.0..core::f64::consts::PI]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// f32 `J_l` and `J_l⁻¹` around the f32 switches stay within a few f32 ulps of the
    /// f64 power-series truth (glam has no Jacobians; this checks the f32 series cut-offs).
    #[test]
    fn f32_jacobians_match_the_f64_series_at_both_switches(axis in unit_axis(), theta in f32_stress_angle()) {
        use liebe_core::LieJacobian;
        let omega32 = narrow((axis * theta).0);
        let truth = left_jacobian_series(&nalgebra::Vector3::from(widen(omega32)));
        let ours = So3::<f32>::left_jacobian(Vector(omega32));
        assert_close!(wide_matrix(ours), mat(&truth), ulps32(8.0));
        let ours_inv = So3::<f32>::left_jacobian_inv(Vector(omega32));
        let truth_inv = mat(&truth.try_inverse().unwrap());
        assert_close!(wide_matrix(ours_inv), truth_inv, ulps32(16.0));
    }
}

fn wide_matrix(m: Mat3<f32>) -> Mat3<f64> {
    Matrix(m.0.map(widen))
}

fn check_log(q: [f64; 4]) {
    let q = if q[0] < 0.0 { q.map(|x| -x) } else { q };
    let q32 = narrow(q);
    let truth = So3::<f64>::from_quaternion(widen(q32)).log();
    let ours = Vector(widen(So3::<f32>::from_quaternion(q32).log().0));
    let scale = Vector([truth.norm(), 1e-30]).max_abs();
    assert_relative(ours, truth, scale, ulps32(8.0));
    if Vector(widen([q32[1], q32[2], q32[3]])).norm() >= 1e-6 {
        let theirs = Vector(widen(quat(q32).to_scaled_axis().to_array()));
        // At the half turn both axis signs are valid logarithms; glam keeps the sign of
        // `u`, liebe makes the first nonzero component positive.
        let theirs = if ours.dot(&theirs) < 0.0 { -theirs } else { theirs };
        assert_relative(ours, theirs, scale, ulps32(16.0));
    }
}

#[test]
fn log_f32_agrees_up_to_sign_at_negative_axis_half_turn() {
    check_log([0.0, -1.0, 0.0, 0.0]);
}
