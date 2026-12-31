//! PGA `Motor` as a rigid motion, against nalgebra's `Isometry3` and the `se(3)` matrix
//! exponential.

mod common;

use common::*;
use liebe_core::{Bivector, Motor, Point, So3, Vec3, Vector};
use nalgebra as na;
use proptest::prelude::*;

/// A unit motor and the same rigid motion in nalgebra.
fn rigid_motion() -> impl Strategy<Value = (Motor<f64>, na::Isometry3<f64>)> {
    (quaternion(), wide_vector()).prop_map(|(q, t)| {
        let iso = na::Isometry3::from_parts(na::Translation3::from(na_vec(t)), unit_quaternion(q));
        (Motor::new(So3::from_quaternion(q), t), iso)
    })
}

/// `motor * p` on a Euclidean point, back in Cartesian coordinates.
fn act(m: &Motor<f64>, p: Vec3<f64>) -> Vec3<f64> {
    (*m * Point::new(p[0], p[1], p[2])).xyz()
}

/// Asserts `|a − b| ≤ tol · scale` component-wise.
#[track_caller]
fn assert_relative(a: Vec3<f64>, b: Vec3<f64>, scale: f64, tol: f64) {
    assert_close((a - b).0.map(|x| x / scale), [0.0; 3], tol);
}

/// `[[[ω]×, v], [0, 0]]`, the 4 × 4 matrix of `ξ = [v; ω]` in `se(3)`.
fn algebra_matrix(xi: &Vector<f64, 6>) -> na::Matrix4<f64> {
    let mut x = na::Matrix4::zeros();
    x.fixed_view_mut::<3, 3>(0, 0).copy_from(&hat(&na::Vector3::new(xi[3], xi[4], xi[5])));
    x.fixed_view_mut::<3, 1>(0, 3).copy_from(&na::Vector3::new(xi[0], xi[1], xi[2]));
    x
}

/// `[v; ω]` with `θ` from the stress angles and `|v|` up to 10³.
fn twist() -> impl Strategy<Value = Vector<f64, 6>> {
    let v = (unit_axis(), (-3.0..=3.0f64).prop_map(|e| 10f64.powf(e))).prop_map(|(a, r)| a * r);
    let v = prop_oneof![Just(Vector([0.0; 3])), v];
    (v, rotation_vector()).prop_map(|(v, w)| Vector([v[0], v[1], v[2], w[0], w[1], w[2]]))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// The sandwich `M p M̃` on a point agrees with `Isometry3::transform_point`.
    #[test]
    fn action_matches_isometry((m, iso) in rigid_motion(), p in wide_vector()) {
        let reference = vec(&iso.transform_point(&na::Point3::from(na_vec(p))).coords);
        let magnitude = p.norm() + iso.translation.vector.norm();
        assert_relative(act(&m, p), reference, magnitude, ulps(32.0));
    }

    /// Motor composition agrees with isometry composition, as an action on points.
    #[test]
    fn composition_matches_isometry((a, ia) in rigid_motion(), (b, ib) in rigid_motion(), p in wide_vector()) {
        let reference = vec(&(ia * ib).transform_point(&na::Point3::from(na_vec(p))).coords);
        let magnitude = p.norm() + ib.translation.vector.norm() + ia.translation.vector.norm();
        assert_relative(act(&(a * b), p), reference, magnitude, ulps(64.0));
    }

    /// `quaternion()` and `translation()` recover the isometry's parts.
    #[test]
    fn parts_match_isometry((m, iso) in rigid_motion()) {
        assert_same_rotation(m.quaternion(), wxyz(&iso.rotation), ulps(8.0));
        let t = iso.translation.vector;
        assert_relative(m.translation(), vec(&t), t.norm(), ulps(16.0));
    }

    /// `exp(from_twist(ξ))` agrees with the Padé exponential of the `se(3)` matrix.
    #[test]
    fn exp_matches_the_matrix_exponential(xi in twist(), p in wide_vector()) {
        let reference = algebra_matrix(&xi).exp();
        let r = reference.fixed_view::<3, 3>(0, 0).into_owned();
        let t = reference.fixed_view::<3, 1>(0, 3).into_owned();
        let expected = vec(&(r * na_vec(p) + t));
        let magnitude = p.norm() + Vector([xi[0], xi[1], xi[2]]).norm().max(1.0);
        assert_relative(act(&Motor::exp(Bivector::from_twist(xi)), p), expected, magnitude, ulps(64.0));
    }

    /// `log` inverts the independent Padé exponential (off the half turn, where `log` is
    /// single-valued): the twist comes back.
    #[test]
    fn log_inverts_the_matrix_exponential(xi in twist()) {
        let omega = principal(Vector([xi[3], xi[4], xi[5]]));
        let xi = Vector([xi[0], xi[1], xi[2], omega[0], omega[1], omega[2]]);
        let reference = algebra_matrix(&xi).exp();
        let rotation = na::Rotation3::from_matrix_unchecked(reference.fixed_view::<3, 3>(0, 0).into_owned());
        let q = wxyz(&na::UnitQuaternion::from_rotation_matrix(&rotation));
        let t = Vector([reference[(0, 3)], reference[(1, 3)], reference[(2, 3)]]);
        let back = Motor::new(So3::from_quaternion(q), t).log().twist();
        let scale = Vector([xi[0], xi[1], xi[2]]).norm().max(1.0);
        assert_close(back.0.map(|x| x / scale), xi.0.map(|x| x / scale), ulps(32.0));
    }
}
