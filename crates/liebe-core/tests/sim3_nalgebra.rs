//! `Sim3` against nalgebra's `Similarity3` and against the Padé matrix exponential.
//!
//! Errors are measured relative to the magnitudes involved (scale up to 10⁶, translations
//! up to 10⁶), since absolute ulps are meaningless across twelve decades.

mod common;
pub mod reference;

use liebe_core::linalg::max_abs;
use liebe_core::{LieGroup, Sim3, So3, Vector};
use nalgebra as na;
use proptest::prelude::*;
use reference::*;

/// A similarity transform with scale and translation spanning twelve decades.
fn similarity() -> impl Strategy<Value = Sim3<f64>> {
    (quaternion(), wide_vector(), magnitude())
        .prop_map(|(q, t, s)| Sim3::new(So3::from_quaternion(q), t, s))
}

/// The same transform in nalgebra.
fn na_similarity(g: &Sim3<f64>) -> na::Similarity3<f64> {
    na::Similarity3::from_parts(
        na::Translation3::from(na_vec(g.translation())),
        unit_quaternion(g.rotation().quaternion()),
        g.scale(),
    )
}

/// `[[σI + [ω]×, v], [0, 0]]`, the 4 × 4 matrix of `ζ = [v; ω; σ]` in `sim(3)`.
fn algebra_matrix(zeta: &Vector<f64, 7>) -> na::Matrix4<f64> {
    let mut x = na::Matrix4::zeros();
    let omega = na::Vector3::new(zeta[3], zeta[4], zeta[5]);
    let block = hat(&omega) + na::Matrix3::identity() * zeta[6];
    x.fixed_view_mut::<3, 3>(0, 0).copy_from(&block);
    x.fixed_view_mut::<3, 1>(0, 3).copy_from(&na::Vector3::new(zeta[0], zeta[1], zeta[2]));
    x
}

/// `[v; ω; σ]` with `θ` from the stress angles, `|σ| ≤ 14` (scales `1e-6 ..= 1e6`) and
/// `|v|` up to 10³.
fn tangent() -> impl Strategy<Value = Vector<f64, 7>> {
    let sigma =
        prop_oneof![Just(0.0), -1e-12..1e-12f64, -1e-3..1e-3f64, -5.0..5.0f64, -14.0..14.0f64];
    let v = (unit_axis(), (-3.0..=3.0f64).prop_map(|e| 10f64.powf(e))).prop_map(|(a, r)| a * r);
    (v, rotation_vector(), sigma).prop_map(|(v, omega, sigma)| {
        Vector([v[0], v[1], v[2], omega[0], omega[1], omega[2], sigma])
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// `p ↦ sRp + t` agrees with nalgebra's `transform_point`.
    #[test]
    fn action_matches(g in similarity(), p in wide_vector()) {
        let reference = na_similarity(&g).transform_point(&na::Point3::from(na_vec(p)));
        let magnitude = g.scale() * p.norm() + g.translation().norm();
        assert_relative(g * p, vec(&reference.coords), magnitude, ulps(16.0));
    }

    /// Composition agrees with nalgebra in rotation, translation and scale.
    #[test]
    fn composition_matches(a in similarity(), b in similarity()) {
        let (ours, reference) = (a * b, na_similarity(&a) * na_similarity(&b));
        assert_same_rotation(ours.rotation().quaternion(), wxyz(&reference.isometry.rotation), ulps(8.0));
        let magnitude = a.scale() * b.translation().norm() + a.translation().norm();
        assert_relative(ours.translation(), vec(&reference.isometry.translation.vector), magnitude, ulps(16.0));
        prop_assert!((ours.scale() - reference.scaling()).abs() <= ulps(2.0) * ours.scale());
    }

    /// The inverse agrees with nalgebra's.
    #[test]
    fn inverse_matches(g in similarity()) {
        let (ours, reference) = (g.inverse(), na_similarity(&g).inverse());
        assert_same_rotation(ours.rotation().quaternion(), wxyz(&reference.isometry.rotation), ulps(8.0));
        let magnitude = g.translation().norm() / g.scale();
        assert_relative(ours.translation(), vec(&reference.isometry.translation.vector), magnitude, ulps(16.0));
        prop_assert!((ours.scale() - reference.scaling()).abs() <= ulps(2.0) * ours.scale());
    }

    /// `exp` agrees with the Padé matrix exponential `[[sR, t], [0, 1]]` of the algebra matrix.
    ///
    /// Scaling and squaring loses about `‖X‖ ε` relative accuracy (Higham 2005), so the
    /// reference itself is only good to `O(1 + |σ| + θ)` ulps; the tolerance scales with it.
    #[test]
    fn exp_matches_the_matrix_exponential(zeta in tangent()) {
        check_exponential(zeta);
    }

    /// f32 `exp` stays within a few f32 ulps of the f64 result, including across the
    /// unit-disc switch `|σ + iθ| = 1` of the `W(σ, θ)` coefficients.
    #[test]
    fn exp_f32_tracks_f64(axis in unit_axis(), radius in 0.9..1.1f64, angle in 0.0..core::f64::consts::TAU, v in unit_axis()) {
        let (sigma, theta) = (radius * angle.cos(), (radius * angle.sin()).abs());
        let zeta: [f64; 7] = [v[0], v[1], v[2], axis[0] * theta, axis[1] * theta, axis[2] * theta, sigma];
        let zeta = zeta.map(|x| x as f32);
        let ours = Sim3::<f32>::exp(Vector(zeta));
        let truth = Sim3::<f64>::exp(Vector(zeta.map(f64::from)));
        let t32 = Vector(ours.translation().0.map(f64::from));
        let f32_ulps = 32.0 * f64::from(f32::EPSILON);
        assert_relative(t32, truth.translation(), max_abs([1.0, truth.translation().norm()]), f32_ulps);
        prop_assert!((f64::from(ours.scale()) - truth.scale()).abs() <= f32_ulps * truth.scale());
    }

    /// `log` inverts the independent Padé exponential: `log(expm(ζ)) = ζ` off the half turn,
    /// with the same `‖X‖`-scaled tolerance as the exponential test.
    #[test]
    fn log_inverts_the_matrix_exponential(zeta in tangent()) {
        let omega = principal(Vector([zeta[3], zeta[4], zeta[5]]));
        let zeta = Vector([zeta[0], zeta[1], zeta[2], omega[0], omega[1], omega[2], zeta[6]]);
        let theta = omega.norm();
        let reference = algebra_matrix(&zeta).exp();
        let s = zeta[6].exp();
        let rotation = mat(&(reference.fixed_view::<3, 3>(0, 0) / s).into_owned());
        let t = Vector([reference[(0, 3)], reference[(1, 3)], reference[(2, 3)]]);
        let back = Sim3::new(So3::from_matrix(&rotation), t, s).log();
        let tol = ulps(16.0) * (1.0 + zeta[6].abs() + theta);
        let v_norm = Vector([zeta[0], zeta[1], zeta[2]]).norm();
        let v_error = [0, 1, 2].map(|i| (back[i] - zeta[i]) / v_norm);
        assert_close(v_error, [0.0; 3], tol);
        assert_close([back[3], back[4], back[5], back[6]], [zeta[3], zeta[4], zeta[5], zeta[6]], tol);
    }
}

fn check_exponential(zeta: Vector<f64, 7>) {
    let g = Sim3::exp(zeta);
    let reference = algebra_matrix(&zeta).exp();
    let s_r = mat(&reference.fixed_view::<3, 3>(0, 0).into_owned());
    let t = Vector([reference[(0, 3)], reference[(1, 3)], reference[(2, 3)]]);
    let s = g.scale();
    let norm = 1.0 + zeta[6].abs() + Vector([zeta[3], zeta[4], zeta[5]]).norm();
    let tol = ulps(16.0) * norm;
    let scale = max_abs([1.0, s]);
    assert_close(flat(&(g.rotation().to_matrix() * s)), flat(&s_r), tol * scale);
    let v_norm = Vector([zeta[0], zeta[1], zeta[2]]).norm();
    assert_relative(g.translation(), t, v_norm * scale, tol);
}

/// A large scale and a rotation parallel to the translation stress the Padé comparison.
#[test]
fn exponential_preserves_the_axis_of_a_large_similarity() {
    check_exponential(Vector([0.0, 0.0, -1.0, 0.0, 0.0, -0.10766124951852045, 13.394739633044097]));
}
