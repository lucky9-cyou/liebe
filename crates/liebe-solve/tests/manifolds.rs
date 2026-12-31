//! `⊞`/`⊟` laws for every manifold, with the sphere's hard cases: `−e₃`, the
//! basis seam at `z = 0`, and near-antipodal pairs.

use liebe::{Manifold, Scalar, So3, Vec3, Vector};
use liebe_solve::{InverseDepth, PositiveScalar, S2};
use proptest::prelude::*;

fn any_vector<const N: usize>(r: f64) -> impl Strategy<Value = Vector<f64, N>> {
    proptest::array::uniform(-r..=r).prop_map(Vector)
}

fn any_direction() -> impl Strategy<Value = S2<f64>> {
    any_vector::<3>(1.0).prop_filter("nonzero", |v| v.norm() > 1e-3).prop_map(S2::new)
}

/// Directions at the places where the basis or the logarithm is delicate.
fn hard_direction() -> impl Strategy<Value = S2<f64>> {
    prop_oneof![
        Just(S2::new(Vec3::new(0.0, 0.0, -1.0))),
        Just(S2::new(Vec3::new(0.0, 0.0, 1.0))),
        any_vector::<2>(1e-6).prop_map(|v| S2::new(Vec3::new(v[0], v[1], -1.0))),
        any_vector::<2>(1.0).prop_map(|v| S2::new(Vec3::new(v[0], v[1], 1e-12))),
        any_vector::<2>(1.0).prop_map(|v| S2::new(Vec3::new(v[0], v[1], -1e-12))),
        any_direction(),
    ]
}

/// Two hard directions that are not antipodal, where `⊟` is unique.
fn non_antipodal_pair() -> impl Strategy<Value = (S2<f64>, S2<f64>)> {
    (hard_direction(), hard_direction())
        .prop_filter("antipodal", |(x, y)| x.direction().dot(&y.direction()) > -1.0 + 1e-6)
}

fn assert_close<const N: usize>(a: Vector<f64, N>, b: Vector<f64, N>, tol: f64) {
    let err = (a - b).max_abs();
    assert!(err <= tol, "‖a − b‖∞ = {err:e}\n  a = {a:?}\n  b = {b:?}");
}

proptest! {
    #[test]
    fn sphere_basis_is_orthonormal_and_right_handed(x in hard_direction()) {
        let b = x.basis();
        let (b1, b2) = (b.column(0), b.column(1));
        assert_close(Vector([b1.dot(&b1), b2.dot(&b2), b1.dot(&b2)]), Vector([1.0, 1.0, 0.0]), 1e-14);
        assert_close(b1.cross(&b2), x.direction(), 1e-14);
    }

    #[test]
    /// `‖δ‖ ≤ 2.1√2 < π`, inside the injectivity radius.
    fn sphere_boxminus_inverts_boxplus(y in hard_direction(), delta in any_vector::<2>(2.1)) {
        assert_close(y.boxplus(delta).boxminus(&y), delta, 1e-9);
    }

    #[test]
    fn sphere_boxplus_inverts_boxminus((x, y) in non_antipodal_pair()) {
        assert_close(y.boxplus(x.boxminus(&y)).direction(), x.direction(), 1e-9);
    }

    #[test]
    fn positive_scalar_roundtrips(rho in 1e-8..1e8_f64, delta in -20.0..20.0_f64) {
        let rho = PositiveScalar::new(rho);
        let moved = rho.boxplus(Vector([delta]));
        prop_assert!(moved.value() > 0.0);
        assert_close(moved.boxminus(&rho), Vector([delta]), 1e-12);
    }

    #[test]
    fn inverse_depth_roundtrips(p in any_vector::<3>(1e3), delta in any_vector::<3>(1.0)) {
        prop_assume!(p.norm() > 1e-2);
        let x = InverseDepth::from_point(p);
        assert_close(x.point(), p, 1e-9 * p.norm());
        assert_close(x.boxplus(delta).boxminus(&x), delta, 1e-9);
    }

    #[test]
    fn rotations_and_vectors_roundtrip(omega in any_vector::<3>(1.0), delta in any_vector::<3>(1.0)) {
        let r = <So3<f64> as liebe::LieGroup<3>>::exp(omega);
        assert_close(r.boxplus(delta).boxminus(&r), delta, 1e-12);
        assert_close(omega.boxplus(delta).boxminus(&omega), delta, 1e-15);
    }
}

#[test]
fn sphere_boxminus_of_antipodes_has_length_pi() {
    let y = S2::new(Vec3::new(0.0, 0.0, -1.0));
    let x = S2::new(Vec3::new(0.0, 0.0, 1.0));
    let delta = x.boxminus(&y);
    assert!((delta.norm() - core::f64::consts::PI).abs() < 1e-15);
    assert_close(y.boxplus(delta).direction(), x.direction(), 1e-15);
}

/// An oblique unit vector can have a rounded squared norm on either side of one.
#[test]
fn sphere_log_selects_the_first_meridian_at_oblique_antipodes() {
    fn check<S: Scalar>() {
        let v = Vec3::new(S::ONE, S::ONE, S::ONE);
        assert_eq!(S2::new(-v).boxminus(&S2::new(v)), Vector([S::PI, S::ZERO]));
    }
    check::<f64>();
    check::<f32>();
}

/// Squaring a subnormal tangent loses its direction and π divided by its length overflows.
#[test]
fn sphere_log_keeps_a_subnormal_offset_from_the_antipode() {
    fn check<S: Scalar>() {
        let north = S2::new(Vec3::unit(2));
        let offset = S::MIN_POSITIVE * S::EPSILON;
        let target = S2::new(Vec3::new(S::ZERO, -offset, -S::ONE));
        assert_eq!(target.boxminus(&north), Vector([S::ZERO, -S::PI]));
    }
    check::<f64>();
    check::<f32>();
}

/// On either polar chart, x ∝ (2r e, ±(r²−1)) has angle π − 2 atan r.
/// These half angles also drive the Lean direction oracle.
#[test]
fn sphere_log_follows_the_shortest_meridian_from_both_poles() {
    fn check<S: Scalar>() {
        for sign in [-S::ONE, S::ONE] {
            let pole = S2::new(Vec3::unit(2) * sign);
            let meridian = Vector([S::lit(0.6), sign * S::lit(0.8)]);
            for r in [2_f64.powi(-54), 2_f64.powi(-16), 0.125, 0.5] {
                let theta = S::lit(core::f64::consts::PI - 2.0 * r.atan());
                let target = S2::new(Vec3::new(
                    S::lit(1.2 * r),
                    S::lit(1.6 * r),
                    sign * S::lit(r * r - 1.0),
                ));
                let error = (target.boxminus(&pole) - meridian * theta).max_abs();
                // Two normalizations, tangent projection and angle evaluation.
                assert!(error <= S::lit(16.0) * S::EPSILON * theta, "r={r}, error={error:?}");
            }
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn invalid_values_are_rejected() {
    assert!(PositiveScalar::try_new(0.0).is_none());
    assert!(PositiveScalar::try_new(f64::INFINITY).is_none());
    assert!(S2::try_new(Vec3::new(0.0, 0.0, 0.0)).is_none());
    for x in [0.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(InverseDepth::try_from_point(Vec3::new(x, 0.0, 0.0)).is_none());
    }
}

#[test]
fn a_finite_direction_stays_unit_when_its_square_is_subnormal_or_overflows() {
    for x in [2e-162, f64::from_bits(1), f64::MAX] {
        let bearing = S2::new(Vec3::new(x, 0.0, 0.0));
        assert_eq!(bearing.direction(), Vec3::unit(0));
        let basis = bearing.basis();
        assert_eq!(basis.column(0).cross(&basis.column(1)), Vec3::unit(0));
    }
    for x in [4e-23, f32::from_bits(1), f32::MAX] {
        assert_eq!(S2::new(Vec3::new(x, 0.0, 0.0)).direction(), Vec3::unit(0));
    }
}

#[test]
fn a_nonfinite_sphere_trial_keeps_its_basis_and_residual_nonfinite() {
    let start = S2::new(Vec3::unit(2));
    let trial = start.boxplus(Vector([f64::NAN, 0.0]));
    assert!(trial.basis().max_abs().is_nan());
    assert!(!start.boxminus(&trial).is_finite());
}

#[test]
fn inverse_depth_roundtrips_distances_whose_squares_are_out_of_range() {
    for exponent in [-600, 600] {
        let point = Vec3::unit(0) * 2.0_f64.powi(exponent);
        let landmark = InverseDepth::from_point(point);
        assert_eq!(landmark.point(), point);
        assert_eq!(landmark.bearing().direction(), Vec3::unit(0));
        assert_eq!(landmark.rho().value(), 2.0_f64.powi(-exponent));
    }
}

#[test]
fn inverse_depth_preserves_finite_coordinates_even_when_distance_overflows() {
    let bearing = S2::new(Vector([1.0; 3]));
    let rho = PositiveScalar::new(f64::MIN_POSITIVE / 4.0);
    let point = InverseDepth::new(bearing, rho).point();
    assert_eq!(point * rho.value(), bearing.direction());
}

#[test]
fn inverse_depth_rejects_a_rounded_reciprocal_that_would_reconstruct_infinity() {
    // 1/MAX rounds to 2⁻¹⁰²⁴, whose reciprocal is already outside f64.
    let point = Vec3::new(f64::MAX, 0.0, 0.0);
    assert!(InverseDepth::try_from_point(point).is_none());
}
