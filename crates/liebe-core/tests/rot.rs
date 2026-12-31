//! Rot6D / Rot9D forward maps, the 3 × 3 SVD, and their VJPs.

mod common;

use common::{DIFFERENCE_ERROR, Distance, H, any_vector, assert_close, rotation_vector, ulps};
use liebe_core::linalg::max_abs;
use liebe_core::numeric::central_difference;
use liebe_core::rot::{Rot6D, Rot9D, Svd3};
use liebe_core::{Mat3, Matrix, Scalar, Vec3, Vector};
use proptest::prelude::*;

// Unit-scale orthogonality checks combine short dot products, normalization
// and a cross product. Projection also combines three columns in each
// Gram–Schmidt basis or Jacobi sweep.
const ORTHOGONALITY: f64 = ulps(32.0);
const PROJECTION: f64 = 3.0 * ORTHOGONALITY;
// Axis-aligned and exactly degenerate examples have only a few rounded operations.
const AXIAL: f64 = ulps(4.0);

// ---- helpers ------------------------------------------------------------------------

/// Rodrigues' formula, used only to manufacture test rotations.
fn rotation(omega: Vec3<f64>) -> Mat3<f64> {
    let theta = omega.norm();
    let k = omega.skew();
    if theta == 0.0 {
        return Mat3::identity();
    }
    Mat3::identity() + (theta.sin() / theta) * k + ((1.0 - theta.cos()) / (theta * theta)) * (k * k)
}

/// `U diag(σ) Vᵀ` from two rotation vectors.
fn compose_svd(u: Vec3<f64>, sigma: [f64; 3], v: Vec3<f64>) -> Mat3<f64> {
    rotation(u) * Mat3::diagonal(&Vector(sigma)) * rotation(v).transpose()
}

fn assert_special_orthogonal(r: &Mat3<f64>, tol: f64) {
    assert_close!(r.transpose() * *r, Mat3::identity(), tol);
    assert_close!(r.determinant(), 1.0, tol);
}

fn assert_valid_svd(m: &Mat3<f64>, svd: &Svd3<f64>, tol: f64) {
    let (u, sigma, v) = (svd.u(), svd.sigma(), svd.v());
    assert_close!(u.transpose() * u, Mat3::identity(), tol);
    assert_close!(v.transpose() * v, Mat3::identity(), tol);
    assert!(sigma[0] >= sigma[1] && sigma[1] >= sigma[2] && sigma[2] >= 0.0, "{sigma:?}");
    let scale = max_abs([1.0, sigma[0]]);
    assert_close!(u * Mat3::diagonal(&sigma) * v.transpose(), *m, tol * scale);
}

/// `⟨A, B⟩ = Σᵢⱼ AᵢⱼBᵢⱼ`.
fn frobenius(a: &Mat3<f64>, b: &Mat3<f64>) -> f64 {
    (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| a[i][j] * b[i][j]).sum()
}

fn flatten(m: &Mat3<f64>) -> Vector<f64, 9> {
    Vector::from_fn(|k| m[k / 3][k % 3])
}

fn unflatten(x: &Vector<f64, 9>) -> Mat3<f64> {
    Matrix::from_fn(|i, j| x[3 * i + j])
}

/// Central-difference gradient of a scalar function.
fn numeric_gradient<const N: usize>(
    f: impl Fn(Vector<f64, N>) -> f64,
    x: Vector<f64, N>,
    h: f64,
) -> Vector<f64, N> {
    Vector(central_difference(|delta| Vector([f(x + delta)]), h)[0])
}

fn rot9d_gradient_error(m: Mat3<f64>, grad: Mat3<f64>, h: f64) -> f64 {
    let analytic = flatten(&Rot9D::from_matrix(&m).vjp(&grad));
    let loss =
        |x: Vector<f64, 9>| frobenius(&grad, &Rot9D::from_matrix(&unflatten(&x)).to_matrix());
    let numeric = numeric_gradient(loss, flatten(&m), h);
    analytic.distance(&numeric) / max_abs([1.0, analytic.norm()])
}

fn any_matrix(r: f64) -> impl Strategy<Value = Mat3<f64>> {
    any_vector::<9>(r).prop_map(|x| unflatten(&x))
}

fn any_rotation() -> impl Strategy<Value = Mat3<f64>> {
    rotation_vector(0.0..core::f64::consts::PI).prop_map(rotation)
}

#[test]
fn continuous_encodings_keep_their_unprojected_inputs() {
    let m = Matrix([[1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]]);
    let columns = Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let six = Rot6D::from_vector(columns);
    assert_eq!(six, Rot6D::from_matrix(&m));
    assert_eq!(six.input(), columns);
    assert_eq!(Rot9D::from_matrix(&m).input(), m);
}

#[test]
fn rotation_vjps_keep_small_skew_gradients_beside_large_diagonals() {
    fn check<S: Scalar>() {
        let [x, y, z] = [0, 1, 2].map(Vec3::<S>::unit);
        // At I the diagonal has no tangent component. Uniform scaling by 1/MAX
        // would erase the entire skew part before either pullback sees it.
        let delta = S::EPSILON.squared();
        let skew = z.skew() * delta;
        let grad = Mat3::identity() * S::MAX + skew;
        let expected = Rot6D::new(y * (S::TWO * delta), Vec3::zeros()).input();
        assert_eq!(Rot6D::new(x, y).vjp(&grad), expected);
        assert_eq!(Rot9D::from_matrix(&Mat3::identity()).vjp(&grad), skew);
    }
    check::<f32>();
    check::<f64>();
}

// ---- Rot6D --------------------------------------------------------------------------

proptest! {
    #[test]
    fn rot6d_is_special_orthogonal(a in any_vector::<6>(10.0)) {
        assert_special_orthogonal(&Rot6D::from_vector(a).to_matrix(), PROJECTION);
    }

    #[test]
    fn rot6d_is_special_orthogonal_near_collinear(
        a1 in any_vector::<3>(1.0),
        k in -3.0..3.0f64,
        noise in any_vector::<3>(1e-12),
    ) {
        let r = Rot6D::new(a1, a1 * k + noise).to_matrix();
        assert_special_orthogonal(&r, PROJECTION);
    }

    #[test]
    fn rot6d_roundtrips_rotations(r in any_rotation()) {
        assert_close!(Rot6D::from_matrix(&r).to_matrix(), r, PROJECTION);
    }

    #[test]
    fn rot6d_vjp_matches_central_differences(
        a in any_vector::<6>(2.0).prop_filter("well conditioned", |a| {
            let (a1, a2) = (a.segment::<3>(0), a.segment::<3>(3));
            a1.norm() > 0.1 && a1.cross(&a2).norm() > 0.1 * a1.norm() * a2.norm()
        }),
        g in any_matrix(1.0),
    ) {
        let loss = |x: Vector<f64, 6>| frobenius(&g, &Rot6D::from_vector(x).to_matrix());
        // The separation filter caps the angular amplification at ten.
        let tolerance = 32.0 * DIFFERENCE_ERROR * 10.0;
        assert_close!(Rot6D::from_vector(a).vjp(&g), numeric_gradient(loss, a, H), tolerance);
    }
}

#[test]
fn zero_rotation_encodings_complete_to_identity() {
    let zero = Vec3::<f64>::zeros();
    assert_eq!(Rot6D::new(zero, zero).to_matrix(), Mat3::identity());
    assert_eq!(Rot9D::<f64>::from_matrix(&Mat3::zeros()).to_matrix(), Mat3::identity());
}

#[test]
fn rot6d_degenerate_inputs_stay_finite() {
    let zero = Vec3::zeros();
    let x = Vec3::new(2.0, 0.0, 0.0);
    // Exactly collinear off-axis input: one Gram–Schmidt pass left `b₁` residue in `b₂`.
    let y = Vec3::new(0.0, -0.4048170197445348, 0.0);
    for (a1, a2) in [(zero, zero), (zero, x), (x, zero), (x, x * -3.0), (y, y * 1.5107638117043904)]
    {
        let rot = Rot6D::new(a1, a2);
        assert_special_orthogonal(&rot.to_matrix(), AXIAL);
        assert!(rot.vjp(&Mat3::identity()).iter().all(|g| g.is_finite()));
    }
}

proptest! {
    /// `[k a₁; k a₂]` maps like `[a₁; a₂]`, and the gradient scales as `1/k`, for `k` spanning
    /// most of the `f64` exponent range (the old `‖a₁‖ > ε` guard broke both below `1e-16`).
    #[test]
    fn rot6d_is_scale_invariant(
        a in any_vector::<6>(2.0).prop_filter("well conditioned", |a| {
            let (a1, a2) = (a.segment::<3>(0), a.segment::<3>(3));
            a1.norm() > 0.1 && a1.cross(&a2).norm() > 0.1 * a1.norm() * a2.norm()
        }),
        exponent in -300i32..300,
        g in any_matrix(1.0),
    ) {
        let k = 10f64.powi(exponent);
        let (unit, scaled) = (Rot6D::from_vector(a), Rot6D::from_vector(a * k));
        assert_close!(scaled.to_matrix(), unit.to_matrix(), ORTHOGONALITY);
        let (vjp, scaled_vjp) = (unit.vjp(&g), scaled.vjp(&g) * k);
        assert_close!(scaled_vjp, vjp, PROJECTION * max_abs([1.0, vjp.norm()]));
    }
}

/// For a₂ = e₁ + δ e₃, d(b₂·e₂)/d(a₂·e₂) = 1/|δ| until the guard selects e₂.
/// At the guard the second column has no dependence on a₂. All values are dyadic.
#[test]
fn rot6d_vjp_changes_to_zero_at_the_parallel_guard() {
    fn check<S: Scalar>() {
        let [x, y, z] = [0, 1, 2].map(Vec3::<S>::unit);
        let gradient = y.outer(&y);
        for delta in [S::EPSILON * S::TWO, -S::EPSILON * S::TWO] {
            let smooth = Rot6D::new(x, x + z * delta);
            assert_eq!(smooth.vjp(&gradient).segment::<3>(3) * delta.abs(), y);
            let guarded = Rot6D::new(x, x + z * (delta * S::HALF));
            assert_eq!(guarded.vjp(&gradient).segment::<3>(3), Vec3::zeros());
        }
    }
    check::<f64>();
    check::<f32>();
}

/// Recorded by the numerics review: `a₁ = (0, 1e-8, 0)` in `f32` (and `1e-20` in `f64`) fell
/// below the absolute `‖a₁‖ > ε` guard, so `b₁` became `e₁` instead of `e₂`, and the VJP
/// divided by `ε` where the forward pass divided by `‖a₁‖`.
#[test]
fn rot6d_tiny_first_column_keeps_its_direction() {
    let r = Rot6D::new(Vec3::new(0.0f32, 1e-8, 0.0), Vec3::new(0.0, 0.0, 1.0)).to_matrix();
    assert_eq!(r.column(0), Vec3::new(0.0, 1.0, 0.0));
    let rot = Rot6D::new(Vec3::new(0.0f64, 1e-20, 0.0), Vec3::new(0.0, 0.0, 1.0));
    assert_eq!(rot.to_matrix().column(0), Vec3::new(0.0, 1.0, 0.0));

    // ∂b₁/∂a₁ scales as 1/‖a₁‖: compare against the same input at unit scale.
    let g = Matrix([[0.3, -0.2, 0.5], [0.1, 0.4, -0.6], [0.7, 0.2, 0.9]]);
    let unit = Rot6D::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)).vjp(&g);
    assert_close!(rot.vjp(&g).segment::<3>(0) * 1e-20, unit.segment::<3>(0), AXIAL);
}

#[test]
fn rot6d_handles_huge_and_subnormal_columns() {
    let (a1, a2) = (Vec3::new(1.0, 2.0, -0.5), Vec3::new(-0.3, 0.8, 1.1));
    let expected = Rot6D::new(a1, a2).to_matrix();
    for k in [1e300, 1e-300] {
        assert_close!(Rot6D::new(a1 * k, a2 * k).to_matrix(), expected, PROJECTION);
    }
    // Subnormal inputs keep only a few significant digits, so only orthogonality is exact.
    assert_special_orthogonal(&Rot6D::new(a1 * 4e-320, a2 * 4e-320).to_matrix(), AXIAL);
    let r = Rot6D::new(Vec3::new(1e30f32, 2e30, -5e29), Vec3::new(-3e29, 8e29, 1.1e30)).to_matrix();
    assert!((r.transpose() * r - Mat3::identity()).max_abs() < 8.0 * f32::EPSILON);
}

#[test]
fn rot6d_projects_oblique_columns_at_independent_extreme_scales() {
    fn check<S: Scalar>() {
        let [x, y, z] = [0, 1, 2].map(Vec3::<S>::unit);
        let expected = Mat3::from_columns(
            &(x + y).normalized(),
            &(y - x + z * S::TWO).normalized(),
            &(x - y + z).normalized(),
        );
        // Two projections, two normalizations and a cross product at unit scale.
        let tolerance = 8.0 * S::EPSILON.to_f64();
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let huge = S::MAX * S::lit(0.625);
        for (s, t) in [(tiny, tiny), (huge, huge), (tiny, S::MAX), (S::MAX, tiny)] {
            let r = Rot6D::new((x + y) * s, (y + z) * t).to_matrix();
            assert_close!(r, expected, tolerance);
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn rot6d_vjp_restores_each_column_scale_after_projection() {
    fn check<S: Scalar>() {
        let [x, y, z] = [0, 1, 2].map(Vec3::<S>::unit);
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        // b₂·z varies as δa₂·z/t − δa₁·z/s when a₁ = sx and a₂ = t(x+y).
        for (s, t, g) in [
            (tiny, tiny, tiny),
            (S::ONE, tiny, tiny),
            (tiny, S::ONE, tiny),
            (S::MAX, S::MAX, S::MAX),
        ] {
            let rot = Rot6D::new(x * s, (x + y) * t);
            let gradient = rot.vjp(&(z.outer(&y) * g));
            assert_eq!(gradient.segment::<3>(0), z * -(g / s));
            assert_eq!(gradient.segment::<3>(3), z * (g / t));
        }
        let rot = Rot6D::new(x * tiny, y * tiny);
        assert_eq!(rot.vjp(&(Mat3::identity() * S::MAX)), Vector::zeros());
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn rot6d_propagates_nan() {
    let rot = Rot6D::new(Vec3::new(f64::NAN, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
    assert!(rot.to_matrix().iter().flatten().any(|x| x.is_nan()));
}

// ---- SVD ----------------------------------------------------------------------------

proptest! {
    #[test]
    fn svd_reconstructs_random_matrices(m in any_matrix(10.0)) {
        assert_valid_svd(&m, &m.svd(), PROJECTION);
    }

    #[test]
    fn svd_keeps_tiny_singular_values_accurate(
        u in rotation_vector(0.0..3.0),
        v in rotation_vector(0.0..3.0),
    ) {
        let sigma = [1.0, 1e-5, 1e-10];
        let svd = compose_svd(u, sigma, v).svd();
        for (computed, exact) in svd.sigma().iter().zip(sigma) {
            // Forming U diag(σ) Vᵀ perturbs all entries at scale σ₁ = 1.
            // The column rotations then accumulate relative error at scale σᵢ.
            let tolerance = ulps(4.0) + PROJECTION * exact;
            prop_assert!((computed - exact).abs() <= tolerance, "{computed} vs {exact}");
        }
    }
}

/// Recorded by the numerics review: with a null `σ₃`, `copysign(1, ⟨a₃, n⟩)` read the sign of
/// `−0.0` or of rounding noise, so `U` could come out left-handed despite the documentation.
#[test]
fn svd_completes_a_null_direction_right_handed() {
    // Shrunk by proptest from the property below: the outer product `a bᵀ`.
    let a = Vec3::new(1.9670333693617312, 0.811981970287621, -0.09693530492021825);
    let b = Vec3::new(0.8766778563232184, 1.6191163982772254, -1.02065769539942);
    let recorded = a.outer(&b);
    let signed_zero = Matrix([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -0.0]]);
    for m in [recorded, signed_zero, Mat3::zeros()] {
        let svd = m.svd();
        assert_valid_svd(&m, &svd, ORTHOGONALITY);
        assert_close!(svd.u().determinant(), 1.0, ORTHOGONALITY);
    }
}

proptest! {
    #[test]
    fn svd_of_rank_two_matrices_has_right_handed_u(
        a in any_matrix(2.0),
        b in any_vector::<6>(2.0),
    ) {
        // `A Bᵀ` with `B` spanning two directions has an exactly null third singular value.
        let (b1, b2) = (b.segment::<3>(0), b.segment::<3>(3));
        let m = a * Mat3::from_columns(&b1, &b2, &Vec3::zeros()).transpose();
        let svd = m.svd();
        assert_valid_svd(&m, &svd, PROJECTION);
        assert_close!(svd.u().determinant(), 1.0, PROJECTION);
    }
}

#[test]
fn svd_handles_repeated_and_degenerate_spectra() {
    let (u, v) = (Vec3::new(0.3, -1.2, 0.5), Vec3::new(-0.7, 0.1, 2.0));
    let cases = [
        Mat3::identity(),
        -Mat3::identity(),
        Mat3::zeros(),
        compose_svd(u, [3.0, 2.0, 2.0], v),
        compose_svd(u, [1.0, 1.0, 1.0], v),
        compose_svd(u, [1.0, 1.0, 0.0], v),
        compose_svd(u, [5.0, 0.0, 0.0], v),
        Vec3::new(1.0, 2.0, 3.0).outer(&Vec3::new(-1.0, 0.5, 2.0)),
        Mat3::diagonal(&Vector([1e-300, 1e-300, 0.0])),
    ];
    for m in cases {
        assert_valid_svd(&m, &m.svd(), ORTHOGONALITY);
    }
}

// ---- Rot9D --------------------------------------------------------------------------

proptest! {
    #[test]
    fn rot9d_is_special_orthogonal(m in any_matrix(10.0)) {
        assert_special_orthogonal(&Rot9D::from_matrix(&m).to_matrix(), PROJECTION);
    }

    #[test]
    fn rot9d_is_the_polar_factor(m in any_matrix(10.0)) {
        // M = R P with P symmetric, so RᵀM is symmetric.
        let p = Rot9D::from_matrix(&m).to_matrix().transpose() * m;
        assert_close!(p, p.transpose(), PROJECTION * max_abs([1.0, m.max_abs()]));
    }

    #[test]
    fn rot9d_roundtrips_rotations(r in any_rotation()) {
        assert_close!(Rot9D::from_matrix(&r).to_matrix(), r, PROJECTION);
    }

    #[test]
    fn rot9d_vjp_matches_central_differences(
        m in any_matrix(3.0).prop_filter("away from the cut locus", |m| {
            let p = Rot9D::from_matrix(m).project();
            let sigma = m.svd().sigma();
            let d = p.rotation().determinant() * m.determinant().signum();
            sigma[1] + d * sigma[2] > 0.3 && sigma[2] > 0.05
        }),
        g in any_matrix(1.0),
    ) {
        // Nine terms in the loss and projection sensitivity 2/(σ₂ + dσ₃).
        let tolerance = 32.0 * DIFFERENCE_ERROR * 9.0 * (2.0 / 0.3);
        prop_assert!(rot9d_gradient_error(m, g, H) < tolerance);
    }
}

#[test]
fn rot9d_vjp_matches_central_differences_at_edge_cases() {
    let (u, v) = (Vec3::new(0.4, 0.9, -0.2), Vec3::new(1.1, -0.3, 0.6));
    let g = Matrix([[0.3, -1.0, 0.2], [0.7, 0.1, -0.5], [-0.4, 0.8, 0.9]]);
    let reflect = Mat3::diagonal(&Vector([1.0, 1.0, -1.0]));
    let cases = [
        // d = +1, distinct singular values.
        (compose_svd(u, [3.0, 2.0, 1.0], v), 1e-6),
        // d = −1: the projection flips the smallest direction.
        (compose_svd(u, [3.0, 2.0, 1.0], v) * reflect, 1e-6),
        // Repeated singular values, d = +1 (a scaled rotation).
        (compose_svd(u, [2.0, 2.0, 2.0], v), 1e-6),
        // σ₂ ≈ σ₃, d = +1.
        (compose_svd(u, [3.0, 1.0, 1.0 - 1e-3], v), 1e-6),
        // σ₂ ≈ σ₃, d = −1: σ̃₂ + σ̃₃ = 10⁻³, gradients are large but exact.
        (compose_svd(u, [3.0, 1.0, 1.0 - 1e-3], v) * reflect, 1e-8),
    ];
    for (m, h) in cases {
        let err = rot9d_gradient_error(m, g, h);
        // Normalize by the analytic gradient to cancel the inverse gap.
        // Two projected losses use two SVDs and a nine-term contraction.
        let tolerance = 32.0 * 12.0 * (f64::EPSILON / h + h * h);
        assert!(err < tolerance, "relative gradient error {err:e} for {m:?}");
    }
}

#[test]
fn rot9d_preserves_a_subnormal_half_turn_and_the_absolute_vjp_floor() {
    fn check<S: Scalar>() {
        let half_turn = Mat3::diagonal(&Vector([-S::ONE, -S::ONE, S::ONE]));
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let projection = Rot9D::from_matrix(&(half_turn * tiny)).project();
        assert_eq!(projection.rotation(), half_turn);
        let skew = Vec3::unit(2).skew();
        let gain = S::TWO / S::EPSILON.sqrt();
        assert_eq!(projection.vjp(&skew), skew * gain);
        assert_eq!(projection.vjp(&(skew * tiny)), skew * (tiny * gain));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn rot9d_vjp_survives_overflow_of_singular_values_or_their_sum() {
    fn check<S: Scalar>() {
        let [x, y, z] = [0, 1, 2].map(Vec3::<S>::unit);
        let skew = z.skew();
        // The first matrix has a singular sum 2·MAX, the second has σ₁ = √2·MAX.
        for m in [Mat3::identity(), Mat3::from_columns(&(x + y), &(y - x), &z)] {
            let expected = Rot9D::from_matrix(&m).vjp(&skew);
            let projection = Rot9D::from_matrix(&(m * S::MAX)).project();
            // Allow the rounding of the subnormal gradient and two basis changes.
            let tolerance = 8.0 * S::EPSILON.to_f64();
            assert_close!(projection.vjp(&skew) * S::MAX, expected, tolerance);
            assert_close!(projection.vjp(&(skew * S::MAX)), expected, tolerance);
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn rot9d_cut_locus_gradients_stay_finite() {
    for m in [-Mat3::identity(), Mat3::zeros(), Mat3::diagonal(&Vector([1.0, 1.0, 0.0]))] {
        let rot = Rot9D::from_matrix(&m);
        assert_special_orthogonal(&rot.to_matrix(), AXIAL);
        let g = rot.vjp(&Matrix([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]));
        assert!(g.iter().flatten().all(|x| x.is_finite()), "{g:?}");
    }
}

// ---- f32 ----------------------------------------------------------------------------

#[test]
fn f32_representations_are_special_orthogonal() {
    let a = Vector([0.3f32, -1.2, 0.8, 0.5, 0.4, -2.0]);
    let m = Matrix([[0.9f32, -0.3, 0.2], [0.1, 1.4, -0.6], [-0.5, 0.2, -0.7]]);
    for r in [Rot6D::from_vector(a).to_matrix(), Rot9D::from_matrix(&m).to_matrix()] {
        // On these well-separated matrices the three-term Gram products,
        // determinant and reconstruction stay within eight f32 ulps.
        let err = (r.transpose() * r - Mat3::identity()).max_abs();
        assert!(err < 8.0 * f32::EPSILON, "‖RᵀR − I‖ = {err:e}");
        assert!((r.determinant() - 1.0).abs() < 8.0 * f32::EPSILON);
    }
    let svd = m.svd();
    let (u, sigma, v) = (svd.u(), svd.sigma(), svd.v());
    assert!((u * Mat3::diagonal(&sigma) * v.transpose() - m).max_abs() < 8.0 * f32::EPSILON);
}

/// Squared column norms overflowed for large `‖M‖` (f32 near `1e19`), so every Jacobi
/// rotation was skipped; tiny `‖M‖` underflowed the same way. Singular values must be
/// accurate relative to `‖M‖` across the whole range.
#[test]
fn svd_is_scale_invariant_across_the_float_range() {
    let (u, v) = (rotation(Vector([0.3, -0.7, 0.4])), rotation(Vector([-0.5, 0.2, 0.9])));
    let core = u * Mat3::diagonal(&Vector([3.0, 2.0, 1.0])) * v.transpose();
    for scale in [1e-300, 1e-30, 1.0, 1e10, 1e30, 1e150, 1e300] {
        let svd = (core * scale).svd();
        let sigma = svd.sigma() * (1.0 / scale);
        assert_close!(sigma, Vector([3.0, 2.0, 1.0]), ORTHOGONALITY * 3.0);
        assert_close!(svd.u().transpose() * svd.u(), Mat3::identity(), ORTHOGONALITY);
        assert_close!(svd.v().transpose() * svd.v(), Mat3::identity(), ORTHOGONALITY);
    }
    let core32: Mat3<f32> = Matrix::from_fn(|i, j| core[i][j] as f32);
    for scale in [1e-30f32, 1e-10, 1.0, 1e10, 1e19, 1e30] {
        let svd = (core32 * scale).svd();
        let sigma = svd.sigma() * (1.0 / scale);
        for (k, expected) in [3.0f32, 2.0, 1.0].into_iter().enumerate() {
            // Scale the per-column f32 budget by the leading singular value.
            assert!(
                (sigma[k] - expected).abs() < 16.0 * f32::EPSILON * 3.0,
                "scale {scale}: σ = {:?}",
                svd.sigma()
            );
        }
        let gram = svd.u().transpose() * svd.u() - Mat3::identity();
        assert!(gram.max_abs() < 8.0 * f32::EPSILON, "scale {scale}: UᵀU − I = {gram:?}");
    }
}

/// Scaling by a power of two is exact, so `U` and `V` don't change for ordinary inputs.
#[test]
fn svd_prescaling_leaves_ordinary_inputs_bit_identical() {
    let m = Matrix([[0.9, -0.3, 0.2], [0.1, 1.7, -0.4], [0.5, 0.25, 0.8]]);
    let (a, b) = (m.svd(), (m * 8.0).svd());
    assert_eq!(a.u(), b.u());
    assert_eq!(a.v(), b.v());
    assert_eq!(a.sigma() * 8.0, b.sigma());
}
