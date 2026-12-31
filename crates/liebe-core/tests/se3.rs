//! `Se3` invariants (design doc §8.2), plus `LieAlgebra` for `Se3` and `Sim3`.

mod common;

use core::f64::consts::PI;

use common::{any_vector, assert_close, rotation_vector, stress_angle, unit_quaternion};
use liebe_core::linalg::max_abs;
use liebe_core::numeric::central_difference;
use liebe_core::{
    LieAlgebra, LieGroup, LieJacobian, Line, Manifold, Matrix, Plane, Point, Se3, Sim3, So3, Vec3,
    Vector,
};
use proptest::prelude::*;

type Mat4 = Matrix<f64, 4, 4>;

/// `ξ^ = [[[ω]×, v], [0, 0]]`.
fn hat(xi: Vector<f64, 6>) -> Mat4 {
    let omega = xi.segment::<3>(3).skew();
    Matrix::from_fn(|i, j| match (i, j) {
        (3, _) => 0.0,
        (_, 3) => xi[i],
        _ => omega[i][j],
    })
}

/// Reference `exp` of a `4 × 4` matrix by scaling and squaring a Taylor series.
fn expm(m: Mat4) -> Mat4 {
    let squarings = max_abs([1.0, m.max_abs()]).log2().ceil() as i32 + 4;
    let m = m * 0.5f64.powi(squarings);
    let (mut term, mut sum) = (Mat4::identity(), Mat4::identity());
    for k in 1..30 {
        term = term * m * (1.0 / k as f64);
        sum += term;
    }
    (0..squarings).fold(sum, |e, _| e * e)
}

/// `‖A − B‖∞` of the homogeneous matrices: no sign ambiguity, unlike motors.
fn distance(a: Se3<f64>, b: Se3<f64>) -> f64 {
    (a.to_matrix() - b.to_matrix()).max_abs()
}

fn twist(angles: impl Strategy<Value = f64>) -> impl Strategy<Value = Vector<f64, 6>> {
    (any_vector::<3>(3.0), rotation_vector(angles)).prop_map(|(v, omega)| join(v, omega))
}

fn join(v: Vec3<f64>, omega: Vec3<f64>) -> Vector<f64, 6> {
    let mut xi = Vector::zeros();
    xi.set_segment(0, &v);
    xi.set_segment(3, &omega);
    xi
}

fn any_se3() -> impl Strategy<Value = Se3<f64>> {
    (unit_quaternion(), any_vector::<3>(10.0))
        .prop_map(|(q, t)| Se3::new(So3::from_quaternion(q), t))
}

fn any_point() -> impl Strategy<Value = Vec3<f64>> {
    any_vector::<3>(10.0)
}

/// `ad_ξ eₖ = d/dt (Ad(exp(t ξ)) eₖ)|₀`, checked on the entire basis.
fn check_adjoint_derivative<G: LieAlgebra<D, Scalar = f64>, const D: usize>(xi: Vector<f64, D>) {
    let ad = G::ad(xi);
    for k in 0..D {
        let column = |Vector([t])| G::exp(xi * t).adjoint().column(k);
        assert_close!(ad.column(k), central_difference(column, 1e-6).column(0), 1e-8);
    }
}

proptest! {
    #[test]
    fn exp_matches_the_matrix_exponential(xi in twist(stress_angle())) {
        assert_close!(Se3::exp(xi).to_matrix(), expm(hat(xi)), 1e-12);
    }

    #[test]
    fn from_matrix_inverts_to_matrix(g in any_se3()) {
        let m = g.to_matrix();
        // Reconstructing both a unit rotor and its ideal lane costs a few ulps of t.
        assert_close!(Se3::from_matrix(&m).to_matrix(), m, 16.0 * f64::EPSILON * m.max_abs());
    }

    #[test]
    fn log_exp_roundtrip(xi in twist(stress_angle())) {
        let theta = xi.segment::<3>(3).norm();
        let g = Se3::exp(xi);
        if theta < PI - 1e-9 {
            assert_close!(g.log(), xi, 1e-10);
        } else {
            // At θ = π, ω and −ω are the same rotation but give different v.
            prop_assert!(distance(Se3::exp(g.log()), g) < 1e-12);
        }
    }

    #[test]
    fn exp_log_roundtrip(g in any_se3()) {
        prop_assert!(distance(Se3::exp(g.log()), g) < 1e-12);
    }

    #[test]
    fn pure_translation_roundtrips(v in any_vector::<3>(100.0)) {
        let xi = join(v, Vec3::new(0.0, 0.0, 0.0));
        let g = Se3::exp(xi);
        assert_close!(g.translation(), v, 1e-13);
        assert_close!(g.log(), xi, 1e-13);
    }

    #[test]
    fn rotation_and_translation_roundtrip(q in unit_quaternion(), t in any_point()) {
        let rotation = So3::from_quaternion(q);
        let g = Se3::new(rotation, t);
        assert_close!(g.rotation().to_matrix(), rotation.to_matrix(), 1e-15);
        assert_close!(g.translation(), t, 1e-13);
    }

    #[test]
    fn action_is_rotation_then_translation(g in any_se3(), p in any_point()) {
        let expected = g.rotation() * p + g.translation();
        assert_close!(g * p, expected, 1e-13);
        assert_close!((g * Point::new(p[0], p[1], p[2])).xyz(), expected, 1e-13);
    }

    #[test]
    fn plane_and_line_actions_follow_points(g in any_se3(), p in any_point(), d in any_point()) {
        prop_assume!(d.norm() > 1e-3);
        let moved = g * Line::through(p, d);
        let expected = Line::through(g * p, g.rotation() * d);
        assert_close!(moved.direction(), expected.direction(), 1e-12);
        assert_close!(moved.moment(), expected.moment(), 1e-10);

        let n = d.normalized();
        let plane = Plane::from_parts(n, -n.dot(&p));
        let (n_moved, offset) = (g * plane).parts();
        // The moved plane contains the moved point.
        prop_assert!((n_moved.dot(&(g * p)) + offset).abs() < 1e-10);
    }

    #[test]
    fn action_is_a_homomorphism(a in any_se3(), b in any_se3(), p in any_point()) {
        assert_close!((a * b) * p, a * (b * p), 1e-12);
    }

    #[test]
    fn product_is_associative(a in any_se3(), b in any_se3(), c in any_se3()) {
        prop_assert!(distance((a * b) * c, a * (b * c)) < 1e-12);
    }

    #[test]
    fn inverse_and_identity(g in any_se3()) {
        prop_assert!(distance(g * g.inverse(), Se3::IDENTITY) < 1e-13);
        prop_assert!(distance(g.inverse() * g, Se3::IDENTITY) < 1e-13);
        prop_assert!(distance(g * Se3::IDENTITY, g) < 1e-15);
    }

    #[test]
    fn adjoint_conjugates_the_exponential(g in any_se3(), xi in twist(0.0..3.0)) {
        let conjugated = g * Se3::exp(xi) * g.inverse();
        prop_assert!(distance(conjugated, Se3::exp(g.adjoint() * xi)) < 1e-10);
    }

    #[test]
    fn adjoint_is_a_homomorphism(a in any_se3(), b in any_se3()) {
        assert_close!((a * b).adjoint(), a.adjoint() * b.adjoint(), 1e-11);
    }

    #[test]
    fn left_jacobian_inverts(xi in twist(stress_angle())) {
        let product = Se3::left_jacobian(xi) * Se3::left_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), 1e-10);
    }

    #[test]
    fn left_jacobian_inverts_up_to_two_pi(xi in twist(PI..(2.0 * PI - 0.1))) {
        let product = Se3::left_jacobian(xi) * Se3::left_jacobian_inv(xi);
        assert_close!(product, Matrix::identity(), 1e-8);
    }

    #[test]
    fn right_jacobian_linearizes_exp(xi in twist(0.0..3.0)) {
        // exp(ξ + δ) ≈ exp(ξ) · exp(J_r(ξ) δ).
        let g = Se3::exp(xi);
        let numeric = central_difference(|delta| (Se3::exp(xi + delta)).boxminus(&g), 1e-6);
        assert_close!(Se3::right_jacobian(xi), numeric, 1e-7);
    }

    #[test]
    fn left_jacobian_linearizes_exp(xi in twist(stress_angle())) {
        // exp(ξ + δ) ≈ exp(J_l(ξ) δ) · exp(ξ).
        let g = Se3::exp(xi);
        // The relative motion stays near identity even when the base rotation crosses π.
        let numeric = central_difference(|delta| (Se3::exp(xi + delta) * g.inverse()).log(), 1e-6);
        assert_close!(Se3::left_jacobian(xi), numeric, 1e-7);
    }

    #[test]
    fn right_jacobian_inverse_recovers_the_increment(xi in twist(0.0..3.0)) {
        let g = Se3::exp(xi);
        let numeric = central_difference(|delta| g.boxplus(delta).log(), 1e-6);
        assert_close!(Se3::right_jacobian_inv(xi), numeric, 1e-7);
    }

    #[test]
    fn boxplus_inverts_boxminus(g in any_se3(), other in any_se3()) {
        prop_assert!(distance(other.boxplus(g.boxminus(&other)), g) < 1e-10);
    }

    #[test]
    fn ad_is_the_derivative_of_the_adjoint(xi in twist(0.0..3.0)) {
        check_adjoint_derivative::<Se3<f64>, 6>(xi);
    }

    #[test]
    fn ad_is_the_matrix_commutator(a in twist(0.0..3.0), b in twist(0.0..3.0)) {
        let bracket = Se3::ad(a) * b;
        let (ha, hb) = (hat(a), hat(b));
        let commutator = ha * hb - hb * ha;
        let expected = join(
            Vec3::new(commutator[0][3], commutator[1][3], commutator[2][3]),
            commutator.block::<3, 3>(0, 0).vee(),
        );
        assert_close!(bracket, expected, 1e-12);
    }

    #[test]
    fn sim3_embedding_agrees(g in any_se3(), p in any_point()) {
        let similarity = Sim3::from(g);
        assert_close!(similarity.scale(), 1.0, 0.0);
        assert_close!(similarity * p, g * p, 1e-12);
        prop_assert!(distance(similarity.rigid_part(), g) < 1e-13);
    }

    #[test]
    fn sim3_ad_is_the_derivative_of_its_adjoint(zeta in sim3_tangent()) {
        check_adjoint_derivative::<Sim3<f64>, 7>(zeta);
    }

    #[test]
    fn study_drift_stays_bounded(steps in proptest::collection::vec(twist(0.0..3.0), 64)) {
        let g = steps.iter().fold(Se3::IDENTITY, |g, &xi| g * Se3::exp(xi));
        let [norm, beta] = g.motor().study_residuals();
        prop_assert!(norm.abs() < 1e-13 && beta.abs() < 1e-12);
        let [norm, beta] = g.normalized().motor().study_residuals();
        prop_assert!(norm.abs() < 1e-15 && beta.abs() < 1e-14);
    }
}

fn sim3_tangent() -> impl Strategy<Value = Vector<f64, 7>> {
    (any_vector::<3>(2.0), rotation_vector(0.0..3.0), -2.0..2.0).prop_map(|(v, omega, sigma)| {
        let mut zeta = Vector::zeros();
        zeta.set_segment(0, &v);
        zeta.set_segment(3, &omega);
        zeta[6] = sigma;
        zeta
    })
}

#[test]
fn identity_has_zero_log() {
    assert_close!(Se3::<f64>::IDENTITY.log(), Vector::zeros(), 0.0);
    assert_eq!(Se3::exp(Vector::<f64, 6>::zeros()), Se3::IDENTITY);
}

#[test]
fn half_turn_screw_roundtrips() {
    let g = Se3::exp(Vector([0.5, -1.0, 2.0, 0.0, 0.0, PI]));
    assert!(distance(Se3::exp(g.log()), g) < 1e-14);
    assert_close!(g.log().segment::<3>(3).norm(), PI, 1e-15);
}

#[test]
fn f32_roundtrips() {
    for theta in [0.0f32, 1e-3, 0.3, 0.5, 2.0, 3.1] {
        let xi = Vector([0.3, -0.7, 1.1, theta * 0.6, -theta * 0.8, 0.0]);
        let back = Se3::exp(xi).log();
        let error = (back - xi).max_abs();
        assert!(error < 1e-5, "θ = {theta}: error {error:e}");
        let product = Se3::left_jacobian(xi) * Se3::left_jacobian_inv(xi);
        assert!((product - Matrix::identity()).max_abs() < 1e-5, "θ = {theta}");
    }
}

#[test]
fn from_matrix_preserves_a_half_turn_and_translation_in_f32() {
    let m = Matrix([
        [-1.0_f32, 0.0, 0.0, 3.0],
        [0.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    let g = Se3::from_matrix(&m);
    assert_eq!(g * Vec3::new(1.0, 2.0, 3.0), Vec3::new(2.0, 4.0, -2.0));
    assert_eq!(g.to_matrix(), m);
}
