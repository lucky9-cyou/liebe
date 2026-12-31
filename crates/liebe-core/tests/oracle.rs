//! Replays the Lean oracle (`proofs/fixtures`, `lake exe oracle`) against liebe-core.
//!
//! The fixtures are exact evaluations of the proven definitions, so a refactor or a SIMD
//! rewrite that keeps `lake build` green but changes a formula fails here.
//!
//! Tolerances are in units of the largest exact component (see `common::oracle::Case::check`):
//! - `EXACT` (0 ulp): polynomial formulas on small dyadic inputs. Every intermediate is a
//!   dyadic with few bits, so `f64` arithmetic is exact and any deviation is a wrong formula.
//! - `DIVIDED` (8 ulp): one or two roundings from a division or square root feeding a short
//!   sum of products.
//! - `NORMALIZED` (16 ulp): inputs normalized in floating point (`So3::from_quaternion`), then
//!   composed through a few products (or, for adjoints, re-extracted from a motor before
//!   forming `[t]× R`); each step adds `≲ 2` ulp.
//!
//! Measured headroom (`LIEBE_ORACLE_REPORT=1`): `EXACT` checks are bit-exact, `DIVIDED` ones
//! stay within 3 ulp and `NORMALIZED` ones within 8 ulp.
//!
//! Transcendental functions (`series_full`, `sim3_w`, `motor_exp`) are compared against their
//! true values, which the oracle sums from their power series far past any truncation. Their
//! tolerance comes from the fixture itself (`branch_tolerance`): the truncation `series.rs`
//! makes in its series branch, plus `8κ + 4` ulp for the cancellation `κ` of the evaluated
//! expression. Just below its `0.1` switch, `sin_minus_cos_over_cube` uses 46 of 57.1 ulp,
//! almost all truncation. Motor `exp`/`log` stay within 2 ulp.
//!
//! Jacobians (`jacobians`) are compared against `Σ ad_ζⁿ/(n + 1)!` and its exact inverse with
//! `8 + 8 κ` ulp, `κ = ‖J‖∞ ‖J⁻¹‖∞` from the fixture (measured: at most 8 ulp, against budgets of
//! 16 to 150). The half turn and rotations just below `π` stay within 3 ulp. A `1e-12` relative
//! perturbation of Barfoot's `c₄` fails the Jacobian replay. `oracle_f32.rs` replays the same
//! fixtures in `f32`.

mod common;

use common::oracle::{Case, load};
use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{
    Bivector, LieAlgebra, LieGroup, Line, Mat3, Matrix, Motor, Plane, Point, Reflect, Scalar, Se3,
    Se23, Sim3, So3, Vec3, Vector, series,
};

const EXACT: f64 = 0.0;
const DIVIDED: f64 = 8.0;
const NORMALIZED: f64 = 16.0;

// ---- Conversions between fixture arrays and liebe types ----------------------------------------

const fn vec3(v: [f64; 3]) -> Vec3<f64> {
    Vec3::new(v[0], v[1], v[2])
}

/// Fixture lines are joins of dyadic points, so `d · m = 0` exactly.
fn line(coordinates: [f64; 6]) -> Line<f64> {
    Line::try_from_array(coordinates, 0.0).expect("fixture lines are simple")
}

fn mat3(m: [f64; 9]) -> Mat3<f64> {
    Matrix::from_fn(|i, j| m[3 * i + j])
}

/// Row-major entries of an `R × C` matrix (`N = R C`).
fn flatten<const R: usize, const C: usize, const N: usize>(m: &Matrix<f64, R, C>) -> [f64; N] {
    core::array::from_fn(|k| m[k / C][k % C])
}

fn mat3_array(m: &Mat3<f64>) -> [f64; 9] {
    flatten(m)
}

fn rotation(q: [f64; 4]) -> So3<f64> {
    So3::from_quaternion(q)
}

fn for_each_case(category: &str, check: impl Fn(&Case)) {
    let fixture = load(category);
    assert_eq!(fixture.category, category);
    for case in &fixture.cases {
        check(case);
    }
}

// ---- PGA ------------------------------------------------------------------------------------------

#[test]
fn incidence_matches_the_oracle() {
    for_each_case("pga_incidence", |c| {
        let (p, q) = (Plane::from_array(c.input("plane_p")), Plane::from_array(c.input("plane_q")));
        let (l, k) = (line(c.input("line_l")), line(c.input("line_k")));
        let (x, y) = (Point::from_array(c.input("point_x")), Point::from_array(c.input("point_y")));
        c.check("Plane^Plane", "p_meet_q", (p ^ q).to_array(), EXACT);
        c.check("Plane^Line", "p_meet_l", (p ^ l).to_array(), EXACT);
        c.check("Line^Plane", "l_meet_p", (l ^ p).to_array(), EXACT);
        c.check("Plane^Point", "p_meet_x", [p ^ x], EXACT);
        c.check("Point^Plane", "x_meet_p", [x ^ p], EXACT);
        c.check("Line^Line", "l_meet_k", [l ^ k], EXACT);
        c.check("Point&Point", "x_join_y", (x & y).to_array(), EXACT);
        c.check("Point&Line", "x_join_l", (x & l).to_array(), EXACT);
        c.check("Line&Point", "l_join_x", (l & x).to_array(), EXACT);
        c.check("!Plane", "dual_p", (!p).to_array(), EXACT);
        c.check("!Point", "dual_x", (!x).to_array(), EXACT);
        c.check("!Line", "dual_l", (!l).to_array(), EXACT);
    });
}

#[test]
fn motor_algebra_matches_the_oracle() {
    for_each_case("pga_motor", |c| {
        let (m, n) = (Motor::from_array(c.input("m")), Motor::from_array(c.input("n")));
        c.check("Motor*Motor", "m_times_n", (m * n).to_array(), EXACT);
        c.check("Motor::reverse", "reverse_m", m.reverse().to_array(), EXACT);
        c.check("Motor::study_residuals", "study_m", m.study_residuals(), EXACT);
        c.check("Motor::inverse", "inverse_m", m.inverse().to_array(), DIVIDED);
        c.check(
            "Plane*Plane",
            "p_times_q",
            (Plane::from_array(c.input("plane_p")) * Plane::from_array(c.input("plane_q")))
                .to_array(),
            EXACT,
        );
        c.check(
            "Motor::normalized",
            "normalized_raw",
            Motor::from_array(c.input("raw")).normalized().to_array(),
            DIVIDED,
        );
        let t = c.input::<3>("translation");
        let rigid = Motor::new(So3::from_quaternion(c.input("quaternion")), vec3(t));
        c.check("Motor::new", "rigid", rigid.to_array(), DIVIDED);
        let exact_rigid = Motor::from_array(c.output("rigid"));
        c.check("Motor::translation", "in.translation", exact_rigid.translation().0, DIVIDED);
    });
}

#[test]
fn sandwiches_match_the_oracle() {
    for_each_case("pga_sandwich", |c| {
        let m = Motor::from_array(c.input("m"));
        c.check(
            "Motor*Plane",
            "plane",
            (m * Plane::from_array(c.input("plane"))).to_array(),
            EXACT,
        );
        c.check(
            "Motor*Point",
            "point",
            (m * Point::from_array(c.input("point"))).to_array(),
            EXACT,
        );
        c.check("Motor*Line", "line", (m * line(c.input("line"))).to_array(), EXACT);
        c.check(
            "Motor*Bivector",
            "bivector",
            (m * Bivector::from_array(c.input("bivector"))).to_array(),
            EXACT,
        );
    });
}

#[test]
fn reflections_match_the_oracle() {
    for_each_case("pga_reflect", |c| {
        let mirror = Plane::from_array(c.input("mirror"));
        let (x, y) = (Point::from_array(c.input("point_x")), Point::from_array(c.input("point_y")));
        c.check(
            "Plane::reflect(Plane)",
            "plane",
            mirror.reflect(Plane::from_array(c.input("plane"))).to_array(),
            DIVIDED,
        );
        c.check("Plane::reflect(Point)", "point_x", mirror.reflect(x).to_array(), DIVIDED);
        c.check(
            "Plane::reflect(Line)",
            "line",
            mirror.reflect(line(c.input("line"))).to_array(),
            DIVIDED,
        );
        c.check(
            "Plane::reflect(Line)",
            "reflected_join",
            mirror.reflect(x & y).to_array(),
            DIVIDED,
        );
        c.check(
            "Point&Point",
            "join_of_reflections",
            (mirror.reflect(x) & mirror.reflect(y)).to_array(),
            DIVIDED,
        );
    });
}

// ---- Groups ---------------------------------------------------------------------------------------

#[test]
fn so3_matches_the_oracle() {
    for_each_case("so3", |c| {
        let (a, b) = (rotation(c.input("a")), rotation(c.input("b")));
        c.check("So3::from_quaternion", "a_unit", a.quaternion(), NORMALIZED);
        c.check("So3::to_matrix", "a_matrix", mat3_array(&a.to_matrix()), NORMALIZED);
        c.check("So3*So3", "a_times_b", (a * b).quaternion(), NORMALIZED);
        c.check("So3*So3", "a_times_b_matrix", mat3_array(&(a * b).to_matrix()), NORMALIZED);
        c.check("So3*Vec3", "a_times_vector", (a * vec3(c.input("vector"))).0, NORMALIZED);
    });
}

fn sim3(c: &Case, prefix: &str) -> Sim3<f64> {
    Sim3::new(
        rotation(c.input(&format!("{prefix}_quaternion"))),
        vec3(c.input(&format!("{prefix}_translation"))),
        c.input_scalar(&format!("{prefix}_scale")),
    )
}

#[test]
fn sim3_matches_the_oracle() {
    for_each_case("sim3", |c| {
        let (a, b) = (sim3(c, "a"), sim3(c, "b"));
        let ab = a * b;
        c.check("Sim3*Sim3", "ab_rotation", mat3_array(&ab.rotation().to_matrix()), NORMALIZED);
        c.check("Sim3*Sim3", "ab_translation", ab.translation().0, NORMALIZED);
        c.check("Sim3*Sim3", "ab_scale", [ab.scale()], EXACT);
        c.check("Sim3*Vec3", "a_point", (a * vec3(c.input("point"))).0, NORMALIZED);
        let inverse = a.inverse();
        c.check(
            "Sim3::inverse",
            "a_inverse_rotation",
            mat3_array(&inverse.rotation().to_matrix()),
            NORMALIZED,
        );
        c.check("Sim3::inverse", "a_inverse_translation", inverse.translation().0, NORMALIZED);
        c.check("Sim3::inverse", "a_inverse_scale", [inverse.scale()], 1.0);
    });
}

#[test]
fn adjoints_match_the_oracle() {
    for_each_case("adjoint", |c| {
        let (q, t) = (rotation(c.input("quaternion")), vec3(c.input("translation")));
        let se3 = Se3::new(q, t);
        c.check::<36>("Se3::adjoint", "se3", flatten(&se3.adjoint()), NORMALIZED);
        let sim3 = Sim3::new(q, t, c.input_scalar("scale"));
        c.check::<49>("Sim3::adjoint", "sim3", flatten(&sim3.adjoint()), NORMALIZED);
    });
}

// ---- Learning representations ---------------------------------------------------------------------

#[test]
fn rot6d_matches_the_oracle() {
    for_each_case("rot6d", |c| {
        let rot = Rot6D::new(vec3(c.input("a1")), vec3(c.input("a2")));
        c.check("Rot6D::to_matrix", "matrix", mat3_array(&rot.to_matrix()), NORMALIZED);
    });
}

/// Projecting `a₂` incurs error on the scale of `‖a₂‖`. Normalizing that residual
/// amplifies it by `κ = ‖a₂‖ / ‖u₂‖`. Budget 8 ulp per normalization, with the second
/// weighted by `κ` to cover its contribution to both gradient blocks.
#[test]
fn rot6d_vjp_matches_the_oracle() {
    for_each_case("rot6d", |c| {
        let rot = Rot6D::new(vec3(c.input("a1")), vec3(c.input("a2")));
        let kappa = c.output_scalar("condition_sq").sqrt();
        let gradient = rot.vjp(&mat3(c.input("grad")));
        c.check("Rot6D::vjp", "gradient", gradient.0, 8.0 + 8.0 * kappa);
    });
}

/// `M = R V Σ̃ Vᵀ` is exact in Lean but rounded on the way into `f64`, so the projection sees a
/// relative perturbation `‖δM‖/σ₁ ≲ ε`. First-order perturbation of the polar factor amplifies
/// it by `κ = σ₁ / min(σ̃ᵢ + σ̃ⱼ)` in `R` and by `κ²` in the VJP, whose Sylvester solve divides by
/// the gaps once more; the tolerances are `16 κ` and `32 κ²` ulp (measured: ≤ 4.5 and ≤ 15 ulp,
/// the latter 12 ulp at `κ = 1`, with `κ ∈ [1, 2.7]`).
#[test]
fn rot9d_matches_the_oracle() {
    for_each_case("rot9d", |c| {
        let [s1, s2, s3] = c.input::<3>("signed_singular_values");
        assert!(Vector([s1, s2, s3]).is_finite());
        let gap = (s1 + s2).min(s1 + s3).min(s2 + s3);
        let kappa = s1 / gap;
        let projection = Rot9D::from_matrix(&mat3(c.input("matrix"))).project();
        c.check("Rot9D::project", "rotation", mat3_array(&projection.rotation()), 16.0 * kappa);
        let gradient = projection.vjp(&mat3(c.input("grad")));
        c.check("Projection::vjp", "gradient", mat3_array(&gradient), 32.0 * kappa * kappa);
    });
}

/// The axis-aligned factors are signed permutations. The only amplification is
/// the reciprocal gap in the 23-plane, cancelled by the oracle's divisor for
/// this precision. Budget one division and the final rescaling.
#[test]
fn rot9d_projection_and_scaled_vjp_match_both_sides_of_the_cut() {
    for_each_case("rot9d_cut", |c| {
        let projection = Rot9D::from_matrix(&mat3(c.input("matrix"))).project();
        c.check::<9>("Rot9D::project", "rotation", flatten(&projection.rotation()), EXACT);
        let gradient = projection.vjp(&mat3(c.input("grad")));
        let scaled = gradient * c.input_scalar("divisor_f64");
        c.check::<9>("Projection::vjp", "scaled_gradient", flatten(&scaled), DIVIDED);
    });
}

// ---- Series ---------------------------------------------------------------------------------------

/// The truncated polynomials of `series.rs` below their switches. `series.rs` evaluates the
/// same coefficients by Horner, so it must agree to a few roundings (`2` ulp per Horner step
/// is generous for these short, rapidly decaying sums). The independent reference
/// differs by less than one ulp, so check both with the same budget.
#[test]
fn series_match_the_oracle() {
    for_each_case("series", |c| {
        let (kind, _) = c.name.split_once('/').expect("series cases are `kind/index`");
        let (api, actual) = match kind {
            "sinc" => ("series::sinc", series::sinc(c.input_scalar("x"))),
            "one_minus_cos_over_sq" => (
                "series::one_minus_cos_over_sq",
                series::one_minus_cos_over_sq(c.input_scalar("x")),
            ),
            "theta_minus_sin_over_cube" => (
                "series::theta_minus_sin_over_cube",
                series::theta_minus_sin_over_cube(c.input_scalar("x")),
            ),
            "jl_inv_gamma" => ("series::jl_inv_gamma", series::jl_inv_gamma(c.input_scalar("x"))),
            "atan2_over_y" => (
                "series::atan2_over_y",
                series::atan2_over_y(c.input_scalar("y"), c.input_scalar("x")),
            ),
            "exp_m1_over_x" => {
                ("series::exp_m1_over_x", series::exp_m1_over_x(c.input_scalar("x")))
            }
            other => panic!("unknown series `{other}`"),
        };
        let bound = c.output_scalar("bound");
        let unit = common::oracle::ulp(c.output_scalar("value"));
        assert!((0.0..unit).contains(&bound), "{}: {bound:e} exceeds one ulp", c.name);
        c.check(api, "value", [actual], 4.0);
        c.check(api, "reference", [actual], 4.0);
    });
}

/// Both tails start with two positive terms. Subtracting the rounded polynomial from the
/// reference would erase these corrections, which can be much smaller than one ulp.
#[test]
fn series_bounds_include_the_second_positive_term() {
    for_each_case("series", |c| {
        let (kind, _) = c.name.split_once('/').expect("series cases are `kind/index`");
        let x = c.input_scalar("x");
        let lower = match kind {
            // |B₁₀|/10! and |B₁₂|/12! with a common denominator. On these dyadic
            // angles the numerator is exact, so only the final division rounds.
            "jl_inv_gamma" => x.powi(8) * (27_300.0 + 691.0 * x * x) / 1_307_674_368_000.0,
            "exp_m1_over_x" if x > 0.0 => x.powi(4) * (6.0 + x) / 720.0,
            _ => return,
        };
        assert!(lower <= c.output_scalar("bound"), "{}: remainder below {lower:e}", c.name);
    });
}

/// The tolerance for comparing against a true function value: the `series.rs` truncation the
/// oracle reports (zero in the closed-form branch), plus rounding that grows with the
/// cancellation `condition = Σ|terms|/|value|` of the evaluated expression (`8 κ + 4` ulp:
/// a handful of roundings per term, as for `DIVIDED`).
fn branch_tolerance(value: f64, truncation: f64, condition: f64) -> f64 {
    truncation / common::oracle::ulp(value) + 8.0 * condition + 4.0
}

/// Each threshold itself and its two sides within one f32 relative spacing.
fn assert_switch(arguments: &[f64], switch: f64, name: &str) {
    let spacing = switch * f64::from(f32::EPSILON);
    assert!(
        arguments.iter().any(|&x| (switch - spacing..switch).contains(&x)),
        "{name} < {switch}"
    );
    assert!(arguments.contains(&switch), "{name} = {switch}");
    assert!(arguments.iter().any(|&x| switch < x && x <= switch + spacing), "{name} > {switch}");
}

#[test]
fn rotation_coefficients_cover_both_precisions_at_the_switch() {
    let fixture = load("series_full");
    for kind in ["sinc", "one_minus_cos_over_sq", "jl_inv_gamma", "atan2_over_y"] {
        let switches = if kind == "jl_inv_gamma" {
            [f64::SMALL_EPS_HIGH, f64::from(f32::SMALL_EPS_HIGH)]
        } else {
            [f64::SMALL_EPS_LOW, f64::from(f32::SMALL_EPS_LOW)]
        };
        let mut arguments = Vec::new();
        for c in &fixture.cases {
            if c.name.split_once('/').expect("series cases are `kind/index`").0 != kind {
                continue;
            }
            let x = c.input_scalar("x");
            let argument = match kind {
                "atan2_over_y" if x <= 0.0 => {
                    assert_eq!(c.output_scalar("truncation"), 0.0, "{}", c.name);
                    continue;
                }
                "atan2_over_y" => c.input_scalar("y") / x,
                "one_minus_cos_over_sq" => x.abs() / 2.0,
                _ => x.abs(),
            };
            let truncated = argument > 0.0 && argument < switches[0];
            assert_eq!(c.output_scalar("truncation") > 0.0, truncated, "{}", c.name);
            arguments.push(argument);
        }
        for switch in switches {
            assert_switch(&arguments, switch, kind);
        }
    }
}

#[test]
fn motor_half_angles_cover_the_switches_and_large_screw_motions() {
    let mut half_angles = Vec::new();
    for c in load("motor_exp").cases {
        let xi = Vector(c.input::<6>("twist"));
        let v = xi.segment::<3>(0);
        let omega = xi.segment::<3>(3);
        if omega.dot(&v) != 0.0 {
            half_angles.push(omega.norm() / 2.0);
        }
    }
    for switch in [
        f64::SMALL_EPS_LOW,
        f64::from(f32::SMALL_EPS_LOW),
        f64::SMALL_EPS_HIGH,
        f64::from(f32::SMALL_EPS_HIGH),
    ] {
        assert_switch(&half_angles, switch, "motor half-angle");
    }
    assert!(half_angles.iter().any(|&u| (0.75..1.5).contains(&u)));
}

/// `series.rs` against the true coefficient functions (the oracle sums their power series far
/// past every truncation), in both branches: below the switch the error is the reported
/// truncation, above it the closed form's rounding scaled by its cancellation.
#[test]
fn coefficient_functions_match_the_oracle_in_both_branches() {
    for_each_case("series_full", |c| {
        let (kind, _) = c.name.split_once('/').expect("series cases are `kind/index`");
        let x = c.input_scalar("x");
        let (api, actual) = match kind {
            "sinc" => ("series::sinc", series::sinc(x)),
            "one_minus_cos_over_sq" => {
                ("series::one_minus_cos_over_sq", series::one_minus_cos_over_sq(x))
            }
            "jl_inv_gamma" => ("series::jl_inv_gamma", series::jl_inv_gamma(x)),
            "atan2_over_y" => {
                ("series::atan2_over_y", series::atan2_over_y(c.input_scalar("y"), x))
            }
            "theta_minus_sin_over_cube" => {
                ("series::theta_minus_sin_over_cube", series::theta_minus_sin_over_cube(x))
            }
            "sin_minus_cos_over_cube" => {
                ("series::sin_minus_cos_over_cube", series::sin_minus_cos_over_cube(x))
            }
            "se3_c3" => ("series::se3_q.1", series::se3_q(x).1),
            "se3_c4" => ("series::se3_q.2", series::se3_q(x).2),
            "se3_d1" => ("series::se3_q_derivatives.0", series::se3_q_derivatives(x).0),
            "se3_d2" => ("series::se3_q_derivatives.1", series::se3_q_derivatives(x).1),
            "se3_d3" => ("series::se3_q_derivatives.2", series::se3_q_derivatives(x).2),
            other => panic!("unknown series `{other}`"),
        };
        let value = c.output_scalar("value");
        assert!((0.0..1e-40).contains(&c.output_scalar("bound")), "{}", c.name);
        let ulps =
            branch_tolerance(value, c.output_scalar("truncation"), c.output_scalar("condition"));
        c.check(api, "value", [actual], ulps);
    });
}

/// `series::sim3_w` against `W = Σ (σI + K)ⁿ/(n + 1)!` (`Exp.wCoeffs`), coefficient by
/// coefficient, in the unit-disc series branch and the closed-form branch.
#[test]
fn sim3_w_matches_the_oracle() {
    for_each_case("sim3_w", |c| {
        let (a, b, cc) = series::sim3_w(c.input_scalar("sigma"), c.input_scalar("theta"));
        let exact = c.output::<3>("abc");
        let truncation = c.output::<3>("truncation");
        let condition = c.output::<3>("condition");
        let ulps =
            core::array::from_fn(|k| branch_tolerance(exact[k], truncation[k], condition[k]));
        c.check_w([a, b, cc], ulps);
    });
}

/// `Motor::exp` and `Se3::exp` against the exponential series of the proven geometric product
/// (`Exp.expSeries`), and `log` back to the dyadic twist. The closed form rounds through
/// `cos u`, `sinc u` and `sin_minus_cos_over_cube(u)` into a few products (`DIVIDED`); `log`
/// reads a motor that was itself rounded on the way in and divides by `sinc u` once more.
#[test]
fn motor_exponential_matches_the_oracle() {
    for_each_case("motor_exp", |c| {
        let xi = c.input::<6>("twist");
        c.check(
            "Motor::exp",
            "motor",
            Motor::exp(Bivector::from_twist(Vector(xi))).to_array(),
            DIVIDED,
        );
        c.check("Se3::exp", "motor", Se3::exp(Vector(xi)).motor().to_array(), DIVIDED);
        let exact = Motor::from_array(c.output("motor"));
        c.check("Motor::log", "in.twist", exact.log().twist().0, DIVIDED);
        let se3 = Se3::from_motor(exact).log();
        c.check("Se3::log", "in.twist", se3.0, DIVIDED);
    });
}

/// The rotor in the PGA exponential is [w, −x, −y, −z]. Check the imaginary
/// part on its own scale even for tiny angles, then log both signs of the
/// reference quaternion independently of the Rust exponential.
#[test]
fn so3_exponential_and_logarithm_match_the_oracle() {
    for_each_case("motor_exp", |c| {
        let omega = Vector(c.input::<6>("twist")).segment::<3>(3);
        let [w, yz, zx, xy, ..] = c.output::<8>("motor");
        let q = [w, -yz, -zx, -xy];
        c.check_rotor(So3::exp(omega), DIVIDED);
        for (api, reference) in [("So3::log(q)", q), ("So3::log(-q)", q.map(|x| -x))] {
            let log = So3::from_quaternion(reference).log();
            c.check_omega(api, log, DIVIDED);
        }
    });
}

// ---- Jacobians and the half turn --------------------------------------------------------------

/// The tolerance for a Jacobian or its inverse: `8 + 8 κ` ulp of the largest exact entry, with
/// `κ = ‖J‖∞ ‖J⁻¹‖∞` from the fixture. The closed forms (and `Sim3`'s scaling and squaring)
/// are backward stable, so their entrywise error scales with the condition number; the `8`
/// covers the few roundings of the coefficient functions when `κ ≈ 1`.
fn jacobian_tolerance(condition: f64) -> f64 {
    8.0 + 8.0 * condition
}

fn check_jacobians<G, const D: usize, const N: usize>(c: &Case)
where
    G: liebe_core::LieJacobian<D, Scalar = f64> + LieAlgebra<D>,
{
    let xi = Vector(c.input::<D>("tangent"));
    c.check::<N>("LieAlgebra::ad", "ad", flatten(&G::ad(xi)), EXACT);
    let (cl, cr) = (c.output_scalar("condition"), c.output_scalar("condition_r"));
    c.check::<N>(
        "LieJacobian::left_jacobian",
        "jl",
        flatten(&G::left_jacobian(xi)),
        jacobian_tolerance(cl),
    );
    c.check::<N>(
        "LieJacobian::left_jacobian_inv",
        "jl_inv",
        flatten(&G::left_jacobian_inv(xi)),
        jacobian_tolerance(cl),
    );
    c.check::<N>(
        "LieJacobian::right_jacobian",
        "jr",
        flatten(&G::right_jacobian(xi)),
        jacobian_tolerance(cr),
    );
    c.check::<N>(
        "LieJacobian::right_jacobian_inv",
        "jr_inv",
        flatten(&G::right_jacobian_inv(xi)),
        jacobian_tolerance(cr),
    );
}

/// `So3`, `Se3` and `Sim3` Jacobians against `Σ ad_ζⁿ/(n + 1)!` (`Jacobian.jlApply`) and its
/// exact inverse, from `θ = 0` through both series switches to `π − 1.5·10⁻⁷`, with `σ` up
/// to `±2`.
#[test]
fn jacobians_match_the_oracle() {
    for_each_case("jacobians", |c| match c.name.split_once('/').expect("`group/index`").0 {
        "so3" => check_jacobians::<So3<f64>, 3, 9>(c),
        "se3" => check_jacobians::<Se3<f64>, 6, 36>(c),
        "sim3" => check_jacobians::<Sim3<f64>, 7, 49>(c),
        other => panic!("unknown group `{other}`"),
    });
}

/// `exp ζ = (I + KJ, Wv, exp σ)` from the rational Jacobian blocks. The scale costs a
/// single exponential. For `log`, use the rounded reference pose so errors in the two
/// Rust maps cannot cancel. Matrix-to-quaternion normalization precedes the solve for `v`.
#[test]
fn sim3_exponential_and_logarithm_match_the_oracle() {
    let fixture = load("jacobians");
    for c in fixture.cases.iter().filter(|c| c.name.starts_with("sim3/")) {
        let zeta = Vector(c.input("tangent"));
        let pose = Sim3::exp(zeta);
        c.check::<9>("Sim3::exp", "rotation", flatten(&pose.rotation().to_matrix()), DIVIDED);
        c.check("Sim3::exp", "translation", pose.translation().0, DIVIDED);
        c.check("Sim3::exp", "scale", [pose.scale()], 2.0);

        let r = So3::from_matrix(&mat3(c.output("rotation")));
        let [scale] = c.output("scale");
        let exact = Sim3::new(r, vec3(c.output("translation")), scale);
        c.check("Sim3::log", "in.tangent", exact.log().0, NORMALIZED);
    }
}

/// Nine-dimensional powers of `ad`, with both vector columns varied independently.
#[test]
fn extended_poses_match_the_oracle() {
    for_each_case("se23", |c| {
        check_jacobians::<Se23<f64>, 9, 81>(c);
        let xi = Vector(c.input("tangent"));
        let q = rotation(c.input("quaternion"));
        let g = Se23::new(q, xi.segment(0), xi.segment(3));
        c.check::<81>("Se23::adjoint", "adjoint", flatten(&g.adjoint()), NORMALIZED);

        let pose = Se23::exp(xi);
        c.check::<9>("Se23::exp", "rotation", flatten(&pose.rotation().to_matrix()), DIVIDED);
        c.check("Se23::exp", "velocity", pose.velocity().0, DIVIDED);
        c.check("Se23::exp", "position", pose.position().0, DIVIDED);

        let r = So3::from_matrix(&mat3(c.output("rotation")));
        let exact = Se23::new(r, vec3(c.output("velocity")), vec3(c.output("position")));
        c.check("Se23::log", "in.tangent", exact.log().0, NORMALIZED);
    });
}

/// The exact half turn `w = 0`: `So3::log` and the motor logarithm take the axis whose first
/// nonzero component is positive (`docs/decisions.md`), whichever sign the quaternion carries.
/// The quaternion `(0, x, y, z)/n` is rounded on the way in, so the axis is off by `≲ 1` ulp
/// before `log` multiplies it by `π` (`DIVIDED`).
#[test]
fn half_turn_logarithms_match_the_oracle() {
    for_each_case("half_turn", |c| {
        let q = c.input::<4>("quaternion");
        assert_eq!(q[0], 0.0, "{}: a half turn has w = 0", c.name);
        let rotation = So3::from_quaternion(q);
        c.check("So3::log", "so3_log", rotation.log().0, DIVIDED);
        let t = vec3(c.input("translation"));
        let m = Motor::new(rotation, t);
        c.check("Motor::new", "motor", m.to_array(), DIVIDED);
        c.check("Motor::log", "twist", m.log().twist().0, DIVIDED);
        c.check("Se3::log", "twist", Se3::new(rotation, t).log().0, DIVIDED);
    });
}

#[test]
#[should_panic(expected = "non-finite tolerance")]
fn an_infinite_budget_cannot_hide_a_wrong_result() {
    let case = &load("motor_exp").cases[0];
    case.check("Motor::exp", "motor", [0.0; 8], f64::INFINITY);
}

/// Bound the oracle's own residual separately from the error of the Rust kernel.
#[test]
fn rational_reference_tails_stay_below_1e_40() {
    for category in ["motor_exp", "jacobians", "se23"] {
        for_each_case(category, |c| {
            assert!((0.0..1e-40).contains(&c.output_scalar("bound")), "{}", c.name);
        });
    }
    for_each_case("sim3_w", |c| {
        let bound = c.output::<3>("bound");
        assert!(bound.iter().all(|&x| x >= 0.0) && bound.iter().sum::<f64>() < 1e-40, "{}", c.name);
    });
}
