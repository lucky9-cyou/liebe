//! Replays the Lean oracle (`proofs/fixtures`) in `f32`.
//!
//! The `f64` replay (`oracle.rs`) never reaches the `f32` code paths: their own series switches
//! (`SMALL_EPS_LOW = 1e-2`, `SMALL_EPS_HIGH = 0.5`), the 12-term unit-disc sums and the `f32`
//! constants. Here every exact value is rounded once, from the fixture's 40-digit decimal, to
//! `f32`, and tolerances are in `f32` ulps of the largest exact component, with the same
//! budgets as `oracle.rs`:
//! - `EXACT` (0 ulp): polynomial formulas on small dyadic inputs, still exact in 24 bits;
//! - `DIVIDED` (8 ulp) and `NORMALIZED` (16 ulp): a division or square root, or inputs
//!   normalized in floating point, feeding a few products;
//! - transcendental functions: the fixture's `8 κ + 4` ulp for the cancellation `κ` of the
//!   evaluated expression. `series_full` uses the `f32` branch's own `κ`. Below `0.5` its
//!   four-term polynomials have `κ = 1` and truncation below a tenth of an `f32` ulp.

mod common;

use common::oracle::{Case, load};
use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{
    Bivector, LieAlgebra, LieGroup, LieJacobian, Line, Mat3, Matrix, Motor, Plane, Point, Reflect,
    Se3, Se23, Sim3, So3, Vec3, Vector, series,
};

const EXACT: f64 = 0.0;
const DIVIDED: f64 = 8.0;
const NORMALIZED: f64 = 16.0;

const fn vec3(v: [f32; 3]) -> Vec3<f32> {
    Vec3::new(v[0], v[1], v[2])
}

/// Fixture lines are joins of dyadic points, so `d · m = 0` exactly.
fn line(coordinates: [f32; 6]) -> Line<f32> {
    Line::try_from_array(coordinates, 0.0).expect("fixture lines are simple")
}

fn mat3(m: [f32; 9]) -> Mat3<f32> {
    Matrix::from_fn(|i, j| m[3 * i + j])
}

fn flatten<const R: usize, const C: usize, const N: usize>(m: &Matrix<f32, R, C>) -> [f32; N] {
    core::array::from_fn(|k| m[k / C][k % C])
}

fn rotation(q: [f32; 4]) -> So3<f32> {
    So3::from_quaternion(q)
}

fn for_each_case(category: &str, check: impl Fn(&Case)) {
    let fixture = load(category);
    assert_eq!(fixture.category, category);
    for case in &fixture.cases {
        check(case);
    }
}

/// `8 κ + 4` ulp (the `f64` replay's `branch_tolerance` without a truncation term).
fn branch_tolerance(condition: f64) -> f64 {
    8.0 * condition + 4.0
}

// ---- PGA ----------------------------------------------------------------------------------------

#[test]
fn incidence_matches_the_oracle_in_f32() {
    for_each_case("pga_incidence", |c| {
        let (p, q) =
            (Plane::from_array(c.input_f32("plane_p")), Plane::from_array(c.input_f32("plane_q")));
        let (l, k) = (line(c.input_f32("line_l")), line(c.input_f32("line_k")));
        let (x, y) =
            (Point::from_array(c.input_f32("point_x")), Point::from_array(c.input_f32("point_y")));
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
fn motors_and_sandwiches_match_the_oracle_in_f32() {
    for_each_case("pga_motor", |c| {
        let (m, n) = (Motor::from_array(c.input_f32("m")), Motor::from_array(c.input_f32("n")));
        c.check("Motor*Motor", "m_times_n", (m * n).to_array(), EXACT);
        c.check("Motor::reverse", "reverse_m", m.reverse().to_array(), EXACT);
        c.check("Motor::study_residuals", "study_m", m.study_residuals(), EXACT);
        c.check("Motor::inverse", "inverse_m", m.inverse().to_array(), DIVIDED);
        let (p, q) =
            (Plane::from_array(c.input_f32("plane_p")), Plane::from_array(c.input_f32("plane_q")));
        c.check("Plane*Plane", "p_times_q", (p * q).to_array(), EXACT);
        c.check(
            "Motor::normalized",
            "normalized_raw",
            Motor::from_array(c.input_f32("raw")).normalized().to_array(),
            DIVIDED,
        );
        let t = vec3(c.input_f32("translation"));
        let rigid = Motor::new(rotation(c.input_f32("quaternion")), t);
        c.check("Motor::new", "rigid", rigid.to_array(), DIVIDED);
        let exact = Motor::from_array(c.output_f32("rigid"));
        c.check("Motor::translation", "in.translation", exact.translation().0, DIVIDED);
    });
    for_each_case("pga_sandwich", |c| {
        let m = Motor::from_array(c.input_f32("m"));
        c.check(
            "Motor*Plane",
            "plane",
            (m * Plane::from_array(c.input_f32("plane"))).to_array(),
            EXACT,
        );
        c.check(
            "Motor*Point",
            "point",
            (m * Point::from_array(c.input_f32("point"))).to_array(),
            EXACT,
        );
        c.check("Motor*Line", "line", (m * line(c.input_f32("line"))).to_array(), EXACT);
        c.check(
            "Motor*Bivector",
            "bivector",
            (m * Bivector::from_array(c.input_f32("bivector"))).to_array(),
            EXACT,
        );
    });
}

#[test]
fn reflections_match_the_oracle_in_f32() {
    for_each_case("pga_reflect", |c| {
        let mirror = Plane::from_array(c.input_f32("mirror"));
        let (x, y) =
            (Point::from_array(c.input_f32("point_x")), Point::from_array(c.input_f32("point_y")));
        let plane = Plane::from_array(c.input_f32("plane"));
        c.check("Plane::reflect(Plane)", "plane", mirror.reflect(plane).to_array(), DIVIDED);
        c.check("Plane::reflect(Point)", "point_x", mirror.reflect(x).to_array(), DIVIDED);
        c.check(
            "Plane::reflect(Line)",
            "line",
            mirror.reflect(line(c.input_f32("line"))).to_array(),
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

// ---- Groups -------------------------------------------------------------------------------------

#[test]
fn groups_match_the_oracle_in_f32() {
    for_each_case("so3", |c| {
        let (a, b) = (rotation(c.input_f32("a")), rotation(c.input_f32("b")));
        let ab = a * b;
        c.check("So3::from_quaternion", "a_unit", a.quaternion(), NORMALIZED);
        c.check::<9>("So3::to_matrix", "a_matrix", flatten(&a.to_matrix()), NORMALIZED);
        c.check("So3*So3", "a_times_b", ab.quaternion(), NORMALIZED);
        c.check::<9>("So3*So3", "a_times_b_matrix", flatten(&ab.to_matrix()), NORMALIZED);
        c.check("So3*Vec3", "a_times_vector", (a * vec3(c.input_f32("vector"))).0, NORMALIZED);
    });
    for_each_case("sim3", |c| {
        let g = |p: &str| {
            Sim3::new(
                rotation(c.input_f32(&format!("{p}_quaternion"))),
                vec3(c.input_f32(&format!("{p}_translation"))),
                c.input_scalar_f32(&format!("{p}_scale")),
            )
        };
        let (a, b) = (g("a"), g("b"));
        let ab = a * b;
        c.check::<9>("Sim3*Sim3", "ab_rotation", flatten(&ab.rotation().to_matrix()), NORMALIZED);
        c.check("Sim3*Sim3", "ab_translation", ab.translation().0, NORMALIZED);
        c.check("Sim3*Sim3", "ab_scale", [ab.scale()], EXACT);
        c.check("Sim3*Vec3", "a_point", (a * vec3(c.input_f32("point"))).0, NORMALIZED);
        let inverse = a.inverse();
        c.check::<9>(
            "Sim3::inverse",
            "a_inverse_rotation",
            flatten(&inverse.rotation().to_matrix()),
            NORMALIZED,
        );
        c.check("Sim3::inverse", "a_inverse_translation", inverse.translation().0, NORMALIZED);
        // The scales are small dyadics, so only the reciprocal rounds.
        c.check("Sim3::inverse", "a_inverse_scale", [inverse.scale()], 1.0);
    });
    for_each_case("adjoint", |c| {
        let (q, t) = (rotation(c.input_f32("quaternion")), vec3(c.input_f32("translation")));
        c.check::<36>("Se3::adjoint", "se3", flatten(&Se3::new(q, t).adjoint()), NORMALIZED);
        let sim3 = Sim3::new(q, t, c.input_scalar_f32("scale"));
        c.check::<49>("Sim3::adjoint", "sim3", flatten(&sim3.adjoint()), NORMALIZED);
    });
}

fn check_jacobians<G, const D: usize, const N: usize>(c: &Case)
where
    G: LieJacobian<D, Scalar = f32> + LieAlgebra<D>,
{
    let xi = Vector(c.input_f32::<D>("tangent"));
    c.check::<N>("LieAlgebra::ad", "ad", flatten(&G::ad(xi)), EXACT);
    let tolerance = |key: &str| 8.0 + 8.0 * c.output_scalar(key);
    c.check::<N>(
        "LieJacobian::left_jacobian",
        "jl",
        flatten(&G::left_jacobian(xi)),
        tolerance("condition"),
    );
    c.check::<N>(
        "LieJacobian::left_jacobian_inv",
        "jl_inv",
        flatten(&G::left_jacobian_inv(xi)),
        tolerance("condition"),
    );
    c.check::<N>(
        "LieJacobian::right_jacobian",
        "jr",
        flatten(&G::right_jacobian(xi)),
        tolerance("condition_r"),
    );
    c.check::<N>(
        "LieJacobian::right_jacobian_inv",
        "jr_inv",
        flatten(&G::right_jacobian_inv(xi)),
        tolerance("condition_r"),
    );
}

/// Repeated rotations must not count as distinct cases merely because the case names differ.
#[test]
fn jacobian_tangents_remain_distinct_in_f32() {
    fn check<const D: usize>(cases: &[Case], group: &str) {
        let mut tangents = Vec::new();
        for case in cases.iter().filter(|c| c.name.starts_with(group)) {
            let xi = Vector(case.input_f32::<D>("tangent"));
            assert!(!tangents.contains(&xi), "{}: repeated tangent {xi:?}", case.name);
            tangents.push(xi);
        }
        assert!(tangents.len() >= 24, "{group} needs at least 24 distinct tangents");
    }

    let fixture = load("jacobians");
    check::<3>(&fixture.cases, "so3/");
    check::<6>(&fixture.cases, "se3/");
    check::<7>(&fixture.cases, "sim3/");
}

/// The `f32` Jacobians, through `f32`'s own switches (`θ < 0.5` takes the series).
#[test]
fn jacobians_match_the_oracle_in_f32() {
    for_each_case("jacobians", |c| match c.name.split_once('/').expect("`group/index`").0 {
        "so3" => check_jacobians::<So3<f32>, 3, 9>(c),
        "se3" => check_jacobians::<Se3<f32>, 6, 36>(c),
        "sim3" => check_jacobians::<Sim3<f32>, 7, 49>(c),
        other => panic!("unknown group `{other}`"),
    });
}

/// `exp ζ = (I + KJ, Wv, exp σ)` from the rational Jacobian blocks. The scale costs a
/// single exponential. For `log`, use the rounded reference pose so errors in the two
/// Rust maps cannot cancel. Matrix-to-quaternion normalization precedes the solve for `v`.
#[test]
fn sim3_exponential_and_logarithm_match_the_oracle_in_f32() {
    let fixture = load("jacobians");
    for c in fixture.cases.iter().filter(|c| c.name.starts_with("sim3/")) {
        let zeta = Vector(c.input_f32("tangent"));
        let pose = Sim3::exp(zeta);
        c.check::<9>("Sim3::exp", "rotation", flatten(&pose.rotation().to_matrix()), DIVIDED);
        c.check("Sim3::exp", "translation", pose.translation().0, DIVIDED);
        c.check("Sim3::exp", "scale", [pose.scale()], 2.0);

        let r = So3::from_matrix(&mat3(c.output_f32("rotation")));
        let [scale] = c.output_f32("scale");
        let exact = Sim3::new(r, vec3(c.output_f32("translation")), scale);
        c.check("Sim3::log", "in.tangent", exact.log().0, NORMALIZED);
    }
}

/// Nine-dimensional powers of `ad`, with both vector columns varied independently.
#[test]
fn extended_poses_match_the_oracle_f32() {
    for_each_case("se23", |c| {
        check_jacobians::<Se23<f32>, 9, 81>(c);
        let xi = Vector(c.input_f32("tangent"));
        let q = rotation(c.input_f32("quaternion"));
        let g = Se23::new(q, xi.segment(0), xi.segment(3));
        c.check::<81>("Se23::adjoint", "adjoint", flatten(&g.adjoint()), NORMALIZED);

        let pose = Se23::exp(xi);
        c.check::<9>("Se23::exp", "rotation", flatten(&pose.rotation().to_matrix()), DIVIDED);
        c.check("Se23::exp", "velocity", pose.velocity().0, DIVIDED);
        c.check("Se23::exp", "position", pose.position().0, DIVIDED);

        let r = So3::from_matrix(&mat3(c.output_f32("rotation")));
        let exact = Se23::new(r, vec3(c.output_f32("velocity")), vec3(c.output_f32("position")));
        c.check("Se23::log", "in.tangent", exact.log().0, NORMALIZED);
    });
}

#[test]
fn so3_exponential_and_logarithm_match_the_oracle_in_f32() {
    for_each_case("motor_exp", |c| {
        let omega = Vector(c.input_f32::<6>("twist")).segment::<3>(3);
        let [w, yz, zx, xy, ..] = c.output_f32::<8>("motor");
        let q = [w, -yz, -zx, -xy];
        c.check_rotor(So3::exp(omega), DIVIDED);
        for (api, reference) in [("So3::log(q)", q), ("So3::log(-q)", q.map(|x| -x))] {
            let log = So3::from_quaternion(reference).log();
            c.check_omega(api, log, DIVIDED);
        }
    });
}

#[test]
fn exponentials_and_half_turns_match_the_oracle_in_f32() {
    for_each_case("motor_exp", |c| {
        let xi = Vector(c.input_f32("twist"));
        c.check("Motor::exp", "motor", Motor::exp(Bivector::from_twist(xi)).to_array(), DIVIDED);
        c.check("Se3::exp", "motor", Se3::exp(xi).motor().to_array(), DIVIDED);
        let exact = Motor::from_array(c.output_f32("motor"));
        c.check("Motor::log", "in.twist", exact.log().twist().0, DIVIDED);
        let se3 = Se3::from_motor(exact).log();
        c.check("Se3::log", "in.twist", se3.0, DIVIDED);
    });
    for_each_case("half_turn", |c| {
        let q = c.input_f32::<4>("quaternion");
        let [w, ..] = q;
        assert_eq!(w, 0.0, "{}: a half turn has w = 0", c.name);
        let rotation = So3::from_quaternion(q);
        c.check("So3::log", "so3_log", rotation.log().0, DIVIDED);
        let t = vec3(c.input_f32("translation"));
        let m = Motor::new(rotation, t);
        c.check("Motor::new", "motor", m.to_array(), DIVIDED);
        c.check("Motor::log", "twist", m.log().twist().0, DIVIDED);
        c.check("Se3::log", "twist", Se3::new(rotation, t).log().0, DIVIDED);
    });
}

// ---- Learning representations -------------------------------------------------------------------

/// The same projection error budget as `rot6d_vjp_matches_the_oracle`, in f32 ulps.
#[test]
fn rot6d_vjp_matches_the_oracle_in_f32() {
    for_each_case("rot6d", |c| {
        let rot = Rot6D::new(vec3(c.input_f32("a1")), vec3(c.input_f32("a2")));
        let kappa = c.output_scalar("condition_sq").sqrt();
        let gradient = rot.vjp(&mat3(c.input_f32("grad")));
        c.check("Rot6D::vjp", "gradient", gradient.0, 8.0 + 8.0 * kappa);
    });
}

#[test]
fn rotation_representations_match_the_oracle_in_f32() {
    for_each_case("rot6d", |c| {
        let rot = Rot6D::new(vec3(c.input_f32("a1")), vec3(c.input_f32("a2")));
        c.check::<9>("Rot6D::to_matrix", "matrix", flatten(&rot.to_matrix()), NORMALIZED);
    });
    for_each_case("rot9d", |c| {
        let [s1, s2, s3] = c.input::<3>("signed_singular_values");
        assert!(Vector([s1, s2, s3]).is_finite());
        let kappa = s1 / (s1 + s2).min(s1 + s3).min(s2 + s3);
        let projection = Rot9D::from_matrix(&mat3(c.input_f32("matrix"))).project();
        c.check::<9>("Rot9D::project", "rotation", flatten(&projection.rotation()), 16.0 * kappa);
        c.check::<9>(
            "Projection::vjp",
            "gradient",
            flatten(&projection.vjp(&mat3(c.input_f32("grad")))),
            32.0 * kappa * kappa,
        );
    });
}

/// The axis-aligned factors are signed permutations. The only amplification is
/// the reciprocal gap in the 23-plane, cancelled by the oracle's divisor for
/// this precision. Budget one division and the final rescaling.
#[test]
fn rot9d_projection_and_scaled_vjp_match_both_sides_of_the_cut_f32() {
    for_each_case("rot9d_cut", |c| {
        let projection = Rot9D::from_matrix(&mat3(c.input_f32("matrix"))).project();
        c.check::<9>("Rot9D::project", "rotation", flatten(&projection.rotation()), EXACT);
        let gradient = projection.vjp(&mat3(c.input_f32("grad")));
        let scaled = gradient * c.input_scalar_f32("divisor_f32");
        c.check::<9>("Projection::vjp", "scaled_gradient", flatten(&scaled), DIVIDED);
    });
}

// ---- Series -------------------------------------------------------------------------------------

#[test]
fn series_match_the_oracle_in_f32() {
    for_each_case("series", |c| {
        let (kind, _) = c.name.split_once('/').expect("`kind/index`");
        let x = || c.input_scalar_f32("x");
        let (api, actual) = match kind {
            "sinc" => ("series::sinc", series::sinc(x())),
            "one_minus_cos_over_sq" => {
                ("series::one_minus_cos_over_sq", series::one_minus_cos_over_sq(x()))
            }
            "theta_minus_sin_over_cube" => {
                ("series::theta_minus_sin_over_cube", series::theta_minus_sin_over_cube(x()))
            }
            "jl_inv_gamma" => ("series::jl_inv_gamma", series::jl_inv_gamma(x())),
            "atan2_over_y" => (
                "series::atan2_over_y",
                series::atan2_over_y(c.input_scalar_f32("y"), c.input_scalar_f32("x")),
            ),
            "exp_m1_over_x" => ("series::exp_m1_over_x", series::exp_m1_over_x(x())),
            other => panic!("unknown series `{other}`"),
        };
        c.check(api, "value", [actual], 4.0);
        c.check(api, "reference", [actual], 4.0);
    });
    for_each_case("series_full", |c| {
        let (kind, _) = c.name.split_once('/').expect("`kind/index`");
        let x = c.input_scalar_f32("x");
        let (api, actual) = match kind {
            "sinc" => ("series::sinc", series::sinc(x)),
            "one_minus_cos_over_sq" => {
                ("series::one_minus_cos_over_sq", series::one_minus_cos_over_sq(x))
            }
            "jl_inv_gamma" => ("series::jl_inv_gamma", series::jl_inv_gamma(x)),
            "atan2_over_y" => {
                ("series::atan2_over_y", series::atan2_over_y(c.input_scalar_f32("y"), x))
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
        c.check(api, "value", [actual], branch_tolerance(c.output_scalar("condition_f32")));
    });
    for_each_case("sim3_w", |c| {
        let (a, b, cc) = series::sim3_w(c.input_scalar_f32("sigma"), c.input_scalar_f32("theta"));
        let condition = c.output::<3>("condition");
        c.check_w([a, b, cc], condition.map(branch_tolerance));
    });
}

/// In [0.1, 0.5) the f64 numerator cancels but f32 evaluates a polynomial.
/// Its first omitted term fits inside the existing rounding allowance.
#[test]
fn series_budget_matches_the_f32_switches() {
    use liebe_core::Scalar;

    for_each_case("series_full", |c| {
        let (kind, _) = c.name.split_once('/').expect("`kind/index`");
        let x = c.input_scalar_f32("x");
        let (argument, threshold) = match kind {
            "sinc" => (x.abs(), f32::SMALL_EPS_LOW),
            "one_minus_cos_over_sq" => (x.abs() / 2.0, f32::SMALL_EPS_LOW),
            "atan2_over_y" => (c.input_scalar_f32("y"), f32::SMALL_EPS_LOW * x),
            "theta_minus_sin_over_cube" | "sin_minus_cos_over_cube" | "jl_inv_gamma" => {
                (x.abs(), f32::SMALL_EPS_HIGH)
            }
            "se3_c3" | "se3_c4" => (x.abs(), 1.0),
            "se3_d1" | "se3_d2" | "se3_d3" => (x.abs(), 2.0),
            other => panic!("unknown series `{other}`"),
        };
        let series_branch = argument < threshold;
        let condition = c.output_scalar("condition_f32");
        let expected = if series_branch { 1.0 } else { c.output_scalar("condition") };
        assert_eq!(condition, expected, "{}", c.name);

        let [value] = c.output_f32("value");
        let truncation = c.output_scalar("truncation_f32");
        let unit = f64::from(common::oracle::ulp_f32(value));
        assert_eq!(truncation > 0.0, series_branch && argument != 0.0, "{}", c.name);
        assert!((0.0..0.1 * unit).contains(&truncation), "{}", c.name);
    });
}
