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
//!   evaluated expression. `κ` is reported for the `f64` branch; where the `f32` switch is
//!   higher (`[0.1, 0.5)`), `f32` takes the series with `κ = 1`, so the `f64` value is an upper
//!   bound. The truncations of the `f32` series (four terms below `0.5`, twelve on the unit
//!   disc) stay below a tenth of an `f32` ulp, so they need no budget of their own.

mod common;

use common::oracle::{Case, assert_ulps_f32, load};
use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{
    Bivector, LieGroup, LieJacobian, Line, Mat3, Matrix, Motor, Plane, Point, Reflect, Se3, Sim3,
    So3, Vec3, Vector, series,
};

const EXACT: f64 = 0.0;
const DIVIDED: f64 = 8.0;
const NORMALIZED: f64 = 16.0;

const fn vec3(v: [f32; 3]) -> Vec3<f32> {
    Vec3::new(v[0], v[1], v[2])
}

const fn motor(m: [f32; 8]) -> Motor<f32> {
    Motor { p1: [m[0], m[1], m[2], m[3]], p2: [m[4], m[5], m[6], m[7]] }
}

const fn motor_array(m: Motor<f32>) -> [f32; 8] {
    let ([s, a, b, c], [d, e, f, g]) = (m.p1, m.p2);
    [s, a, b, c, d, e, f, g]
}

fn line(l: [f32; 6]) -> Line<f32> {
    Line::from_plucker(vec3([l[0], l[1], l[2]]), vec3([l[3], l[4], l[5]]), 0.0)
        .expect("fixture lines are simple")
}

const fn line_array(l: Line<f32>) -> [f32; 6] {
    bivector_array(l.bivector())
}

const fn bivector(b: [f32; 6]) -> Bivector<f32> {
    Bivector::new(vec3([b[0], b[1], b[2]]), vec3([b[3], b[4], b[5]]))
}

const fn bivector_array(b: Bivector<f32>) -> [f32; 6] {
    let ([a, b1, c], [d, e, f]) = (b.euclidean.0, b.ideal.0);
    [a, b1, c, d, e, f]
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
    for case in &load(category).cases {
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
        let (p, q) = (Plane(c.input_f32("plane_p")), Plane(c.input_f32("plane_q")));
        let (l, k) = (line(c.input_f32("line_l")), line(c.input_f32("line_k")));
        let (x, y) = (Point(c.input_f32("point_x")), Point(c.input_f32("point_y")));
        c.check_f32("p_meet_q", line_array(p ^ q), EXACT);
        c.check_f32("p_meet_l", (p ^ l).0, EXACT);
        c.check_f32("p_meet_x", [p ^ x], EXACT);
        c.check_f32("l_meet_k", [l ^ k], EXACT);
        c.check_f32("x_join_y", line_array(x & y), EXACT);
        c.check_f32("x_join_l", (x & l).0, EXACT);
        c.check_f32("dual_p", (!p).0, EXACT);
        c.check_f32("dual_l", line_array(!l), EXACT);
    });
}

#[test]
fn motors_and_sandwiches_match_the_oracle_in_f32() {
    for_each_case("pga_motor", |c| {
        let (m, n) = (motor(c.input_f32("m")), motor(c.input_f32("n")));
        c.check_f32("m_times_n", motor_array(m * n), EXACT);
        c.check_f32("study_m", m.study_residuals(), EXACT);
        c.check_f32("inverse_m", motor_array(m.inverse()), DIVIDED);
        c.check_f32("normalized_raw", motor_array(motor(c.input_f32("raw")).normalized()), DIVIDED);
        let rigid = Motor::from_rotation_translation(
            c.input_f32("quaternion"),
            vec3(c.input_f32("translation")),
        );
        c.check_f32("rigid", motor_array(rigid), DIVIDED);
    });
    for_each_case("pga_sandwich", |c| {
        let m = motor(c.input_f32("m"));
        c.check_f32("plane", (m * Plane(c.input_f32("plane"))).0, EXACT);
        c.check_f32("point", (m * Point(c.input_f32("point"))).0, EXACT);
        c.check_f32("line", line_array(m * line(c.input_f32("line"))), EXACT);
        c.check_f32("bivector", bivector_array(m * bivector(c.input_f32("bivector"))), EXACT);
    });
}

#[test]
fn reflections_match_the_oracle_in_f32() {
    for_each_case("pga_reflect", |c| {
        let mirror = Plane(c.input_f32("mirror"));
        let (x, y) = (Point(c.input_f32("point_x")), Point(c.input_f32("point_y")));
        c.check_f32("point_x", mirror.reflect(x).0, DIVIDED);
        c.check_f32("line", line_array(mirror.reflect(line(c.input_f32("line")))), DIVIDED);
        c.check_f32("reflected_join", line_array(mirror.reflect(x & y)), DIVIDED);
        c.check_f32(
            "join_of_reflections",
            line_array(mirror.reflect(x) & mirror.reflect(y)),
            DIVIDED,
        );
    });
}

// ---- Groups -------------------------------------------------------------------------------------

#[test]
fn groups_match_the_oracle_in_f32() {
    for_each_case("so3", |c| {
        let (a, b) = (rotation(c.input_f32("a")), rotation(c.input_f32("b")));
        c.check_f32::<9>("a_matrix", flatten(&a.matrix()), NORMALIZED);
        c.check_f32("a_times_b", (a * b).quaternion(), NORMALIZED);
        c.check_f32("a_times_vector", (a * vec3(c.input_f32("vector"))).0, NORMALIZED);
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
        c.check_f32("ab_translation", (a * b).translation().0, NORMALIZED);
        c.check_f32("a_point", (a * vec3(c.input_f32("point"))).0, NORMALIZED);
        c.check_f32("a_inverse_translation", a.inverse().translation().0, NORMALIZED);
    });
    for_each_case("adjoint", |c| {
        let (q, t) = (rotation(c.input_f32("quaternion")), vec3(c.input_f32("translation")));
        c.check_f32::<36>(
            "se3",
            flatten(&Se3::from_rotation_translation(q, t).adjoint()),
            NORMALIZED,
        );
        let sim3 = Sim3::new(q, t, c.input_scalar_f32("scale"));
        c.check_f32::<49>("sim3", flatten(&sim3.adjoint()), NORMALIZED);
    });
}

fn check_jacobians<G, const D: usize, const N: usize>(c: &Case)
where
    G: LieJacobian<D, Scalar = f32>,
{
    let xi = Vector(c.input_f32::<D>("tangent"));
    let tolerance = |key: &str| 8.0 + 8.0 * c.output_scalar(key);
    c.check_f32::<N>("jl", flatten(&G::left_jacobian(xi)), tolerance("condition"));
    c.check_f32::<N>("jl_inv", flatten(&G::left_jacobian_inv(xi)), tolerance("condition"));
    c.check_f32::<N>("jr", flatten(&G::right_jacobian(xi)), tolerance("condition_r"));
    c.check_f32::<N>("jr_inv", flatten(&G::right_jacobian_inv(xi)), tolerance("condition_r"));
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

#[test]
fn exponentials_and_half_turns_match_the_oracle_in_f32() {
    for_each_case("motor_exp", |c| {
        let xi = c.input_f32::<6>("twist");
        c.check_f32("motor", motor_array(Motor::exp(Bivector::from_twist(xi))), DIVIDED);
        let exact = motor(c.output_f32("motor"));
        assert_ulps_f32(&exact.log().twist(), &xi, DIVIDED, &format!("{} log (f32)", c.name));
    });
    for_each_case("half_turn", |c| {
        let q = c.input_f32::<4>("quaternion");
        c.check_f32("so3_log", So3::from_quaternion(q).log().0, DIVIDED);
        let m = Motor::from_rotation_translation(q, vec3(c.input_f32("translation")));
        c.check_f32("twist", m.log().twist(), DIVIDED);
    });
}

// ---- Learning representations -------------------------------------------------------------------

#[test]
fn rotation_representations_match_the_oracle_in_f32() {
    for_each_case("rot6d", |c| {
        let rot = Rot6D::new(vec3(c.input_f32("a1")), vec3(c.input_f32("a2")));
        c.check_f32::<9>("matrix", flatten(&rot.to_matrix()), NORMALIZED);
    });
    for_each_case("rot9d", |c| {
        let [s1, s2, s3] = c.input::<3>("signed_singular_values");
        let kappa = s1 / (s1 + s2).min(s1 + s3).min(s2 + s3);
        let projection = Rot9D(mat3(c.input_f32("matrix"))).project();
        c.check_f32::<9>("rotation", flatten(&projection.rotation()), 16.0 * kappa);
        c.check_f32::<9>(
            "gradient",
            flatten(&projection.vjp(&mat3(c.input_f32("grad")))),
            32.0 * kappa * kappa,
        );
    });
}

// ---- Series -------------------------------------------------------------------------------------

#[test]
fn series_match_the_oracle_in_f32() {
    for_each_case("series", |c| {
        let (kind, _) = c.name.split_once('/').expect("`kind/index`");
        let x = || c.input_scalar_f32("x");
        let actual = match kind {
            "sinc" => series::sinc(x()),
            "one_minus_cos_over_sq" => series::one_minus_cos_over_sq(x()),
            "theta_minus_sin_over_cube" => series::theta_minus_sin_over_cube(x()),
            "jl_inv_gamma" => series::jl_inv_gamma(x()),
            "atan2_over_y" => {
                series::atan2_over_y(c.input_scalar_f32("y"), c.input_scalar_f32("x"))
            }
            "exp_m1_over_x" => series::exp_m1_over_x(x()),
            other => panic!("unknown series `{other}`"),
        };
        c.check_f32("value", [actual], 4.0);
    });
    for_each_case("series_full", |c| {
        let (kind, _) = c.name.split_once('/').expect("`kind/index`");
        let x = c.input_scalar_f32("x");
        let actual = match kind {
            "theta_minus_sin_over_cube" => series::theta_minus_sin_over_cube(x),
            "sin_minus_cos_over_cube" => series::sin_minus_cos_over_cube(x),
            "se3_c3" => series::se3_q(x).1,
            "se3_c4" => series::se3_q(x).2,
            other => panic!("unknown series `{other}`"),
        };
        c.check_f32("value", [actual], branch_tolerance(c.output_scalar("condition")));
    });
    for_each_case("sim3_w", |c| {
        let (a, b, cc) = series::sim3_w(c.input_scalar_f32("sigma"), c.input_scalar_f32("theta"));
        let (exact, condition) = (c.output_f32::<3>("abc"), c.output::<3>("condition"));
        for (k, actual) in [a, b, cc].into_iter().enumerate() {
            let what = format!("{} `abc`[{k}] (f32)", c.name);
            assert_ulps_f32(&[actual], &[exact[k]], branch_tolerance(condition[k]), &what);
        }
    });
}
