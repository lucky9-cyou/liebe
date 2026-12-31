//! Replay of the Lean oracle's CGA fixtures (`proofs/fixtures/cga_*.json`) against `liebe_core::cga`.
//!
//! Lean evaluates `Cga.MV.gp`, `wedge`, `sandwich`, `dual` and `undual` (pinned to `R(4,1)` by
//! `proofs/LiebeProofs/Cga.lean`) at exact rationals. The dyadic products and sandwiches fit
//! even in the 24-bit significand of `f32`. Rotors and dilators can have non-dyadic coefficients.
#![cfg(feature = "cga")]

mod common;

use common::oracle::{Case, load};
use liebe_core::{Scalar, So3, Vector, cga};

const EXACT: f64 = 0.0;
/// A normalization or square root followed by a sandwich costs up to 3 ulp in these fixtures.
/// The composed similarity includes both steps and gets twice the budget (measured ≤ 5 ulp).
const NORMALIZED: f64 = 8.0;

/// Round Lean's decimals directly to the precision used by the kernels and the ulp checks.
trait OracleScalar: Scalar {
    fn input<const N: usize>(case: &Case, key: &str) -> [Self; N];
    fn check<const N: usize>(case: &Case, key: &str, actual: [Self; N], ulps: f64);
}

impl OracleScalar for f64 {
    fn input<const N: usize>(case: &Case, key: &str) -> [Self; N] {
        case.input(key)
    }

    fn check<const N: usize>(case: &Case, key: &str, actual: [Self; N], ulps: f64) {
        case.check(key, actual, ulps);
    }
}

impl OracleScalar for f32 {
    fn input<const N: usize>(case: &Case, key: &str) -> [Self; N] {
        case.input_f32(key)
    }

    fn check<const N: usize>(case: &Case, key: &str, actual: [Self; N], ulps: f64) {
        case.check_f32(key, actual, ulps);
    }
}

fn points<S: OracleScalar>(case: &Case) -> (cga::Point<S>, cga::Point<S>) {
    let point = |key| cga::Point::new(Vector(S::input(case, key)));
    (point("x"), point("y"))
}

fn sphere<S: OracleScalar>(case: &Case, key: &str) -> cga::Sphere<S> {
    cga::Sphere::try_from_array(S::input(case, key)).expect("oracle spheres have e0 ≠ 0")
}

fn check_products<S: OracleScalar>() {
    for case in &load("cga_products").cases {
        let v = cga::Versor::from_array(S::input(case, "v"));
        let w = cga::Versor::from_array(S::input(case, "w"));
        S::check(case, "v_times_w", (v * w).to_array(), EXACT);
        S::check(case, "reverse_v", v.reverse().to_array(), EXACT);

        let (a, b) = (sphere::<S>(case, "sphere_a"), sphere::<S>(case, "sphere_b"));
        let circle = cga::Circle::from_array(S::input(case, "circle"));
        S::check(case, "a_meet_b", (a ^ b).to_array(), EXACT);
        S::check(case, "circle_meet_a", (circle ^ a).to_array(), EXACT);
        S::check(case, "dual_a", (!a).to_array(), EXACT);

        let (x, y) = points::<S>(case);
        S::check(case, "point_x", x.to_array(), EXACT);
        S::check(case, "x_join_y", (x & y).to_array(), EXACT);
    }
}

fn check_sandwiches<S: OracleScalar>() {
    for case in &load("cga_sandwich").cases {
        let v = cga::Versor::from_array(S::input(case, "v"));
        let sphere = sphere::<S>(case, "sphere");
        let circle = cga::Circle::from_array(S::input(case, "circle"));
        let pair = cga::PointPair::from_array(S::input(case, "pair"));
        S::check(case, "sphere", (v * sphere).to_array(), EXACT);
        S::check(case, "circle", (v * circle).to_array(), EXACT);
        S::check(case, "pair", (v * pair).to_array(), EXACT);
    }
}

fn check_geometry<S: OracleScalar>() {
    for case in &load("cga_geometry").cases {
        let (x, y) = points::<S>(case);
        let translator = cga::Motor::translator(Vector(S::input(case, "translation")));
        let rotor = cga::Motor::rotor(So3::from_quaternion(S::input(case, "quaternion")));
        let [scale] = S::input(case, "scale");
        let dilator = cga::Similarity::dilator(scale);
        let similarity = cga::Similarity::from(translator * rotor) * dilator;
        S::check(case, "translated", (translator * x).to_array(), EXACT);
        S::check(case, "rotated", (rotor * x).to_array(), NORMALIZED);
        S::check(case, "dilated", (dilator * x).to_array(), NORMALIZED);
        S::check(case, "similarity", (similarity * x).to_array(), 2.0 * NORMALIZED);
        S::check(case, "inner_xy", [-S::HALF * x.distance_squared(&y)], EXACT);
    }
}

#[test]
fn f64_products_joins_and_duals_match_the_lean_oracle() {
    check_products::<f64>();
}

#[test]
fn f32_products_joins_and_duals_match_the_lean_oracle() {
    check_products::<f32>();
}

#[test]
fn f64_even_versor_sandwiches_match_the_lean_oracle() {
    check_sandwiches::<f64>();
}

#[test]
fn f32_even_versor_sandwiches_match_the_lean_oracle() {
    check_sandwiches::<f32>();
}

#[test]
fn f64_similarities_and_point_distances_match_the_lean_oracle() {
    check_geometry::<f64>();
}

#[test]
fn f32_similarities_and_point_distances_match_the_lean_oracle() {
    check_geometry::<f32>();
}
