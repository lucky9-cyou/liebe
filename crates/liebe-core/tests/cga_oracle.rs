//! Replay of the Lean oracle's CGA fixtures (`proofs/fixtures/cga_*.json`) against `liebe_core::cga`.
//!
//! Lean evaluates `Cga.MV.gp`, `wedge`, `sandwich`, `dual` and `undual` (pinned to `R(4,1)` by
//! `proofs/LiebeProofs/Cga.lean`) at exact rationals. The dyadic products and sandwiches fit
//! even in the 24-bit significand of `f32`. Rotors and dilators can have non-dyadic coefficients.
#![cfg(feature = "cga")]

mod common;

use common::oracle::{Case, Precision, load};
use liebe_core::{So3, Vector, cga};

const EXACT: f64 = 0.0;
/// A normalization or square root followed by a sandwich costs up to 3 ulp in these fixtures.
/// The composed similarity includes both steps and gets twice the budget (measured ≤ 5 ulp).
const NORMALIZED: f64 = 8.0;

fn points<S: Precision>(case: &Case) -> (cga::Point<S>, cga::Point<S>) {
    let point = |key| cga::Point::new(Vector(case.input_as::<S, _>(key)));
    (point("x"), point("y"))
}

fn sphere<S: Precision>(case: &Case, key: &str) -> cga::Sphere<S> {
    cga::Sphere::try_from_array(case.input_as::<S, _>(key)).expect("oracle spheres have e0 ≠ 0")
}

fn check_products<S: Precision>() {
    for case in &load("cga_products").cases {
        let v = cga::Versor::from_array(case.input_as::<S, _>("v"));
        let w = cga::Versor::from_array(case.input_as::<S, _>("w"));
        case.check("Versor*Versor", "v_times_w", (v * w).to_array(), EXACT);
        case.check("Versor::reverse", "reverse_v", v.reverse().to_array(), EXACT);

        let (a, b) = (sphere::<S>(case, "sphere_a"), sphere::<S>(case, "sphere_b"));
        let circle = cga::Circle::from_array(case.input_as::<S, _>("circle"));
        case.check("Sphere^Sphere", "a_meet_b", (a ^ b).to_array(), EXACT);
        case.check("Circle^Sphere", "circle_meet_a", (circle ^ a).to_array(), EXACT);
        case.check("!Sphere", "dual_a", (!a).to_array(), EXACT);

        let (x, y) = points::<S>(case);
        case.check("Point::new", "point_x", x.to_array(), EXACT);
        case.check("Point&Point", "x_join_y", (x & y).to_array(), EXACT);
    }
}

fn check_sandwiches<S: Precision>() {
    for case in &load("cga_sandwich").cases {
        let v = cga::Versor::from_array(case.input_as::<S, _>("v"));
        let sphere = sphere::<S>(case, "sphere");
        let circle = cga::Circle::from_array(case.input_as::<S, _>("circle"));
        let pair = cga::PointPair::from_array(case.input_as::<S, _>("pair"));
        case.check("Versor*Sphere", "sphere", (v * sphere).to_array(), EXACT);
        case.check("Versor*Circle", "circle", (v * circle).to_array(), EXACT);
        case.check("Versor*PointPair", "pair", (v * pair).to_array(), EXACT);
    }
}

fn check_geometry<S: Precision>() {
    for case in &load("cga_geometry").cases {
        let (x, y) = points::<S>(case);
        let translator = cga::Motor::translator(Vector(case.input_as::<S, _>("translation")));
        let rotor = cga::Motor::rotor(So3::from_quaternion(case.input_as::<S, _>("quaternion")));
        let [scale] = case.input_as::<S, _>("scale");
        let dilator = cga::Similarity::dilator(scale);
        let similarity = cga::Similarity::from(translator * rotor) * dilator;
        case.check("Motor::translator*Point", "translated", (translator * x).to_array(), EXACT);
        case.check("Motor::rotor*Point", "rotated", (rotor * x).to_array(), NORMALIZED);
        case.check("Similarity::dilator*Point", "dilated", (dilator * x).to_array(), NORMALIZED);
        case.check("Similarity*Point", "similarity", (similarity * x).to_array(), 2.0 * NORMALIZED);
        case.check(
            "Point::distance_squared",
            "inner_xy",
            [-S::HALF * x.distance_squared(&y)],
            EXACT,
        );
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
