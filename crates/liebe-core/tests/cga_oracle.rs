//! Replay of the Lean oracle's CGA fixtures (`proofs/fixtures/cga_*.json`) against `liebe_core::cga`.
//!
//! Lean evaluates `Cga.MV.gp`, `wedge`, `sandwich`, `dual` and `undual` (pinned to `R(4,1)` by
//! `proofs/LiebeProofs/Cga.lean`) at exact rationals. Inputs are small dyadics, so every
//! product, sum and sandwich of them is exact in `f64` and the kernels must be bit-exact.
//! Only the cases whose Rust inputs are irrational (rotor normalization, `√k` in the dilator)
//! get a few ulp.
#![cfg(feature = "cga")]

mod common;

use common::oracle::load;
use liebe_core::linalg::Vec3;
use liebe_core::{So3, cga};

/// Products and sandwiches of dyadics: every intermediate is representable.
const EXACT: f64 = 0.0;
/// Rotors from `So3::from_quaternion` (one normalization) and dilators from `√k`: measured ≤ 3 ulp,
/// and ≤ 5 ulp for the composed similarity (allowed `2 × NORMALIZED`).
const NORMALIZED: f64 = 8.0;

const fn v3(a: [f64; 3]) -> Vec3<f64> {
    Vec3::new(a[0], a[1], a[2])
}

fn sphere(a: [f64; 5]) -> cga::Sphere<f64> {
    cga::Sphere::try_from_array(a).expect("oracle spheres have e0 ≠ 0")
}

#[test]
fn products_outer_products_joins_and_duals() {
    for case in load("cga_products").cases {
        let (v, w) =
            (cga::Versor::from_array(case.input("v")), cga::Versor::from_array(case.input("w")));
        case.check("v_times_w", (v * w).to_array(), EXACT);
        case.check("reverse_v", v.reverse().to_array(), EXACT);
        let (a, b) = (sphere(case.input("sphere_a")), sphere(case.input("sphere_b")));
        case.check("a_meet_b", (a ^ b).to_array(), EXACT);
        case.check(
            "circle_meet_a",
            (cga::Circle::from_array(case.input("circle")) ^ a).to_array(),
            EXACT,
        );
        let (x, y) = (cga::Point::new(v3(case.input("x"))), cga::Point::new(v3(case.input("y"))));
        case.check("point_x", x.to_array(), EXACT);
        case.check("x_join_y", (x & y).to_array(), EXACT);
        case.check("dual_a", (!a).to_array(), EXACT);
    }
}

#[test]
fn sandwiches_of_general_even_elements() {
    for case in load("cga_sandwich").cases {
        let v = cga::Versor::from_array(case.input("v"));
        case.check("sphere", (v * sphere(case.input("sphere"))).to_array(), EXACT);
        case.check("circle", (v * cga::Circle::from_array(case.input("circle"))).to_array(), EXACT);
        case.check("pair", (v * cga::PointPair::from_array(case.input("pair"))).to_array(), EXACT);
    }
}

#[test]
fn translators_rotors_dilators_and_similarities() {
    for case in load("cga_geometry").cases {
        let (x, y) = (cga::Point::new(v3(case.input("x"))), cga::Point::new(v3(case.input("y"))));
        let translator = cga::Motor::translator(v3(case.input("translation")));
        let rotor = cga::Motor::rotor(So3::from_quaternion(case.input("quaternion")));
        let dilator = cga::Similarity::dilator(case.input_scalar("scale"));
        case.check("translated", (translator * x).to_array(), EXACT);
        case.check("rotated", (rotor * x).to_array(), NORMALIZED);
        case.check("dilated", (dilator * x).to_array(), NORMALIZED);
        let similarity = cga::Similarity::from(translator * rotor) * dilator;
        case.check("similarity", (similarity * x).to_array(), 2.0 * NORMALIZED);
        case.check("inner_xy", [-0.5 * x.distance_squared(&y)], EXACT);
    }
}
