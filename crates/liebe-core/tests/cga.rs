//! CGA `R(4,1)`: every generated kernel against an independent reference product, and the
//! geometry built on them.
//!
//! The reference works on the orthonormal basis `{e1, e2, e3, e+, e−}` (`e±² = ±1`) with
//! bitmask blades, and reaches the null storage basis of `docs/decisions.md` only through the
//! change of basis `e0 = ½(e− − e+)`, `ei = e− + e+`. It shares no code or table with
//! `proofs/gen/cga.py`.
#![cfg(feature = "cga")]

mod common;

use common::ulps;
use liebe_core::linalg::Vec3;
use liebe_core::{Sim3, So3, Vector, cga, pga};
use proptest::prelude::*;

// ---- Reference algebra ------------------------------------------------------------------

/// Metric of the orthonormal generators `e1, e2, e3, e+, e−` (bits 0..4).
const METRIC: [f64; 5] = [1.0, 1.0, 1.0, 1.0, -1.0];

type Mv = [f64; 32];

fn blade_product(a: usize, b: usize) -> (f64, usize) {
    let mut swaps = 0;
    let mut x = a >> 1;
    while x != 0 {
        swaps += (x & b).count_ones();
        x >>= 1;
    }
    let mut sign = if swaps % 2 == 0 { 1.0 } else { -1.0 };
    for (bit, m) in METRIC.iter().enumerate() {
        if a & b & (1 << bit) != 0 {
            sign *= m;
        }
    }
    (sign, a ^ b)
}

fn product(a: &Mv, b: &Mv, outer: bool) -> Mv {
    let mut out = [0.0; 32];
    for i in 0..32 {
        for j in 0..32 {
            if a[i] == 0.0 || b[j] == 0.0 || (outer && i & j != 0) {
                continue;
            }
            let (sign, k) = blade_product(i, j);
            out[k] += sign * a[i] * b[j];
        }
    }
    out
}

/// A generator of the null basis in orthonormal coordinates.
fn generator(name: char) -> Mv {
    let mut v = [0.0; 32];
    match name {
        '1' => v[1] = 1.0,
        '2' => v[2] = 1.0,
        '3' => v[4] = 1.0,
        '0' => (v[8], v[16]) = (-0.5, 0.5),
        'i' => (v[8], v[16]) = (1.0, 1.0),
        _ => unreachable!(),
    }
    v
}

/// Storage basis of `docs/decisions.md`, as wedge words of null generators.
const WORDS: [&str; 32] = [
    "", "1", "2", "3", "0", "i", "23", "31", "12", "1i", "2i", "3i", "01", "02", "03", "0i", "123",
    "23i", "31i", "12i", "023", "031", "012", "10i", "20i", "30i", "0123", "123i", "230i", "310i",
    "120i", "1230i",
];

struct Reference {
    /// Column `k`: storage blade `k` in orthonormal coordinates.
    basis: [Mv; 32],
    /// The inverse change of basis, row-major.
    inverse: [[f64; 32]; 32],
}

impl Reference {
    fn new() -> Self {
        let basis = WORDS.map(|word| {
            let mut scalar = [0.0; 32];
            scalar[0] = 1.0;
            word.chars().fold(scalar, |acc, g| product(&acc, &generator(g), true))
        });
        // Gauss–Jordan on [B | I], B[r][c] = basis[c][r].
        let mut m = [[0.0; 64]; 32];
        for r in 0..32 {
            for c in 0..32 {
                m[r][c] = basis[c][r];
            }
            m[r][32 + r] = 1.0;
        }
        for c in 0..32 {
            let p = (c..32).max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs())).unwrap();
            m.swap(c, p);
            let pivot = m[c][c];
            m[c].iter_mut().for_each(|x| *x /= pivot);
            for r in 0..32 {
                if r != c {
                    let f = m[r][c];
                    let row = m[c];
                    m[r].iter_mut().zip(row).for_each(|(x, y)| *x -= f * y);
                }
            }
        }
        let inverse = core::array::from_fn(|r| core::array::from_fn(|c| m[r][32 + c]));
        Self { basis, inverse }
    }

    fn orthonormal(&self, a: &Mv) -> Mv {
        let mut out = [0.0; 32];
        for (k, x) in a.iter().enumerate() {
            out.iter_mut().zip(&self.basis[k]).for_each(|(o, b)| *o += x * b);
        }
        out
    }

    fn null(&self, a: &Mv) -> Mv {
        core::array::from_fn(|r| self.inverse[r].iter().zip(a).map(|(m, x)| m * x).sum())
    }

    fn gp(&self, a: &Mv, b: &Mv) -> Mv {
        self.null(&product(&self.orthonormal(a), &self.orthonormal(b), false))
    }

    fn wedge(&self, a: &Mv, b: &Mv) -> Mv {
        self.null(&product(&self.orthonormal(a), &self.orthonormal(b), true))
    }

    fn pseudoscalar(&self) -> Mv {
        embed(31, &[1.0])
    }

    /// `x I⁻¹ = −x I`.
    fn dual(&self, a: &Mv) -> Mv {
        self.gp(a, &self.pseudoscalar()).map(|x| -x)
    }

    fn undual(&self, a: &Mv) -> Mv {
        self.gp(a, &self.pseudoscalar())
    }

    fn sandwich(&self, v: &Mv, x: &Mv) -> Mv {
        self.gp(&self.gp(v, x), &reverse(v))
    }
}

const GRADE_START: [usize; 7] = [0, 1, 6, 16, 26, 31, 32];

fn grade_of(k: usize) -> usize {
    (0..6).find(|&g| k < GRADE_START[g + 1]).unwrap()
}

fn reverse(a: &Mv) -> Mv {
    core::array::from_fn(|k| if matches!(grade_of(k) % 4, 2 | 3) { -a[k] } else { a[k] })
}

fn embed(start: usize, xs: &[f64]) -> Mv {
    let mut out = [0.0; 32];
    out[start..start + xs.len()].copy_from_slice(xs);
    out
}

// The reference sums up to 32 products per blade, with four basis
// conversions in a sandwich. Include cancellation before grade projection.
const PRODUCT: f64 = ulps(32.0) * 32.0 * 4.0;
// Two short Euclidean dot products, divisions or square roots at unit scale.
const GEOMETRY: f64 = ulps(32.0);

/// The grade-`g` part of `a`, which must be all of it.
fn grade<const N: usize>(a: &Mv, g: usize) -> [f64; N] {
    let others: f64 =
        a.iter().enumerate().filter(|(k, _)| grade_of(*k) != g).map(|(_, x)| x.abs()).sum();
    assert!(
        others < 32.0 * PRODUCT * (1.0 + a.iter().map(|x| x.abs()).sum::<f64>()),
        "not pure grade {g}: {a:?}"
    );
    project(a, g)
}

/// The grade-`g` part of `a`. A general even element is not a versor, so its sandwich mixes
/// grades; the kernels compute exactly this projection.
fn project<const N: usize>(a: &Mv, g: usize) -> [f64; N] {
    core::array::from_fn(|i| a[GRADE_START[g] + i])
}

/// The two points of a pair, sorted by `z`.
fn by_z(pair: cga::PointPair<f64>) -> [Vec3<f64>; 2] {
    let mut points = pair.points().unwrap().map(|p| p.position());
    points.sort_by(|a, b| a[2].total_cmp(&b[2]));
    points
}

fn even(v: &[f64; 16]) -> Mv {
    let mut out = [0.0; 32];
    out[0] = v[0];
    out[6..16].copy_from_slice(&v[1..11]);
    out[26..31].copy_from_slice(&v[11..16]);
    out
}

fn even_of(a: &Mv) -> [f64; 16] {
    core::array::from_fn(|i| match i {
        0 => a[0],
        1..=10 => a[5 + i],
        _ => a[15 + i],
    })
}

fn close<const N: usize>(a: &[f64; N], b: &[f64; N], tol: f64) {
    let scale = 1.0 + Vector(*b).max_abs();
    common::assert_close!(Vector(*a), Vector(*b), tol * scale);
}

const fn v3(a: [f64; 3]) -> Vec3<f64> {
    Vec3::new(a[0], a[1], a[2])
}

// ---- Strategies ---------------------------------------------------------------------------

fn array<const N: usize>() -> impl Strategy<Value = [f64; N]> {
    proptest::array::uniform(-2.0..2.0)
}

fn sphere() -> impl Strategy<Value = cga::Sphere<f64>> {
    array::<5>().prop_filter_map("weight", |mut a| {
        a[3] += 2.5_f64.copysign(a[3]);
        cga::Sphere::try_from_array(a)
    })
}

fn plane() -> impl Strategy<Value = cga::Plane<f64>> {
    (array::<3>(), -2.0..2.0).prop_filter_map("normal", |(n, d)| {
        let n = v3(n);
        (n.norm() > 0.1).then(|| cga::Plane::new(n, d))
    })
}

fn point() -> impl Strategy<Value = cga::Point<f64>> {
    array::<3>().prop_map(|x| cga::Point::new(v3(x)))
}

fn rotation() -> impl Strategy<Value = So3<f64>> {
    array::<4>().prop_filter_map("nonzero", |q| {
        (q.iter().map(|x| x * x).sum::<f64>() > 0.1).then(|| So3::from_quaternion(q))
    })
}

fn similarity() -> impl Strategy<Value = Sim3<f64>> {
    (rotation(), array::<3>(), -1.5..1.5_f64)
        .prop_map(|(r, t, sigma)| Sim3::new(r, v3(t), sigma.exp()))
}

// ---- Kernels against the reference ------------------------------------------------------

#[test]
fn reference_is_r41_on_the_null_basis() {
    let r = Reference::new();
    let (e0, ei) = (embed(4, &[1.0]), embed(5, &[1.0]));
    assert!((r.gp(&e0, &ei)[0] + 1.0).abs() < ulps(4.0), "e0 · ei = −1");
    assert!(r.gp(&e0, &e0).iter().all(|x| x.abs() < ulps(4.0)), "e0² = 0");
    assert!(r.gp(&ei, &ei).iter().all(|x| x.abs() < ulps(4.0)), "ei² = 0");
    let i = r.pseudoscalar();
    let ii = r.gp(&i, &i);
    assert!(
        (ii[0] + 1.0).abs() < GEOMETRY && ii[1..].iter().all(|x| x.abs() < GEOMETRY),
        "I² = −1"
    );
}

proptest! {
    #[test]
    fn meets_are_outer_products(a in sphere(), b in sphere(), c in sphere(), p in plane(), q in plane()) {
        let r = Reference::new();
        let v = |x: [f64; 5]| embed(1, &x);
        close(&(a ^ b).to_array(), &grade(&r.wedge(&v(a.to_array()), &v(b.to_array())), 2), PRODUCT);
        close(&(a ^ p).to_array(), &grade(&r.wedge(&v(a.to_array()), &v(p.to_array())), 2), PRODUCT);
        close(&(p ^ a).to_array(), &grade(&r.wedge(&v(p.to_array()), &v(a.to_array())), 2), PRODUCT);
        close(&(p ^ q).to_array(), &grade(&r.wedge(&v(p.to_array()), &v(q.to_array())), 2), PRODUCT);
        let circle = a ^ b;
        let expected = r.wedge(&embed(6, &circle.to_array()), &v(c.to_array()));
        close(&(circle ^ c).to_array(), &grade(&expected, 3), PRODUCT);
        close(&(c ^ circle).to_array(), &grade(&expected, 3), PRODUCT);
        let expected = r.wedge(&embed(6, &circle.to_array()), &v(p.to_array()));
        close(&(circle ^ p).to_array(), &grade(&expected, 3), PRODUCT);
        let line = p ^ q;
        let expected = r.wedge(&embed(6, &line.to_array()), &v(c.to_array()));
        close(&(line ^ c).to_array(), &grade(&expected, 3), PRODUCT);
    }

    #[test]
    fn joins_and_duals_go_through_opns(x in point(), y in point(), z in point(), w in point(), s in sphere()) {
        let r = Reference::new();
        let v = |p: [f64; 5]| embed(1, &p);
        let (px, py, pz, pw) = (v(x.to_array()), v(y.to_array()), v(z.to_array()), v(w.to_array()));
        let pair = x & y;
        close(&pair.to_array(), &grade(&r.dual(&r.wedge(&px, &py)), 3), PRODUCT);
        let opns_circle = r.wedge(&r.wedge(&px, &py), &pz);
        close(&(pair & z).to_array(), &grade(&r.dual(&opns_circle), 2), PRODUCT);
        close(&cga::Circle::through(&x, &y, &z).to_array(), &grade(&r.dual(&opns_circle), 2), PRODUCT);
        let opns_sphere = r.wedge(&opns_circle, &pw);
        close(&((pair & z) & w).to_array(), &grade(&opns_sphere, 4), PRODUCT);
        let ds = cga::DualSphere::through(&x, &y, &z, &w);
        close(&ds.to_array(), &grade(&opns_sphere, 4), PRODUCT);
        close(&(!s).to_array(), &grade(&r.undual(&v(s.to_array())), 4), PRODUCT);
        let back = (!s).to_sphere().unwrap();
        close(&back.to_array(), &s.to_array(), ulps(4.0));
        let line = cga::Line::through_points(&x, &y);
        let ei = embed(5, &[1.0]);
        close(&line.to_array(), &grade(&r.dual(&r.wedge(&r.wedge(&px, &py), &ei)), 2), PRODUCT);
    }

    #[test]
    fn sandwiches_and_composition_match_the_reference(
        va in array::<16>(), wa in array::<16>(), s in sphere(), c in array::<10>(), t in array::<10>(),
    ) {
        let r = Reference::new();
        let (v, w) = (cga::Versor::from_array(va), cga::Versor::from_array(wa));
        let (ve, we) = (even(&va), even(&wa));
        close(&(v * w).to_array(), &even_of(&r.gp(&ve, &we)), PRODUCT);
        close(&v.reverse().to_array(), &even_of(&reverse(&ve)), 0.0);
        let x = embed(1, &s.to_array());
        close(&(v * s).to_array(), &project(&r.sandwich(&ve, &x), 1), PRODUCT);
        let circle = cga::Circle::from_array(c);
        close(&(v * circle).to_array(), &project(&r.sandwich(&ve, &embed(6, &c)), 2), PRODUCT);
        let pair = cga::PointPair::from_array(t);
        close(&(v * pair).to_array(), &project(&r.sandwich(&ve, &embed(16, &t)), 3), PRODUCT);
    }

    #[test]
    fn rounds_read_back_through_the_reference(a in sphere(), b in sphere(), x in point()) {
        let r = Reference::new();
        let circle = a ^ b;
        let k = r.undual(&embed(6, &circle.to_array()));
        let ei = embed(5, &[1.0]);
        // Extracting the center divides a second product by its weight.
        // Nearby centers can cancel in that weight before division.
        if let Some(center) = circle.center() {
            let expected: [f64; 5] = grade(&r.gp(&r.gp(&k, &ei), &k), 1);
            let weight = expected[3];
            close(&center.position().0, &[expected[0] / weight, expected[1] / weight, expected[2] / weight], 32.0 * PRODUCT);
        }
        // Inversion: ‖x' − c‖ ‖x − c‖ = r² on the ray from the center.
        // After inversion scale by the lengths of the rays before subtraction.
        let sphere = cga::Sphere::new(a.center(), 1.5);
        if let Some(image) = sphere.invert(&x) {
            let (d, d2) = (x.position() - a.center(), image.position() - a.center());
            prop_assert!((d.norm() * d2.norm() - 2.25).abs() < PRODUCT * (1.0 + d2.norm()));
            prop_assert!(d.cross(&d2).norm() < PRODUCT * (1.0 + d.norm() * d2.norm()));
            prop_assert!(d.dot(&d2) > 0.0);
        }
    }
}

// ---- Geometry -----------------------------------------------------------------------------

#[test]
fn point_null_check_rejects_spurious_equalities_after_overflow_or_underflow() {
    for s in [f64::MAX, 1e300, 1e-300, f64::MIN_POSITIVE, f64::from_bits(1)] {
        assert!(cga::Point::try_from_array([s, 0.0, 0.0, 1.0, 0.0]).is_none());
        assert!(cga::Point::try_from_array([0.0, 0.0, 0.0, s, s]).is_none());
    }
    for s in [f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
        assert!(cga::Point::try_from_array([s, 0.0, 0.0, 1.0, 0.0]).is_none());
        assert!(cga::Point::try_from_array([0.0, 0.0, 0.0, s, s]).is_none());
    }
}

#[test]
fn null_points_keep_extreme_homogeneous_weights() {
    // (s,s,0,s,s) is null for every nonzero s, including the smallest subnormal.
    for s in [f64::MAX, -f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1)] {
        let point = [s, s, 0.0, s, s];
        assert_eq!(cga::Point::try_from_array(point).unwrap().to_array(), point);
    }
    for s in [f32::MAX, -f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
        let point = [s, s, 0.0, s, s];
        assert_eq!(cga::Point::try_from_array(point).unwrap().to_array(), point);
    }
}

#[test]
fn pga_embedding_preserves_extreme_weights_and_radial_terms() {
    fn check<S: liebe_core::Scalar>(x: S, w: S, radial: S) {
        let point = pga::Point::from_homogeneous(Vec3::unit(0) * x, w);
        let embedded = cga::Point::try_from(point).unwrap();
        assert_eq!(embedded.to_array(), [x, S::ZERO, S::ZERO, w, radial]);
        assert_eq!(cga::Point::try_from_array(embedded.to_array()), Some(embedded));
        assert_eq!(pga::Point::from(embedded), point);
    }
    for w in [1e200_f64, -1e-200] {
        check(w, w, w / 2.0);
    }
    for w in [1e20_f32, -1e-30] {
        check(w, w, w / 2.0);
    }
    // x² = 2wi even though one of w/x, i/x overflows.
    let (x, w, i) = (2_f64.powi(-25), 2_f64.powi(1023), f64::from_bits(1));
    check(x, w, i);
    check(x, i, w);
    let (x, w, i) = (2_f32.powi(-11), 2_f32.powi(126), f32::from_bits(1));
    check(x, w, i);
    check(x, i, w);
}

#[test]
fn pga_embedding_rejects_unrepresentable_radial_terms() {
    fn check<S: liebe_core::Scalar>() {
        let least = S::MIN_POSITIVE * S::EPSILON;
        // For x = 3w = 3·least, the radial term rounds to a nonzero but inaccurate 4·least.
        for (x, w) in
            [(S::MAX, S::ONE), (least, least), (least, S::ONE), (S::lit(3.0) * least, least)]
        {
            let point = pga::Point::from_homogeneous(Vec3::unit(0) * x, w);
            assert_eq!(cga::Point::try_from(point), Err(cga::PointError::Unrepresentable));
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn null_check_balances_opposite_weight_and_infinity_exponents() {
    // x² = 2 w i, with w/x outside the finite range.
    let (x, w, i) = (2_f64.powi(-25), 2_f64.powi(1023), f64::from_bits(1));
    assert!(cga::Point::try_from_array([x, 0.0, 0.0, w, i]).is_some());
    assert!(cga::Point::try_from_array([x, 0.0, 0.0, i, w]).is_some());
    let (x, w, i) = (2_f32.powi(-11), 2_f32.powi(126), f32::from_bits(1));
    assert!(cga::Point::try_from_array([x, 0.0, 0.0, w, i]).is_some());
    assert!(cga::Point::try_from_array([x, 0.0, 0.0, i, w]).is_some());
}

proptest! {
    #[test]
    fn points_are_null_and_measure_distance(x in array::<3>(), y in array::<3>(), w in 0.5..3.0_f64) {
        let (p, q) = (cga::Point::new(v3(x)), cga::Point::new(v3(y)));
        prop_assert!(cga::Point::try_from_array(p.to_array()).is_some());
        let weighted = cga::Point::try_from_array(p.to_array().map(|c| c * w)).unwrap();
        prop_assert!((weighted.position() - v3(x)).norm() < GEOMETRY);
        prop_assert!((p.distance_squared(&q) - (v3(x) - v3(y)).norm_squared()).abs() < PRODUCT);
        prop_assert!((weighted.distance_squared(&q) - (v3(x) - v3(y)).norm_squared()).abs() < PRODUCT);
    }

    #[test]
    fn similarity_versors_act_like_sim3(g in similarity(), x in array::<3>()) {
        let v = cga::Similarity::from(g);
        let image = v * cga::Point::new(v3(x));
        common::assert_close!(image.position(), g * v3(x), PRODUCT);
        let back = Sim3::from(v);
        common::assert_close!(back * v3(x), g * v3(x), PRODUCT);
        prop_assert!((back.scale() / g.scale() - 1.0).abs() < ulps(64.0));
        // Spheres map to spheres with scaled radius.
        let s = cga::Sphere::new(v3(x), 0.75);
        let moved = v * s;
        common::assert_close!(moved.center(), g * v3(x), PRODUCT);
        prop_assert!((moved.radius_squared().sqrt() - 0.75 * g.scale()).abs() < PRODUCT * g.scale());
    }

    #[test]
    fn motors_bridge_pga_exactly(r in rotation(), t in array::<3>(), x in array::<3>()) {
        let m = pga::Motor::new(r, v3(t));
        let c = cga::Motor::from(m);
        prop_assert_eq!(pga::Motor::from(c), m);
        let pga_image = (m * pga::Point::new(x[0], x[1], x[2])).xyz();
        common::assert_close!((c * cga::Point::new(v3(x))).position(), pga_image, PRODUCT);
        prop_assert_eq!(c.versor().try_to_motor(), Some(c));
        prop_assert!(cga::Similarity::dilator(2.0).versor().try_to_motor().is_none());
        let se3 = liebe_core::Se3::from_motor(m);
        common::assert_close!((cga::Motor::from(se3) * cga::Point::new(v3(x))).position(), se3 * v3(x), PRODUCT);
        let composed = c * c.reverse();
        close(&composed.versor().to_array(), &cga::Versor::IDENTITY.to_array(), GEOMETRY);
    }

    #[test]
    fn flats_bridge_pga_exactly(p in plane(), q in plane(), x in array::<3>()) {
        let (pp, pq) = (pga::Plane::from(p), pga::Plane::from(q));
        prop_assert_eq!(cga::Plane::from(pp), p);
        let line = cga::Line::from(pp ^ pq);
        close(&line.to_array(), &(p ^ q).to_array(), ulps(4.0));
        prop_assert_eq!(pga::Line::from(line), pp ^ pq);
        let point = pga::Point::from_homogeneous(v3(x) * 2.0, 2.0);
        let cpoint = cga::Point::try_from(point).unwrap();
        common::assert_close!(cpoint.position(), v3(x), ulps(4.0));
        prop_assert_eq!(pga::Point::from(cpoint), point);
        prop_assert_eq!(cga::Point::try_from(pga::Point::ideal(1.0, 0.0, 0.0)), Err(cga::PointError::Ideal));
        prop_assert_eq!(cga::Point::try_from(pga::Point::new(f64::NAN, 0.0, 0.0)), Err(cga::PointError::NonFinite));
        let nonfinite = pga::Point::from_homogeneous(v3(x), f64::INFINITY);
        prop_assert_eq!(cga::Point::try_from(nonfinite), Err(cga::PointError::NonFinite));
        // Motions agree on planes and lines too.
        let m = cga::Motor::translator(v3(x)) * cga::Motor::rotor(So3::from_axis_angle(v3([0.0, 0.0, 1.0]), 0.7));
        let pm = pga::Motor::from(m);
        close(&(m * p).to_array(), &cga::Plane::from(pm * pp).to_array(), PRODUCT);
        close(&(m * line).to_array(), &cga::Line::from(pm * (pp ^ pq)).to_array(), PRODUCT);
    }
}

#[test]
fn three_spheres_meet_in_a_point_pair() {
    let (a, b, c) = (
        cga::Sphere::new(v3([0.0, 0.0, 0.0]), 2.0),
        cga::Sphere::new(v3([2.0, 0.0, 0.0]), 2.0),
        cga::Sphere::new(v3([1.0, 1.0, 0.0]), 1.5),
    );
    let pair = a ^ b ^ c;
    let z = (3.0_f64 - 0.875 * 0.875).sqrt();
    let [low, high] = by_z(pair);
    common::assert_close!(low, v3([1.0, 0.875, -z]), GEOMETRY);
    common::assert_close!(high, v3([1.0, 0.875, z]), GEOMETRY);
    let [p, q] = pair.points().unwrap();
    for s in [a, b, c] {
        assert!(s.power(&p).abs() < GEOMETRY && s.power(&q).abs() < GEOMETRY);
    }
    // Spheres that miss: the pair is imaginary.
    let far = cga::Sphere::new(v3([10.0, 0.0, 0.0]), 1.0);
    assert!((a ^ b ^ far).points().is_none());
}

#[test]
fn a_sphere_cuts_a_line_in_two_points() {
    let line = cga::Line::through(v3([1.0, 0.0, 0.0]), v3([0.0, 1.0, 0.0]));
    let mut points =
        (line ^ cga::Sphere::new(v3([0.0, 0.0, 0.0]), 2.0)).points().unwrap().map(|p| p.position());
    points.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let y = 3.0_f64.sqrt();
    common::assert_close!(points[0], v3([1.0, -y, 0.0]), GEOMETRY);
    common::assert_close!(points[1], v3([1.0, y, 0.0]), GEOMETRY);
}

#[test]
fn circles_spheres_and_planes_through_points() {
    let p = |x: [f64; 3]| cga::Point::new(v3(x));
    let circle =
        cga::Circle::through(&p([3.0, 1.0, 1.0]), &p([1.0, 3.0, 1.0]), &p([-1.0, 1.0, 1.0]));
    common::assert_close!(circle.center().unwrap().position(), v3([1.0, 1.0, 1.0]), GEOMETRY);
    assert!((circle.radius_squared() - 4.0).abs() < ulps(64.0));
    let sphere = cga::Sphere::through(
        &p([1.0, 0.0, 0.0]),
        &p([0.0, 1.0, 0.0]),
        &p([-1.0, 0.0, 0.0]),
        &p([0.0, 0.0, 1.0]),
    )
    .unwrap();
    common::assert_close!(sphere.center(), v3([0.0, 0.0, 0.0]), ulps(4.0));
    assert!((sphere.radius_squared() - 1.0).abs() < ulps(4.0));
    let plane =
        cga::Plane::through(&p([0.0, 0.0, 2.0]), &p([1.0, 0.0, 2.0]), &p([0.0, 1.0, 2.0])).unwrap();
    let (normal, offset) = plane.parts();
    assert!((offset / normal.norm() + normal[2].signum() * 2.0).abs() < GEOMETRY);
    assert!(plane.signed_distance(&p([5.0, -3.0, 2.0])).abs() < GEOMETRY);
    assert!(
        cga::Sphere::through(
            &p([0.0, 0.0, 2.0]),
            &p([1.0, 0.0, 2.0]),
            &p([0.0, 1.0, 2.0]),
            &p([3.0, 1.0, 2.0])
        )
        .is_none()
    );
    // Sphere ∩ plane is a circle with the expected radius.
    let cut =
        cga::Sphere::new(v3([0.0, 0.0, 0.0]), 2.0) ^ cga::Plane::new(v3([0.0, 0.0, 1.0]), -1.0);
    common::assert_close!(cut.center().unwrap().position(), v3([0.0, 0.0, 1.0]), GEOMETRY);
    assert!((cut.radius_squared() - 3.0).abs() < GEOMETRY);
    let a = cga::Plane::new(v3([1.0, 0.0, 0.0]), 0.0);
    let b = cga::Plane::new(v3([1.0, 1.0, 0.0]), 3.0);
    assert!((a.angle(&b) - core::f64::consts::FRAC_PI_4).abs() < ulps(4.0));
}

/// Three spheres near `‖x‖ ≈ scale` through a known point pair, intersected in global
/// coordinates and through [`cga::Local`]; returns the worst position error of each.
fn far_from_origin(scale: f64) -> (f64, f64) {
    let c = v3([1.234_567, -0.654_321, 0.271_828]) * scale;
    // Centers in the plane z = 0 around `c`, pair at `c + (0.55, 0.3, ±0.7)`.
    let offsets = [[0.1, 0.2, 0.0], [1.3, -0.4, 0.0], [0.45, 0.95, 0.0]];
    let pair = [v3([0.55, 0.3, -0.7]), v3([0.55, 0.3, 0.7])];
    let radius = |o: [f64; 3]| (pair[1] - v3(o)).norm();
    let global = offsets.map(|o| cga::Sphere::new(c + v3(o), radius(o)));
    let local = cga::Local::new(c);
    let spheres = offsets.map(|o| local.sphere(c + v3(o), radius(o)));
    let error = |mut points: [Vec3<f64>; 2]| {
        points.sort_by(|a, b| a[2].total_cmp(&b[2]));
        liebe_core::linalg::max_abs((0..2).map(|i| (points[i] - (c + pair[i])).norm()))
    };
    let g = (global[0] ^ global[1] ^ global[2])
        .points()
        .map_or(f64::INFINITY, |[p, q]| error([p.position(), q.position()]));
    let l = (spheres[0] ^ spheres[1] ^ spheres[2])
        .points()
        .map(|[p, q]| error([local.position(&p), local.position(&q)]))
        .unwrap();
    (g, l)
}

#[test]
fn localization_keeps_precision_far_from_the_origin() {
    for scale in [1.0, 1e3, 1e6] {
        let (global, local) = far_from_origin(scale);
        eprintln!("cga: three spheres at ‖x‖ ≈ {scale:e}: global {global:.1e}, local {local:.1e}");
        // Local errors stay at a few ulp of the coordinates themselves.
        assert!(
            local <= GEOMETRY * liebe_core::linalg::max_abs([1.0, scale]),
            "local error {local:e} at {scale:e}"
        );
    }
    let (global, local) = far_from_origin(1e6);
    assert!(
        // Demand three orders of separation even if the local answer rounds exactly.
        global > 1e3 * liebe_core::linalg::max_abs([local, ulps(1.0) * 1e6]),
        "global coordinates should lose precision: {global:e}"
    );
}

#[test]
fn f32_sphere_intersection_and_similarity_match_cartesian_geometry() {
    let a = cga::Sphere::new(Vec3::new(0.0_f32, 0.0, 0.0), 2.0);
    let b = cga::Sphere::new(Vec3::new(2.0_f32, 0.0, 0.0), 2.0);
    let c = cga::Sphere::new(Vec3::new(1.0_f32, 1.0, 0.0), 1.5);
    let [p, q] = (a ^ b ^ c).points().unwrap();
    let p = if p.position()[2] < q.position()[2] { p } else { q };
    // Coordinates up to three and one sandwich or quadratic root.
    let tolerance = 24.0 * f32::EPSILON * 3.0;
    assert!(
        (p.position() - Vec3::new(1.0, 0.875, -(3.0_f32 - 0.765_625).sqrt())).norm() < tolerance
    );
    let g = Sim3::new(
        So3::from_axis_angle(Vec3::new(0.0_f32, 0.0, 1.0), 0.5),
        Vec3::new(1.0, 2.0, 3.0),
        1.5,
    );
    let x = Vec3::new(0.3_f32, -0.2, 0.7);
    assert!(
        ((cga::Similarity::from(g) * cga::Point::new(x)).position() - g * x).norm() < tolerance
    );
}

#[test]
fn degenerate_flats_convert_without_nan() {
    let ideal = cga::Plane::from(pga::Plane::from_normal(Vec3::zeros(), 2.0));
    assert_eq!(ideal.to_array(), [0.0, 0.0, 0.0, 0.0, -2.0]);
    assert_eq!(pga::Plane::from(ideal), pga::Plane::from_normal(Vec3::zeros(), 2.0));
    let line = cga::Line::from(
        pga::Plane::from_normal(v3([1.0, 0.0, 0.0]), 0.0)
            ^ pga::Plane::from_normal(v3([2.0, 0.0, 0.0]), 1.0),
    );
    assert!(line.to_array().iter().all(|x| x.is_finite()));
    assert!(cga::Point::try_from(pga::Point::new(1.0, 2.0, 3.0)).is_ok());
}

#[test]
fn subnormal_homogeneous_weights_recover_finite_geometry() {
    fn check<S: liebe_core::Scalar>(w: S) {
        let x = w * S::TWO;
        let point = cga::Point::try_from_array([x, S::ZERO, S::ZERO, w, x]).expect("null");
        let sphere =
            cga::Sphere::try_from_array([x, S::ZERO, S::ZERO, w, S::ZERO]).expect("sphere");
        let origin = cga::Point::new(Vec3::zeros());
        let center = Vec3::unit(0) * S::TWO;
        assert_eq!(point.position(), center);
        assert_eq!(sphere.center(), center);
        assert_eq!(point.distance_squared(&origin), S::lit(4.0));
        assert_eq!(sphere.radius_squared(), S::lit(4.0));
        assert_eq!(sphere.power(&point), S::lit(-4.0));
    }
    for sign in [-1_i8, 1] {
        check(f64::from(sign) * f64::from_bits(1));
        check(f32::from(sign) * f32::from_bits(1));
    }
}

#[test]
fn a_versor_with_a_nonfinite_coefficient_cannot_be_a_motor() {
    for index in 0..16 {
        for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut coefficients = cga::Versor::IDENTITY.to_array();
            coefficients[index] = nonfinite;
            assert!(cga::Versor::from_array(coefficients).try_to_motor().is_none());
        }
    }
}

#[test]
fn finite_sphere_geometry_survives_overflow_of_the_squared_center() {
    fn check<S: liebe_core::Scalar>() {
        // With w = 2^-127 or 2^-1023, (x/w)² = 2/w overflows but 1/w is finite.
        let w = S::MIN_POSITIVE * S::HALF;
        let x = S::MIN_POSITIVE.sqrt();
        let point = cga::Point::try_from_array([x, S::ZERO, S::ZERO, w, S::ONE]).unwrap();
        for sign in [S::ONE, -S::ONE] {
            for (i, radius_squared) in [(S::HALF, S::ONE / w), (S::ONE, S::ZERO)] {
                let sphere =
                    cga::Sphere::try_from_array([x, S::ZERO, S::ZERO, w, i].map(|v| v * sign))
                        .unwrap();
                assert_eq!(
                    (sphere.radius_squared(), sphere.power(&point)),
                    (radius_squared, -radius_squared)
                );
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn extreme_null_vectors_have_zero_radius_power_and_self_distance() {
    fn check<S: liebe_core::Scalar>(x: S, w: S, i: S) {
        let null = [x, S::ZERO, S::ZERO, w, i];
        let sphere = cga::Sphere::try_from_array(null).unwrap();
        let point = cga::Point::try_from_array(null).unwrap();
        assert_eq!(
            (sphere.radius_squared(), sphere.power(&point), point.distance_squared(&point)),
            (S::ZERO, S::ZERO, S::ZERO)
        );
        let shifted = cga::Point::try_from_array([x, w, S::ZERO, w, i]).unwrap();
        assert_eq!(point.distance_squared(&shifted), S::ONE);
    }
    check(2_f64.powi(-25), f64::from_bits(1), 2_f64.powi(1023));
    check(2_f32.powi(-11), f32::from_bits(1), 2_f32.powi(126));
}

#[test]
fn sphere_geometry_keeps_subnormal_radial_terms() {
    fn check<S: liebe_core::Scalar>(tiny: S) {
        let origin = cga::Point::new(Vec3::zeros());
        // Each radial term is half the least subnormal after division by w.
        let sphere =
            cga::Sphere::try_from_array([S::ZERO, S::ZERO, S::ZERO, S::TWO, -tiny]).unwrap();
        assert_eq!((sphere.radius_squared(), sphere.power(&origin)), (tiny, -tiny));
        let null = [S::TWO * tiny.sqrt(), S::ZERO, S::ZERO, S::TWO, tiny];
        let point = cga::Point::try_from_array(null).unwrap();
        let sphere = cga::Sphere::try_from_array(null).unwrap();
        assert_eq!((sphere.radius_squared(), sphere.power(&point)), (S::ZERO, S::ZERO));
        let at_origin =
            cga::Sphere::try_from_array([S::ZERO, S::ZERO, S::ZERO, tiny, S::ZERO]).unwrap();
        assert_eq!(at_origin.power(&point), tiny);
    }
    check(f32::from_bits(1));
    check(f64::from_bits(1));
}

#[test]
fn sphere_radius_retains_a_unit_offset_after_large_terms_cancel() {
    fn check<S: liebe_core::Scalar>(x: S, w: S, i: S) {
        // x² = 2wi. The second coordinate contributes exactly w².
        let sphere = cga::Sphere::try_from_array([x, w, S::ZERO, w, i]).unwrap();
        assert_eq!(sphere.radius_squared(), S::ONE);
    }
    check(2_f32.powi(16), 2_f32.powi(-64), 2_f32.powi(95));
    check(2_f64.powi(200), 2_f64.powi(-500), 2_f64.powi(899));
}

#[test]
fn opposite_radial_terms_cancel_at_the_surface() {
    let point = cga::Point::new(Vec3::new(96.0_f64, 128.0, 0.0));
    let sphere = cga::Sphere::new(Vec3::zeros(), 160.0);
    assert_eq!(sphere.power(&point), 0.0);
}
