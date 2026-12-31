//! PGA `R(3,0,1)`: every expanded formula against a generic 16-component multivector,
//! plus incidence, outermorphism, Study and exp/log properties.

mod common;
#[path = "pga/products.rs"]
mod products;

use std::f64::consts::FRAC_PI_2;
use std::ops::{Add, Mul};

use common::oracle::{Case, blades_from_lean, blades_to_lean, load};
use common::{Distance, any_vector, assert_close, ulps, unit_axis};
use liebe_core::series::sin_minus_cos_over_cube;
use liebe_core::{Bivector, Line, Motor, Plane, Point, Reflect, Scalar, So3, Vec3, Vector};
use proptest::prelude::*;

// ---- Reference algebra ----------------------------------------------------------------------

/// A multivector indexed by blade bitmask (`bit i` = `e_i`), canonical ascending order.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mv<S = f64>([S; 16]);

/// Reordering sign of `e_A e_B`: one swap per pair (`i ∈ A`, `j ∈ B`, `i > j`).
fn reorder_sign<S: Scalar>(a: usize, b: usize) -> S {
    let swaps: u32 = (0..4).filter(|j| b >> j & 1 == 1).map(|j| (a >> (j + 1)).count_ones()).sum();
    if swaps % 2 == 0 { S::ONE } else { -S::ONE }
}

const fn grade(blade: usize) -> u32 {
    blade.count_ones()
}

impl<S: Scalar> Mv<S> {
    const fn zero() -> Self {
        Self([S::ZERO; 16])
    }

    fn product(self, rhs: Self, keep: impl Fn(usize, usize) -> bool) -> Self {
        let mut out = Self::zero();
        for a in 0..16 {
            for b in 0..16 {
                // e0² = 0 kills any shared e0; e1..e3 square to +1.
                if keep(a, b) && a & b & 1 == 0 {
                    out.0[a ^ b] += reorder_sign::<S>(a, b) * self.0[a] * rhs.0[b];
                }
            }
        }
        out
    }

    fn gp(self, rhs: Self) -> Self {
        self.product(rhs, |_, _| true)
    }

    fn outer(self, rhs: Self) -> Self {
        self.product(rhs, |a, b| a & b == 0)
    }

    fn map_grades(self, sign: impl Fn(u32) -> S) -> Self {
        Self(core::array::from_fn(|blade| sign(grade(blade)) * self.0[blade]))
    }

    fn reverse(self) -> Self {
        self.map_grades(|k| if (k * k.saturating_sub(1) / 2) % 2 == 0 { S::ONE } else { -S::ONE })
    }

    fn involute(self) -> Self {
        self.map_grades(|k| if k % 2 == 0 { S::ONE } else { -S::ONE })
    }

    /// Right complement: `e_A ↦ σ e_{Aᶜ}` with `e_A ∧ σ e_{Aᶜ} = e0123`.
    fn complement(self) -> Self {
        let mut out = Self::zero();
        for a in 0..16 {
            out.0[15 ^ a] += reorder_sign::<S>(a, 15 ^ a) * self.0[a];
        }
        out
    }

    /// `x^{−⋆} = (−1)^{k(4−k)} x^⋆`.
    fn inverse_complement(self) -> Self {
        self.involute().complement()
    }

    fn regressive(self, rhs: Self) -> Self {
        self.inverse_complement().outer(rhs.inverse_complement()).complement()
    }

    const fn scalar(k: S) -> Self {
        let mut out = Self::zero();
        out.0[0] = k;
        out
    }

    const fn pseudoscalar(k: S) -> Self {
        let mut out = Self::zero();
        out.0[15] = k;
        out
    }
}

impl<S: Scalar> Add for Mv<S> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}

impl<S: Scalar> Mul<S> for Mv<S> {
    type Output = Self;

    fn mul(self, k: S) -> Self {
        Self(self.0.map(|x| k * x))
    }
}

impl Distance for Mv {
    fn distance(&self, other: &Self) -> f64 {
        liebe_core::linalg::max_abs((0..16).map(|i| self.0[i] - other.0[i]))
    }
}

/// liebe's named basis as `(bitmask, sign)`, e.g. `e31 = −e1e3`.
const PLANE_BASIS: [(usize, f64); 4] = [(0b0001, 1.0), (0b0010, 1.0), (0b0100, 1.0), (0b1000, 1.0)];
const EUCLIDEAN_BASIS: [(usize, f64); 3] = [(0b1100, 1.0), (0b1010, -1.0), (0b0110, 1.0)];
const IDEAL_BASIS: [(usize, f64); 3] = [(0b0011, 1.0), (0b0101, 1.0), (0b1001, 1.0)];
const POINT_BASIS: [(usize, f64); 4] =
    [(0b1101, -1.0), (0b1011, 1.0), (0b0111, -1.0), (0b1110, 1.0)];
const ROTOR_BASIS: [(usize, f64); 4] =
    [(0b0000, 1.0), (0b1100, 1.0), (0b1010, -1.0), (0b0110, 1.0)];
const DUAL_BASIS: [(usize, f64); 4] = [(0b1111, 1.0), (0b0011, 1.0), (0b0101, 1.0), (0b1001, 1.0)];

fn embed<S: Scalar>(out: &mut Mv<S>, values: &[S], basis: &[(usize, f64)]) {
    for (&x, &(blade, sign)) in values.iter().zip(basis) {
        out.0[blade] += S::lit(sign) * x;
    }
}

trait Embed<S: Scalar> {
    fn mv(&self) -> Mv<S>;
}

impl<S: Scalar> Embed<S> for Plane<S> {
    fn mv(&self) -> Mv<S> {
        let mut out = Mv::zero();
        embed(&mut out, &self.to_array(), &PLANE_BASIS);
        out
    }
}

impl<S: Scalar> Embed<S> for Bivector<S> {
    fn mv(&self) -> Mv<S> {
        let mut out = Mv::zero();
        embed(&mut out, &self.euclidean().0, &EUCLIDEAN_BASIS);
        embed(&mut out, &self.ideal().0, &IDEAL_BASIS);
        out
    }
}

impl<S: Scalar> Embed<S> for Line<S> {
    fn mv(&self) -> Mv<S> {
        self.bivector().mv()
    }
}

impl<S: Scalar> Embed<S> for Point<S> {
    fn mv(&self) -> Mv<S> {
        let mut out = Mv::zero();
        embed(&mut out, &self.to_array(), &POINT_BASIS);
        out
    }
}

impl<S: Scalar> Embed<S> for Motor<S> {
    fn mv(&self) -> Mv<S> {
        let mut out = Mv::zero();
        let coefficients = self.to_array();
        embed(&mut out, &coefficients[..4], &ROTOR_BASIS);
        embed(&mut out, &coefficients[4..], &DUAL_BASIS);
        out
    }
}

/// The reference sandwich `M X M̃`.
fn sandwich(motor: &Motor<f64>, x: Mv) -> Mv {
    motor.mv().gp(x).gp(motor.mv().reverse())
}

/// The reference reflection `P X̂ P⁻¹`.
fn reflection(plane: &Plane<f64>, x: Mv) -> Mv {
    let p = plane.mv();
    let inv = p * (1.0 / p.gp(p).0[0]);
    p.gp(x.involute()).gp(inv)
}

// ---- Strategies -----------------------------------------------------------------------------

fn vec3(r: f64) -> impl Strategy<Value = Vec3<f64>> {
    any_vector::<3>(r)
}

fn any_plane() -> impl Strategy<Value = Plane<f64>> {
    proptest::array::uniform4(-2.0..2.0)
        .prop_map(Plane::from_array)
        .prop_filter("proper plane", |p| p.parts().0.norm() > 0.1)
}

fn unit_plane() -> impl Strategy<Value = Plane<f64>> {
    (unit_axis(), -2.0..2.0).prop_map(|(n, d)| Plane::from_normal(n, d))
}

fn any_point() -> impl Strategy<Value = Point<f64>> {
    proptest::array::uniform4(-2.0..2.0).prop_map(Point::from_array)
}

fn any_rotation() -> impl Strategy<Value = So3<f64>> {
    any_vector::<4>(1.0)
        .prop_filter("nonzero", |q| q.norm() > 1e-3)
        .prop_map(|q| So3::from_quaternion(q.0))
}

fn euclidean_point() -> impl Strategy<Value = Point<f64>> {
    vec3(2.0).prop_map(|p| Point::from_homogeneous(p, 1.0))
}

fn any_bivector() -> impl Strategy<Value = Bivector<f64>> {
    (vec3(2.0), vec3(2.0)).prop_map(|(l, k)| Bivector::new(l, k))
}

fn any_line() -> impl Strategy<Value = Line<f64>> {
    (vec3(2.0), unit_axis()).prop_map(|(p, d)| Line::through(p, d))
}

/// An arbitrary even element: not a rigid motion, so formulas are tested as algebra.
fn any_even() -> impl Strategy<Value = Motor<f64>> {
    proptest::array::uniform8(-2.0..2.0).prop_map(Motor::from_array)
}

/// A twist with rotation angle `2‖d‖ < π`, so `log ∘ exp` is the identity on it.
fn principal_bivector() -> impl Strategy<Value = Bivector<f64>> {
    (unit_axis(), 0.0..FRAC_PI_2 - 1e-6, vec3(3.0))
        .prop_map(|(axis, u, m)| Bivector::new(axis * u, m))
}

fn rigid_motion() -> impl Strategy<Value = Motor<f64>> {
    (unit_axis(), 0.0..FRAC_PI_2, vec3(3.0))
        .prop_map(|(axis, u, m)| Motor::exp(Bivector::new(axis * u, m)))
}

// ---- Storage --------------------------------------------------------------------------------

#[test]
fn arrays_follow_the_blade_order() {
    let d = Vec3::new(1.0, 2.0, 3.0);
    let m = Vec3::new(4.0, 5.0, 6.0);
    let plane = Plane::new(1.0, 2.0, 3.0, -4.0);
    assert_eq!(Plane::from_normal(d, -4.0), plane);
    assert_eq!(plane.to_array(), [-4.0, 1.0, 2.0, 3.0]);
    assert_eq!(Plane::from_array(plane.to_array()), plane);

    let point = Point::from_homogeneous(d, -4.0);
    assert_eq!(point.to_array(), [1.0, 2.0, 3.0, -4.0]);
    assert_eq!(Point::from_array(point.to_array()), point);

    let bivector = Bivector::new(d, m);
    assert_eq!(bivector.to_array(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(Bivector::from_array(bivector.to_array()), bivector);

    let motor = Motor::from_array([-1.0, 1.0, 2.0, 3.0, -2.0, 4.0, 5.0, 6.0]);
    assert_eq!(motor.parts(), (-1.0, d, -2.0, m));
    assert_eq!(motor.to_array(), [-1.0, 1.0, 2.0, 3.0, -2.0, 4.0, 5.0, 6.0]);
    assert_eq!(Motor::from_array(motor.to_array()), motor);
}

#[test]
fn xyz_divides_by_subnormal_weights() {
    fn check<S: Scalar>() {
        let least = S::MIN_POSITIVE * S::EPSILON;
        for w in [least, -least] {
            let point = Point::from_homogeneous(Vec3::new(w, S::ZERO, -w), w);
            assert_eq!(point.xyz(), Vec3::new(S::ONE, S::ZERO, -S::ONE));
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn plane_normalization_preserves_offsets_at_extreme_scales() {
    fn check<S: Scalar>() {
        let zero = S::ZERO;
        for s in [S::MIN_POSITIVE * S::EPSILON, S::MAX] {
            let plane = Plane::new(s, -s, zero, -s);
            let unit = S::ONE / S::TWO.sqrt();
            let (normal, offset) = plane.normalized().parts();
            // Three rounded operations on the scaled normal.
            let tolerance = S::lit(3.0) * S::EPSILON;
            assert!((normal - Vec3::new(unit, -unit, zero)).max_abs() <= tolerance);
            assert!((offset + unit).abs() <= tolerance);
        }
        // Scaling d by the inverse of the largest normal component would overflow.
        let plane = Plane::new(S::HALF, S::HALF, zero, S::MAX * S::lit(0.625));
        let (_, offset) = plane.normalized().parts();
        assert!((offset / S::MAX - S::lit(0.625) * S::TWO.sqrt()).abs() <= S::EPSILON);
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn line_array_preserves_the_plucker_condition() {
    let line = Line::through(Vec3::new(4.0, 5.0, 6.0), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(line.to_array(), [1.0, 2.0, 3.0, 3.0, -6.0, 3.0]);
    assert_eq!(Line::try_from_array(line.to_array(), 0.0), Some(line));
    assert!(Line::try_from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.0).is_none());
}

// A product component sums at most sixteen terms. Inputs are bounded by two,
// or four for a line moment. Sandwiched components can sum 8² triple products.
const PRODUCT: f64 = ulps(16.0) * 16.0 * 4.0 * 4.0;
const SANDWICH: f64 = ulps(32.0) * 64.0 * 16.0;
// Plane normals are bounded below by 0.1, so normalization before
// composition can magnify a coordinate by another factor of ten.
const REFLECTION: f64 = SANDWICH * 10.0;

#[test]
fn line_through_preserves_a_one_ulp_offset_from_the_axis() {
    fn check<S: Scalar>() {
        let direction = Vec3::new(S::ONE, S::lit(3.0), S::lit(5.0));
        let point = direction + Vec3::unit(0) * S::EPSILON;
        // (d + ε e₁) × d = ε (0, −5, 3), exactly representable in both precisions.
        let moment = Vec3::new(S::ZERO, -S::lit(5.0), S::lit(3.0)) * S::EPSILON;
        let line = Line::through(point, direction);
        assert_eq!(line.moment(), moment);
        assert_eq!(Line::try_from_array(line.to_array(), S::ZERO), Some(line));
        let finite = Point::from_homogeneous(point, S::ONE);
        let ideal = Point::from_homogeneous(direction, S::ZERO);
        assert_eq!(finite & ideal, line);
        #[cfg(feature = "cga")]
        assert_eq!(liebe_core::cga::Line::through(point, direction).plucker(), (direction, moment));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn point_joins_and_dual_plane_meets_retain_small_plucker_coordinates() {
    fn check<S: Scalar>() {
        let (three, five) = (S::lit(3.0), S::lit(5.0));
        let d = Vec3::new(S::ONE, three, five);
        let p = d + Vec3::unit(0) * S::EPSILON;
        let x = Point::from_homogeneous(p, S::ONE + S::EPSILON);
        let y = Point::from_homogeneous(d, S::ONE);
        // (1 + ε) d − p and p × d are both exact multiples of ε.
        let direction = Vec3::new(S::ZERO, three, five) * S::EPSILON;
        let moment = Vec3::new(S::ZERO, -five, three) * S::EPSILON;
        let line = x & y;
        assert_eq!((line.direction(), line.moment()), (direction, moment));
        assert_eq!(!x ^ !y, !line);
        #[cfg(feature = "cga")]
        {
            use liebe_core::cga;
            let meet = cga::Plane::from(!x) ^ cga::Plane::from(!y);
            assert_eq!(Line::from(meet), !line);
            let [a, b] = [x, y].map(|p| cga::Point::try_from(p).expect("finite point"));
            assert_eq!(Line::from(cga::Line::through_points(&a, &b)), line);
        }
    }
    check::<f32>();
    check::<f64>();
}

// ---- Products match the reference algebra ---------------------------------------------------

proptest! {
    #[test]
    fn motor_product_is_the_geometric_product(a in any_even(), b in any_even()) {
        assert_close!((a * b).mv(), a.mv().gp(b.mv()), PRODUCT);
    }

    #[test]
    fn plane_product_is_the_geometric_product(p in any_plane(), q in any_plane()) {
        assert_close!((p * q).mv(), p.mv().gp(q.mv()), PRODUCT);
    }

    #[test]
    fn reverse_is_the_reference_reverse(m in any_even()) {
        assert_close!(m.reverse().mv(), m.mv().reverse(), 0.0);
    }

    #[test]
    fn sandwich_on_points_is_m_x_m_reverse(m in any_even(), x in any_point()) {
        assert_close!((m * x).mv(), sandwich(&m, x.mv()), SANDWICH);
    }

    #[test]
    fn sandwich_on_planes_is_m_x_m_reverse(m in any_even(), p in any_plane()) {
        assert_close!((m * p).mv(), sandwich(&m, p.mv()), SANDWICH);
    }

    #[test]
    fn sandwich_on_bivectors_is_m_x_m_reverse(m in any_even(), b in any_bivector()) {
        assert_close!((m * b).mv(), sandwich(&m, b.mv()), SANDWICH);
    }

    #[test]
    fn meets_are_outer_products(p in any_plane(), q in any_plane(), l in any_line(), x in any_point()) {
        assert_close!((p ^ q).mv(), p.mv().outer(q.mv()), PRODUCT);
        assert_close!((p ^ l).mv(), p.mv().outer(l.mv()), PRODUCT);
        assert_close!((l ^ p).mv(), l.mv().outer(p.mv()), PRODUCT);
        assert_close!(Mv::pseudoscalar(p ^ x), p.mv().outer(x.mv()), PRODUCT);
        assert_close!(Mv::pseudoscalar(x ^ p), x.mv().outer(p.mv()), PRODUCT);
    }

    #[test]
    fn line_meet_line_is_the_outer_product(a in any_line(), b in any_line()) {
        assert_close!(Mv::pseudoscalar(a ^ b), a.mv().outer(b.mv()), PRODUCT);
    }

    #[test]
    fn joins_are_regressive_products(x in any_point(), y in any_point(), l in any_line()) {
        assert_close!((x & y).mv(), x.mv().regressive(y.mv()), PRODUCT);
        assert_close!((x & l).mv(), x.mv().regressive(l.mv()), PRODUCT);
        assert_close!((l & x).mv(), l.mv().regressive(x.mv()), PRODUCT);
    }

    #[test]
    fn dual_is_the_right_complement(p in any_plane(), x in any_point(), b in any_bivector()) {
        assert_close!((!p).mv(), p.mv().complement(), 0.0);
        assert_close!((!x).mv(), x.mv().complement(), 0.0);
        assert_close!((!b).mv(), b.mv().complement(), 0.0);
        assert_close!(p.mv().outer((!p).mv()), Mv::pseudoscalar(p.to_array().iter().map(|c| c * c).sum()), PRODUCT);
    }

    #[test]
    fn reflections_are_graded_sandwiches(p in any_plane(), q in any_plane(), l in any_line(), x in any_point()) {
        assert_close!(p.reflect(q).mv(), reflection(&p, q.mv()), SANDWICH);
        assert_close!(p.reflect(l).mv(), reflection(&p, l.mv()), SANDWICH);
        assert_close!(p.reflect(x).mv(), reflection(&p, x.mv()), SANDWICH);
    }
}

// ---- Geometry -------------------------------------------------------------------------------

proptest! {
    #[test]
    fn motors_are_outermorphisms(m in rigid_motion(), p in any_plane(), q in any_plane(), l in any_line()) {
        assert_close!((m * (p ^ q)).mv(), ((m * p) ^ (m * q)).mv(), SANDWICH);
        assert_close!((m * (p ^ l)).mv(), ((m * p) ^ (m * l)).mv(), SANDWICH);
    }

    #[test]
    fn motors_preserve_joins(m in rigid_motion(), x in any_point(), y in any_point()) {
        assert_close!((m * (x & y)).mv(), ((m * x) & (m * y)).mv(), SANDWICH);
    }

    #[test]
    fn reflections_preserve_meets(r in any_plane(), p in any_plane(), q in any_plane(), l in any_line()) {
        assert_close!(r.reflect(p ^ q).mv(), (r.reflect(p) ^ r.reflect(q)).mv(), REFLECTION);
        assert_close!(r.reflect(p ^ l).mv(), (r.reflect(p) ^ r.reflect(l)).mv(), REFLECTION);
    }

    #[test]
    fn reflections_negate_joins(r in any_plane(), x in any_point(), y in any_point()) {
        assert_close!(r.reflect(x & y).mv(), (-(r.reflect(x) & r.reflect(y))).mv(), REFLECTION);
    }

    #[test]
    fn reflected_points_have_negated_weight_and_mirror_coordinates(r in unit_plane(), x in euclidean_point()) {
        let (n, d) = r.parts();
        let p = x.xyz();
        let mirrored = r.reflect(x);
        assert_close!(mirrored.parts().1, -1.0, 0.0);
        assert_close!(mirrored.xyz(), p - n * (2.0 * (n.dot(&p) + d)), PRODUCT);
    }

    #[test]
    fn two_reflections_are_the_plane_product_motor(p in unit_plane(), q in unit_plane(), x in any_point()) {
        assert_close!(p.reflect(q.reflect(x)).mv(), ((p * q) * x).mv(), REFLECTION);
    }

    #[test]
    fn joined_line_contains_both_points(x in any_point(), y in any_point()) {
        let line = x & y;
        assert_close!((x & line).mv(), Mv::zero(), PRODUCT);
        assert_close!((y & line).mv(), Mv::zero(), PRODUCT);
    }

    #[test]
    fn plane_through_three_points_contains_them(x in any_point(), y in any_point(), z in any_point()) {
        let plane = (x & y) & z;
        for point in [x, y, z] {
            assert_close!(plane ^ point, 0.0, SANDWICH);
        }
    }

    #[test]
    fn meet_of_planes_lies_in_both(p in any_plane(), q in any_plane()) {
        let line = p ^ q;
        assert_close!((p ^ line).mv(), Mv::zero(), PRODUCT);
        assert_close!((q ^ line).mv(), Mv::zero(), PRODUCT);
    }

    #[test]
    fn meet_of_plane_and_line_lies_on_both(p in any_plane(), l in any_line()) {
        let x = p ^ l;
        assert_close!(p ^ x, 0.0, PRODUCT);
        assert_close!((x & l).mv(), Mv::zero(), PRODUCT);
    }

    #[test]
    fn rigid_motion_acts_as_rotation_then_translation(rotation in any_rotation(), t in vec3(3.0), x in vec3(3.0)) {
        let q = rotation.quaternion();
        let m = Motor::new(rotation, t);
        assert_close!((m * Point::from_homogeneous(x, 1.0)).xyz(), hamilton_rotate(q, x) + t, PRODUCT);
        assert_close!(Vector(m.quaternion()), Vector(q), 0.0);
        assert_close!(m.translation(), t, PRODUCT);
        assert_close!(Vector(m.study_residuals()), Vector([0.0; 2]), ulps(32.0));
    }

    #[test]
    fn motor_acts_on_planes_like_on_points(m in rigid_motion(), p in any_plane(), x in any_point()) {
        assert_close!((m * p) ^ (m * x), p ^ x, SANDWICH);
    }
}

#[test]
fn parallel_planes_meet_in_an_ideal_line() {
    let line = Plane::new(0.0, 0.0, 1.0, -1.0) ^ Plane::new(0.0, 0.0, 2.0, 3.0);
    assert_close!(line.direction(), Vec3::zeros(), 0.0);
    assert!(line.moment().norm() > 1.0);
}

#[test]
fn point_join_runs_from_first_to_second() {
    let line = Point::new(1.0, 2.0, 3.0) & Point::new(2.0, 2.0, 3.0);
    assert_close!(line.direction(), Vec3::new(1.0, 0.0, 0.0), 0.0);
}

// A user-supplied relative incidence threshold, nine decades below the
// longitudinal perturbation in the rejection sample.
const PLUCKER_TOLERANCE: f64 = 1e-12;

#[test]
fn plucker_constructor_rejects_screws() {
    let (d, m) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
    assert!(Line::try_from_plucker(d, m, PLUCKER_TOLERANCE).is_some());
    assert!(Line::try_from_plucker(d, m + d * 1e-3, PLUCKER_TOLERANCE).is_none());
}

// ---- Study condition ------------------------------------------------------------------------

proptest! {
    #[test]
    fn inverse_is_the_two_sided_inverse(m in any_even()) {
        prop_assume!(m.to_array()[..4].iter().map(|x| x * x).sum::<f64>() > 1e-2);
        // The inverse dual term divides by the squared rotor norm twice.
        let tolerance = ulps(32.0) / (1e-2 * 1e-2);
        assert_close!((m * m.inverse()).mv(), Motor::IDENTITY.mv(), tolerance);
        assert_close!((m.inverse() * m).mv(), Motor::IDENTITY.mv(), tolerance);
    }

    #[test]
    fn motor_times_reverse_is_n_squared_plus_two_beta_e0123(m in any_even()) {
        let [defect, beta] = m.study_residuals();
        let expected = Mv::scalar(defect + 1.0) + Mv::pseudoscalar(2.0 * beta);
        assert_close!(m.mv().gp(m.reverse().mv()), expected, PRODUCT);
    }

    #[test]
    fn normalization_projects_onto_rigid_motions(m in any_even()) {
        prop_assume!(m.to_array()[..4].iter().map(|x| x * x).sum::<f64>() > 1e-2);
        assert_normalization_is_an_idempotent_projection(m);
    }
}

fn assert_normalization_is_an_idempotent_projection(m: Motor<f64>) {
    let n = m.normalized();
    // The rotor norm can be as small as 0.1. Its reciprocal magnifies
    // the four-term Study correction, including the recorded case below.
    let tolerance = ulps(4.0) * 10.0;
    assert_close!(Vector(n.study_residuals()), Vector([0.0; 2]), tolerance);
    assert_close!(n.normalized().mv(), n.mv(), tolerance);
}

/// Recorded by proptest: re-normalizing this unit motor moves a component by 8 ulp,
/// which failed the original 1e-15 tolerance.
#[test]
fn normalization_is_idempotent_on_a_recorded_rounding_case() {
    assert_normalization_is_an_idempotent_projection(Motor::from_array([
        0.2919279569510859,
        0.09570379257944309,
        0.11204213076068578,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.9772127300204554,
    ]));
}

proptest! {

    #[test]
    fn hemisphere_alignment_keeps_the_motion(m in rigid_motion(), r in rigid_motion(), x in any_point()) {
        let aligned = (-m).align_hemisphere(&r);
        assert!((0..4).map(|i| aligned.to_array()[i] * r.to_array()[i]).sum::<f64>() >= 0.0);
        assert_close!((aligned * x).mv(), (m * x).mv(), PRODUCT);
    }
}

#[test]
fn study_residual_stays_tiny_after_ten_thousand_compositions() {
    let step = Motor::exp(Bivector::new(Vec3::new(0.3, -0.2, 0.5), Vec3::new(0.7, 0.1, -0.4)));
    let mut m = Motor::IDENTITY;
    for _ in 0..10_000 {
        m = m * step;
    }
    let drift = m.study_residuals().map(f64::abs);
    // The axial dual component grows by |d·m|/‖d‖ < 0.017 per step.
    // Accumulate drift at the final scale over all 10 000 products.
    let tolerance = ulps(2.0) * 10_000.0 * 170.0;
    assert!(drift.iter().all(|&r| r < tolerance), "drift {drift:?}");
    let renormalized = m.normalized().study_residuals().map(f64::abs);
    assert!(renormalized.iter().all(|&r| r < f64::STUDY_TOL), "residual {renormalized:?}");
}

// ---- Exponential and logarithm --------------------------------------------------------------

// On 0 ≤ u ≤ π/2, 1/sinc(u) ≤ π/2. The ideal column has norm ≤ 3√3 < 6.
// Budget for both trigonometric evaluations and the screw coupling.
const MOTOR_ROUNDTRIP: f64 = ulps(64.0) * 6.0;

proptest! {
    #[test]
    fn exp_is_a_rigid_motion(b in any_bivector()) {
        assert_close!(Vector(Motor::exp(b).study_residuals()), Vector([0.0; 2]), MOTOR_ROUNDTRIP);
    }

    #[test]
    fn log_inverts_exp(b in principal_bivector()) {
        let back = Motor::exp(b).log();
        assert_close!(back.euclidean(), b.euclidean(), MOTOR_ROUNDTRIP);
        assert_close!(back.ideal(), b.ideal(), MOTOR_ROUNDTRIP);
    }

    #[test]
    fn exp_inverts_log(m in rigid_motion()) {
        assert_close!(Motor::exp(m.log()).mv(), m.canonical().mv(), MOTOR_ROUNDTRIP);
    }

    #[test]
    fn log_ignores_the_double_cover(m in rigid_motion()) {
        assert_close!((-m).log().mv(), m.log().mv(), MOTOR_ROUNDTRIP);
    }

    #[test]
    fn exp_is_a_one_parameter_subgroup(b in any_bivector(), s in -1.0..1.0, t in -1.0..1.0) {
        assert_close!((Motor::exp(b * s) * Motor::exp(b * t)).mv(), Motor::exp(b * (s + t)).mv(), SANDWICH);
    }

    #[test]
    fn twist_exp_matches_the_se3_matrix_exponential(v in vec3(3.0), omega in vec3(3.0), x in vec3(2.0)) {
        let xi = Vector::concat(v, omega);
        let m = Motor::exp(Bivector::from_twist(xi));
        let (rotation, translation) = se3_exp(v, omega);
        assert_close!((m * Point::from_homogeneous(x, 1.0)).xyz(), rotation(x) + translation, SANDWICH);
        assert_close!(Bivector::from_twist(xi).twist(), xi, ulps(4.0));
    }
}

#[test]
fn log_is_exact_near_the_branch_points() {
    let axis = Vec3::new(2.0, -1.0, 2.0).normalized();
    let m = Vec3::new(0.3, 0.5, -0.7);
    for u in [0.0, 1e-12, 1e-7, 1e-4, 0.1, FRAC_PI_2 - 1e-7, FRAC_PI_2 - 1e-12] {
        let b = Bivector::new(axis * u, m);
        let back = Motor::exp(b).log();
        assert_close!(back.euclidean(), b.euclidean(), MOTOR_ROUNDTRIP);
        assert_close!(back.ideal(), b.ideal(), MOTOR_ROUNDTRIP);
    }
}

#[test]
fn pure_translation_roundtrips_through_exp_and_log() {
    let t = Vec3::new(2.0, -3.0, 4.0);
    let xi = Vector::concat(t, Vec3::zeros());
    let m = Motor::exp(Bivector::from_twist(xi));
    assert_close!(m.translation(), t, ulps(4.0));
    assert_close!(Bivector::from_twist(Vector::zeros()).twist(), Vector::<f64, 6>::zeros(), 0.0);
    assert_close!(m.log().twist(), xi, ulps(4.0));
}

#[test]
fn canonical_half_turn_flips_both_motor_lanes_including_signed_zeros() {
    let shift = Vec3::new(2.0, -4.0, 6.0);
    for q in [[-0.0, 1.0, -2.0, 0.0], [0.0, -0.0, 1.0, -2.0], [-0.0, 0.0, -0.0, 1.0]] {
        let motor = Motor::new(So3::from_quaternion(q), shift);
        let expected = motor.to_array().map(f64::to_bits);
        for m in [motor, -motor] {
            assert_eq!(m.canonical().to_array().map(f64::to_bits), expected);
        }
    }
}

#[test]
fn sandwich_scales_homogeneous_points_and_leaves_ideal_points_untranslated() {
    let half_turn = So3::from_quaternion([0.0, 1.0, 0.0, 0.0]);
    let rigid = Motor::new(half_turn, Vec3::new(4.0, -2.0, 8.0));
    let m = Motor::from_array(rigid.to_array().map(|x| 2.0 * x));
    // Doubling M scales every blade of M X M̃ by four.
    assert_eq!(
        (m * Point::from_array([2.0, 3.0, -4.0, -2.0])).to_array(),
        [-24.0, 4.0, -48.0, -8.0]
    );
    assert_eq!((m * Point::ideal(2.0, 3.0, -4.0)).to_array(), [8.0, -12.0, 16.0, 0.0]);
}

#[test]
fn half_turn_log_uses_the_canonical_axis() {
    // A rotation by π about z has w = 0; both ±M must log to ω = +π ẑ.
    let m = Motor::new(So3::from_quaternion([0.0, 0.0, 0.0, 1.0]), Vec3::zeros());
    for m in [m, -m] {
        let omega = m.log().twist().segment(3);
        assert_close!(omega, Vec3::new(0.0, 0.0, core::f64::consts::PI), ulps(4.0));
    }
}

#[test]
fn screw_coupling_series_meets_the_closed_form() {
    let closed = |u: f64| (u.sin() - u * u.cos()) / u.powi(3);
    let switch = f64::SMALL_EPS_HIGH;
    // At 0.1 the first omitted term u⁸/3991680 ≈ 2.5e-15 adds
    // to cancellation in the closed form and the change in u.
    assert_close!(
        sin_minus_cos_over_cube(switch * (1.0 - 1e-12)),
        closed(switch * (1.0 + 1e-12)),
        ulps(44.0)
    );
    assert_close!(sin_minus_cos_over_cube(0.0), 1.0 / 3.0, 0.0);
    assert_close!(sin_minus_cos_over_cube(1.3), closed(1.3), ulps(1.0) / 3.0);
}

// ---- Reference rotations --------------------------------------------------------------------

fn hamilton_rotate(q: [f64; 4], v: Vec3<f64>) -> Vec3<f64> {
    let [w, x, y, z] = q;
    let u = Vec3::new(x, y, z);
    let t = u.cross(&v) * 2.0;
    v + t * w + u.cross(&t)
}

/// `exp([ξ]^)` as `(R, t)` with Rodrigues `R` and `t = V(ω) v`.
fn se3_exp(v: Vec3<f64>, omega: Vec3<f64>) -> (impl Fn(Vec3<f64>) -> Vec3<f64>, Vec3<f64>) {
    let theta = omega.norm();
    let (a, b, c) = (
        theta.sin() / theta,
        (1.0 - theta.cos()) / theta.powi(2),
        (theta - theta.sin()) / theta.powi(3),
    );
    let k = omega.skew();
    let rotation = move |x: Vec3<f64>| x + k * x * a + k * (k * x) * b;
    (rotation, v + k * v * b + k * (k * v) * c)
}

// ---- The reference algebra against the Lean oracle ------------------------------------------

type Products<S> = [(&'static str, Mv<S>); 6];

/// The Lean fixtures use multiples of 1/4 up to 3. Each product sums at most 16
/// multiples of 1/16 bounded by 9, so even single precision is exact.
fn product_cases() -> Vec<Case> {
    let fixture = load("pga_products");
    assert_eq!(fixture.category, "pga_products");
    assert_eq!(fixture.cases.len(), 24);
    fixture.cases
}

fn reference_products<S: Scalar>(a: Mv<S>, b: Mv<S>) -> Products<S> {
    [
        ("gp", a.gp(b)),
        ("wedge", a.outer(b)),
        ("join", a.regressive(b)),
        ("reverse", a.reverse()),
        ("involute", a.involute()),
        ("rcomp", a.complement()),
    ]
}

fn replay_products(api: &str, products: impl Fn(Mv, Mv) -> Products<f64>) {
    for c in product_cases() {
        let a = Mv(blades_from_lean(c.input("a")));
        let b = Mv(blades_from_lean(c.input("b")));
        for (key, product) in products(a, b) {
            c.check(api, key, blades_to_lean(product.0), 0.0);
        }
    }
}

fn replay_products_f32(api: &str, products: impl Fn(Mv<f32>, Mv<f32>) -> Products<f32>) {
    for c in product_cases() {
        let a = Mv(blades_from_lean(c.input_f32("a")));
        let b = Mv(blades_from_lean(c.input_f32("b")));
        for (key, product) in products(a, b) {
            c.check(api, key, blades_to_lean(product.0), 0.0);
        }
    }
}

#[test]
fn reference_algebra_matches_the_lean_oracle() {
    replay_products("reference_products", reference_products);
}

#[test]
fn reference_algebra_matches_the_lean_oracle_in_f32() {
    replay_products_f32("reference_products", reference_products);
}

#[test]
fn plucker_validation_is_invariant_under_extreme_scaling() {
    for scale in [f64::from_bits(1), 1e-200, 1e200, f64::MAX] {
        let d = Vec3::new(scale, 0.0, 0.0);
        let m = Vec3::new(0.0, scale, 0.0);
        assert!(Line::try_from_plucker(d, d, PLUCKER_TOLERANCE).is_none());
        assert!(Line::try_from_plucker(d, m, 0.0).is_some());
    }
    let d = Vec3::new(1.0, 0.0, 0.0);
    assert!(Line::try_from_plucker(d, d, f64::INFINITY).is_none());
    assert!(Line::try_from_plucker(d, d * f64::NAN, 0.0).is_none());
}
