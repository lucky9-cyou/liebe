//! Assemble all 16 coefficients using the public PGA operators. Only the basis
//! conversions and linear combinations are shared with the bitmask reference.

use liebe_core::{Bivector, Line, Motor, Plane, Point, Scalar, Vec3};

use super::{DUAL_BASIS, Embed, Mv, PLANE_BASIS, POINT_BASIS, Products, ROTOR_BASIS};

impl<S: Scalar> Mv<S> {
    fn coefficients<const N: usize>(self, basis: [(usize, f64); N]) -> [S; N] {
        basis.map(|(blade, sign)| S::lit(sign) * self.0[blade])
    }

    /// The even part, grade one and grade three.
    fn parts(self) -> (Motor<S>, Plane<S>, Point<S>) {
        let [s, b1, b2, b3] = self.coefficients(ROTOR_BASIS);
        let [c, m1, m2, m3] = self.coefficients(DUAL_BASIS);
        let even = Motor::from_array([s, b1, b2, b3, c, m1, m2, m3]);
        let plane = Plane::from_array(self.coefficients(PLANE_BASIS));
        let point = Point::from_array(self.coefficients(POINT_BASIS));
        (even, plane, point)
    }

    /// `A = E + O J` with both factors even and `J = e123`.
    fn even_factors(self) -> (Motor<S>, Motor<S>) {
        let (even, plane, point) = self.parts();
        let [d, nx, ny, nz] = plane.to_array();
        let [x, y, z, w] = point.to_array();
        (even, Motor::from_array([w, -nx, -ny, -nz, -d, -x, -y, -z]))
    }
}

/// `J M J⁻¹` changes the sign of exactly the blades containing e0.
fn conjugate<S: Scalar>(motor: Motor<S>) -> Motor<S> {
    let [s, b1, b2, b3, c, m1, m2, m3] = motor.to_array();
    Motor::from_array([s, b1, b2, b3, -c, -m1, -m2, -m3])
}

/// `M J` in the plane and point bases.
fn times_j<S: Scalar>(motor: Motor<S>) -> Mv<S> {
    let (s, b, c, m) = motor.parts();
    Plane::from_normal(-b, -c).mv() + Point::from_homogeneous(-m, s).mv()
}

/// `(E + O J)(F + P J) = E F − O (J P J⁻¹) + (E P + O (J F J⁻¹)) J`, since `J² = −1`.
fn geometric_product<S: Scalar>(a: Mv<S>, b: Mv<S>) -> Mv<S> {
    let (e, o) = a.even_factors();
    let (f, p) = b.even_factors();
    let even = (e * f).mv() + (-o * conjugate(p)).mv();
    let odd = times_j(e * p) + times_j(o * conjugate(f));
    even + odd
}

/// A general bivector splits into a line through the origin and an ideal line.
fn lines<S: Scalar>(b: Bivector<S>) -> (Line<S>, Line<S>) {
    let origin = Vec3::zeros();
    (Line::through(origin, b.euclidean()), !Line::through(origin, b.ideal()))
}

fn typed_products<S: Scalar>(a: Mv<S>, b: Mv<S>) -> Products<S> {
    let (m, p, x) = a.parts();
    let (n, q, y) = b.parts();
    let (s, d, c, h) = m.parts();
    let (t, e, f, k) = n.parts();
    let bivector = Bivector::new(d, h);
    let (l, l0) = lines(bivector);
    let (r, r0) = lines(Bivector::new(e, k));

    // Grades adding to four contribute the same number to the pseudoscalar of
    // the meet and the scalar of the join.
    let incidence = (p ^ y) + (x ^ q) + (l ^ r0) + (l0 ^ r);
    let points = (p ^ r).mv() + (p ^ r0).mv() + (l ^ q).mv() + (l0 ^ q).mv();
    let planes = (x & r).mv() + (x & r0).mv() + (l & y).mv() + (l0 & y).mv();
    // The scalar is the unit for meet, e0123 for join. The unit pair occurs twice.
    let scalars = a * t + b * s + Mv::scalar(-s * t);
    let pseudoscalars = a * f + b * c + Mv::pseudoscalar(-c * f);
    let meet = scalars + (p ^ q).mv() + points + Mv::pseudoscalar(incidence);
    let join = pseudoscalars + (x & y).mv() + planes + Mv::scalar(incidence);
    let dual = Mv::scalar(c) + (!x).mv() + (!bivector).mv() + (!p).mv() + Mv::pseudoscalar(s);
    [
        ("gp", geometric_product(a, b)),
        ("wedge", meet),
        ("join", join),
        ("reverse", m.reverse().mv() + p.mv() + (-x).mv()),
        ("involute", m.mv() + (-p).mv() + (-x).mv()),
        ("rcomp", dual),
    ]
}

#[test]
fn typed_products_match_the_lean_oracle() {
    super::replay_products("typed_products", typed_products);
}

#[test]
fn typed_products_match_the_lean_oracle_in_f32() {
    super::replay_products_f32("typed_products", typed_products);
}

/// Bilinearity reduces each product to 16 × 16 blade pairs. Individual signs
/// are observable here even if two bad terms cancel on a dense fixture.
fn check_blade_pairs<S: Scalar>() {
    let blade = |i: usize| {
        let mut basis = Mv::zero();
        basis.0[i] = S::ONE;
        basis
    };
    for i in 0..16 {
        for j in 0..16 {
            let (a, b) = (blade(i), blade(j));
            let expected = super::reference_products(a, b);
            for (actual, reference) in typed_products(a, b).into_iter().zip(expected) {
                assert_eq!(actual, reference, "blade pair ({i:#06b}, {j:#06b})");
            }
        }
    }
}

#[test]
fn typed_products_match_the_reference_on_every_blade_pair() {
    check_blade_pairs::<f64>();
    check_blade_pairs::<f32>();
}
