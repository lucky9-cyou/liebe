//! Checked conformal objects in null-basis order.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{
    Circle, DualSphere, Line, Local, Motor, Plane, Point, PointPair, Similarity, Sphere, Versor,
    kernel,
};
use crate::linalg::compensated_dot;
use crate::serialization::{coefficients, nonzero};
use crate::{Scalar, Se3, Vec3, Vector, pga};

coefficients! {
    Point => |x| Self::try_from_array(x);
    Sphere => |sphere| Self::try_from_array(sphere);
    Plane => |plane| Self::try_from_array(plane).filter(|_| nonzero(&plane));
    DualSphere => |dual| nonzero(&dual).then_some(Self::from_array(dual));
    Circle => |circle| simple(Vector(circle)).then_some(Self::from_array(circle));
    PointPair => |pair| simple(Vector(kernel::undual_3(&pair))).then_some(Self::from_array(pair));
    Line => |line| Self::try_from_coefficients(Vector(line));
    Versor => |v| Some(Self::from_array(v));
}

/// A bivector is simple when `B ∧ B = ⟨B²⟩₄ = 0`.
fn simple<S: Scalar>(b: Vector<S, 10>) -> bool {
    if !b.0.into_iter().all(S::is_finite) {
        return false;
    }
    // Scale first to test a relative residual even for tiny or enormous blades.
    let scale = b.0.into_iter().map(S::abs).fold(S::ZERO, S::max);
    if scale == S::ZERO {
        return false;
    }
    let mut even = [S::ZERO; 16];
    even[1..11].copy_from_slice(&b.map(|x| x / scale).0);
    let blade = Versor::from_array(even);
    (blade * blade).to_array()[11..].iter().all(|x| x.abs() <= S::EPSILON.sqrt())
}

impl<S: Scalar> Line<S> {
    fn try_from_coefficients(line: Vector<S, 10>) -> Option<Self> {
        let flat = line[6..].iter().all(|&x| x == S::ZERO);
        let (d, m) = (line.segment(0), line.segment(3));
        let simple = pga::Line::try_from_plucker(d, m, S::EPSILON.sqrt()).is_some();
        (flat && simple && nonzero(&line.0)).then_some(Self(line.0))
    }
}

coefficients! {
    Local as Vec3<S> => |local| local.origin(), |origin| Some(Self::new(origin));
    Motor as Versor<S> => |m| m.versor(), |v| Self::try_from_versor(v);
    Similarity as Versor<S> => |g| g.versor(), |v| Self::try_from_versor(v);
}

impl<S: Scalar> Motor<S> {
    fn try_from_versor(v: Versor<S>) -> Option<Self> {
        // Conversion to PGA must not discard even a tiny e0 component.
        let rigid = pga::Motor::from(Self(v));
        (Self::from(rigid).versor() == v && Se3::try_from_motor(rigid).is_some()).then_some(Self(v))
    }
}

impl<S: Scalar> Similarity<S> {
    fn try_from_versor(v: Versor<S>) -> Option<Self> {
        // T R D fixes the point at infinity projectively. Its expansion has
        // no e01, e02, e03 or e0123 term, and the reverse is its inverse.
        let flat = [7, 8, 9, 11].into_iter().all(|i| v.0[i] == S::ZERO);
        if !flat || !similarity_residuals(v).0.into_iter().all(|x| x.abs() <= S::STUDY_TOL) {
            return None;
        }
        let origin = v * Point::new(Vec3::zeros());
        let scale = S::ONE / origin.weight();
        let finite = scale.is_finite()
            && scale > S::ZERO
            && origin.position().0.into_iter().all(S::is_finite);
        finite.then_some(Self(v))
    }
}

/// The scalar, e123i, e230i, e310i and e120i terms of `V Ṽ − 1` for a flat versor.
fn similarity_residuals<S: Scalar>(v: Versor<S>) -> Vector<S, 5> {
    let [s, b1, b2, b3, m1, m2, m3, _, _, _, d, _, c, k1, k2, k3] = v.to_array();
    let (b, k) = (Vec3::new(b1, b2, b3), Vec3::new(k1, k2, k3));
    // For T R D the two factors are R / √scale and R √scale. Form them
    // before multiplying so that s² − d² cannot round a large error to one.
    let (s_minus, s_plus) = (s - d, s + d);
    let (b_minus, b_plus) = (b - k, b + k);
    let scalar = s_minus * s_plus + b_minus.dot(&b_plus);
    let [x, y, z] = (b_plus * s_minus - b_minus * s_plus - b_minus.cross(&b_plus)).0;

    // A large translation can magnify a term lost to rounding in s + d or b + k.
    // Accumulate (s + d)c − (b + k)·m as separate products.
    let beta = compensated_dot(
        Vector([s, b1, b2, b3, d, k1, k2, k3]),
        Vector([c, -m1, -m2, -m3, c, -m1, -m2, -m3]),
    );
    Vector([scalar - S::ONE, S::TWO * beta, x, y, z])
}

#[test]
fn factored_similarity_residuals_match_the_clifford_product_for_all_basis_pairs() {
    // Both expressions are quadratic. Basis pairs exercise every cross term exactly.
    let flat = [0, 1, 2, 3, 4, 5, 6, 10, 12, 13, 14, 15];
    for i in flat {
        for j in flat {
            let mut v = Versor([0.0_f64; 16]);
            v.0[i] += 1.0;
            v.0[j] += 1.0;
            let product = v * v.reverse();
            let [scalar, dual, x, y, z] = similarity_residuals(v).0;
            let mut expected = Versor::IDENTITY;
            expected.0[0] += scalar;
            expected.0[12..].copy_from_slice(&[dual, x, y, z]);
            assert_eq!(product, expected, "basis pair ({i}, {j})");
        }
    }
}
