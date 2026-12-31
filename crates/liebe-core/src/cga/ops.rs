//! Operators: `^` meet of IPNS objects, `&` join through points, `!` dual, `*` sandwich.
//!
//! The join of IPNS objects is the outer product of their OPNS forms, `A & B = (A_o ∧ B_o) I⁻¹`
//! with `A_o = A I`; a point is its own OPNS form.

use core::ops::{BitAnd, BitXor, Mul, Not};

use super::{Circle, DualSphere, Line, Plane, Point, PointPair, Sphere, Versor, kernel};
use crate::{Scalar, pga};

/// `a ^ b` for two grade-1 IPNS objects.
macro_rules! meet_vectors {
    ($($a:ident ^ $b:ident -> $out:ident;)*) => {$(
        impl<S: Scalar> BitXor<$b<S>> for $a<S> {
            type Output = $out<S>;

            #[inline]
            fn bitxor(self, rhs: $b<S>) -> $out<S> {
                $out(kernel::wedge_1_1(&self.0, &rhs.0))
            }
        }
    )*};
}

meet_vectors! {
    Sphere ^ Sphere -> Circle;
    Sphere ^ Plane -> Circle;
    Plane ^ Sphere -> Circle;
}

/// `P ∧ Q` has the same Plücker coordinates as the compensated PGA meet.
impl<S: Scalar> BitXor for Plane<S> {
    type Output = Line<S>;

    #[inline]
    fn bitxor(self, rhs: Self) -> Line<S> {
        Line::from(pga::Plane::from(self) ^ pga::Plane::from(rhs))
    }
}

/// `a ^ b` of a grade-2 and a grade-1 IPNS object, in either order (they commute).
macro_rules! meet_bivector_vector {
    ($($a:ident ^ $b:ident;)*) => {$(
        impl<S: Scalar> BitXor<$b<S>> for $a<S> {
            type Output = PointPair<S>;

            #[inline]
            fn bitxor(self, rhs: $b<S>) -> PointPair<S> {
                PointPair(kernel::wedge_2_1(&self.0, &rhs.0))
            }
        }

        impl<S: Scalar> BitXor<$a<S>> for $b<S> {
            type Output = PointPair<S>;

            #[inline]
            fn bitxor(self, rhs: $a<S>) -> PointPair<S> {
                rhs ^ self
            }
        }
    )*};
}

meet_bivector_vector! {
    Circle ^ Sphere;
    Circle ^ Plane;
    Line ^ Sphere;
}

/// The point pair through two points, `(p ∧ q) I⁻¹`.
impl<S: Scalar> BitAnd for Point<S> {
    type Output = PointPair<S>;

    #[inline]
    fn bitand(self, rhs: Self) -> PointPair<S> {
        PointPair(kernel::dual_2(&kernel::wedge_1_1(&self.0, &rhs.0)))
    }
}

/// The circle through a point pair and a point, `(P_o ∧ r) I⁻¹`.
impl<S: Scalar> BitAnd<Point<S>> for PointPair<S> {
    type Output = Circle<S>;

    #[inline]
    fn bitand(self, rhs: Point<S>) -> Circle<S> {
        Circle(kernel::dual_3(&kernel::wedge_2_1(&kernel::undual_3(&self.0), &rhs.0)))
    }
}

/// The sphere (or plane) through a circle and a point, `C_o ∧ s`, in OPNS form.
impl<S: Scalar> BitAnd<Point<S>> for Circle<S> {
    type Output = DualSphere<S>;

    #[inline]
    fn bitand(self, rhs: Point<S>) -> DualSphere<S> {
        DualSphere(kernel::wedge_3_1(&kernel::undual_2(&self.0), &rhs.0))
    }
}

/// The OPNS form `σ I` of a sphere.
impl<S: Scalar> Not for Sphere<S> {
    type Output = DualSphere<S>;

    #[inline]
    fn not(self) -> DualSphere<S> {
        DualSphere(kernel::undual_1(&self.0))
    }
}

/// The OPNS form `π I` of a plane.
impl<S: Scalar> Not for Plane<S> {
    type Output = DualSphere<S>;

    #[inline]
    fn not(self) -> DualSphere<S> {
        DualSphere(kernel::undual_1(&self.0))
    }
}

/// `V X Ṽ` on a grade-1 element.
#[inline(always)]
fn sandwich_1<S: Scalar>(v: &Versor<S>, x: &[S; 5]) -> [S; 5] {
    kernel::odd_even_1(&kernel::even_vector(&v.0, x), &kernel::reverse_even(&v.0))
}

/// `V X Ṽ` on a grade-2 element.
#[inline(always)]
fn sandwich_2<S: Scalar>(v: &Versor<S>, x: &[S; 10]) -> [S; 10] {
    kernel::even_even_2(&kernel::even_bivector(&v.0, x), &kernel::reverse_even(&v.0))
}

/// `V X Ṽ` on a grade-3 element.
#[inline(always)]
fn sandwich_3<S: Scalar>(v: &Versor<S>, x: &[S; 10]) -> [S; 10] {
    kernel::odd_even_3(&kernel::even_trivector(&v.0, x), &kernel::reverse_even(&v.0))
}

macro_rules! sandwich {
    ($($t:ident => $f:ident;)*) => {$(
        /// The sandwich `V X Ṽ`.
        impl<S: Scalar> Mul<$t<S>> for Versor<S> {
            type Output = $t<S>;

            #[inline]
            fn mul(self, x: $t<S>) -> $t<S> {
                $t($f(&self, &x.0))
            }
        }
    )*};
}

sandwich! {
    Point => sandwich_1;
    Sphere => sandwich_1;
    Circle => sandwich_2;
    PointPair => sandwich_3;
}

/// The sandwich `V π Ṽ`. Translators, rotors and dilators keep planes flat; the `e0` left by
/// rounding is cleared.
impl<S: Scalar> Mul<Plane<S>> for Versor<S> {
    type Output = Plane<S>;

    #[inline]
    fn mul(self, x: Plane<S>) -> Plane<S> {
        let [a, b, c, _, d] = sandwich_1(&self, &x.0);
        Plane([a, b, c, S::ZERO, d])
    }
}

/// The sandwich `V L Ṽ`. Translators, rotors and dilators keep lines flat; the `e0`
/// components left by rounding are cleared.
impl<S: Scalar> Mul<Line<S>> for Versor<S> {
    type Output = Line<S>;

    #[inline]
    fn mul(self, x: Line<S>) -> Line<S> {
        let mut a = sandwich_2(&self, &x.0);
        a[6..].fill(S::ZERO);
        Line(a)
    }
}

/// Composition: `(V W) X (V W)~ = V (W X W̃) Ṽ`.
impl<S: Scalar> Mul for Versor<S> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self(kernel::even_even(&self.0, &rhs.0))
    }
}
