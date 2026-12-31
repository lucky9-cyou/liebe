//! Meet `^`, join `&`, dual `!`, plane products and reflections (§3.1).
//!
//! Write a plane as `(N, d)`, a point as `(p, w)` and a bivector as `(l, k)`
//! (Euclidean part `l`, ideal part `k`).
#![allow(
    clippy::suspicious_arithmetic_impl,
    reason = "`^` and `&` are the meet and join, whose formulas add and multiply"
)]

use core::ops::{Add, BitAnd, BitXor, Mul, Neg, Not, Sub};

use super::{Bivector, Line, Motor, Plane, Point};
use crate::Scalar;
use crate::linalg::{Vector, compensated_cross, compensated_dot};

// ---- Meet: the outer product ----------------------------------------------------------

impl<S: Scalar> BitXor for Plane<S> {
    type Output = Line<S>;

    /// `P ∧ Q`: direction `N_P × N_Q`, moment `d_P N_Q − d_Q N_P`.
    #[inline]
    fn bitxor(self, rhs: Self) -> Line<S> {
        // Duality swaps the same six compensated minors as a point join.
        !(!self & !rhs)
    }
}

impl<S: Scalar> BitXor<Line<S>> for Plane<S> {
    type Output = Point<S>;

    /// `P ∧ L`: `p = N × k − d l`, `w = N · l`.
    #[inline]
    fn bitxor(self, line: Line<S>) -> Point<S> {
        let (n, d) = self.parts();
        let (l, k) = (line.direction(), line.moment());
        Point::from_homogeneous(n.cross(&k) - l * d, n.dot(&l))
    }
}

impl<S: Scalar> BitXor<Plane<S>> for Line<S> {
    type Output = Point<S>;

    /// `L ∧ P = P ∧ L` (grades 2 and 1 commute under `∧`).
    #[inline(always)]
    fn bitxor(self, plane: Plane<S>) -> Point<S> {
        plane ^ self
    }
}

impl<S: Scalar> BitXor<Point<S>> for Plane<S> {
    type Output = S;

    /// The `e0123` coefficient of `P ∧ X`, `N · p + d w`: zero iff the point lies on the plane.
    #[inline(always)]
    fn bitxor(self, point: Point<S>) -> S {
        let ((n, d), (p, w)) = (self.parts(), point.parts());
        n.dot(&p) + d * w
    }
}

impl<S: Scalar> BitXor<Plane<S>> for Point<S> {
    type Output = S;

    /// `X ∧ P = −(P ∧ X)` (grades 3 and 1 anticommute under `∧`).
    #[inline(always)]
    fn bitxor(self, plane: Plane<S>) -> S {
        -(plane ^ self)
    }
}

impl<S: Scalar> BitXor for Line<S> {
    type Output = S;

    /// The `e0123` coefficient of `L₁ ∧ L₂`, `l₁·k₂ + k₁·l₂`: zero iff the lines are coplanar.
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> S {
        self.direction().dot(&rhs.moment()) + self.moment().dot(&rhs.direction())
    }
}

// ---- Join: the regressive product `a ∨ b = (a^{−⋆} ∧ b^{−⋆})^⋆` -------------------------

impl<S: Scalar> BitAnd for Point<S> {
    type Output = Line<S>;

    /// `X ∨ Y`: direction `w_X y − w_Y x`, moment `x × y`. Runs from `X` to `Y`.
    #[inline]
    fn bitand(self, rhs: Self) -> Line<S> {
        let ((x, w), (y, v)) = (self.parts(), rhs.parts());
        let direction = x.zip_map(y, |a, b| compensated_dot(Vector([w, -v]), Vector([b, a])));
        Line::new_unchecked(direction, compensated_cross(&x, &y))
    }
}

impl<S: Scalar> BitAnd<Line<S>> for Point<S> {
    type Output = Plane<S>;

    /// `X ∨ L`: `N = w k + l × p`, `d = −k · p`. Zero iff the point lies on the line.
    #[inline]
    fn bitand(self, line: Line<S>) -> Plane<S> {
        let (p, w) = self.parts();
        let (l, k) = (line.direction(), line.moment());
        Plane::from_normal(k * w + l.cross(&p), -k.dot(&p))
    }
}

impl<S: Scalar> BitAnd<Point<S>> for Line<S> {
    type Output = Plane<S>;

    /// `L ∨ X = X ∨ L`.
    #[inline(always)]
    fn bitand(self, point: Point<S>) -> Plane<S> {
        point & self
    }
}

// ---- Dual: the right complement, `x ∧ !x = e0123` --------------------------------------

impl<S: Scalar> Not for Plane<S> {
    type Output = Point<S>;

    /// `(N, d)⋆ = (N, d)` read as a point.
    #[inline(always)]
    fn not(self) -> Point<S> {
        let (n, d) = self.parts();
        Point::from_homogeneous(n, d)
    }
}

impl<S: Scalar> Not for Point<S> {
    type Output = Plane<S>;

    /// `(p, w)⋆ = −(p, w)` read as a plane.
    #[inline(always)]
    fn not(self) -> Plane<S> {
        let (p, w) = self.parts();
        Plane::from_normal(-p, -w)
    }
}

impl<S: Scalar> Not for Bivector<S> {
    type Output = Self;

    /// `(l, k)⋆ = (k, l)`.
    #[inline(always)]
    fn not(self) -> Self {
        Self::new(self.ideal, self.euclidean)
    }
}

impl<S: Scalar> Not for Line<S> {
    type Output = Self;

    /// `(l, k)⋆ = (k, l)`; still simple.
    #[inline(always)]
    fn not(self) -> Self {
        Self::new_unchecked(self.moment(), self.direction())
    }
}

// ---- Geometric product of planes ---------------------------------------------------------

impl<S: Scalar> Mul for Plane<S> {
    type Output = Motor<S>;

    /// `P Q = N_P · N_Q + P ∧ Q`: reflecting in `Q`, then in `P`, is the motor `P Q`.
    #[inline]
    fn mul(self, rhs: Self) -> Motor<S> {
        let ((n, d), (k, e)) = (self.parts(), rhs.parts());
        Motor::from_parts(n.dot(&k), n.cross(&k), S::ZERO, k * d - n * e)
    }
}

// ---- Reflections --------------------------------------------------------------------------

/// Reflection in a plane: `X ↦ (−1)^k P X P⁻¹ = P X̂ P⁻¹` for a grade-`k` element, `P⁻¹ = P/‖N‖²`.
///
/// Planes and points take the minus sign, lines the plus sign, which makes the map preserve
/// meets. It is orientation-reversing: joins come out negated, `f(X ∨ Y) = −(f X ∨ f Y)`,
/// and a reflected point has weight `−w`.
pub trait Reflect<X> {
    /// The reflection of `x` in `self`.
    fn reflect(&self, x: X) -> X;
}

impl<S: Scalar> Reflect<Plane<S>> for Plane<S> {
    /// Householder on the normal: `(K, e) ↦ (K, e) − 2 (N·K)/‖N‖² (N, d)`.
    #[inline]
    fn reflect(&self, plane: Plane<S>) -> Plane<S> {
        let ((n, d), (k, e)) = (self.parts(), plane.parts());
        let scale = S::TWO * n.dot(&k) / n.norm_squared();
        Plane::from_normal(k - n * scale, e - d * scale)
    }
}

impl<S: Scalar> Reflect<Point<S>> for Plane<S> {
    /// `(p, w) ↦ (2 (N·p + d w)/‖N‖² N − p, −w)`.
    #[inline]
    fn reflect(&self, point: Point<S>) -> Point<S> {
        let ((n, d), (p, w)) = (self.parts(), point.parts());
        let scale = S::TWO * (n.dot(&p) + d * w) / n.norm_squared();
        Point::from_homogeneous(n * scale - p, -w)
    }
}

impl<S: Scalar> Reflect<Line<S>> for Plane<S> {
    /// `l ↦ 2 (N·l)/‖N‖² N − l`, `k ↦ k − 2 (N·k)/‖N‖² N + 2d/‖N‖² N × l`.
    #[inline]
    fn reflect(&self, line: Line<S>) -> Line<S> {
        let (n, d) = self.parts();
        let (l, k) = (line.direction(), line.moment());
        let inv = S::TWO / n.norm_squared();
        Line::new_unchecked(
            n * (n.dot(&l) * inv) - l,
            k - n * (n.dot(&k) * inv) + n.cross(&l) * (d * inv),
        )
    }
}

// ---- Linear structure ---------------------------------------------------------------------

impl<S: Scalar> Add for Bivector<S> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.euclidean + rhs.euclidean, self.ideal + rhs.ideal)
    }
}

impl<S: Scalar> Sub for Bivector<S> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.euclidean - rhs.euclidean, self.ideal - rhs.ideal)
    }
}

impl<S: Scalar> Mul<S> for Bivector<S> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, k: S) -> Self {
        Self::new(self.euclidean * k, self.ideal * k)
    }
}

impl<S: Scalar> Neg for Bivector<S> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.euclidean, -self.ideal)
    }
}

impl<S: Scalar> Neg for Line<S> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self::new_unchecked(-self.direction(), -self.moment())
    }
}

impl<S: Scalar> Neg for Plane<S> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.map(|x| -x))
    }
}

impl<S: Scalar> Neg for Point<S> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.map(|x| -x))
    }
}
