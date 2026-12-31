//! Plane-based 3D projective geometric algebra `R(3,0,1)` (§3.1–3.2).
//!
//! Basis and storage (fixed in `docs/decisions.md`):
//! - [`Plane`] `[e0, e1, e2, e3]`: `ax + by + cz + d = 0  ↔  d e0 + a e1 + b e2 + c e3`.
//! - [`Bivector`] and [`Line`]: Euclidean part `[e23, e31, e12]`, ideal part `[e01, e02, e03]`.
//! - [`Point`] `[e032, e013, e021, e123]` = homogeneous `(x, y, z, w)`; `w = 0` is ideal.
//! - [`Motor`] `p1 = [s, e23, e31, e12]`, `p2 = [e0123, e01, e02, e03]`;
//!   quaternion `(w, x, y, z) = (s, −e23, −e31, −e12)`.
//!
//! Operators: `^` meet (outer product), `&` join (regressive product), `!` right complement
//! (`x ∧ !x = e0123`), `*` geometric product where it closes on the types, and
//! `motor * x` the sandwich `M x M̃`. Reflections are [`Reflect::reflect`].
//!
//! The expanded formulas are derived by `tools/derive_pga.py` and checked against a generic
//! 16-component product in `tests/pga.rs`.

mod motor;
mod ops;

pub use ops::Reflect;

use crate::Scalar;
use crate::linalg::{Vec3, Vector};
use crate::scalar::power_of_two_near;

/// The plane `ax + by + cz + d = 0`, stored as `[d, a, b, c]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub struct Plane<S: Scalar>(pub [S; 4]);

/// A general bivector: a screw axis or a line with a pitch. Lines are the simple ones.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Bivector<S: Scalar> {
    /// Euclidean part `[e23, e31, e12]`.
    pub euclidean: Vec3<S>,
    /// Ideal part `[e01, e02, e03]`.
    pub ideal: Vec3<S>,
}

/// A line: a simple bivector, `direction · moment = 0`.
///
/// Built by joining points, meeting planes, [`Line::through`] or the checked
/// [`Line::try_from_plucker`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Line<S: Scalar>(Bivector<S>);

/// The homogeneous point `x e032 + y e013 + z e021 + w e123`, stored as `[x, y, z, w]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub struct Point<S: Scalar>(pub [S; 4]);

/// An element of the even subalgebra; a rigid motion when `M M̃ = 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Motor<S: Scalar> {
    /// Rotor lane `[s, e23, e31, e12]`.
    pub p1: [S; 4],
    /// Ideal lane `[e0123, e01, e02, e03]`.
    pub p2: [S; 4],
}

impl<S: Scalar> Plane<S> {
    /// The plane `ax + by + cz + d = 0`.
    #[inline(always)]
    pub const fn new(a: S, b: S, c: S, d: S) -> Self {
        Self([d, a, b, c])
    }

    /// The plane `normal · x + offset = 0`.
    #[inline(always)]
    pub const fn from_parts(normal: Vec3<S>, offset: S) -> Self {
        let [a, b, c] = normal.0;
        Self([offset, a, b, c])
    }

    /// `(normal, offset)`.
    #[inline(always)]
    pub const fn parts(&self) -> (Vec3<S>, S) {
        let [d, a, b, c] = self.0;
        (Vec3::new(a, b, c), d)
    }

    /// The plane scaled to a unit normal.
    #[inline]
    pub fn normalized(&self) -> Self {
        let (normal, offset) = self.parts();
        let inv = S::ONE / normal.norm();
        Self::from_parts(normal * inv, offset * inv)
    }
}

impl<S: Scalar> Bivector<S> {
    /// The bivector with Euclidean part `[e23, e31, e12]` and ideal part `[e01, e02, e03]`.
    #[inline(always)]
    pub const fn new(euclidean: Vec3<S>, ideal: Vec3<S>) -> Self {
        Self { euclidean, ideal }
    }

    /// The `se(3)` twist `ξ = [v; ω]` as `B = −½ (v·e0i + ω·e_jk)`, so that `exp(B)` moves
    /// points by `exp([ξ]^)`.
    #[inline]
    pub fn from_twist(xi: Vector<S, 6>) -> Self {
        Self::new(xi.segment(3), xi.segment(0)) * -S::HALF
    }

    /// The twist `[v; ω]` of this bivector, inverse of [`Bivector::from_twist`].
    #[inline]
    pub fn twist(&self) -> Vector<S, 6> {
        let ([wx, wy, wz], [vx, vy, vz]) = ((self.euclidean * -S::TWO).0, (self.ideal * -S::TWO).0);
        Vector([vx, vy, vz, wx, wy, wz])
    }
}

impl<S: Scalar> Line<S> {
    /// The line through `point` along `direction`: moment `point × direction`.
    #[inline]
    pub fn through(point: Vec3<S>, direction: Vec3<S>) -> Self {
        Self(Bivector::new(direction, point.cross(&direction)))
    }

    /// A line from Plücker coordinates, or `None` unless `|d · m| ≤ tol · ‖d‖ ‖m‖`.
    /// Both vectors and the nonnegative tolerance must be finite.
    #[inline]
    pub fn try_from_plucker(direction: Vec3<S>, moment: Vec3<S>, tol: S) -> Option<Self> {
        if !tol.is_finite()
            || tol < S::ZERO
            || !direction.iter().chain(moment.iter()).all(|x| x.is_finite())
        {
            return None;
        }
        // Independent binary scales keep both products representable and preserve exact incidence.
        let scaled = |v: Vec3<S>| {
            let largest = v.0.into_iter().map(S::abs).fold(S::MIN_POSITIVE, S::max);
            v * (S::ONE / power_of_two_near(largest))
        };
        let (d, m) = (scaled(direction), scaled(moment));
        (d.dot(&m).abs() <= tol * (d.norm_squared() * m.norm_squared()).sqrt())
            .then_some(Self(Bivector::new(direction, moment)))
    }

    /// Wraps a bivector the caller knows to be simple.
    #[inline(always)]
    pub(crate) const fn new_unchecked(euclidean: Vec3<S>, ideal: Vec3<S>) -> Self {
        Self(Bivector::new(euclidean, ideal))
    }

    /// Direction `[e23, e31, e12]`.
    #[inline(always)]
    pub const fn direction(&self) -> Vec3<S> {
        self.0.euclidean
    }

    /// Moment `[e01, e02, e03]`.
    #[inline(always)]
    pub const fn moment(&self) -> Vec3<S> {
        self.0.ideal
    }

    /// The line as a general bivector.
    #[inline(always)]
    pub const fn bivector(&self) -> Bivector<S> {
        self.0
    }
}

impl<S: Scalar> From<Line<S>> for Bivector<S> {
    #[inline(always)]
    fn from(line: Line<S>) -> Self {
        line.0
    }
}

impl<S: Scalar> Point<S> {
    /// The Euclidean point `(x, y, z, 1)`.
    #[inline(always)]
    pub const fn new(x: S, y: S, z: S) -> Self {
        Self([x, y, z, S::ONE])
    }

    /// The ideal point (direction) `(x, y, z, 0)`.
    #[inline(always)]
    pub const fn direction(x: S, y: S, z: S) -> Self {
        Self([x, y, z, S::ZERO])
    }

    /// The point `(v, w)`.
    #[inline(always)]
    pub const fn from_parts(v: Vec3<S>, w: S) -> Self {
        let [x, y, z] = v.0;
        Self([x, y, z, w])
    }

    /// `((x, y, z), w)`.
    #[inline(always)]
    pub const fn parts(&self) -> (Vec3<S>, S) {
        let [x, y, z, w] = self.0;
        (Vec3::new(x, y, z), w)
    }

    /// Euclidean coordinates `(x, y, z) / w`. Undefined for ideal points.
    #[inline(always)]
    pub fn xyz(&self) -> Vec3<S> {
        let (v, w) = self.parts();
        v * (S::ONE / w)
    }
}

impl<S: Scalar> Motor<S> {
    /// The identity motor.
    pub const IDENTITY: Self = Self { p1: [S::ONE, S::ZERO, S::ZERO, S::ZERO], p2: [S::ZERO; 4] };

    /// The motor `s + b·e_jk + c e0123 + m·e0i`.
    #[inline(always)]
    pub const fn from_parts(s: S, b: Vec3<S>, c: S, m: Vec3<S>) -> Self {
        let ([b1, b2, b3], [m1, m2, m3]) = (b.0, m.0);
        Self { p1: [s, b1, b2, b3], p2: [c, m1, m2, m3] }
    }

    /// `(s, [e23, e31, e12], e0123, [e01, e02, e03])`.
    #[inline(always)]
    pub const fn parts(&self) -> (S, Vec3<S>, S, Vec3<S>) {
        let ([s, b1, b2, b3], [c, m1, m2, m3]) = (self.p1, self.p2);
        (s, Vec3::new(b1, b2, b3), c, Vec3::new(m1, m2, m3))
    }
}
