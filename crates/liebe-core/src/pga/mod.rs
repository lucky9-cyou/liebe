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
//! `proofs/gen/pga.py` generates the full product tables checked by Lean. The expanded Rust
//! formulas are tested against those tables and an independent 16-component product.

pub(crate) mod motor;
mod ops;
#[cfg(feature = "serde")]
mod serialization;

pub use ops::Reflect;

use crate::Scalar;
use crate::linalg::{Vec3, Vector, compensated_cross};

/// The plane `ax + by + cz + d = 0`, stored as `[d, a, b, c]`.
///
/// ```
/// use liebe_core::{Plane, Point};
///
/// let floor = Plane::new(0.0, 0.0, 1.0, -2.0);
/// assert_eq!(floor ^ Point::new(3.0, 0.0, 2.0), 0.0);
/// assert_eq!(floor ^ Point::new(3.0, 0.0, 2.5), 0.5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
#[must_use]
pub struct Plane<S: Scalar>([S; 4]);

/// A general bivector represents a screw axis. Its simple elements are [`Line`]s.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[must_use]
pub struct Bivector<S: Scalar> {
    /// Euclidean part `[e23, e31, e12]`.
    euclidean: Vec3<S>,
    /// Ideal part `[e01, e02, e03]`.
    ideal: Vec3<S>,
}

/// A simple bivector with `direction · moment = 0`.
///
/// Built by joining points, meeting planes, [`Line::through`] or the checked
/// [`Line::try_from_plucker`].
///
/// ```
/// use liebe_core::{Line, Plane, Point, Vec3};
///
/// let vertical: Line<_> = Point::new(1.0, 2.0, 0.0) & Point::new(1.0, 2.0, 1.0);
/// let ceiling = Plane::new(0.0, 0.0, 1.0, -3.0);
/// assert_eq!((ceiling ^ vertical).xyz(), Vec3::new(1.0, 2.0, 3.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
#[must_use]
pub struct Line<S: Scalar>(Bivector<S>);

/// The homogeneous point `x e032 + y e013 + z e021 + w e123`, stored as `[x, y, z, w]`.
///
/// ```
/// use liebe_core::{Point, Se3, Vec3};
///
/// let shift = Se3::from_translation(Vec3::new(3.0, 0.0, 0.0));
/// let direction = Point::ideal(1.0, 0.0, 0.0);
/// assert_eq!(shift * direction, direction);
/// assert_eq!(shift * Point::new(1.0, 0.0, 0.0), Point::new(4.0, 0.0, 0.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
#[must_use]
pub struct Point<S: Scalar>([S; 4]);

/// An element of the even subalgebra representing a rigid motion when `M M̃ = 1`.
///
/// ```
/// use liebe_core::{Motor, Plane, Point, So3, Vec3};
///
/// let lift = Motor::new(So3::IDENTITY, Vec3::new(0.0, 0.0, 2.0));
/// let floor = Plane::new(0.0, 0.0, 1.0, 0.0);
/// let foot = Point::new(1.0, 0.0, 0.0);
/// assert_eq!((lift * floor) ^ (lift * foot), 0.0);
/// assert_eq!(lift.reverse() * (lift * foot), foot);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[must_use]
pub struct Motor<S: Scalar> {
    /// Rotor lane `[s, e23, e31, e12]`.
    p1: [S; 4],
    /// Ideal lane `[e0123, e01, e02, e03]`.
    p2: [S; 4],
}

impl<S: Scalar> Plane<S> {
    /// A plane from storage order `[d, a, b, c]`, with the offset first.
    ///
    /// ```
    /// use liebe_core::Plane;
    /// let floor = Plane::new(0.0, 0.0, 1.0, -2.0);
    /// assert_eq!(floor.to_array(), [-2.0, 0.0, 0.0, 1.0]);
    /// assert_eq!(Plane::from_array(floor.to_array()), floor);
    /// ```
    #[inline(always)]
    pub const fn from_array(coefficients: [S; 4]) -> Self {
        Self(coefficients)
    }

    /// `[d, a, b, c]` for `ax + by + cz + d = 0`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 4] {
        self.0
    }

    /// The plane `ax + by + cz + d = 0`.
    #[inline(always)]
    pub const fn new(a: S, b: S, c: S, d: S) -> Self {
        Self([d, a, b, c])
    }

    /// The plane `normal · x + offset = 0`.
    #[inline(always)]
    pub const fn from_normal(normal: Vec3<S>, offset: S) -> Self {
        let [a, b, c] = normal.0;
        Self([offset, a, b, c])
    }

    /// `(normal, offset)`.
    #[inline(always)]
    pub const fn parts(&self) -> (Vec3<S>, S) {
        let [d, a, b, c] = self.0;
        (Vec3::new(a, b, c), d)
    }

    /// The plane `(n, d) / ‖n‖` for a finite, nonzero normal.
    #[inline]
    pub fn normalized(&self) -> Self {
        let (normal, offset) = self.parts();
        let scale = normal.inverse_binary_scale();
        let scaled = normal * scale;
        let length = scaled.norm();
        // Scale tiny offsets up before division, and large ones down before multiplication.
        let distance = if scale > S::ONE && offset.abs() <= S::ONE {
            offset * scale / length
        } else {
            offset / length * scale
        };
        Self::from_normal(scaled * (S::ONE / length), distance)
    }
}

impl<S: Scalar> Bivector<S> {
    /// A bivector from `[e23, e31, e12, e01, e02, e03]`, Euclidean part first.
    #[inline(always)]
    pub const fn from_array(coefficients: [S; 6]) -> Self {
        let b = Vector(coefficients);
        Self::new(b.segment(0), b.segment(3))
    }

    /// `[e23, e31, e12, e01, e02, e03]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 6] {
        Vector::concat(self.euclidean, self.ideal).0
    }

    /// Euclidean part `[e23, e31, e12]`.
    #[inline(always)]
    pub const fn euclidean(&self) -> Vec3<S> {
        self.euclidean
    }

    /// Ideal part `[e01, e02, e03]`.
    #[inline(always)]
    pub const fn ideal(&self) -> Vec3<S> {
        self.ideal
    }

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
        Vector::concat(self.ideal, self.euclidean) * -S::TWO
    }
}

impl<S: Scalar> Line<S> {
    /// Plücker coordinates `[e23, e31, e12, e01, e02, e03]` checked by [`Line::try_from_plucker`].
    ///
    /// ```
    /// use liebe_core::{Line, Point};
    /// let axis = Point::new(0.0, 0.0, 0.0) & Point::new(1.0, 0.0, 0.0);
    /// assert_eq!(axis.to_array(), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    /// assert_eq!(Line::try_from_array(axis.to_array(), 0.0), Some(axis));
    /// ```
    #[inline]
    pub fn try_from_array(coordinates: [S; 6], tol: S) -> Option<Self> {
        let b = Bivector::from_array(coordinates);
        Self::try_from_plucker(b.euclidean, b.ideal, tol)
    }

    /// Direction and moment `[e23, e31, e12, e01, e02, e03]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 6] {
        self.0.to_array()
    }

    /// The line `[direction; point × direction]` through `point`.
    ///
    /// Compensated products preserve small moments when the line passes near the origin.
    #[inline]
    pub fn through(point: Vec3<S>, direction: Vec3<S>) -> Self {
        Self(Bivector::new(direction, compensated_cross(&point, &direction)))
    }

    /// A line from Plücker coordinates, or `None` unless `|d · m| ≤ tol · ‖d‖ ‖m‖`.
    /// Both vectors and the nonnegative tolerance must be finite.
    #[inline]
    pub fn try_from_plucker(direction: Vec3<S>, moment: Vec3<S>, tol: S) -> Option<Self> {
        if !tol.is_finite() || tol < S::ZERO || !direction.is_finite() || !moment.is_finite() {
            return None;
        }
        // Independent binary scales keep both products representable and preserve exact incidence.
        let scaled = |v: Vec3<S>| v * v.inverse_binary_scale();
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
    /// A homogeneous point from `[x, y, z, w]`, including ideal points (`w = 0`).
    ///
    /// ```
    /// use liebe_core::{Point, Vec3};
    /// let p = Point::from_array([2.0, 4.0, 6.0, 2.0]);
    /// assert_eq!(p.xyz(), Vec3::new(1.0, 2.0, 3.0));
    /// assert_eq!(p.to_array(), [2.0, 4.0, 6.0, 2.0]);
    /// ```
    #[inline(always)]
    pub const fn from_array(coordinates: [S; 4]) -> Self {
        Self(coordinates)
    }

    /// `[x, y, z, w]`, preserving the homogeneous weight.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 4] {
        self.0
    }

    /// The Euclidean point `(x, y, z, 1)`.
    #[inline(always)]
    pub const fn new(x: S, y: S, z: S) -> Self {
        Self([x, y, z, S::ONE])
    }

    /// The ideal point (direction) `(x, y, z, 0)`.
    #[inline(always)]
    pub const fn ideal(x: S, y: S, z: S) -> Self {
        Self([x, y, z, S::ZERO])
    }

    /// The homogeneous point `(v, w)`, with position `v / w` when `w ≠ 0`.
    #[inline(always)]
    pub const fn from_homogeneous(v: Vec3<S>, w: S) -> Self {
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
        v.map(|x| x / w)
    }
}

impl<S: Scalar> Motor<S> {
    /// The identity motor.
    pub const IDENTITY: Self = Self { p1: [S::ONE, S::ZERO, S::ZERO, S::ZERO], p2: [S::ZERO; 4] };

    /// An even element from `[s, e23, e31, e12, e0123, e01, e02, e03]`, without normalization.
    ///
    /// ```
    /// use liebe_core::{Motor, Point};
    /// let m = Motor::from_array([1.0, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0]);
    /// assert_eq!(m * Point::new(0.0, 0.0, 0.0), Point::new(1.0, 0.0, 0.0));
    /// assert_eq!(Motor::from_array(m.to_array()), m);
    /// ```
    #[inline(always)]
    pub const fn from_array([s, b1, b2, b3, c, m1, m2, m3]: [S; 8]) -> Self {
        Self { p1: [s, b1, b2, b3], p2: [c, m1, m2, m3] }
    }

    /// `[s, e23, e31, e12, e0123, e01, e02, e03]`, rotor lane first.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 8] {
        let ([s, b1, b2, b3], [c, m1, m2, m3]) = (self.p1, self.p2);
        [s, b1, b2, b3, c, m1, m2, m3]
    }

    /// The motor `s + b·e_jk + c e0123 + m·e0i`.
    #[inline(always)]
    pub(crate) const fn from_parts(s: S, b: Vec3<S>, c: S, m: Vec3<S>) -> Self {
        let ([b1, b2, b3], [m1, m2, m3]) = (b.0, m.0);
        Self::from_array([s, b1, b2, b3, c, m1, m2, m3])
    }

    /// `(s, [e23, e31, e12], e0123, [e01, e02, e03])`.
    #[inline(always)]
    pub const fn parts(&self) -> (S, Vec3<S>, S, Vec3<S>) {
        let ([s, b1, b2, b3], [c, m1, m2, m3]) = (self.p1, self.p2);
        (s, Vec3::new(b1, b2, b3), c, Vec3::new(m1, m2, m3))
    }
}
