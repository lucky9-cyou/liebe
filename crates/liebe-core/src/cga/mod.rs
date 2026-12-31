//! 3D conformal geometric algebra `R(4,1)` (roadmap: `liebe_core::cga`).
//!
//! The algebra is written on the null basis `{e1, e2, e3, e0, ei}` with `e0 · ei = −1` and
//! `e0² = ei² = 0`: `e0` is the origin and `ei = e∞` the point at infinity. A Euclidean point `x`
//! embeds as the null vector `X = x + ½‖x‖² ei + e0`, and `X · Y = −½ ‖x − y‖²`.
//!
//! **Representation.** Every object is stored in its *inner-product null space* (IPNS) form:
//! `x` lies on `A` when `X ⌋ A = 0`. Spheres and planes are vectors, circles and lines are
//! bivectors, point pairs are trivectors. As in plane-based PGA, the outer product intersects:
//!
//! | `^` (meet) | result |
//! | :--- | :--- |
//! | [`Sphere`] `^` [`Sphere`], [`Sphere`] `^` [`Plane`] | [`Circle`] |
//! | [`Plane`] `^` [`Plane`] | [`Line`] |
//! | [`Circle`] `^` [`Sphere`] / [`Plane`], [`Line`] `^` [`Sphere`] | [`PointPair`] |
//!
//! Objects *through* points come from the outer product of the points in the dual (OPNS)
//! form: `p & q` is a [`PointPair`], `pair & r` a [`Circle`] and `circle & s` a
//! [`DualSphere`]; [`Circle::through`], [`Sphere::through`], [`Plane::through`] and
//! [`Line::through_points`] wrap the common cases. `!` maps a [`Sphere`] or [`Plane`] to its
//! OPNS form [`DualSphere`] (`!x = x I`, with `I = e1 e2 e3 e0 ei`, `I² = −1`), and
//! [`DualSphere::to_sphere`] / [`DualSphere::to_plane`] map back (`x I⁻¹`).
//!
//! **Versors.** [`Versor`] holds a general even element (16 components); [`Motor`] is the rigid
//! subgroup (translators [`Motor::translator`] and rotors [`Motor::rotor`]) and [`Similarity`]
//! adds dilators ([`Similarity::dilator`]). `v * x` is the sandwich `V X Ṽ` on every object;
//! `v * w` composes. [`Sphere::invert`] is the odd sandwich of inversion.
//!
//! **Bridges.** Conversions to the rest of the crate are explicit `From`/`TryFrom` impls, never
//! implicit: `cga::Plane`, `cga::Line` and `cga::Motor` to and from their [`crate::pga`]
//! counterparts (the IPNS line and the rigid motor share PGA's Plücker and motor components
//! exactly); `cga::Point` into `pga::Point`, and back through `TryFrom` because an ideal PGA
//! point (`w = 0`) has no embedding ([`PointError`]); [`Se3`](crate::Se3) to `cga::Motor`; and
//! [`Sim3`](crate::Sim3) to and from `cga::Similarity` (`T R D`).
//!
//! **Precision.** The embedding stores `½‖x‖²`, so absolute errors grow like `ε ‖x‖²` far from
//! the origin. [`Local`] embeds everything relative to a reference point instead; see its docs
//! for measured errors.
//!
//! **Naming.** `Point`, `Plane`, `Line` and `Motor` at the crate root are PGA's. The CGA types
//! mirror those names inside this module and are never re-exported, so they are always written
//! with the module path:
//!
//! ```
//! use liebe_core::*;
//! use liebe_core::cga;
//!
//! let pga_point = Point::new(1.0, 2.0, 3.0); // PGA
//! let cga_point = cga::Point::try_from(pga_point).unwrap(); // CGA, explicitly converted
//! let sphere = cga::Sphere::new(Vec3::new(1.0, 2.0, 0.0), 3.0);
//! assert_eq!(sphere.power(&cga_point), 0.0); // Small integer coordinates here are exact.
//! let back: Point<f64> = cga_point.into();
//! assert_eq!(back.xyz(), pga_point.xyz());
//! ```
//!
//! **Example: the geometry of IK-Geo subproblem 3.** Rotating `p₁` about an axis `k` through
//! the origin sweeps a circle; the angles that put it at distance `d` from `p₂` are where that
//! circle meets the sphere of radius `d` about `p₂`
//! (`liebe::kinematics::analytic::rotate_to_distance` solves the same problem in closed form):
//!
//! ```
//! use liebe_core::cga;
//! use liebe_core::linalg::Vec3;
//!
//! let (k, p1, p2, d) = (Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.5), Vec3::new(0.0, 2.0, 0.5), 1.5_f64);
//! let foot = k * k.dot(&p1);
//! let swept = cga::Sphere::new(foot, (p1 - foot).norm()) ^ cga::Plane::new(k, -k.dot(&p1));
//! let [a, b] = (swept ^ cga::Sphere::new(p2, d)).points().unwrap();
//! // The two meets and point extraction round at the scale of p₂.
//! let tolerance = 32.0 * f64::EPSILON * 2.0;
//! for x in [a.position(), b.position()] {
//!     assert!(((x - p2).norm() - d).abs() < tolerance); // at distance d from p₂ …
//!     assert!(((x - foot).norm() - 1.0).abs() < tolerance && (x[2] - 0.5).abs() < tolerance); // … on the circle
//! }
//! let angles = [a, b].map(|x| x.position()[1].atan2(x.position()[0])); // the two rotation angles
//! # assert!((angles[0] - angles[1]).abs() > 0.1);
//! ```
//!
//! Storage orders are in `docs/decisions.md`. The expanded products in `kernel.rs` are generated
//! by `proofs/gen/cga.py`, proven against the Clifford rules in `proofs/LiebeProofs/Cga.lean`,
//! and checked in `tests/cga.rs` against an independent orthonormal-basis product.

#[rustfmt::skip]
mod kernel;
mod local;
mod ops;
mod round;
#[cfg(feature = "serde")]
mod serialization;
mod versor;

pub use local::Local;
pub use round::PointError;

use crate::linalg::{Vec3, Vector, compensated_dot};
use crate::scalar::power_of_two_near;
use crate::{Scalar, pga};

/// A point `w (x + ½‖x‖² ei + e0)`, stored as `[e1, e2, e3, e0, ei]`; `w` is its weight.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point<S: Scalar>([S; 5]);

/// A sphere `w (c + ½(‖c‖² − r²) ei + e0)` in IPNS form, stored as `[e1, e2, e3, e0, ei]`.
///
/// `r² < 0` is an imaginary sphere, which still intersects correctly with other objects.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere<S: Scalar>([S; 5]);

/// The plane `n · x + d = 0` in IPNS form `n − d ei`, stored as `[e1, e2, e3, e0, ei]` with
/// `e0 = 0`; a zero normal is the plane at infinity.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane<S: Scalar>([S; 5]);

/// A sphere or plane in OPNS form (the outer product of four points on it), stored as
/// `[e0123, e123i, e230i, e310i, e120i]`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualSphere<S: Scalar>([S; 5]);

/// A circle in IPNS form (the meet of two spheres), stored as
/// `[e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i]`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle<S: Scalar>([S; 10]);

/// A line in IPNS form (the meet of two planes), stored like a [`Circle`]; only the direction
/// `[e23, e31, e12]` and moment `[e1i, e2i, e3i]` are nonzero, exactly PGA's Plücker pair.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line<S: Scalar>([S; 10]);

/// A point pair in IPNS form (the meet of three spheres), stored as
/// `[e123, e23i, e31i, e12i, e023, e031, e012, e10i, e20i, e30i]`.
///
/// An imaginary pair (two spheres that miss each other) has no real [`PointPair::points`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointPair<S: Scalar>([S; 10]);

/// An even versor `[s; e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i; e0123, e123i, e230i,
/// e310i, e120i]`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Versor<S: Scalar>([S; 16]);

/// A rigid motion `T R`: an even versor without `e0` components. Converts to and from
/// [`crate::pga::Motor`] component for component.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motor<S: Scalar>(Versor<S>);

/// A similarity `T R D`, `p ↦ s R p + t`; converts to and from [`Sim3`](crate::Sim3).
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity<S: Scalar>(Versor<S>);

/// `[e1, e2, e3]` of a grade-1 array.
#[inline(always)]
const fn euclidean<S: Scalar>(a: &[S; 5]) -> Vec3<S> {
    Vector(*a).segment(0)
}

/// The point at infinity `ei`.
#[inline(always)]
const fn infinity<S: Scalar>() -> [S; 5] {
    let o = S::ZERO;
    [o, o, o, o, S::ONE]
}

/// The grade-1 array `v + origin e0 + infinity ei`.
#[inline(always)]
const fn vector<S: Scalar>(v: Vec3<S>, origin: S, infinity: S) -> [S; 5] {
    Vector::concat(v, Vector([origin, infinity])).0
}

/// `p₁ ∧ p₂ ∧ p₃`: the OPNS circle through three points.
#[inline(always)]
fn opns3<S: Scalar>(p1: &Point<S>, p2: &Point<S>, p3: &Point<S>) -> [S; 10] {
    kernel::wedge_2_1(&kernel::wedge_1_1(&p1.0, &p2.0), &p3.0)
}

/// The inner product of two grade-1 elements, `a · b = a₁b₁ + a₂b₂ + a₃b₃ − a₀b∞ − a∞b₀`.
#[inline(always)]
fn inner<S: Scalar>(a: &[S; 5], b: &[S; 5]) -> S {
    euclidean(a).dot(&euclidean(b)) - a[3] * b[4] - a[4] * b[3]
}

/// `factor (a · b) / (wₐ wᵦ)` for two finite-weight grade-1 elements.
#[inline]
fn weighted_inner<S: Scalar>(a: &[S; 5], b: &[S; 5], factor: S) -> S {
    let unit = |v: &[S; 5]| v.map(|x| x / v[3]);
    let product = inner(&unit(a), &unit(b));
    if (product.abs() > S::MIN_POSITIVE && (factor * product).is_finite())
        || !a.iter().chain(b).all(|x| x.is_finite())
    {
        return factor * product;
    }

    // Keep room for three squares and the factor of two, without scaling
    // tiny offsets out of a sum whose large terms can cancel exactly.
    let margin = S::lit(4.0) * S::MIN_POSITIVE.sqrt();
    let scaled = |v: &[S; 5]| {
        let [x, y, z, w, i] = *v;
        // The last component can be much larger than the Euclidean ones.
        // Its exponent sets the smallest divisor that keeps i / scale finite.
        let radial = power_of_two_near(i.abs()) * S::MIN_POSITIVE * S::HALF;
        // Opposite radial products can cancel. Their geometric mean is
        // √|wₐ iₐ| √|wᵦ iᵦ|, so bound each factor separately.
        let geometric = w.abs().sqrt() * (i.abs().sqrt() * margin);
        let largest = Vector([x, y, z, w]).max_abs() * margin;
        let scale =
            power_of_two_near(Vector([largest, S::MIN_POSITIVE, radial, geometric]).max_abs());
        v.map(|c| c / scale)
    };
    let a = scaled(a);
    let [x, y, z, w, i] = scaled(b);
    let numerator = factor * compensated_dot(Vector(a), Vector([x, y, z, -i, -w]));
    // Dividing by a large weight first can lose a tiny numerator. A product
    // of two tiny weights can itself underflow, so divide separately there.
    let weights = a[3] * w;
    if weights.abs() >= S::MIN_POSITIVE { numerator / weights } else { numerator / a[3] / w }
}

impl<S: Scalar> Point<S> {
    /// The point `x + ½‖x‖² ei + e0` of weight 1.
    #[inline]
    pub fn new(x: Vec3<S>) -> Self {
        Self(vector(x, S::ONE, S::HALF * x.norm_squared()))
    }

    /// A null vector with nonzero, finite weight `−X · ei = X₀`, or `None`.
    ///
    /// `X² = 0` is checked to `√ε` relative to the size of the terms of `X · X`.
    /// Binary scaling keeps the test meaningful when individual squares
    /// would overflow or underflow. Accepted coefficients are unchanged.
    #[inline]
    pub fn try_from_array(a: [S; 5]) -> Option<Self> {
        let [_, _, _, w, radial] = a;
        if w == S::ZERO || !Vector(a).is_finite() {
            return None;
        }
        // A common binary scale keeps the squares finite and separates zero
        // from the smallest subnormal, even if both unscaled products vanish.
        let x = euclidean(&a);
        let inv = x.inverse_binary_scale();
        let squared = (x * inv).norm_squared();
        // Opposite exponents can make w * inv overflow even for a null point.
        // Delay one scaling until after multiplication in that case.
        let (small, large) = if w.abs() < radial.abs() { (w, radial) } else { (radial, w) };
        let scaled_large = large * inv;
        let product = if scaled_large.is_finite() {
            (small * inv) * scaled_large
        } else {
            (small * inv) * large * inv
        };
        let scale = squared + S::TWO * product.abs();
        let null = (squared - product - product).abs() <= S::EPSILON.sqrt() * scale;
        (scale.is_finite() && null).then_some(Self(a))
    }

    /// `[e1, e2, e3, e0, ei]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 5] {
        self.0
    }

    /// The weight `w = X₀`.
    #[inline(always)]
    pub const fn weight(&self) -> S {
        self.0[3]
    }

    /// The Euclidean position `x = (X₁, X₂, X₃) / w`.
    #[inline]
    pub fn position(&self) -> Vec3<S> {
        euclidean(&self.0).map(|x| x / self.weight())
    }

    /// The same point with weight 1.
    #[inline]
    pub fn normalized(&self) -> Self {
        Self(self.0.map(|x| x / self.weight()))
    }

    /// `‖x − y‖² = −2 X · Y / (w_X w_Y)`.
    #[inline]
    pub fn distance_squared(&self, other: &Self) -> S {
        // Subtract positions first so tiny weights and nearby points retain their distance.
        let delta = self.position() - other.position();
        if !delta.iter().any(|x| x.is_nan()) {
            return delta.norm_squared();
        }
        // A finite null vector can have an unrepresentable Cartesian coordinate
        // only at subnormal weights. Rescale them to integers so the minors
        // retain even a one-subnormal difference in another coordinate.
        let least = S::MIN_POSITIVE * S::EPSILON;
        let (u, v) = (self.weight() / least, other.weight() / least);
        let difference =
            |x, y| compensated_dot(Vector([x, y]), Vector([v, -u])) / (u * other.weight());
        euclidean(&self.0).zip_map(euclidean(&other.0), difference).norm_squared()
    }
}

impl<S: Scalar> Sphere<S> {
    /// The sphere of `center` and `radius`.
    #[inline]
    pub fn new(center: Vec3<S>, radius: S) -> Self {
        Self::from_center_radius_squared(center, radius * radius)
    }

    /// The sphere `c + ½(‖c‖² − r²) ei + e0`; `r² < 0` is an imaginary sphere.
    #[inline]
    pub fn from_center_radius_squared(center: Vec3<S>, radius_squared: S) -> Self {
        Self(vector(center, S::ONE, S::HALF * (center.norm_squared() - radius_squared)))
    }

    /// A grade-1 element with nonzero, finite weight `e0`, or `None` (weight 0 is a plane).
    #[inline]
    pub fn try_from_array(a: [S; 5]) -> Option<Self> {
        (a[3] != S::ZERO && Vector(a).is_finite()).then_some(Self(a))
    }

    /// `[e1, e2, e3, e0, ei]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 5] {
        self.0
    }

    /// The weight `w = σ₀`.
    #[inline(always)]
    pub const fn weight(&self) -> S {
        self.0[3]
    }

    /// The center `(σ₁, σ₂, σ₃) / w`.
    #[inline]
    pub fn center(&self) -> Vec3<S> {
        euclidean(&self.0).map(|x| x / self.weight())
    }

    /// `r² = σ · σ / w²`; negative for an imaginary sphere.
    #[inline]
    pub fn radius_squared(&self) -> S {
        weighted_inner(&self.0, &self.0, S::ONE)
    }

    /// The power of `point` with respect to the sphere, `‖x − c‖² − r² = −2 X · σ / (w_X w_σ)`:
    /// negative inside, zero on the sphere, positive outside.
    #[inline]
    pub fn power(&self, point: &Point<S>) -> S {
        weighted_inner(&point.0, &self.0, -S::TWO)
    }

    /// The sphere through four points, `!(p₁ ∧ p₂ ∧ p₃ ∧ p₄)`, or `None` if they are coplanar
    /// (the result is then a [`Plane`], see [`Plane::through`]).
    #[inline]
    pub fn through(p1: &Point<S>, p2: &Point<S>, p3: &Point<S>, p4: &Point<S>) -> Option<Self> {
        DualSphere::through(p1, p2, p3, p4).to_sphere()
    }
}

impl<S: Scalar> Plane<S> {
    /// The plane `normal · x + offset = 0`, as in [`crate::pga::Plane::from_normal`].
    #[inline]
    pub fn new(normal: Vec3<S>, offset: S) -> Self {
        Self(vector(normal, S::ZERO, -offset))
    }

    /// A finite grade-1 element with `e0 = 0`, or `None`. A zero normal is the plane at infinity.
    #[inline]
    pub fn try_from_array(a: [S; 5]) -> Option<Self> {
        (a[3] == S::ZERO && Vector(a).is_finite()).then_some(Self(a))
    }

    /// `[e1, e2, e3, e0, ei]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 5] {
        self.0
    }

    /// `(normal, offset)` with `normal · x + offset = 0`.
    #[inline]
    pub fn parts(&self) -> (Vec3<S>, S) {
        (euclidean(&self.0), -self.0[4])
    }

    /// The signed distance of `point` along the normal, `(n · x + d) / ‖n‖`.
    #[inline]
    pub fn signed_distance(&self, point: &Point<S>) -> S {
        let (normal, offset) = self.parts();
        (normal.dot(&point.position()) + offset) / normal.norm()
    }

    /// The angle between the two planes' normals in `[0, π]`: `cos θ ‖n₁‖‖n₂‖ = π₁ · π₂`.
    #[inline]
    pub fn angle(&self, other: &Self) -> S {
        let (n1, n2) = (euclidean(&self.0), euclidean(&other.0));
        n1.cross(&n2).norm().atan2(inner(&self.0, &other.0))
    }

    /// The plane through three points, `!(p₁ ∧ p₂ ∧ p₃ ∧ ei)`, or `None` if they are collinear.
    #[inline]
    pub fn through(p1: &Point<S>, p2: &Point<S>, p3: &Point<S>) -> Option<Self> {
        let a = kernel::dual_4(&kernel::wedge_3_1(&opns3(p1, p2, p3), &infinity()));
        // Rounding leaves `e0` at the noise level of the other components; clear it.
        (euclidean(&a).norm_squared() > S::ZERO).then(|| Self([a[0], a[1], a[2], S::ZERO, a[4]]))
    }
}

impl<S: Scalar> DualSphere<S> {
    /// The sphere (or plane) through four points, `p₁ ∧ p₂ ∧ p₃ ∧ p₄`.
    #[inline]
    pub fn through(p1: &Point<S>, p2: &Point<S>, p3: &Point<S>, p4: &Point<S>) -> Self {
        Self(kernel::wedge_3_1(&opns3(p1, p2, p3), &p4.0))
    }

    /// The IPNS sphere `self I⁻¹`, or `None` if it is a plane.
    #[inline]
    pub fn to_sphere(&self) -> Option<Sphere<S>> {
        Sphere::try_from_array(kernel::dual_4(&self.0))
    }

    /// The IPNS plane `self I⁻¹`, or `None` if it is a sphere.
    #[inline]
    pub fn to_plane(&self) -> Option<Plane<S>> {
        Plane::try_from_array(kernel::dual_4(&self.0))
    }

    /// A grade-4 element `[e0123, e123i, e230i, e310i, e120i]`.
    #[inline(always)]
    pub const fn from_array(a: [S; 5]) -> Self {
        Self(a)
    }

    /// `[e0123, e123i, e230i, e310i, e120i]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 5] {
        self.0
    }
}

impl<S: Scalar> Circle<S> {
    /// A grade-2 element in the storage order of [`Circle`].
    #[inline(always)]
    pub const fn from_array(a: [S; 10]) -> Self {
        Self(a)
    }

    /// `[e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 10] {
        self.0
    }

    /// The circle through three points, `!(p₁ ∧ p₂ ∧ p₃)`.
    #[inline]
    pub fn through(p1: &Point<S>, p2: &Point<S>, p3: &Point<S>) -> Self {
        Self(kernel::dual_3(&opns3(p1, p2, p3)))
    }
}

impl<S: Scalar> Line<S> {
    /// The line through `point` along `direction`.
    #[inline]
    pub fn through(point: Vec3<S>, direction: Vec3<S>) -> Self {
        Self::from(pga::Line::through(point, direction))
    }

    /// The line through two points, `!(p ∧ q ∧ ei)`.
    #[inline]
    pub fn through_points(p: &Point<S>, q: &Point<S>) -> Self {
        // Wedging with ei drops the radial terms, leaving the homogeneous PGA join.
        Self::from(pga::Point::from(*p) & pga::Point::from(*q))
    }

    /// The line with Plücker direction `[e23, e31, e12]` and moment `[e1i, e2i, e3i]`
    /// (`moment = point × direction`), as in [`crate::pga::Line`].
    #[inline]
    pub const fn from_plucker(direction: Vec3<S>, moment: Vec3<S>) -> Self {
        let plucker = Vector::<S, 6>::concat(direction, moment);
        Self(Vector::concat(plucker, Vector::<S, 4>::zeros()).0)
    }

    /// `(direction, moment)`.
    #[inline]
    pub const fn plucker(&self) -> (Vec3<S>, Vec3<S>) {
        let a = Vector(self.0);
        (a.segment(0), a.segment(3))
    }

    /// `[e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i]`; the last four are zero.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 10] {
        self.0
    }
}

impl<S: Scalar> PointPair<S> {
    /// A grade-3 element in the storage order of [`PointPair`].
    #[inline(always)]
    pub const fn from_array(a: [S; 10]) -> Self {
        Self(a)
    }

    /// `[e123, e23i, e31i, e12i, e023, e031, e012, e10i, e20i, e30i]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 10] {
        self.0
    }
}
