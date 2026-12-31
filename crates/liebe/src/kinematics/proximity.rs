//! Distances between posed shapes, with their gradients, for obstacle-avoiding IK.
//!
//! Two pieces, so built-in shapes and external collision libraries share one path:
//!
//! - [`DistanceQuery`] answers "how far apart are these two shapes at these poses": a
//!   signed distance with world-frame witness points and normal, as a [`Contact`]. The
//!   built-in [`ShapePair`] of spheres and capsules implements it; so can an adapter around
//!   a collision library (`liebe_solve` ships one for `parry`, behind its `parry` feature).
//! - [`Contact::gradient`] differentiates the distance with respect to the two poses, so a
//!   query never has to supply derivatives.
//!
//! # Gradient
//!
//! For convex shapes the closest points may slide over the surfaces, but to first order
//! only the rigid motion of each witness point counts (the envelope theorem). Under the
//! right perturbation `T ⊞ ξ = T exp(ξ)`, `ξ = [v; ω]`, a body point `p = T y` moves with
//! velocity `v(p) = R v − R [y]× ω`, so with `n` the unit normal from `a` to `b`:
//!
//! ```text
//! ∂d/∂ξ_a = −v_a(p_a)ᵀ n,    ∂d/∂ξ_b = v_b(p_b)ᵀ n.
//! ```
//!
//! The distance is only C⁰ where the closest pair switches features (an endpoint against an
//! interior, parallel segments whose closest pair is not unique, a vertex against a face) and
//! where the shapes touch; the gradient there is one of the one-sided derivatives.
//!
//! # Built-in shapes
//!
//! [`Sphere`] and [`Capsule`] are a *core* (a point or a segment) swept by a radius, so their
//! signed distance is `‖c_a − c_b‖ − r_a − r_b` over the closest core points. It is exact
//! while the cores are apart; once the cores themselves touch, the true depth is larger and
//! `d` reports `−(r_a + r_b)`. General convex shapes, meshes and broad phase belong to a
//! collision library such as `parry`; plug it in through [`DistanceQuery`].
//!
//! ```
//! use liebe::kinematics::proximity::{Capsule, DistanceQuery, ShapePair, Sphere};
//! use liebe::{Se3, So3, Vec3, assert_close};
//!
//! let forearm = Capsule::new(Vec3::zeros(), Vec3::new(0.0, 0.0, 0.4), 0.05_f64);
//! let ball = Sphere::new(Vec3::zeros(), 0.1);
//! let pair = ShapePair::new(forearm, ball);
//!
//! let here = Se3::new(So3::IDENTITY, Vec3::zeros());
//! let there = Se3::new(So3::IDENTITY, Vec3::new(0.5, 0.0, 0.2));
//! let contact = pair.query(&here, &there, 1.0).unwrap();
//!
//! // Unit-scale projection, normalization and subtraction of the two radii.
//! let tolerance = 16.0 * f64::EPSILON;
//! assert_close!(contact.distance(), 0.35, tolerance); // 0.5 − 0.05 − 0.1
//! assert_close!((contact.normal() - Vec3::new(1.0, 0.0, 0.0)).norm(), 0.0, tolerance);
//! assert!(pair.query(&here, &there, 0.3).is_none()); // farther than max_distance
//!
//! // Moving the ball along +x increases the distance at unit rate.
//! let [_, d_ball] = contact.gradient(&here, &there);
//! assert_close!(d_ball[0], 1.0, tolerance);
//! ```

use core::ops::Mul;

use liebe_core::{LieGroup, Scalar, Se3, Vec3, Vector};

use super::task;

/// A signed distance between two posed shapes, in the world frame.
///
/// The gradient requires a unit normal.
///
/// ```compile_fail,E0616
/// use liebe::{Vec3, kinematics::proximity::Contact};
///
/// fn scale_normal(contact: &mut Contact<f64>) {
///     contact.normal = Vec3::unit(0) * 2.0;
/// }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact<S: Scalar> {
    distance: S,
    point_a: Vec3<S>,
    point_b: Vec3<S>,
    normal: Vec3<S>,
}

/// The signed distance between two shapes attached to two bodies.
///
/// Implement it for anything that can measure the pair — the built-in [`ShapePair`], or an
/// adapter around a collision library. Only the distance and its witnesses are needed;
/// [`Contact::gradient`] supplies the derivatives.
pub trait DistanceQuery<S: Scalar> {
    /// The contact between the first shape at `pose_a` and the second at `pose_b`, or `None`
    /// if they are farther apart than `max_distance`.
    ///
    /// Use [`Contact::try_new`] for external witnesses. Return `Some(Contact::nan())` for
    /// an invalid measurement or NaN limit so that the solver detects the failure.
    fn query(&self, pose_a: &Se3<S>, pose_b: &Se3<S>, max_distance: S) -> Option<Contact<S>>;
}

impl<S: Scalar> Contact<S> {
    /// A finite signed distance and two world-frame witnesses with a unit normal.
    ///
    /// The caller supplies the orientation from shape `a` to shape `b` and the
    /// corresponding witnesses `p_b − p_a = d n`. Returns `None` for non-finite
    /// inputs or a normal that fails [`Vec3::is_unit`].
    pub fn try_new(
        distance: S,
        point_a: Vec3<S>,
        point_b: Vec3<S>,
        normal: Vec3<S>,
    ) -> Option<Self> {
        (distance.is_finite() && point_a.is_finite() && point_b.is_finite() && normal.is_unit())
            .then_some(Self { distance, point_a, point_b, normal })
    }

    /// A failed distance query with NaN in every component, including the gradient.
    pub fn nan() -> Self {
        let distance = S::lit(f64::NAN);
        let nan = Vec3::new(distance, distance, distance);
        Self { distance, point_a: nan, point_b: nan, normal: nan }
    }

    /// Signed distance, positive when apart and negative when penetrating.
    pub const fn distance(&self) -> S {
        self.distance
    }

    /// World-frame witness point on the first shape.
    pub const fn point_a(&self) -> Vec3<S> {
        self.point_a
    }

    /// World-frame witness point on the second shape.
    pub const fn point_b(&self) -> Vec3<S> {
        self.point_b
    }

    /// Unit normal from the first shape towards the second, or NaNs for a failed query.
    pub const fn normal(&self) -> Vec3<S> {
        self.normal
    }

    /// `[∂d/∂ξ_a, ∂d/∂ξ_b]` for right-perturbation twists `[v; ω]` of the two poses:
    /// `−v_a(p_a)ᵀ n` and `v_b(p_b)ᵀ n` (see the [module docs](self)).
    pub fn gradient(&self, pose_a: &Se3<S>, pose_b: &Se3<S>) -> [Vector<S, 6>; 2] {
        let along = |pose: &Se3<S>, point: Vec3<S>| {
            task::point_jacobian(pose, pose.inverse() * point).transpose() * self.normal
        };
        [-along(pose_a, self.point_a), along(pose_b, self.point_b)]
    }
}

/// A ball: a center and a radius, in its body's frame.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere<S: Scalar> {
    center: Vec3<S>,
    radius: S,
}

/// A segment swept by a radius, in its body's frame.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule<S: Scalar> {
    ends: [Vec3<S>; 2],
    radius: S,
}

/// Either built-in shape.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape<S: Scalar> {
    /// A ball.
    Sphere(Sphere<S>),
    /// A capsule.
    Capsule(Capsule<S>),
}

/// Two built-in shapes, the first attached to body `a` and the second to body `b`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapePair<S: Scalar> {
    a: Shape<S>,
    b: Shape<S>,
}

impl<S: Scalar> Sphere<S> {
    /// A ball of `radius ≥ 0` around `center`.
    ///
    /// # Panics
    /// In debug builds, if `radius` is negative or not finite; use [`try_new`](Self::try_new)
    /// for untrusted input.
    pub fn new(center: Vec3<S>, radius: S) -> Self {
        debug_assert!(valid_radius(radius), "sphere radius must be finite and ≥ 0");
        Self { center, radius }
    }

    /// A ball, or `None` if `radius` is negative or not finite.
    pub fn try_new(center: Vec3<S>, radius: S) -> Option<Self> {
        valid_radius(radius).then_some(Self { center, radius })
    }

    /// The center, in the body frame.
    pub const fn center(&self) -> Vec3<S> {
        self.center
    }

    /// The radius.
    pub const fn radius(&self) -> S {
        self.radius
    }
}

impl<S: Scalar> Capsule<S> {
    /// The segment `a → b` swept by `radius ≥ 0`; `a = b` is a ball.
    ///
    /// # Panics
    /// In debug builds, if `radius` is negative or not finite; use [`try_new`](Self::try_new)
    /// for untrusted input.
    pub fn new(a: Vec3<S>, b: Vec3<S>, radius: S) -> Self {
        debug_assert!(valid_radius(radius), "capsule radius must be finite and ≥ 0");
        Self { ends: [a, b], radius }
    }

    /// A capsule, or `None` if `radius` is negative or not finite.
    pub fn try_new(a: Vec3<S>, b: Vec3<S>, radius: S) -> Option<Self> {
        valid_radius(radius).then_some(Self { ends: [a, b], radius })
    }

    /// The segment's endpoints, in the body frame.
    pub const fn ends(&self) -> [Vec3<S>; 2] {
        self.ends
    }

    /// The radius.
    pub const fn radius(&self) -> S {
        self.radius
    }
}

impl<S: Scalar> Shape<S> {
    /// The core segment (the center twice for a sphere) and the radius.
    const fn core(&self) -> ([Vec3<S>; 2], S) {
        match self {
            Self::Sphere(s) => ([s.center, s.center], s.radius),
            Self::Capsule(c) => (c.ends, c.radius),
        }
    }
}

impl<S: Scalar> From<Sphere<S>> for Shape<S> {
    fn from(sphere: Sphere<S>) -> Self {
        Self::Sphere(sphere)
    }
}

impl<S: Scalar> From<Capsule<S>> for Shape<S> {
    fn from(capsule: Capsule<S>) -> Self {
        Self::Capsule(capsule)
    }
}

impl<S: Scalar> ShapePair<S> {
    /// Shape `a` on the first body and shape `b` on the second.
    pub fn new(a: impl Into<Shape<S>>, b: impl Into<Shape<S>>) -> Self {
        Self { a: a.into(), b: b.into() }
    }

    /// The contact at the given poses, however far apart the shapes are.
    pub fn contact(&self, pose_a: &Se3<S>, pose_b: &Se3<S>) -> Contact<S> {
        let (core_a, radius_a) = self.a.core();
        let (core_b, radius_b) = self.b.core();
        let (ta, tb) = (pose_a.translation(), pose_b.translation());
        // Remove large shared translations before adding the body offsets.
        // Sterbenz's lemma guarantees an exact subtraction on these components.
        let origin = ta.zip_map(tb, |x, y| {
            let common = if x.abs() <= y.abs() { x } else { y };
            if (x - y).abs() <= common.abs() { common } else { S::ZERO }
        });
        let a = core_a.map(|p| pose_a.rotation() * p + (ta - origin));
        let b = core_b.map(|p| pose_b.rotation() * p + (tb - origin));

        let [s, t] = closest_parameters(a, b);
        let (closest_a, closest_b) = (lerp(a, s), lerp(b, t));
        let gap = closest_b - closest_a;
        let scale = gap.max_abs();
        let (length, normal) = if scale == S::ZERO {
            (S::ZERO, (a[1] - a[0]).any_perpendicular())
        } else {
            // Normalize before restoring the scale. A subnormal length can round
            // away a component or have an infinite reciprocal.
            let direction = gap.map(|x| x / scale);
            let norm = direction.norm();
            (norm * scale, direction * (S::ONE / norm))
        };

        Contact::try_new(
            length - radius_a - radius_b,
            origin + closest_a + normal * radius_a,
            origin + closest_b - normal * radius_b,
            normal,
        )
        .unwrap_or_else(Contact::nan)
    }
}

impl<S: Scalar> DistanceQuery<S> for ShapePair<S> {
    fn query(&self, pose_a: &Se3<S>, pose_b: &Se3<S>, max_distance: S) -> Option<Contact<S>> {
        if max_distance.is_nan() {
            return Some(Contact::nan());
        }
        let contact = self.contact(pose_a, pose_b);
        (contact.distance() <= max_distance || contact.distance().is_nan()).then_some(contact)
    }
}

/// `g * sphere`: the same ball expressed in the frame `g` maps into.
impl<S: Scalar> Mul<Sphere<S>> for Se3<S> {
    type Output = Sphere<S>;

    fn mul(self, sphere: Sphere<S>) -> Sphere<S> {
        Sphere { center: self * sphere.center, ..sphere }
    }
}

/// `g * capsule`: the same capsule expressed in the frame `g` maps into.
impl<S: Scalar> Mul<Capsule<S>> for Se3<S> {
    type Output = Capsule<S>;

    fn mul(self, capsule: Capsule<S>) -> Capsule<S> {
        Capsule { ends: capsule.ends.map(|p| self * p), ..capsule }
    }
}

/// `g * shape`, for either shape.
impl<S: Scalar> Mul<Shape<S>> for Se3<S> {
    type Output = Shape<S>;

    fn mul(self, shape: Shape<S>) -> Shape<S> {
        match shape {
            Shape::Sphere(s) => Shape::Sphere(self * s),
            Shape::Capsule(c) => Shape::Capsule(self * c),
        }
    }
}

/// The parameters `[s, t] ∈ [0, 1]²` of the closest points of segments `a` and `b`
/// (Ericson, *Real-Time Collision Detection*, §5.1.9).
fn closest_parameters<S: Scalar>(a: [Vec3<S>; 2], b: [Vec3<S>; 2]) -> [S; 2] {
    let (da, db, r) = (a[1] - a[0], b[1] - b[0], b[0] - a[0]);
    if !da.is_finite() || !db.is_finite() || !r.is_finite() {
        return [S::lit(f64::NAN); 2];
    }
    match (da == Vec3::zeros(), db == Vec3::zeros()) {
        (true, true) => return [S::ZERO; 2],
        (true, false) => return [S::ZERO, unit(project(-r, db))],
        (false, true) => return [unit(project(r, da)), S::ZERO],
        (false, false) => {}
    }

    // Clamp on a, project onto b, then project back if b hits a bound.
    let s = unit(line_parameter(da, db, r));
    let t = project(lerp(a, s) - b[0], db);
    if t < S::ZERO {
        [unit(project(r, da)), S::ZERO]
    } else if t > S::ONE {
        [unit(project(b[1] - a[0], da)), S::ONE]
    } else {
        [s, t]
    }
}

/// `f(r / scale)` for a linear form `f`. A far point can overflow in units of a
/// short segment. In that case drop the orthogonal components before dividing.
fn scaled_projection<S: Scalar>(r: Vec3<S>, scale: S, f: impl Fn(Vec3<S>) -> S) -> S {
    let offset = r.map(|x| x / scale);
    if offset.is_finite() { f(offset) } else { f(r) / scale }
}

/// `r·d / (d·d)` in units of the largest component of the nonzero direction `d`.
fn project<S: Scalar>(r: Vec3<S>, d: Vec3<S>) -> S {
    let scale = d.max_abs();
    let u = d.map(|x| x / scale);
    scaled_projection(r, scale, |p| p.dot(&u)) / u.norm_squared()
}

/// `s = (r × b)·n / (n·n)`, `n = a × b`. The cross product retains shallow angles
/// that disappear in `(a·a)(b·b) − (a·b)²`. Parallel lines admit `s = 0`.
fn line_parameter<S: Scalar>(a: Vec3<S>, b: Vec3<S>, r: Vec3<S>) -> S {
    let n = a.cross(&b);
    let denominator = n.norm_squared();
    if denominator.is_finite() && denominator >= S::MIN_POSITIVE {
        let numerator = r.cross(&b).dot(&n);
        return if numerator.is_finite() { numerator / denominator } else { S::lit(f64::NAN) };
    }

    // Outside the range of the fourth-degree denominator, scale the two
    // directions independently. The scale of b cancels.
    let (sa, sb) = (a.max_abs(), b.max_abs());
    let (u, v) = (a.map(|x| x / sa), b.map(|x| x / sb));
    let n = u.cross(&v);
    let scale = n.max_abs();
    if scale == S::ZERO {
        return S::ZERO;
    }
    let normal = n.map(|x| x / scale);
    scaled_projection(r, sa, |p| p.cross(&v).dot(&normal)) / normal.norm_squared() / scale
}

/// Clamp a parameter to `[0, 1]`, propagating NaN.
fn unit<S: Scalar>(x: S) -> S {
    if x < S::ZERO {
        S::ZERO
    } else if x > S::ONE {
        S::ONE
    } else {
        x
    }
}

/// Interpolate from the nearer endpoint to retain both ends exactly.
#[inline]
fn lerp<S: Scalar>([p, q]: [Vec3<S>; 2], s: S) -> Vec3<S> {
    if s <= S::HALF { p + (q - p) * s } else { q + (p - q) * (S::ONE - s) }
}

fn valid_radius<S: Scalar>(radius: S) -> bool {
    radius.is_finite() && radius >= S::ZERO
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nan_endpoint_contaminates_both_segment_parameters() {
        let origin = Vec3::zeros();
        let invalid = Vec3::new(f64::NAN, 0.0, 0.0);
        let [s, t] = closest_parameters([invalid, origin], [origin, origin]);
        assert!(s.is_nan() && t.is_nan());
    }

    #[test]
    fn an_indeterminate_projection_is_not_clipped_to_an_endpoint() {
        // The denominator is finite but the fourth-degree numerator overflows.
        let a = [Vec3::zeros(), Vec3::new(1e76_f64, 0.0, 0.0)];
        let b = [Vec3::new(1e82, 0.0, 0.0), Vec3::new(1e82 + 1e76, 1e76, 0.0)];
        let [s, t] = closest_parameters(a, b);
        assert!(s.is_nan() && t.is_nan());
    }

    #[test]
    fn a_nan_point_propagates_to_the_segment_parameter() {
        let segment = [Vec3::zeros(), Vec3::unit(0)];
        let point = Vec3::new(0.0, f64::NAN, 0.0);
        assert!(closest_parameters(segment, [point; 2])[0].is_nan());
    }
}
