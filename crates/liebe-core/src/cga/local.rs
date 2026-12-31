//! Localization: conformal embeddings relative to a reference point.

use super::{Circle, Line, Plane, Point, Sphere};
use crate::Scalar;
use crate::linalg::Vec3;

/// Embeds Euclidean data relative to a reference point `origin`, and maps results back.
///
/// The embedding `x + ½‖x‖² ei + e0` stores `½‖x‖²`, so with `‖x‖ ~ L` every product carries an
/// absolute error of order `ε L²` that the final division by a weight does not remove.
/// Shifting the inputs by `−origin` *before* embedding (one rounding per coordinate) keeps `L`
/// at the size of the configuration; results are shifted back afterwards.
///
/// Measured in `tests/cga.rs` on three unit-sized spheres meeting in a known point pair:
///
/// | `‖x‖` | global coordinates | `Local` |
/// | ---: | ---: | ---: |
/// | 1 | 1.4e-15 | 1.1e-16 |
/// | 10³ | 2.2e-7 | 1.1e-13 |
/// | 10⁶ | pair lost (rounded to imaginary) | 1.2e-10 (an ulp of the coordinates) |
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Local<S: Scalar> {
    origin: Vec3<S>,
}

impl<S: Scalar> Local<S> {
    /// Coordinates relative to `origin`.
    #[inline]
    pub const fn new(origin: Vec3<S>) -> Self {
        Self { origin }
    }

    /// The reference point.
    #[inline(always)]
    pub const fn origin(&self) -> Vec3<S> {
        self.origin
    }

    /// The point `x`, embedded at `x − origin`.
    #[inline]
    pub fn point(&self, x: Vec3<S>) -> Point<S> {
        Point::new(x - self.origin)
    }

    /// The sphere of `center` and `radius`.
    #[inline]
    pub fn sphere(&self, center: Vec3<S>, radius: S) -> Sphere<S> {
        Sphere::new(center - self.origin, radius)
    }

    /// The plane `normal · x + offset = 0`, i.e. `normal · (x − o) + (offset + normal · o) = 0`.
    #[inline]
    pub fn plane(&self, normal: Vec3<S>, offset: S) -> Plane<S> {
        Plane::new(normal, offset + normal.dot(&self.origin))
    }

    /// The line through `point` along `direction`.
    #[inline]
    pub fn line(&self, point: Vec3<S>, direction: Vec3<S>) -> Line<S> {
        Line::through(point - self.origin, direction)
    }

    /// The global position of a local point.
    #[inline]
    pub fn position(&self, point: &Point<S>) -> Vec3<S> {
        point.position() + self.origin
    }

    /// The global center of a local sphere.
    #[inline]
    pub fn center(&self, sphere: &Sphere<S>) -> Vec3<S> {
        sphere.center() + self.origin
    }

    /// The global center of a local circle.
    #[inline]
    pub fn circle_center(&self, circle: &Circle<S>) -> Option<Vec3<S>> {
        circle.center().map(|c| self.position(&c))
    }
}
