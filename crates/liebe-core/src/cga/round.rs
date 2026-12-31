//! Reading Euclidean data off rounds, inversion, and the PGA bridges for flats.
//!
//! For a round `K` in OPNS form: its center is the point `K ei K`, its squared radius is
//! `ρ² = −K² / (ei ⌋ K)²`, and a point pair `P` splits into the points `(P ± √(P²)) (ei ⌋ P)`.

use super::{Circle, Line, Plane, Point, PointPair, Sphere, euclidean, infinity, inner, kernel};
use crate::{Scalar, pga};

impl<S: Scalar> Circle<S> {
    /// The center, `K ei K` with `K = C I` the OPNS circle.
    #[inline]
    pub fn center(&self) -> Option<Point<S>> {
        let k = kernel::undual_2(&self.0);
        let center = kernel::even_trivector_1(&kernel::trivector_vector(&k, &infinity()), &k);
        Point::try_from_array(center)
    }

    /// `ρ² = −K² / (ei ⌋ K)²`; negative for an imaginary circle.
    #[inline]
    pub fn radius_squared(&self) -> S {
        let k = kernel::undual_2(&self.0);
        let direction = kernel::vector_trivector_2(&infinity(), &k);
        let [kk] = kernel::trivector_trivector_0(&k, &k);
        let [dd] = kernel::bivector_bivector_0(&direction, &direction);
        -kk / dd
    }
}

impl<S: Scalar> PointPair<S> {
    /// The two points `(P ∓ √(P²)) (ei ⌋ P)` of the OPNS pair `P = T I`, or `None` if the pair
    /// is imaginary (`P² < 0`) or a point lies at infinity.
    #[inline]
    pub fn points(&self) -> Option<[Point<S>; 2]> {
        let p = kernel::undual_3(&self.0);
        let [p2] = kernel::bivector_bivector_0(&p, &p);
        if p2 < S::ZERO {
            return None;
        }
        let root = p2.sqrt();
        let direction = kernel::vector_bivector_1(&infinity(), &p);
        let along = kernel::bivector_vector_1(&p, &direction);
        let point = |sign: S| {
            Point::try_from_array(core::array::from_fn(|k| along[k] + sign * root * direction[k]))
        };
        Some([point(-S::ONE)?, point(S::ONE)?])
    }
}

impl<S: Scalar> Sphere<S> {
    /// Inversion in the sphere, `x ↦ c + r² (x − c)/‖x − c‖²`: the odd sandwich `−σ X σ / σ²`.
    ///
    /// `None` for the center (it maps to infinity) and for spheres of radius zero.
    #[inline]
    pub fn invert(&self, point: &Point<S>) -> Option<Point<S>> {
        let image = kernel::even_vector_1(&kernel::vector_vector(&self.0, &point.0), &self.0);
        let scale = -S::ONE / inner(&self.0, &self.0);
        Point::try_from_array(image.map(|x| x * scale))
    }
}

/// Why a PGA point has no conformal embedding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointError {
    /// An ideal point (`w = 0`): a direction, not a point.
    Ideal,
    /// A coordinate or the weight is not finite.
    NonFinite,
}

impl core::fmt::Display for PointError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Ideal => "an ideal PGA point (w = 0) has no conformal embedding",
            Self::NonFinite => {
                "a PGA point with a non-finite coordinate has no conformal embedding"
            }
        })
    }
}

impl core::error::Error for PointError {}

/// The CGA point of a finite PGA point `(v, w)`: `v + ½‖v‖²/w ei + w e0`.
impl<S: Scalar> TryFrom<pga::Point<S>> for Point<S> {
    type Error = PointError;

    /// Embeds a homogeneous PGA point and preserves its weight.
    ///
    /// # Errors
    ///
    /// Returns [`PointError::NonFinite`] if any input component is non-finite,
    /// or [`PointError::Ideal`] for a finite input of weight zero.
    #[inline]
    fn try_from(point: pga::Point<S>) -> Result<Self, PointError> {
        let (v, w) = point.parts();
        if !(w.is_finite() && v.iter().all(|x| x.is_finite())) {
            return Err(PointError::NonFinite);
        }
        if w == S::ZERO {
            return Err(PointError::Ideal);
        }
        Ok(Self([v[0], v[1], v[2], w, S::HALF * v.norm_squared() / w]))
    }
}

/// The homogeneous PGA point `(X₁, X₂, X₃, X₀)`: same position and weight. Every `cga::Point`
/// has a nonzero weight, so the result is never an ideal point.
impl<S: Scalar> From<Point<S>> for pga::Point<S> {
    #[inline]
    fn from(point: Point<S>) -> Self {
        Self::from_parts(euclidean(&point.0), point.weight())
    }
}

/// The plane `n·x + d = 0` as `n − d ei`. PGA's ideal plane `d e0` maps to `−d ei`, the plane at
/// infinity.
impl<S: Scalar> From<pga::Plane<S>> for Plane<S> {
    #[inline]
    fn from(plane: pga::Plane<S>) -> Self {
        let (normal, offset) = plane.parts();
        Self::new(normal, offset)
    }
}

impl<S: Scalar> From<Plane<S>> for pga::Plane<S> {
    #[inline]
    fn from(plane: Plane<S>) -> Self {
        let (normal, offset) = plane.parts();
        Self::from_parts(normal, offset)
    }
}

/// The same Plücker coordinates: the IPNS line `π₁ ∧ π₂` equals PGA's meet of the planes.
impl<S: Scalar> From<pga::Line<S>> for Line<S> {
    #[inline]
    fn from(line: pga::Line<S>) -> Self {
        Self::from_plucker(line.direction(), line.moment())
    }
}

impl<S: Scalar> From<Line<S>> for pga::Line<S> {
    #[inline]
    fn from(line: Line<S>) -> Self {
        let (direction, moment) = line.plucker();
        Self::new_unchecked(direction, moment)
    }
}
