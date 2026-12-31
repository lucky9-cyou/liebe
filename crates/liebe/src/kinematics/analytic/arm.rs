//! Whole-arm closed-form IK for 6R and 7R arms.
//!
//! The 6R solvers work on `G = T* M⁻¹ = e₁ ⋯ e₆` (with `eᵢ = exp(Sᵢ qᵢ)`) and peel joints off
//! with subproblems, using two invariances:
//! - a point on an axis is fixed by that joint's motion;
//! - motions about parallel axes `k` never change the height `k·x` of a point, nor the
//!   direction `k`.
//!
//! Construction checks the [`Chain`] geometry once and selects the subproblems.
//! All solution branches use fixed-capacity storage.

mod offset;
mod parallel;
mod spherical;
mod srs;

use core::fmt;

use liebe_core::{Scalar, Vec3, Vector};
pub use offset::SevenOffset;
pub use parallel::ThreeParallel;
pub use spherical::SphericalWrist;
pub use srs::SevenSrs;

use super::subproblem::{rotate, rotate_into_plane, rotate_onto, roundoff, tolerance, wrap};
use super::{Fit, Solutions};
use crate::kinematics::{Chain, Screw};

/// Why a chain does not have the structure a closed-form solver needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructureError {
    /// Joint `i` (0-based) is not revolute.
    NotRevolute(usize),
    /// Axes `i` and `j` should be parallel.
    NotParallel(usize, usize),
    /// Axes `i` and `j` should intersect.
    NotIntersecting(usize, usize),
    /// Axes `i` and `j` are parallel where forbidden or lie on the same line.
    Parallel(usize, usize),
    /// The elbow cannot vary the reach between the shoulder and the wrist.
    DegenerateElbow,
}

impl fmt::Display for StructureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRevolute(i) => write!(f, "joint {i} is not revolute"),
            Self::NotParallel(i, j) => write!(f, "axes {i} and {j} must be parallel"),
            Self::NotIntersecting(i, j) => write!(f, "axes {i} and {j} must intersect"),
            Self::Parallel(i, j) => write!(f, "axes {i} and {j} are parallel or coincident"),
            Self::DegenerateElbow => f.write_str("the elbow cannot change the reach"),
        }
    }
}

impl core::error::Error for StructureError {}

/// A revolute axis: unit direction `k` through the point `o` closest to the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Axis<S: Scalar> {
    k: Vec3<S>,
    o: Vec3<S>,
}

impl<S: Scalar> Axis<S> {
    fn of(screw: &Screw<S>, index: usize) -> Result<Self, StructureError> {
        let omega = screw.omega();
        let n = omega.norm();
        // Each joint coordinate must be a physical angle in radians. A raw twist
        // with a nonunit axis would give a different joint angle in the forward sweep.
        require(
            (n - S::ONE).abs() <= tolerance::<S>() && screw.pitch().abs() <= tolerance::<S>(),
            StructureError::NotRevolute(index),
        )?;
        let o = omega.cross(&screw.v()) * (S::ONE / n.squared());
        require(o.is_finite(), StructureError::NotRevolute(index))?;
        Ok(Self { k: omega * (S::ONE / n), o })
    }

    /// The point `o + R(k, θ)(x − o)`: `x` moved by this joint.
    #[inline(always)]
    fn turn(&self, theta: S, x: Vec3<S>) -> Vec3<S> {
        self.o + rotate(self.k, theta, x - self.o)
    }

    /// `sin θ` of the angle between the two axes; every structural test classifies by it.
    fn sine_to(&self, other: &Self) -> S {
        self.k.cross(&other.k).norm()
    }

    /// Parallel to within the relative `√ε` used for exactness throughout the solver.
    fn parallel(&self, other: &Self) -> bool {
        self.sine_to(other) <= tolerance::<S>()
    }

    /// The crossing point if the axes meet above [`crossing_tolerance`].
    ///
    /// For unit directions, `|L₁ ∧ L₂| = distance · sin θ`. Scale the distance tolerance
    /// by the same sine so that shallow angles cannot hide a gap between skew axes.
    fn meet(&self, other: &Self) -> Option<Vec3<S>> {
        let sine = self.sine_to(other);
        if sine <= crossing_tolerance::<S>() {
            return None;
        }
        let line = |a: &Self| liebe_core::Line::through(a.o, a.k);
        let wedge = (line(self) ^ line(other)).abs();
        let scale = S::ONE + Vector([self.o.norm(), other.o.norm()]).max_abs();
        (scale.is_finite() && wedge <= tolerance::<S>() * scale * sine).then(|| {
            let across = self.k.cross(&other.k);
            let s = (other.o - self.o).cross(&other.k).dot(&across) / across.norm_squared();
            self.o + self.k * s
        })
    }

    fn passes_through(&self, point: Vec3<S>) -> bool {
        let offset = point - self.o;
        let scale = S::ONE + point.norm();
        (offset - self.k * self.k.dot(&offset)).norm() <= tolerance::<S>() * scale
    }
}

/// The smallest `sin θ` at which two axes' crossing point is trusted: `ε^{1/4}`.
///
/// The point is `o₁ + s k₁` with `s ∝ 1/sin²θ`, so a direction error of `ε` moves it by about
/// `ε/sin²θ`; at `sin θ = ε^{1/4}` that is `√ε`, the solver's exactness tolerance. Axes between
/// `√ε` and `ε^{1/4}` apart (up to about 1° in `f32`, `1e-4` rad in `f64`) are therefore neither
/// parallel nor reliably crossing, and the solvers reject such near-degenerate arms with a
/// [`StructureError`] error instead of returning inaccurate joint angles.
#[inline(always)]
fn crossing_tolerance<S: Scalar>() -> S {
    tolerance::<S>().sqrt()
}

fn axes<S: Scalar>(chain: &Chain<S, 6>) -> Result<[Axis<S>; 6], StructureError> {
    let s = chain.screws();
    let axes = [
        Axis::of(&s[0], 0)?,
        Axis::of(&s[1], 1)?,
        Axis::of(&s[2], 2)?,
        Axis::of(&s[3], 3)?,
        Axis::of(&s[4], 4)?,
        Axis::of(&s[5], 5)?,
    ];
    // Consecutive turns on one line leave only their signed sum observable.
    for (i, pair) in axes.windows(2).enumerate() {
        require(
            !pair[0].parallel(&pair[1]) || !pair[0].passes_through(pair[1].o),
            StructureError::Parallel(i, i + 1),
        )?;
    }
    Ok(axes)
}

const fn require(condition: bool, error: StructureError) -> Result<(), StructureError> {
    if condition { Ok(()) } else { Err(error) }
}

/// A unit vector perpendicular to the unit vector `k`.
///
/// Crossing with `e₁` when `|k₁| < ½` (else `e₂`) keeps `‖k × e‖ ≥ ½`, so the normalization
/// never divides by a small number.
fn perpendicular<S: Scalar>(k: Vec3<S>) -> Vec3<S> {
    let e = if k[0].abs() < S::HALF {
        Vec3::new(S::ONE, S::ZERO, S::ZERO)
    } else {
        Vec3::new(S::ZERO, S::ONE, S::ZERO)
    };
    k.cross(&e).normalized()
}

/// Keeps the exact branches if any exist, else the least-squares ones.
struct Branches<S: Scalar> {
    exact: Solutions<Vector<S, 6>, 8>,
    closest: Solutions<Vector<S, 6>, 8>,
}

impl<S: Scalar> Branches<S> {
    const fn new() -> Self {
        Self { exact: Solutions::new(Fit::Exact), closest: Solutions::new(Fit::LeastSquares) }
    }

    const fn push(&mut self, q: Vector<S, 6>, fit: Fit) {
        match fit {
            Fit::Exact => self.exact.push(q),
            Fit::LeastSquares => self.closest.push(q),
        }
    }

    const fn finish(self) -> Solutions<Vector<S, 6>, 8> {
        if self.exact.is_empty() { self.closest } else { self.exact }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis<S: Scalar>(theta: S) -> [Axis<S>; 2] {
        let (sin, cos) = theta.sin_cos();
        let o = Vec3::zeros();
        [
            Axis { k: Vec3::new(S::ZERO, S::ZERO, S::ONE), o },
            Axis { k: Vec3::new(sin, S::ZERO, cos), o },
        ]
    }

    /// The numerics review found `parallel` comparing `sin θ` and `meet` comparing `sin²θ` with
    /// the same `√ε`. Both now classify through `sine_to` with the two documented thresholds;
    /// this pins the three regimes in `f32` and `f64`.
    #[test]
    fn axes_classify_by_one_angle_with_documented_thresholds() {
        let [a, b] = axis(1e-9f64);
        assert!(a.parallel(&b) && a.meet(&b).is_none());
        let [a, b] = axis(1e-6f64);
        assert!(!a.parallel(&b) && a.meet(&b).is_none(), "gray zone");
        let [a, b] = axis(1e-3f64);
        assert!(!a.parallel(&b) && a.meet(&b).is_some_and(|p| p.norm() < 1e-12));

        let [a, b] = axis(1e-4f32);
        assert!(a.parallel(&b) && a.meet(&b).is_none());
        let [a, b] = axis(0.5f32.to_radians());
        assert!(!a.parallel(&b) && a.meet(&b).is_none(), "gray zone");
        let [a, b] = axis(5f32.to_radians());
        assert!(!a.parallel(&b) && a.meet(&b).is_some_and(|p| p.norm() < 1e-6));
    }
}
