//! Whole-arm closed-form IK for 6R and 7R arms.
//!
//! The 6R solvers work on `G = T* M⁻¹ = e₁ ⋯ e₆` (with `eᵢ = exp(Sᵢ qᵢ)`) and peel joints off
//! with subproblems, using two invariances:
//! - a point on an axis is fixed by that joint's motion;
//! - motions about parallel axes `k` never change the height `k·x` of a point, nor the
//!   direction `k`.
//!
//! The structure is checked once, when the solver is built from a [`Chain`]; `solve` then
//! runs without branches on the chain and without allocation.

mod srs;

use core::fmt;

use liebe_core::{LieGroup, Scalar, Se3, So3, Vec3, Vector};
pub use srs::SevenSrs;

use super::subproblem::{
    rotate, rotate_both_onto, rotate_into_plane, rotate_onto, rotate_to_distance, tolerance, wrap,
};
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
    /// Axes `i` and `j` must not be parallel.
    Parallel(usize, usize),
    /// The elbow axis contains a spherical joint centre, so reach cannot determine its angle.
    DegenerateElbow,
}

impl fmt::Display for StructureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRevolute(i) => write!(f, "joint {i} is not revolute"),
            Self::NotParallel(i, j) => write!(f, "axes {i} and {j} must be parallel"),
            Self::NotIntersecting(i, j) => write!(f, "axes {i} and {j} must intersect"),
            Self::Parallel(i, j) => write!(f, "axes {i} and {j} must not be parallel"),
            Self::DegenerateElbow => {
                f.write_str("the elbow axis must avoid both spherical centres")
            }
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
        // `ω` is unit for revolute and helical screws and exactly zero for prismatic ones, so
        // the same relative `√ε` that decides exactness elsewhere separates them; a pitch
        // below it is rounding, not a helical joint.
        if n <= tolerance::<S>() || screw.pitch().abs() > tolerance::<S>() {
            return Err(StructureError::NotRevolute(index));
        }
        Ok(Self { k: omega * (S::ONE / n), o: omega.cross(&screw.v()) * (S::ONE / n.squared()) })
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

    /// The crossing point with `other`, if the two axes meet (PGA: `L₁ ∧ L₂ = 0`) at an angle
    /// wide enough for the point to be trusted (see [`crossing_tolerance`]).
    fn meet(&self, other: &Self) -> Option<Vec3<S>> {
        let across = self.k.cross(&other.k);
        let line = |a: &Self| liebe_core::Line::through(a.o, a.k);
        let coplanar = (line(self) ^ line(other)).abs();
        let scale = S::ONE + self.o.norm().max(other.o.norm());
        if self.sine_to(other) <= crossing_tolerance::<S>() || coplanar > tolerance::<S>() * scale {
            return None;
        }
        let s = (other.o - self.o).cross(&other.k).dot(&across) / across.norm_squared();
        Some(self.o + self.k * s)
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
    Ok([
        Axis::of(&s[0], 0)?,
        Axis::of(&s[1], 1)?,
        Axis::of(&s[2], 2)?,
        Axis::of(&s[3], 3)?,
        Axis::of(&s[4], 4)?,
        Axis::of(&s[5], 5)?,
    ])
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

    const fn push(&mut self, q: [S; 6], fit: Fit) {
        match fit {
            Fit::Exact => self.exact.push(Vector(q)),
            Fit::LeastSquares => self.closest.push(Vector(q)),
        }
    }

    const fn finish(self) -> Solutions<Vector<S, 6>, 8> {
        if self.exact.is_empty() { self.closest } else { self.exact }
    }
}

// ---- Two parallel axes and a spherical wrist ------------------------------------------------

/// Closed-form IK for 6R arms whose axes 2 ∥ 3 and whose axes 4, 5, 6 meet at a wrist centre
/// `c`: the PUMA, KUKA and ABB family, shoulder offsets allowed. Up to 8 solutions.
///
/// 1. The wrist joints fix `c`, so `e₁e₂e₃ c = G c = w`.
/// 2. `e₂e₃` keeps heights along `k₂`, so `k₂ᵀ e₁⁻¹ w = k₂ᵀ c` — SP4 for `q₁`.
/// 3. `e₂` keeps distances to its axis, so `‖e₃ c − o₂‖ = ‖e₁⁻¹ w − o₂‖` — SP3 for `q₃`,
///    then SP1 for `q₂`.
/// 4. The wrist rotation `R₄R₅R₆ = (R₁R₂R₃)ᵀ R_G`: SP2 on `k₆` gives `q₄, q₅`, SP1 gives `q₆`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphericalWrist<S: Scalar> {
    axes: [Axis<S>; 6],
    wrist: Vec3<S>,
    home_inverse: Se3<S>,
    /// A unit vector `⟂ k₆`, the probe for `q₆`.
    probe: Vec3<S>,
}

impl<S: Scalar> SphericalWrist<S> {
    /// The solver for `chain`.
    ///
    /// # Errors
    /// [`StructureError`] if a joint is non-revolute or the axes do not fit this family.
    pub fn new(chain: &Chain<S, 6>) -> Result<Self, StructureError> {
        let axes = axes(chain)?;
        require(axes[1].parallel(&axes[2]), StructureError::NotParallel(1, 2))?;
        require(!axes[0].parallel(&axes[1]), StructureError::Parallel(0, 1))?;
        require(!axes[3].parallel(&axes[4]), StructureError::Parallel(3, 4))?;
        let wrist = axes[3].meet(&axes[4]).ok_or(StructureError::NotIntersecting(3, 4))?;
        require(axes[5].passes_through(wrist), StructureError::NotIntersecting(4, 5))?;
        let probe = perpendicular(axes[5].k);
        Ok(Self { axes, wrist, home_inverse: chain.home().inverse(), probe })
    }

    /// Every joint vector `q` with `T(q) = target`, or the least-squares ones if the target is
    /// out of reach.
    pub fn solve(&self, target: &Se3<S>) -> Solutions<Vector<S, 6>, 8> {
        let [a1, a2, a3, a4, a5, a6] = self.axes;
        let g = *target * self.home_inverse;
        let rotation = g.rotation();
        let w = g * self.wrist;

        let mut branches = Branches::new();
        let shoulders = rotate_into_plane(a2.k, a1.k, w - a1.o, a2.k.dot(&(self.wrist - a1.o)));
        for minus_q1 in shoulders.iter() {
            let q1 = -minus_q1;
            let x = a1.turn(minus_q1, w);
            let elbows =
                rotate_to_distance(a3.k, self.wrist - a3.o, a2.o - a3.o, (x - a2.o).norm());
            for q3 in elbows.iter() {
                let (q2, fit2) = rotate_onto(a2.k, a3.turn(q3, self.wrist) - a2.o, x - a2.o);
                let arm = So3::from_axis_angle(a1.k, q1)
                    * So3::from_axis_angle(a2.k, q2)
                    * So3::from_axis_angle(a3.k, q3);
                let wrist = arm.inverse() * rotation;
                let tips = rotate_both_onto(a4.k, wrist * a6.k, a5.k, a6.k);
                for (minus_q4, q5) in tips.iter() {
                    let q4 = -minus_q4;
                    let reached = rotate(a5.k, -q5, rotate(a4.k, minus_q4, wrist * self.probe));
                    let (q6, fit6) = rotate_onto(a6.k, self.probe, reached);
                    let fit = shoulders.fit().and(elbows.fit()).and(fit2).and(tips.fit()).and(fit6);
                    branches.push([q1, q2, q3, q4, q5, q6], fit);
                }
            }
        }
        branches.finish()
    }
}

// ---- Three parallel axes (UR) ---------------------------------------------------------------

/// Closed-form IK for 6R arms whose axes 2 ∥ 3 ∥ 4 (`k`) and whose axes 5 and 6 meet at `c`:
/// the Universal Robots family. Up to 8 solutions.
///
/// 1. `e₅e₆` fix `c`, and `e₂e₃e₄` keeps heights along `k`, so `kᵀ e₁⁻¹ G c = kᵀ c` — SP4
///    for `q₁`.
/// 2. `R₂R₃R₄ = R(k, q₂+q₃+q₄)` keeps `k`, so `R₆ (R_Gᵀ R₁ k) = R₅ᵀ k` — SP2 for `q₅, q₆`.
/// 3. The remaining `H = e₁⁻¹ G e₆⁻¹ e₅⁻¹ = e₂e₃e₄` is planar: SP1 on its rotation gives
///    `q₂+q₃+q₄`, and the point `o₄` on axis 4 gives `q₃` (SP3) and `q₂` (SP1).
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeParallel<S: Scalar> {
    axes: [Axis<S>; 6],
    screws: [Screw<S>; 6],
    wrist: Vec3<S>,
    home_inverse: Se3<S>,
    /// A unit vector `⟂ k`, the probe for `q₂+q₃+q₄`.
    probe: Vec3<S>,
}

impl<S: Scalar> ThreeParallel<S> {
    /// The solver for `chain`.
    ///
    /// # Errors
    /// [`StructureError`] if a joint is non-revolute or the axes do not fit this family.
    pub fn new(chain: &Chain<S, 6>) -> Result<Self, StructureError> {
        let axes = axes(chain)?;
        require(axes[1].parallel(&axes[2]), StructureError::NotParallel(1, 2))?;
        require(axes[1].parallel(&axes[3]), StructureError::NotParallel(1, 3))?;
        require(!axes[0].parallel(&axes[1]), StructureError::Parallel(0, 1))?;
        require(!axes[4].parallel(&axes[1]), StructureError::Parallel(1, 4))?;
        let wrist = axes[4].meet(&axes[5]).ok_or(StructureError::NotIntersecting(4, 5))?;
        let probe = perpendicular(axes[1].k);
        Ok(Self {
            axes,
            screws: *chain.screws(),
            wrist,
            home_inverse: chain.home().inverse(),
            probe,
        })
    }

    /// Every joint vector `q` with `T(q) = target`, or the least-squares ones if the target is
    /// out of reach.
    pub fn solve(&self, target: &Se3<S>) -> Solutions<Vector<S, 6>, 8> {
        let [a1, a2, a3, a4, a5, a6] = self.axes;
        let k = a2.k;
        let g = *target * self.home_inverse;
        let rotation = g.rotation();
        let w = g * self.wrist;

        let mut branches = Branches::new();
        let shoulders = rotate_into_plane(k, a1.k, w - a1.o, k.dot(&(self.wrist - a1.o)));
        for minus_q1 in shoulders.iter() {
            let q1 = -minus_q1;
            let tilted = rotation.inverse() * rotate(a1.k, q1, k);
            let wrists = rotate_both_onto(a5.k, k, a6.k, tilted);
            for (minus_q5, q6) in wrists.iter() {
                let q5 = -minus_q5;
                let planar = self.screws[0].motion(minus_q1)
                    * g
                    * self.screws[5].motion(-q6)
                    * self.screws[4].motion(minus_q5);
                let (sum, fit_sum) = rotate_onto(k, self.probe, planar.rotation() * self.probe);
                let y = planar * a4.o;
                let elbows = rotate_to_distance(a3.k, a4.o - a3.o, a2.o - a3.o, (y - a2.o).norm());
                for q3 in elbows.iter() {
                    let (q2, fit2) = rotate_onto(k, a3.turn(q3, a4.o) - a2.o, y - a2.o);
                    let q4 = wrap(wrap(sum - q2) - q3);
                    let fit =
                        shoulders.fit().and(wrists.fit()).and(fit_sum).and(elbows.fit()).and(fit2);
                    branches.push([q1, q2, q3, q4, q5, q6], fit);
                }
            }
        }
        branches.finish()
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
