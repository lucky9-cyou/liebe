//! Uniform cumulative cubic B-splines on Lie groups (§5.1–5.2).

use alloc::vec::Vec;

use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Vector};

use crate::spline::knots::{Knot, Knots};
use crate::spline::segment::{Linearization, MotionLinearization, Sample, Segment};

/// A `C²` trajectory `T(t)` on the Lie group `G`.
///
/// Segment `i` covers `t ∈ [t₀ + iΔt, t₀ + (i+1)Δt]` and depends on the four
/// control points `Tᵢ … Tᵢ₊₃`:
///
/// ```text
/// T(u) = Tᵢ · exp(B̃₁(u) Ω₁) · exp(B̃₂(u) Ω₂) · exp(B̃₃(u) Ω₃),   Ωⱼ = log(Tᵢ₊ⱼ₋₁⁻¹ Tᵢ₊ⱼ)
/// ```
///
/// The increments `Ω` are cached, so evaluation costs three `exp` and no `log`.
///
/// **Domain.** `n` control points give `n − 3` segments on `[start, end]`.
/// Querying outside it is a logic error: debug builds panic, release builds
/// clamp `t` to the domain. The `try_*` methods return `None` instead; see the
/// [module docs](super).
///
/// **Branches.** `Ω` is the principal logarithm, so consecutive control points
/// must be less than a half turn apart. The double cover of a quaternion or
/// motor needs no alignment: the logarithm already picks the short way round.
#[derive(Clone, Debug)]
pub struct CubicSpline<G: LieGroup<DOF>, const DOF: usize> {
    knots: Knots<G::Scalar>,
    points: Vec<G>,
    increments: Vec<Vector<G::Scalar, DOF>>,
}

impl<G: LieGroup<DOF>, const DOF: usize> CubicSpline<G, DOF> {
    /// The spline through `points` with knots `start, start + step, …`.
    ///
    /// # Panics
    ///
    /// If there are fewer than four control points or `step` is not positive.
    pub fn new(start: G::Scalar, step: G::Scalar, points: Vec<G>) -> Self {
        Self::on(Knots::new(start, step, points.len()), points)
    }

    /// The spline on `knots` through `points`.
    ///
    /// # Panics
    ///
    /// If `points.len()` differs from `knots.count()`.
    pub fn on(knots: Knots<G::Scalar>, points: Vec<G>) -> Self {
        assert_eq!(points.len(), knots.count(), "one control point per knot");
        let increments = points.windows(2).map(|pair| pair[1].boxminus(&pair[0])).collect();
        Self { knots, points, increments }
    }

    /// The knot vector.
    #[inline]
    pub const fn knots(&self) -> Knots<G::Scalar> {
        self.knots
    }

    /// The first instant of the domain.
    #[inline]
    pub const fn start(&self) -> G::Scalar {
        self.knots.start()
    }

    /// The last instant of the domain, `start + (n − 3)·step`.
    #[inline]
    pub fn end(&self) -> G::Scalar {
        self.knots.end()
    }

    /// The knot spacing `Δt`.
    #[inline]
    pub const fn step(&self) -> G::Scalar {
        self.knots.step()
    }

    /// The control points.
    #[inline]
    pub fn points(&self) -> &[G] {
        &self.points
    }

    /// Replaces control point `k`, refreshing the two increments it touches.
    pub fn set_point(&mut self, k: usize, point: G) {
        self.points[k] = point;
        if k > 0 {
            self.increments[k - 1] = point.boxminus(&self.points[k - 1]);
        }
        if let Some(next) = self.points.get(k + 1) {
            self.increments[k] = next.boxminus(&point);
        }
    }

    /// The segment holding `t` and the parameter inside it.
    #[inline]
    pub fn segment(&self, t: G::Scalar) -> (Segment<G, DOF>, G::Scalar) {
        let Knot { segment, u } = self.knots.locate(t);
        let omegas =
            [self.increments[segment], self.increments[segment + 1], self.increments[segment + 2]];
        (Segment::from_increments(segment, self.points[segment], omegas), u)
    }

    /// `T(t)`.
    #[inline]
    pub fn evaluate(&self, t: G::Scalar) -> G {
        let (segment, u) = self.segment(t);
        segment.evaluate(u)
    }

    /// `T(t)`, or `None` if `t` is outside the domain or NaN (see the [module docs](super)).
    #[inline]
    pub fn try_evaluate(&self, t: G::Scalar) -> Option<G> {
        self.knots.contains(t).then(|| self.evaluate(t))
    }
}

impl<G: LieAlgebra<DOF>, const DOF: usize> CubicSpline<G, DOF> {
    /// Pose, body velocity and body acceleration at `t`; see [`Segment::sample`].
    #[inline]
    pub fn sample(&self, t: G::Scalar) -> Sample<G, DOF> {
        let (segment, u) = self.segment(t);
        segment.sample(u, self.step())
    }

    /// [`sample`](Self::sample), or `None` if `t` is outside the domain or NaN.
    #[inline]
    pub fn try_sample(&self, t: G::Scalar) -> Option<Sample<G, DOF>> {
        self.knots.contains(t).then(|| self.sample(t))
    }
}

impl<G: LieJacobian<DOF>, const DOF: usize> CubicSpline<G, DOF> {
    /// `T(t)` and its control-point Jacobians; see [`Segment::linearize`].
    #[inline]
    pub fn linearize(&self, t: G::Scalar) -> Linearization<G, DOF> {
        let (segment, u) = self.segment(t);
        segment.linearize(u)
    }
}

impl<G: LieAlgebra<DOF> + LieJacobian<DOF>, const DOF: usize> CubicSpline<G, DOF> {
    /// Body velocity and acceleration at `t` with their control-point Jacobians;
    /// see [`Segment::linearize_motion`].
    #[inline]
    pub fn linearize_motion(&self, t: G::Scalar) -> MotionLinearization<G, DOF> {
        let (segment, u) = self.segment(t);
        segment.linearize_motion(u, self.step())
    }
}
