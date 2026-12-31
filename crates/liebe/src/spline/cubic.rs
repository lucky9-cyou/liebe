//! Uniform cumulative cubic B-splines on Lie groups (§5.1–5.2).

use alloc::vec::Vec;

use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Vector};

use crate::spline::segment::{Linearization, MotionLinearization, Sample, Segment};
use crate::spline::{ControlPoint, Knots};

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
///
/// ```
/// use liebe::{LieGroup, So3, Vec3, assert_close};
/// use liebe::spline::{Knots, So3Spline};
///
/// let knots = Knots::new(0.0, 0.1, 6);
/// let points = (0..knots.point_count())
///     .map(|k| So3::exp(Vec3::new(0.0, 0.0, 0.2 * k as f64)))
///     .collect();
/// let spin = So3Spline::new(knots, points);
/// assert_eq!(knots.segment_count(), 3);
/// // Three weighted rotation increments at a rate of 2 rad/s.
/// assert_close!(spin.sample(0.15).velocity()[2], 2.0, 16.0 * f64::EPSILON * 2.0);
/// ```
///
/// A typed trajectory preserves the frames of its control points.
///
/// ```
/// use liebe::frames::{frames, In, Transform};
/// use liebe::spline::{CubicSpline, Knots};
/// use liebe::{Se3, Vector};
///
/// frames!(World, Camera);
/// let home = Transform::<World, Camera>::new(Se3::IDENTITY);
/// let path = CubicSpline::new(Knots::new(0.0, 0.1, 4), vec![home; 4]);
/// let pose: Transform<World, Camera> = path.evaluate(0.05);
/// let velocity: In<Camera, Vector<f64, 6>> = path.sample(0.05).velocity();
/// assert_eq!(pose, home);
/// assert_eq!(*velocity.get(), Vector::zeros());
/// ```
///
/// ```compile_fail
/// # use liebe::frames::{frames, Transform};
/// # use liebe::spline::{CubicSpline, Knots};
/// # use liebe::Se3;
/// # frames!(World, Camera);
/// # let home = Transform::<World, Camera>::new(Se3::IDENTITY);
/// # let path = CubicSpline::new(Knots::new(0.0, 0.1, 4), vec![home; 4]);
/// let reversed: Transform<Camera, World> = path.evaluate(0.05);
/// ```
#[must_use]
#[derive(Clone, Debug)]
pub struct CubicSpline<G: LieGroup<DOF>, const DOF: usize, P: ControlPoint<G, DOF> = G> {
    knots: Knots<G::Scalar>,
    points: Vec<P>,
    increments: Vec<Vector<G::Scalar, DOF>>,
}

impl<G: LieGroup<DOF>, const DOF: usize, P: ControlPoint<G, DOF>> CubicSpline<G, DOF, P> {
    /// The spline on `knots` with control points `points`.
    ///
    /// # Panics
    ///
    /// If `points.len()` differs from `knots.point_count()`.
    pub fn new(knots: Knots<G::Scalar>, points: Vec<P>) -> Self {
        assert_eq!(points.len(), knots.point_count(), "one control point per knot");
        let increments =
            points.windows(2).map(|pair| pair[1].group().boxminus(&pair[0].group())).collect();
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
    pub fn points(&self) -> &[P] {
        &self.points
    }

    /// Replaces control point `k`, refreshing the two increments it touches.
    ///
    /// # Panics
    ///
    /// If `k` is outside the control-point array.
    pub fn set_point(&mut self, k: usize, point: P) {
        self.points[k] = point;
        if k > 0 {
            self.increments[k - 1] = point.group().boxminus(&self.points[k - 1].group());
        }
        if let Some(next) = self.points.get(k + 1) {
            self.increments[k] = next.group().boxminus(&point.group());
        }
    }

    /// The segment holding `t` and the parameter inside it.
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn segment(&self, t: G::Scalar) -> (Segment<G, DOF, P>, G::Scalar) {
        let time = self.knots.locate(t);
        let segment = time.segment();
        let omegas =
            [self.increments[segment], self.increments[segment + 1], self.increments[segment + 2]];
        (Segment::from_increments(segment, self.points[segment], omegas), time.u())
    }

    /// `T(t)`.
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn evaluate(&self, t: G::Scalar) -> P {
        let (segment, u) = self.segment(t);
        segment.evaluate(u)
    }

    /// `T(t)`, or `None` if `t` is outside the domain or NaN (see the [module docs](super)).
    #[inline]
    pub fn try_evaluate(&self, t: G::Scalar) -> Option<P> {
        self.knots.contains(t).then(|| self.evaluate(t))
    }
}

impl<G: LieAlgebra<DOF>, const DOF: usize, P: ControlPoint<G, DOF>> CubicSpline<G, DOF, P> {
    /// Pose, body velocity and body acceleration at `t`; see [`Segment::sample`].
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn sample(&self, t: G::Scalar) -> Sample<P, DOF> {
        let (segment, u) = self.segment(t);
        segment.sample(u, self.step())
    }

    /// [`sample`](Self::sample), or `None` if `t` is outside the domain or NaN.
    #[inline]
    pub fn try_sample(&self, t: G::Scalar) -> Option<Sample<P, DOF>> {
        self.knots.contains(t).then(|| self.sample(t))
    }
}

impl<G: LieJacobian<DOF>, const DOF: usize, P: ControlPoint<G, DOF>> CubicSpline<G, DOF, P> {
    /// `T(t)` and its control-point Jacobians; see [`Segment::linearize`].
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn linearize(&self, t: G::Scalar) -> Linearization<P, DOF> {
        let (segment, u) = self.segment(t);
        segment.linearize(u)
    }
}

impl<G: LieAlgebra<DOF> + LieJacobian<DOF>, const DOF: usize, P: ControlPoint<G, DOF>>
    CubicSpline<G, DOF, P>
{
    /// Body velocity and acceleration at `t` with their control-point Jacobians;
    /// see [`Segment::linearize_motion`].
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline]
    pub fn linearize_motion(&self, t: G::Scalar) -> MotionLinearization<P, DOF> {
        let (segment, u) = self.segment(t);
        segment.linearize_motion(u, self.step())
    }
}
