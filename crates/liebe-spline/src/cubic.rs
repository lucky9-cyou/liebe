//! Uniform cumulative cubic B-splines on Lie groups (§5.1–5.2).

use alloc::vec::Vec;

use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Matrix, Scalar, Vector};

use crate::basis::Basis;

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
/// clamp `t` to the domain.
///
/// **Branches.** `Ω` is the principal logarithm, so consecutive control points
/// must be less than a half turn apart. The double cover of a quaternion or
/// motor needs no alignment: the logarithm already picks the short way round.
#[derive(Clone, Debug)]
pub struct CubicSpline<G: LieGroup<DOF>, const DOF: usize> {
    start: G::Scalar,
    step: G::Scalar,
    points: Vec<G>,
    increments: Vec<Vector<G::Scalar, DOF>>,
}

/// Pose, body velocity `ξ_b = (T⁻¹Ṫ)^∨` and body acceleration `ξ̇_b` at one instant.
#[derive(Clone, Copy, Debug)]
pub struct Sample<G: LieGroup<DOF>, const DOF: usize> {
    /// `T(t)`.
    pub pose: G,
    /// `ξ_b(t)`.
    pub velocity: Vector<G::Scalar, DOF>,
    /// `ξ̇_b(t)`.
    pub acceleration: Vector<G::Scalar, DOF>,
}

/// The pose at one instant with its Jacobians under right perturbation.
///
/// Perturbing the control points as `Tₖ ↦ Tₖ·exp(δₖ)` moves the pose to
/// `T·exp(Σₖ jacobians[k] δ_{first+k})` to first order.
#[derive(Clone, Copy, Debug)]
pub struct Linearization<G: LieGroup<DOF>, const DOF: usize> {
    /// `T(t)`.
    pub pose: G,
    /// Index of the first of the four control points `T(t)` depends on.
    pub first: usize,
    /// `∂T/∂δ_{first+k}` for `k = 0..4`.
    pub jacobians: [Matrix<G::Scalar, DOF, DOF>; 4],
}

/// The segment holding `t` and the parameter `u ∈ [0, 1]` inside it.
struct Knot<S> {
    segment: usize,
    u: S,
}

impl<G: LieGroup<DOF>, const DOF: usize> CubicSpline<G, DOF> {
    /// The spline through `points` with knots `start, start + step, …`.
    ///
    /// # Panics
    ///
    /// If there are fewer than four control points or `step` is not positive.
    pub fn new(start: G::Scalar, step: G::Scalar, points: Vec<G>) -> Self {
        assert!(points.len() >= 4, "a cubic spline needs at least four control points");
        assert!(step > G::Scalar::ZERO, "knot spacing must be positive");
        let increments = points.windows(2).map(|pair| pair[1].boxminus(&pair[0])).collect();
        Self { start, step, points, increments }
    }

    /// The first instant of the domain.
    #[inline]
    pub const fn start(&self) -> G::Scalar {
        self.start
    }

    /// The last instant of the domain, `start + (n − 3)·step`.
    #[inline]
    pub fn end(&self) -> G::Scalar {
        self.start + self.step * G::Scalar::lit(self.segments() as f64)
    }

    /// The knot spacing `Δt`.
    #[inline]
    pub const fn step(&self) -> G::Scalar {
        self.step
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

    /// `T(t)`.
    #[inline]
    pub fn evaluate(&self, t: G::Scalar) -> G {
        let Knot { segment, u } = self.locate(t);
        let basis = Basis::at(u, self.step);
        let omegas = self.omegas(segment);
        (0..3).fold(self.points[segment], |pose, j| pose * G::exp(omegas[j] * basis.value[j]))
    }

    /// Segment containing `t` (clamped to the domain).
    #[inline(always)]
    fn locate(&self, t: G::Scalar) -> Knot<G::Scalar> {
        debug_assert!(
            t >= self.start && t <= self.end(),
            "t = {t:?} outside [{:?}, {:?}]",
            self.start,
            self.end()
        );
        let s = ((t - self.start) / self.step).max(G::Scalar::ZERO);
        // The saturating cast floors non-negative values; `min` keeps `t = end` in the last segment.
        let segment = (s.to_f64() as usize).min(self.segments() - 1);
        let u = (s - G::Scalar::lit(segment as f64)).min(G::Scalar::ONE);
        Knot { segment, u }
    }

    /// The increments `Ω₁, Ω₂, Ω₃` of `segment`.
    #[inline(always)]
    fn omegas(&self, segment: usize) -> [Vector<G::Scalar, DOF>; 3] {
        [self.increments[segment], self.increments[segment + 1], self.increments[segment + 2]]
    }

    #[inline(always)]
    const fn segments(&self) -> usize {
        self.points.len() - 3
    }
}

impl<G: LieAlgebra<DOF>, const DOF: usize> CubicSpline<G, DOF> {
    /// Pose, body velocity and body acceleration at `t`.
    ///
    /// With `Aⱼ = exp(B̃ⱼΩⱼ)`, `ηⱼ = B̃ⱼ'Ωⱼ` and `η̇ⱼ = B̃ⱼ''Ωⱼ`, starting from zero:
    ///
    /// ```text
    /// ξ⁽ʲ⁾ = Ad(Aⱼ⁻¹) ξ⁽ʲ⁻¹⁾ + ηⱼ
    /// ξ̇⁽ʲ⁾ = Ad(Aⱼ⁻¹) ξ̇⁽ʲ⁻¹⁾ + η̇ⱼ + ad(ξ⁽ʲ⁾) ηⱼ
    /// ```
    #[inline]
    pub fn sample(&self, t: G::Scalar) -> Sample<G, DOF> {
        let Knot { segment, u } = self.locate(t);
        let basis = Basis::at(u, self.step);
        let omegas = self.omegas(segment);
        let mut sample = Sample {
            pose: self.points[segment],
            velocity: Vector::zeros(),
            acceleration: Vector::zeros(),
        };
        for j in 0..3 {
            let omega = omegas[j];
            let a = G::exp(omega * basis.value[j]);
            let (eta, eta_dot) = (omega * basis.rate[j], omega * basis.curvature[j]);
            let transport = a.inverse().adjoint();
            sample.velocity = transport * sample.velocity + eta;
            sample.acceleration =
                transport * sample.acceleration + eta_dot + G::ad(sample.velocity) * eta;
            sample.pose = sample.pose * a;
        }
        sample
    }
}

impl<G: LieJacobian<DOF>, const DOF: usize> CubicSpline<G, DOF> {
    /// `T(t)` and its Jacobians with respect to the four control points it depends on.
    ///
    /// With suffix transports `Pⱼ = Ad((Aⱼ₊₁⋯A₃)⁻¹)` and `Dⱼ = B̃ⱼ Pⱼ J_r(B̃ⱼΩⱼ)`, and
    /// since `Ωⱼ` moves by `J_r⁻¹(Ωⱼ)δ` under its head and by `−J_l⁻¹(Ωⱼ)δ` under its tail:
    ///
    /// ```text
    /// ∂T/∂δ₀ = P₀ − D₁J_l⁻¹(Ω₁)
    /// ∂T/∂δⱼ = DⱼJ_r⁻¹(Ωⱼ) − Dⱼ₊₁J_l⁻¹(Ωⱼ₊₁)    (j = 1, 2)
    /// ∂T/∂δ₃ = D₃J_r⁻¹(Ω₃)
    /// ```
    pub fn linearize(&self, t: G::Scalar) -> Linearization<G, DOF> {
        let Knot { segment, u } = self.locate(t);
        let basis = Basis::at(u, self.step);
        let omegas = self.omegas(segment);
        let scaled: [_; 3] = core::array::from_fn(|j| omegas[j] * basis.value[j]);
        let a = scaled.map(G::exp);

        let mut transports = [Matrix::identity(); 4];
        for j in (0..3).rev() {
            transports[j] = transports[j + 1] * a[j].inverse().adjoint();
        }

        let mut jacobians = [transports[0], Matrix::zeros(), Matrix::zeros(), Matrix::zeros()];
        for j in 0..3 {
            let d = transports[j + 1] * G::right_jacobian(scaled[j]) * basis.value[j];
            jacobians[j] -= d * G::left_jacobian_inv(omegas[j]);
            jacobians[j + 1] += d * G::right_jacobian_inv(omegas[j]);
        }

        let pose = a.iter().fold(self.points[segment], |pose, &a| pose * a);
        Linearization { pose, first: segment, jacobians }
    }
}
