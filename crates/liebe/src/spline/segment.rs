//! One segment of a cumulative cubic B-spline and its derivatives (§5.2).

use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Manifold, Matrix, Scalar, Vector};

use crate::spline::basis::Basis;

/// The four control points `T₀ … T₃` a segment depends on, stored as `T₀` and
/// the relative increments `Ωⱼ = log(Tⱼ₋₁⁻¹ Tⱼ)`:
///
/// ```text
/// T(u) = T₀ · exp(B̃₁(u) Ω₁) · exp(B̃₂(u) Ω₂) · exp(B̃₃(u) Ω₃)
/// ```
///
/// [`CubicSpline`](crate::spline::CubicSpline) hands out segments over its cached
/// increments; a fitter builds them straight from the current control points.
#[derive(Clone, Copy, Debug)]
pub struct Segment<G: LieGroup<DOF>, const DOF: usize> {
    first: usize,
    base: G,
    omegas: [Vector<G::Scalar, DOF>; 3],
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

/// Body velocity and acceleration with their Jacobians under right perturbation.
///
/// Perturbing the control points as `Tₖ ↦ Tₖ·exp(δₖ)` moves `ξ_b` by
/// `Σₖ velocity[k] δ_{first+k}` to first order, and `ξ̇_b` likewise.
#[derive(Clone, Copy, Debug)]
pub struct MotionLinearization<G: LieGroup<DOF>, const DOF: usize> {
    /// The sample the Jacobians are taken at.
    pub sample: Sample<G, DOF>,
    /// Index of the first of the four control points the sample depends on.
    pub first: usize,
    /// `∂ξ_b/∂δ_{first+k}`.
    pub velocity: [Matrix<G::Scalar, DOF, DOF>; 4],
    /// `∂ξ̇_b/∂δ_{first+k}`.
    pub acceleration: [Matrix<G::Scalar, DOF, DOF>; 4],
}

type Jacobian<G, const DOF: usize> = Matrix<<G as Manifold>::Scalar, DOF, DOF>;

impl<G: LieGroup<DOF>, const DOF: usize> Segment<G, DOF> {
    /// The segment through four consecutive control points, numbered `0..4`.
    #[inline]
    pub fn from_points(points: [G; 4]) -> Self {
        let omega = |j: usize| points[j + 1].boxminus(&points[j]);
        Self { first: 0, base: points[0], omegas: [omega(0), omega(1), omega(2)] }
    }

    /// Segment `first` of a spline, from its cached increments.
    #[inline(always)]
    pub(crate) const fn from_increments(
        first: usize,
        base: G,
        omegas: [Vector<G::Scalar, DOF>; 3],
    ) -> Self {
        Self { first, base, omegas }
    }

    /// `T(u)`.
    #[inline]
    pub fn evaluate(&self, u: G::Scalar) -> G {
        let basis = Basis::at(u, G::Scalar::ONE);
        (0..3).fold(self.base, |pose, j| pose * G::exp(self.omegas[j] * basis.value[j]))
    }
}

impl<G: LieAlgebra<DOF>, const DOF: usize> Segment<G, DOF> {
    /// Pose, body velocity and body acceleration at `u`, for knot spacing `step`.
    ///
    /// With `Aⱼ = exp(B̃ⱼΩⱼ)`, `ηⱼ = B̃ⱼ'Ωⱼ` and `η̇ⱼ = B̃ⱼ''Ωⱼ`, starting from zero:
    ///
    /// ```text
    /// ξ⁽ʲ⁾ = Ad(Aⱼ⁻¹) ξ⁽ʲ⁻¹⁾ + ηⱼ
    /// ξ̇⁽ʲ⁾ = Ad(Aⱼ⁻¹) ξ̇⁽ʲ⁻¹⁾ + η̇ⱼ + ad(ξ⁽ʲ⁾) ηⱼ
    /// ```
    #[inline]
    pub fn sample(&self, u: G::Scalar, step: G::Scalar) -> Sample<G, DOF> {
        let basis = Basis::at(u, step);
        let mut sample =
            Sample { pose: self.base, velocity: Vector::zeros(), acceleration: Vector::zeros() };
        for j in 0..3 {
            let omega = self.omegas[j];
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

impl<G: LieJacobian<DOF>, const DOF: usize> Segment<G, DOF> {
    /// `T(u)` and its Jacobians with respect to the four control points.
    ///
    /// With suffix transports `Pⱼ = Ad((Aⱼ₊₁⋯A₃)⁻¹)` and `Dⱼ = B̃ⱼ Pⱼ J_r(B̃ⱼΩⱼ)`,
    /// `∂T/∂Ωⱼ = Dⱼ` and `∂T/∂T₀ = P₀`; the chain rule through the increments then gives
    ///
    /// ```text
    /// ∂T/∂δ₀ = P₀ − D₁J_l⁻¹(Ω₁)
    /// ∂T/∂δⱼ = DⱼJ_r⁻¹(Ωⱼ) − Dⱼ₊₁J_l⁻¹(Ωⱼ₊₁)    (j = 1, 2)
    /// ∂T/∂δ₃ = D₃J_r⁻¹(Ω₃)
    /// ```
    pub fn linearize(&self, u: G::Scalar) -> Linearization<G, DOF> {
        let basis = Basis::at(u, G::Scalar::ONE);
        let scaled: [_; 3] = core::array::from_fn(|j| self.omegas[j] * basis.value[j]);
        let a = scaled.map(G::exp);

        let mut transports = [Matrix::identity(); 4];
        for j in (0..3).rev() {
            transports[j] = transports[j + 1] * a[j].inverse().adjoint();
        }
        let by_omega: [_; 3] = core::array::from_fn(|j| {
            transports[j + 1] * G::right_jacobian(scaled[j]) * basis.value[j]
        });

        let mut jacobians = self.onto_points(by_omega);
        jacobians[0] += transports[0];
        let pose = a.iter().fold(self.base, |pose, &a| pose * a);
        Linearization { pose, first: self.first, jacobians }
    }

    /// Spreads Jacobians with respect to `Ω₁, Ω₂, Ω₃` onto the four control points:
    /// `Ωⱼ` moves by `J_r⁻¹(Ωⱼ)δⱼ` under its head and by `−J_l⁻¹(Ωⱼ)δⱼ₋₁` under its tail.
    #[inline]
    fn onto_points(&self, by_omega: [Jacobian<G, DOF>; 3]) -> [Jacobian<G, DOF>; 4] {
        let mut by_point = [Matrix::zeros(); 4];
        for j in 0..3 {
            by_point[j] -= by_omega[j] * G::left_jacobian_inv(self.omegas[j]);
            by_point[j + 1] += by_omega[j] * G::right_jacobian_inv(self.omegas[j]);
        }
        by_point
    }
}

impl<G: LieAlgebra<DOF> + LieJacobian<DOF>, const DOF: usize> Segment<G, DOF> {
    /// Body velocity and acceleration at `u` with their control-point Jacobians.
    ///
    /// Differentiating the recursion of [`sample`](Self::sample): since
    /// `exp(−b(Ω + dΩ)) ≈ exp(−bΩ) exp(−b J_l(bΩ) dΩ)` and `ad_x y = −ad_y x`,
    /// moving `Ωⱼ` changes a transported term by
    ///
    /// ```text
    /// d[Ad(Aⱼ⁻¹) x] = B̃ⱼ Ad(Aⱼ⁻¹) ad(x) J_l(B̃ⱼΩⱼ) dΩⱼ
    /// ```
    ///
    /// and the bracket by `d[ad(ξ⁽ʲ⁾) ηⱼ] = ad(ξ⁽ʲ⁾) dηⱼ − ad(ηⱼ) dξ⁽ʲ⁾`.
    pub fn linearize_motion(&self, u: G::Scalar, step: G::Scalar) -> MotionLinearization<G, DOF> {
        let basis = Basis::at(u, step);
        let identity = Matrix::<G::Scalar, DOF, DOF>::identity();
        let mut sample =
            Sample { pose: self.base, velocity: Vector::zeros(), acceleration: Vector::zeros() };
        // ∂ξ⁽ʲ⁾/∂Ωₘ and ∂ξ̇⁽ʲ⁾/∂Ωₘ for m = 1..3, updated as j runs.
        let mut velocity = [Matrix::zeros(); 3];
        let mut acceleration = [Matrix::zeros(); 3];

        for j in 0..3 {
            let (omega, b) = (self.omegas[j], basis.value[j]);
            let a = G::exp(omega * b);
            let (eta, eta_dot) = (omega * basis.rate[j], omega * basis.curvature[j]);
            let transport = a.inverse().adjoint();
            let transport_moves = |x| transport * G::ad(x) * G::left_jacobian(omega * b) * b;

            let (moved_velocity, moved_acceleration) =
                (transport_moves(sample.velocity), transport_moves(sample.acceleration));
            for m in 0..3 {
                velocity[m] = transport * velocity[m];
                acceleration[m] = transport * acceleration[m];
            }
            velocity[j] += moved_velocity + identity * basis.rate[j];
            acceleration[j] += moved_acceleration + identity * basis.curvature[j];

            sample.velocity = transport * sample.velocity + eta;
            let bracket = G::ad(sample.velocity);
            let bracket_by_velocity = -G::ad(eta);
            for m in 0..3 {
                acceleration[m] += bracket_by_velocity * velocity[m];
            }
            acceleration[j] += bracket * basis.rate[j];

            sample.acceleration = transport * sample.acceleration + eta_dot + bracket * eta;
            sample.pose = sample.pose * a;
        }

        MotionLinearization {
            sample,
            first: self.first,
            velocity: self.onto_points(velocity),
            acceleration: self.onto_points(acceleration),
        }
    }
}
