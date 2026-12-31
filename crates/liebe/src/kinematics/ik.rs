//! Damped least-squares inverse kinematics (design §6.2, audit P2-1).

use liebe_core::linalg::Cholesky;
use liebe_core::{LieGroup, Matrix, Scalar, Se3, Vector};

use crate::kinematics::chain::{Chain, Kinematics};

/// Settings for [`Chain::solve_ik`].
///
/// Damping is split by unit, `Λ = diag(λ_v² I₃, λ_ω² I₃)`, so changing metres to millimetres
/// only rescales `λ_v`.
///
/// The translation and step tolerances are relative to `max(1, ‖t*‖)` and `max(1, ‖q‖)`, so a
/// tolerance stays reachable at any length scale. The defaults are `1e-9`, raised to `16 ε` for
/// scalars whose precision cannot reach that (`f32`: about `1.9e-6`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkOptions<S: Scalar> {
    /// Translational damping `λ_v`, in the chain's length unit.
    pub translation_damping: S,
    /// Rotational damping `λ_ω`, in radians.
    pub rotation_damping: S,
    /// Convergence threshold on `‖t − t*‖ / max(1, ‖t*‖)`.
    pub translation_tolerance: S,
    /// Convergence threshold on the rotation angle between `R` and `R*`.
    pub rotation_tolerance: S,
    /// Convergence threshold on the joint step `‖Δq‖ / max(1, ‖q‖)`, which lets a secondary
    /// objective settle after the pose is reached.
    pub step_tolerance: S,
    /// Largest joint step `‖Δq‖` per iteration; keeps far targets from overshooting.
    pub max_step: S,
    /// Iteration budget.
    pub max_iterations: usize,
}

impl<S: Scalar> Default for IkOptions<S> {
    fn default() -> Self {
        // `1e-9` for `f64`; a few ulp where the scalar cannot resolve that.
        let tolerance = S::lit(1e-9).max(S::EPSILON * S::lit(16.0));
        Self {
            translation_damping: S::lit(1e-3),
            rotation_damping: S::lit(1e-3),
            translation_tolerance: tolerance,
            rotation_tolerance: tolerance,
            step_tolerance: tolerance,
            max_step: S::HALF,
            max_iterations: 200,
        }
    }
}

/// Outcome of an IK solve.
///
/// The final errors and convergence flag describe the same iterate.
///
/// ```compile_fail,E0616
/// use liebe::kinematics::IkReport;
///
/// fn clear_error(report: &mut IkReport<f64>) {
///     report.translation_error = 0.0;
/// }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkReport<S: Scalar> {
    converged: bool,
    iterations: usize,
    translation_error: S,
    rotation_error: S,
    manipulability: S,
}

impl<S: Scalar> IkReport<S> {
    /// Whether the pose tolerances were met and the joint step settled.
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Iterations performed, including rejected steps.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Final translation error `‖t − t*‖` in the chain's length unit.
    pub const fn translation_error(&self) -> S {
        self.translation_error
    }

    /// Final angle between `R` and `R*` in radians.
    pub const fn rotation_error(&self) -> S {
        self.rotation_error
    }

    /// [Yoshikawa manipulability](Kinematics::manipulability) at the final configuration.
    pub const fn manipulability(&self) -> S {
        self.manipulability
    }
}

impl<S: Scalar, const N: usize> Chain<S, N> {
    /// Moves `q` towards `T(q) = target` by damped least squares on the body twist error.
    ///
    /// The undamped Newton equation is `J_b Δq = e` for `e = log(T(q)⁻¹ T*)` because
    /// `e` changes by `−J_l⁻¹(e) J_b Δq` to first order and `J_l(e) e = e`.
    ///
    /// The damping is `D = μΛ + ½‖e‖² I` (Sugihara 2011). The error term suppresses motion
    /// in near-singular directions far from the target and vanishes quadratically as `e → 0`.
    /// Starting at `μ = 1`, a rejection multiplies `μ` by ten up to `1e12` and an accepted
    /// step divides it by ten down to one.
    /// The seed and every step are clamped to the joint limits. With zero damping,
    /// a singular task matrix is retried with a diagonal shift at rounding scale.
    pub fn solve_ik(
        &self,
        target: &Se3<S>,
        q: &mut Vector<S, N>,
        options: &IkOptions<S>,
    ) -> IkReport<S> {
        self.solve_ik_with(target, q, options, |_| Vector::zeros())
    }

    /// [`Chain::solve_ik`] with a secondary joint velocity `q̇₀ = secondary(q)`.
    ///
    /// The extra step `(I − J⁺J) q̇₀` uses the same damped inverse `J⁺ = Jᵀ (J Jᵀ + D)⁻¹`
    /// as the primary task. With damping, some secondary motion can affect the pose.
    pub fn solve_ik_with(
        &self,
        target: &Se3<S>,
        q: &mut Vector<S, N>,
        options: &IkOptions<S>,
        mut secondary: impl FnMut(&Vector<S, N>) -> Vector<S, N>,
    ) -> IkReport<S> {
        *q = self.clamp(*q);
        let damping = unit_damping(options);
        // Twelve rejections take the default diagonal from 1e−6 to 1e6.
        // The same number of accepted steps can restore the original damping.
        let damping_growth = S::lit(10.0);
        let max_mu = S::lit(1e12);
        let mut mu = S::ONE;
        let mut current = Probe::new(self, q, target, options);
        if !damping.max_abs().is_finite() {
            return current.report(false, 0);
        }
        let mut iterations = 0;
        loop {
            let j = current.kinematics.body_jacobian();
            let q0 = secondary(q);
            let twist = j * q0;
            // Both right-hand sides vanish even at a singularity when the
            // pose is exact and the secondary motion is in the null space.
            let (task, null) = if current.error == Vector::zeros() && twist == Vector::zeros() {
                (Vector::zeros(), q0)
            } else {
                let jt = j.transpose();
                let error_damping = Matrix::identity() * (S::HALF * current.error.norm_squared());
                let Some(gram) =
                    task_factor::<S, N>(j * jt + damping * mu + error_damping, options)
                else {
                    return current.report(false, iterations);
                };
                (jt * gram.solve(current.error), q0 - jt * gram.solve(twist))
            };
            let step = task + null;

            // A NaN limit must not turn a clipped step into an unrestricted one.
            let length = step.scaled_norm();
            if !length.is_finite() || options.max_step.is_nan() {
                return current.report(false, iterations);
            }

            let converged =
                current.reached && length <= absolute_tolerance(q, options.step_tolerance);
            if converged || iterations == options.max_iterations {
                return current.report(converged, iterations);
            }
            iterations += 1;

            let shrink = if length > options.max_step { options.max_step / length } else { S::ONE };
            let candidate_q = self.clamp(*q + step * shrink);
            let candidate = Probe::new(self, &candidate_q, target, options);
            // Allow for the task motion from the damped secondary step.
            // Compare lengths because both squared errors can round to zero.
            let reference = Vector::<S, 12>::concat(current.error, (j * null) * shrink);
            if candidate.reached || candidate.error.scaled_norm() < reference.scaled_norm() {
                *q = candidate_q;
                current = candidate;
                mu = (mu / damping_growth).max(S::ONE);
            } else {
                mu = (mu * damping_growth).min(max_mu);
            }
        }
    }
}

/// One evaluated configuration: kinematics, twist error and pose errors.
struct Probe<S: Scalar, const N: usize> {
    kinematics: Kinematics<S, N>,
    error: Vector<S, 6>,
    translation_error: S,
    rotation_error: S,
    reached: bool,
}

impl<S: Scalar, const N: usize> Probe<S, N> {
    fn new(chain: &Chain<S, N>, q: &Vector<S, N>, target: &Se3<S>, options: &IkOptions<S>) -> Self {
        let kinematics = chain.kinematics(q);
        let pose = kinematics.pose();
        let error = (pose.inverse() * *target).log();
        let translation = target.translation();
        let translation_error = (pose.translation() - translation).scaled_norm();
        let rotation_error = (pose.rotation().inverse() * target.rotation()).angle();
        let reached = translation_error
            <= absolute_tolerance(&translation, options.translation_tolerance)
            && rotation_error <= options.rotation_tolerance;
        Self { kinematics, error, translation_error, rotation_error, reached }
    }

    fn report(&self, converged: bool, iterations: usize) -> IkReport<S> {
        IkReport {
            converged,
            iterations,
            translation_error: self.translation_error,
            rotation_error: self.rotation_error,
            manipulability: self.kinematics.manipulability(),
        }
    }
}

/// `τ max(1, ‖x‖₂)` for a relative tolerance `τ`.
#[inline]
fn absolute_tolerance<S: Scalar, const N: usize>(x: &Vector<S, N>, tolerance: S) -> S {
    let scale = Vector([x.scaled_norm(), S::ONE]).max_abs();
    if scale.is_finite() {
        return tolerance * scale;
    }
    // The length can overflow even when every component is finite.
    // Apply τ before restoring the length, including when τ is zero.
    let largest = x.max_abs();
    (tolerance * largest) * x.map(|component| component / largest).norm()
}

/// Factor `J Jᵀ + μΛ + ½‖e‖² I`, allowing for a rank-deficient task when
/// the error-dependent shift is smaller than the rounding of the Gram matrix.
fn task_factor<S: Scalar, const N: usize>(
    mut gram: Matrix<S, 6, 6>,
    options: &IkOptions<S>,
) -> Option<Cholesky<S, 6>> {
    let factor = Cholesky::try_new(gram);
    let undamped = options.translation_damping == S::ZERO || options.rotation_damping == S::ZERO;
    if !undamped || factor.is_some() || !gram.max_abs().is_finite() {
        return factor;
    }
    // Two roundings per product and sum in the N-term dots and the 6-row
    // factorization. Scale each row in its own units. A zero row of J has
    // no effect after multiplication by Jᵀ, so its pivot can be one.
    let shift = S::TWO * S::lit((N + 6) as f64) * S::EPSILON;
    for i in 0..6 {
        let diagonal = gram[i][i];
        gram[i][i] = if diagonal == S::ZERO { S::ONE } else { diagonal + shift * diagonal };
    }
    Cholesky::try_new(gram)
}

/// `Λ = diag(λ_v² I₃, λ_ω² I₃)`.
fn unit_damping<S: Scalar>(options: &IkOptions<S>) -> Matrix<S, 6, 6> {
    let (v, w) = (options.translation_damping.squared(), options.rotation_damping.squared());
    Matrix::diagonal(&Vector([v, v, v, w, w, w]))
}
