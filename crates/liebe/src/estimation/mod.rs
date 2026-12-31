//! Inertial navigation on `SE₂(3)` with absolute position fixes and leg kinematics.
//!
//! [Hartley et al. (2020)](https://arxiv.org/abs/1904.09251) use right-invariant errors for
//! inertial navigation. Here the IMU is bias-compensated. All steps use fixed-size
//! matrices without heap allocation.
//!
//! For a foot on a surveyed point, pass a [kinematic sample](FootContact) and its
//! world anchor to [`InEkf::update_contact`]. For an unknown foothold use
//! [`InEkf::touchdown`] to track it jointly with the navigation state in [`Stance`].
//!
//! The covariance describes `ξ = log(X X̂⁻¹) = [δv; δp; δθ]`. Thus `X = exp(ξ) X̂` and the
//! correction multiplies the estimate on the **left**. To convert a covariance of the
//! library's usual body-frame perturbation, use `P = Ad_X̂ P_body Ad_X̂ᵀ`.
//!
//! For two states driven by the same IMU, the noise-free error evolves exactly as
//! `δθ̇ = 0`, `δv̇ = g × δθ`, `δṗ = δv`. The transition depends only on gravity and time.
//! The IMU noise map and the absolute-position observation do depend on the estimate.
//!
//! All covariance inputs go through [`try_covariance`], which averages roundoff
//! between triangles before checking for positive semidefiniteness.
//! Position and foot observations require a numerically positive-definite
//! innovation covariance. Unresolved directions yield [`FilterError::SingularInnovation`].
//! For very small variances, products and factorizations use rescaled coordinates.
//! Entrywise rounding near zero can still change rank or definiteness when storing
//! a covariance. Use units that keep the variances in the normal range if possible.
//!
//! ```
//! use liebe::{Mat3, Matrix, Se23, Vec3};
//! use liebe::estimation::InEkf;
//!
//! let gravity = Vec3::new(0., 0., -9.81);
//! let mut filter = InEkf::new(Se23::IDENTITY, Matrix::identity() * 0.01, gravity);
//! let force_at_rest = -gravity;
//! filter.predict(force_at_rest, Vec3::zeros(), 0.01, Matrix::identity() * 1e-4)?;
//! assert_eq!(filter.state().velocity(), Vec3::zeros());
//! filter.update_position(Vec3::new(0.1, 0., 0.), Mat3::identity() * 0.001)?;
//! assert!(filter.state().position()[0] > 0.09);
//! # Ok::<(), liebe::estimation::FilterError>(())
//! ```

use core::fmt;

use crate::kinematics::dense::Cholesky;
use crate::series::{one_minus_cos_over_sq, se3_q, se3_q_derivatives};
use crate::{LieGroup, LieJacobian, Mat3, Matrix, Scalar, Se23, So3, Vec3, Vector};

mod contact;
mod covariance;
#[cfg(test)]
mod tests;

pub use contact::{FootContact, Stance};
use covariance::ScaledCovariance;

/// A failed initialization, IMU prediction or measurement update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterError {
    /// The sampling interval must be finite and strictly positive.
    InvalidTimeStep,
    /// A supplied covariance is asymmetric, non-finite or fails a semidefinite factorization.
    InvalidCovariance,
    /// The innovation covariance has no usable positive-definite Cholesky factor.
    /// A pivot must exceed `16 ε` times the largest absolute innovation entry
    /// and each observation's sum of individual variance contributions.
    SingularInnovation,
    /// A state, measurement or computed result has a non-finite component.
    NonFinite,
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidTimeStep => "IMU interval must be finite and positive",
            Self::InvalidCovariance => {
                "expected a finite symmetric positive semidefinite covariance"
            }
            Self::SingularInnovation => {
                "innovation covariance is not numerically positive definite"
            }
            Self::NonFinite => "non-finite navigation state, measurement or computation",
        })
    }
}

impl core::error::Error for FilterError {}

/// Checks a covariance and returns its symmetric part `(P + Pᵀ) / 2`.
///
/// Products such as `G Q Gᵀ` can round differently in the two triangles. For each pair
/// we allow `|Pᵢⱼ − Pⱼᵢ| ≤ 64 ε √Pᵢᵢ √Pⱼⱼ`. A zero variance requires zero covariance.
/// If a trusted change of frame suffers severe cancellation, average its result
/// with `p.zip_map(p.transpose(), f64::midpoint)` (or its `f32` counterpart) first.
///
/// # Errors
///
/// Returns [`FilterError::InvalidCovariance`] for non-finite entries, excessive skew
/// or failure of a diagonal-pivoted LDLᵀ check. Negative pivots are rejected even
/// if caused by rounding near a rank deficiency.
///
/// ```
/// use liebe::{Matrix, estimation::try_covariance};
///
/// let g = Matrix([[0.1_f64, 0.], [0.3, 1.]]);
/// let p = try_covariance(g * 0.01 * g.transpose())?;
/// assert_eq!(p, p.transpose());
/// # Ok::<(), liebe::estimation::FilterError>(())
/// ```
pub fn try_covariance<S: Scalar, const N: usize>(
    mut p: Matrix<S, N, N>,
) -> Result<Matrix<S, N, N>, FilterError> {
    if !p.max_abs().is_finite() || (0..N).any(|i| p[i][i] < S::ZERO) {
        return Err(FilterError::InvalidCovariance);
    }
    if p != p.transpose() {
        let sigma = Vector::<S, N>::from_fn(|i| p[i][i].sqrt());
        for i in 0..N {
            for j in 0..i {
                let skew = (p[i][j] - p[j][i]).abs();
                if covariance::excessive_skew(skew, sigma[i], sigma[j]) {
                    return Err(FilterError::InvalidCovariance);
                }
            }
        }
        p = symmetrize(p);
    }
    covariance_rank(covariance::equilibrate(p), S::ZERO)?;
    Ok(p)
}

/// A right-invariant extended Kalman filter with state `(R, v, p)` and known world gravity.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InEkf<S: Scalar> {
    state: Se23<S>,
    covariance: Matrix<S, 9, 9>,
    gravity: Vec3<S>,
}

impl<S: Scalar> InEkf<S> {
    /// Initializes from an extended pose and the covariance of `log(X X̂⁻¹)`.
    ///
    /// # Panics
    ///
    /// If [`try_new`](Self::try_new) rejects an input.
    pub fn new(state: Se23<S>, covariance: Matrix<S, 9, 9>, gravity: Vec3<S>) -> Self {
        Self::try_new(state, covariance, gravity).expect("invalid InEKF initialization")
    }

    /// Checks a prior with covariance in the world-frame order `[δv; δp; δθ]`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidCovariance`] for an invalid covariance or
    /// [`FilterError::NonFinite`] for non-finite gravity or state.
    pub fn try_new(
        state: Se23<S>,
        covariance: Matrix<S, 9, 9>,
        gravity: Vec3<S>,
    ) -> Result<Self, FilterError> {
        let covariance = try_covariance(covariance)?;
        if !gravity.is_finite() || !state.to_matrix().max_abs().is_finite() {
            return Err(FilterError::NonFinite);
        }
        Ok(Self { state, covariance, gravity })
    }

    /// Estimated body-to-world rotation, world velocity and world position.
    pub const fn state(&self) -> Se23<S> {
        self.state
    }

    /// `P = Cov(log(X X̂⁻¹))` in `[δv; δp; δθ]` order.
    pub const fn covariance(&self) -> Matrix<S, 9, 9> {
        self.covariance
    }

    /// Integrates `Ṙ = R[ω]×`, `v̇ = g + R f`, `ṗ = v` for one constant body IMU sample.
    ///
    /// `specific_force` is in m/s², `angular_velocity` in rad/s and `dt` in seconds.
    /// `noise` is the covariance of the **sample** `[f; ω]`, assumed independent between
    /// calls. For interval averages of white noise with spectral density `Q` use `Q / dt`.
    ///
    /// # Errors
    ///
    /// A nonpositive or non-finite interval, invalid noise covariance or non-finite result
    /// returns a [`FilterError`] and leaves the estimate unchanged.
    pub fn predict(
        &mut self,
        specific_force: Vec3<S>,
        angular_velocity: Vec3<S>,
        dt: S,
        noise: Matrix<S, 6, 6>,
    ) -> Result<(), FilterError> {
        let noise = imu_noise(dt, noise)?;
        let phi = transition(self.gravity, dt);
        let ImuStep { next, b, .. } =
            propagate(self.state, self.gravity, specific_force, angular_velocity, dt);
        let covariance = ScaledCovariance::sum(phi, self.covariance, b, noise).to_matrix();
        self.replace(next, covariance)
    }

    /// Conditions on an independent world-frame measurement `z = p + n` with `Cov(n) = noise`.
    ///
    /// # Errors
    ///
    /// An invalid covariance, a singular innovation or a non-finite measurement or result
    /// returns a [`FilterError`] and leaves the estimate unchanged.
    pub fn update_position(&mut self, z: Vec3<S>, noise: Mat3<S>) -> Result<(), FilterError> {
        let noise = try_covariance(noise)?;
        let p = self.state.position();
        self.correct(observation(p), z - p, noise)
    }

    fn correct(
        &mut self,
        h: Matrix<S, 3, 9>,
        residual: Vec3<S>,
        noise: Mat3<S>,
    ) -> Result<(), FilterError> {
        let (delta, posterior) = condition(self.covariance, h, residual, noise)?;
        // log(exp(δ + e) exp(−δ)) = J_l(δ) e + O(‖e‖²) at the corrected mean.
        let reset = Se23::left_jacobian(delta);
        self.replace(Se23::exp(delta) * self.state, posterior.reset(reset))
    }

    fn replace(&mut self, state: Se23<S>, covariance: Matrix<S, 9, 9>) -> Result<(), FilterError> {
        let state = state.normalized();
        if !state.to_matrix().max_abs().is_finite() || !covariance.max_abs().is_finite() {
            return Err(FilterError::NonFinite);
        }
        self.state = state;
        self.covariance = symmetrize(covariance);
        Ok(())
    }
}

fn imu_noise<S: Scalar>(dt: S, noise: Matrix<S, 6, 6>) -> Result<Matrix<S, 6, 6>, FilterError> {
    if !(dt.is_finite() && dt > S::ZERO) {
        return Err(FilterError::InvalidTimeStep);
    }
    try_covariance(noise)
}

/// `Φ = exp(A dt) = I + A dt + A² dt²/2` since `A³ = 0`.
fn transition<S: Scalar>(gravity: Vec3<S>, dt: S) -> Matrix<S, 9, 9> {
    let mut phi = Matrix::identity();
    phi.set_block(0, 6, &(gravity.skew() * dt));
    phi.set_block(3, 0, &(Mat3::identity() * dt));
    phi.set_block(3, 6, &(gravity.skew() * (S::HALF * dt.squared())));
    phi
}

/// `p(exp(ξ) X) ≈ p + δp − [p]× δθ`.
fn observation<S: Scalar>(position: Vec3<S>) -> Matrix<S, 3, 9> {
    let mut h = Matrix::zeros();
    h.set_block(0, 3, &Mat3::identity());
    h.set_block(0, 6, &-position.skew());
    h
}

/// `K = P Hᵀ (H P Hᵀ + N)⁻¹` and the Joseph covariance in the prior tangent space.
fn condition<S: Scalar, const D: usize>(
    p: Matrix<S, D, D>,
    h: Matrix<S, 3, D>,
    residual: Vec3<S>,
    noise: Mat3<S>,
) -> Result<(Vector<S, D>, ScaledCovariance<S, D>), FilterError> {
    if !residual.is_finite() {
        return Err(FilterError::NonFinite);
    }
    let k = gain(&p, h, noise)?;
    let a = Matrix::identity() - k * h;
    Ok((k * residual, ScaledCovariance::sum(a, p, k, noise)))
}

/// Solve `(H P Hᵀ + N) Kᵀ = H P` in observation units.
fn gain<S: Scalar, const D: usize>(
    p: &Matrix<S, D, D>,
    h: Matrix<S, 3, D>,
    noise: Mat3<S>,
) -> Result<Matrix<S, D, 3>, FilterError> {
    let (h, noise, scale) = covariance::observation_units(p, h, noise);
    let cross = *p * h.transpose();
    let innovation = h * cross + noise;
    // An infinite diagonal can yield a finite zero gain after triangular solves.
    if !innovation.max_abs().is_finite() {
        return Err(FilterError::NonFinite);
    }
    // A change of error frame can cancel the entire H P Hᵀ. Scale the rank
    // check by the contributions before cancellation as well as the result.
    let innovation = symmetrize(innovation);
    let floor = innovation_floor(p, &h, &noise, &innovation);
    if covariance_rank(innovation, floor) != Ok(3) {
        return Err(FilterError::SingularInnovation);
    }
    let innovation = Cholesky::new(innovation);
    // K(cH, c²N) = K(H, N) / c.
    let k = Matrix(cross.0.map(|row| innovation.solve(Vector(row)).0)) * scale;
    if !k.max_abs().is_finite() {
        return Err(FilterError::SingularInnovation);
    }
    Ok(k)
}

/// `Γⱼ(φ) = Σ [φ]×ⁿ/(n+j)!` integrates body vectors once (j = 1) or twice (j = 2).
///
/// The two matrices are `Γⱼ = I/j! + cⱼ K + cⱼ₊₁ K²` with `K = [φ]×`.
/// Each pair contains `Γⱼ` and `∂(Γⱼ f)/∂φ`.
fn integrals<S: Scalar>(phi: Vec3<S>, f: Vec3<S>) -> [(Mat3<S>, Mat3<S>); 2] {
    let theta = phi.norm();
    let k = phi.skew();
    let kf = k * f;
    let c1 = one_minus_cos_over_sq(theta);
    let (c2, c3, _) = se3_q(theta);
    let (d1, d2, d3) = se3_q_derivatives(theta);

    let integral = |a: S, b: S, c: S, db: S, dc: S| {
        let gamma = Mat3::identity() * a + k * b + k * k * c;
        let radial = (kf * db + (k * kf) * dc).outer(&phi);
        let derivative = radial - f.skew() * b - (kf.skew() + k * f.skew()) * c;
        (gamma, derivative)
    };
    [integral(S::ONE, c1, c2, d1, d2), integral(S::HALF, c2, c3, d2, d3)]
}

/// Preserve the local displacement and its ordinary derivative for foot odometry.
/// Recovering either from two large world quantities can lose the leg motion.
struct ImuStep<S: Scalar> {
    next: Se23<S>,
    b: Matrix<S, 9, 6>,
    displacement: Vec3<S>,
    displacement_jacobian: Matrix<S, 3, 6>,
}

/// `v⁺ = v + g dt + R Γ₁ f dt`, `p⁺ = p + v dt + (g/2 + R Γ₂ f) dt²`
/// and `B = ∂ log(X⁺(u + δu) X⁺(u)⁻¹) / ∂δu` at `δu = 0`.
fn propagate<S: Scalar>(
    state: Se23<S>,
    gravity: Vec3<S>,
    f: Vec3<S>,
    omega: Vec3<S>,
    dt: S,
) -> ImuStep<S> {
    let phi = omega * dt;
    let [(gamma1, d1), (gamma2, d2)] = integrals(phi, f);
    let r = state.rotation().adjoint();
    let velocity = state.velocity() + (gravity + r * gamma1 * f) * dt;
    let drift = state.velocity() * dt;
    let acceleration_displacement = (gravity * S::HALF + r * gamma2 * f) * dt.squared();
    let position = state.position() + drift + acceleration_displacement;
    let next = Se23::new(state.rotation() * So3::exp(phi), velocity, position);

    // A left perturbation has δv = dv + [v⁺]× δθ and likewise for position.
    let attitude = r * gamma1 * dt;
    let force_jacobian = r * gamma2 * dt.squared();
    let gyro_jacobian = r * d2 * (dt * dt.squared());
    let mut displacement_jacobian = Matrix::zeros();
    displacement_jacobian.set_block(0, 0, &force_jacobian);
    displacement_jacobian.set_block(0, 3, &gyro_jacobian);
    let mut b = Matrix::zeros();
    b.set_block(0, 0, &attitude);
    b.set_block(3, 0, &force_jacobian);
    b.set_block(6, 3, &attitude);
    b.set_block(0, 3, &(r * d1 * dt.squared() + velocity.skew() * attitude));
    b.set_block(3, 3, &(gyro_jacobian + position.skew() * attitude));
    ImuStep { next, b, displacement: drift + acceleration_displacement, displacement_jacobian }
}

/// Average roundoff in the two triangles of a computed covariance.
fn symmetrize<S: Scalar, const N: usize>(mut p: Matrix<S, N, N>) -> Matrix<S, N, N> {
    for i in 0..N {
        for j in 0..i {
            let (a, b) = (p[i][j], p[j][i]);
            // Halving first can erase subnormal terms. Split only if the sum overflows.
            let sum = a + b;
            let mean = if sum.is_finite() { sum * S::HALF } else { a * S::HALF + b * S::HALF };
            p[i][j] = mean;
            p[j][i] = mean;
        }
    }
    p
}

/// Roundoff budget for the pivots of `H P Hᵀ + N`.
fn innovation_floor<S: Scalar, const D: usize>(
    p: &Matrix<S, D, D>,
    h: &Matrix<S, 3, D>,
    noise: &Mat3<S>,
    innovation: &Mat3<S>,
) -> S {
    // Each row has at most three nonzeros. By Cauchy–Schwarz the absolute
    // sum in H P Hᵀ is at most three times the sum of diagonal contributions.
    // Budget 3 × 3 ε for both short dot products and 7 ε for addition and LDLᵀ.
    let tolerance = S::lit(16.) * S::EPSILON;
    let mut floor = tolerance * innovation.max_abs();
    for i in 0..3 {
        let mut bound = tolerance * noise[i][i].abs();
        for j in 0..D {
            // Squaring H first could overflow even for a finite contribution.
            bound += tolerance * (h[i][j] * p[j][j] * h[i][j]).abs();
        }
        if bound > floor {
            floor = bound;
        }
    }
    floor
}

/// Returns the number of pivots above `floor` in a diagonally pivoted LDLᵀ. Dividing
/// by the largest pivot before multiplying keeps all multipliers bounded by one
/// for a valid covariance and avoids taking two rounded square roots.
fn covariance_rank<S: Scalar, const N: usize>(
    mut p: Matrix<S, N, N>,
    floor: S,
) -> Result<usize, FilterError> {
    for k in 0..N {
        let largest = (k + 1..N).fold(k, |j, i| if p[i][i] > p[j][j] { i } else { j });
        if largest != k {
            p.swap(largest, k);
            for row in &mut p[k..] {
                row.swap(largest, k);
            }
        }
        let pivot = p[k][k];
        if pivot < S::ZERO || !pivot.is_finite() {
            return Err(FilterError::InvalidCovariance);
        }
        if pivot == S::ZERO {
            // A positive semidefinite matrix with zero diagonal is identically zero.
            return if p[k..].iter().all(|row| row[k..].iter().all(|&x| x == S::ZERO)) {
                Ok(k)
            } else {
                Err(FilterError::InvalidCovariance)
            };
        }
        if pivot <= floor {
            return Ok(k);
        }
        for i in k + 1..N {
            // A zero-variance coordinate cannot covary with any other coordinate.
            // Check this before its squared covariance can underflow to zero.
            if p[i][i] == S::ZERO && p[i][k] != S::ZERO {
                return Err(FilterError::InvalidCovariance);
            }
            let multiplier = p[i][k] / pivot;
            for j in k + 1..=i {
                let reduced = p[i][j] - multiplier * p[j][k];
                p[i][j] = reduced;
                p[j][i] = reduced;
            }
        }
    }
    Ok(N)
}

#[cfg(doctest)]
#[doc = include_str!("../../../../docs/leg-odometry.md")]
mod leg_odometry {}
