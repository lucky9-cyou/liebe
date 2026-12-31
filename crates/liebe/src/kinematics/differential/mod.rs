//! Allocation-free differential inverse kinematics for up to 40 joints.
//!
//! Each control cycle solves for the joint velocity `v = q̇` that minimizes
//! `Σ wᵢ ‖Jᵢ v + kᵢ rᵢ‖² + λ ‖v‖²` with the same residuals `rᵢ(q)` as
//! [geometric IK](super::task). Joint ranges, velocity and
//! acceleration bounds, and linear inequalities are enforced by the [active set](qp).
//!
//! ```
//! use liebe::{Se3, Vector, Vec3, assert_close};
//! use liebe::kinematics::{Chain, Screw, task};
//! use liebe::kinematics::differential::{DifferentialIk, DifferentialError};
//!
//! let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY)
//!     .with_limits(Vector([0.0]), Vector([1.0]));
//! let dt = 0.002;
//! let mut q = Vector([0.25_f64]);
//! let step = DifferentialIk::new(&arm, &q, dt)
//!     .velocity_limits(Vector([-0.5]), Vector([0.5]));
//! let axis = step.at_tip(|pose| task::axis(pose, Vec3::unit(0), Vec3::unit(2)));
//! let rest = step.linearize(&Vector([0.3]));
//! let (velocity, report) = step.solve(&[
//!     axis.objective().gain(5.0),
//!     rest.objective().weight(0.01),
//! ])?;
//! q += velocity * dt;
//! assert_eq!(report.active_count(), 1);
//! // One product and one addition on a unit slider.
//! assert_close!(q[0], 0.251, 2.0 * f64::EPSILON);
//! # Ok::<(), DifferentialError>(())
//! ```

use core::fmt;

use liebe_core::linalg::scaled_norm;
use liebe_core::{Matrix, Scalar, Vector};
use qp::{Halfspace, QpError};

use super::{Chain, Kinematics};

mod hierarchy;
pub mod qp;
mod task;

pub use hierarchy::Level;
pub use task::{Objective, Task, TaskLinearization};

/// Invalid controller inputs or a velocity problem without a reliable solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DifferentialError {
    /// The time step is nonpositive or non-finite.
    TimeStep,
    /// The barrier gain is outside `(0, 1]`.
    BarrierGain,
    /// Damping, feedback gains and cost weights must be nonnegative and finite.
    Coefficient,
    /// A state, task or constraint is undefined, incompatible or numerically ill-conditioned.
    QuadraticProgram(QpError),
}

impl fmt::Display for DifferentialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TimeStep => f.write_str("expected a positive finite time step"),
            Self::BarrierGain => f.write_str("expected a barrier gain in (0, 1]"),
            Self::Coefficient => {
                f.write_str("expected nonnegative finite weights, gains and damping")
            }
            Self::QuadraticProgram(error) => error.fmt(f),
        }
    }
}

impl core::error::Error for DifferentialError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::QuadraticProgram(error) => Some(error),
            _ => None,
        }
    }
}

impl From<QpError> for DifferentialError {
    fn from(error: QpError) -> Self {
        Self::QuadraticProgram(error)
    }
}

/// Diagnostics for a velocity command with `M` tasks or priority levels.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Report<S, const M: usize> {
    residuals: Vector<S, M>,
    active_count: usize,
    iterations: usize,
}

impl<S: Scalar, const M: usize> Report<S, M> {
    /// Unweighted residual norms before integration, in input order.
    ///
    /// [`DifferentialIk::solve`] reports `‖rᵢ(q)‖` for each task.
    /// [`DifferentialIk::solve_hierarchy`] reports `√(Σᵢ ‖rᵢ(q)‖²)` for each
    /// priority level. Both include tasks with zero weight.
    pub const fn task_residuals(&self) -> Vector<S, M> {
        self.residuals
    }

    /// Number of tight inequalities and saturated joints in the final command.
    pub const fn active_count(&self) -> usize {
        self.active_count
    }

    /// Total active-set iterations across all levels, including the feasibility phase.
    /// The optional recession check is excluded.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }
}

/// A single control cycle, including the pose and Jacobians shared by all tasks.
///
/// At zero damping, a weakly weighted task can fall below the numerical rank
/// cutoff. In either solve, [`QpError::Unbounded`] then indicates loss of
/// numerical rank in a least-squares objective with a finite lower bound.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct DifferentialIk<'a, S: Scalar, const N: usize> {
    q: Vector<S, N>,
    tip: Kinematics<S, N>,
    dt: S,
    damping: S,
    barrier_gain: S,
    position: Bounds<S, N>,
    velocity: Bounds<S, N>,
    acceleration: Option<(Vector<S, N>, Bounds<S, N>)>,
    inequalities: &'a [Halfspace<S, N>],
}

#[derive(Clone, Copy, Debug)]
struct Bounds<S, const N: usize> {
    lower: Vector<S, N>,
    upper: Vector<S, N>,
}

impl<S: Scalar, const N: usize> Bounds<S, N> {
    fn intersect(&mut self, index: usize, lower: S, upper: S) -> Result<(), QpError> {
        if lower.is_nan() || upper.is_nan() {
            return Err(QpError::NonFinite);
        }
        if lower > self.lower[index] {
            self.lower[index] = lower;
        }
        if upper < self.upper[index] {
            self.upper[index] = upper;
        }
        Ok(())
    }
}

impl<'a, S: Scalar, const N: usize> DifferentialIk<'a, S, N> {
    /// A step of duration `dt` at configuration `q`, with the chain's joint limits.
    ///
    /// The default damping coefficient `λ = √ε` scales with scalar precision. Velocity
    /// and acceleration are initially unrestricted. The solver validates settings at
    /// each solve so that invalid sensor inputs can be handled without panicking.
    pub fn new(chain: &Chain<S, N>, q: &Vector<S, N>, dt: S) -> Self {
        let (lower, upper) = chain.limits();
        Self {
            q: *q,
            tip: chain.kinematics(q),
            dt,
            damping: S::EPSILON.sqrt(),
            barrier_gain: S::ONE,
            position: Bounds { lower, upper },
            velocity: Bounds { lower: Vector([-S::INFINITY; N]), upper: Vector([S::INFINITY; N]) },
            acceleration: None,
            inequalities: &[],
        }
    }

    /// The nonnegative coefficient `λ` in `λ ‖v‖²`. Zero allows a singular task Hessian.
    pub const fn damping(self, damping: S) -> Self {
        Self { damping, ..self }
    }

    /// The fraction `β ∈ (0, 1]` of the remaining joint range available in this step.
    /// The default `β = 1` allows reaching the stop in one step if braking permits.
    /// Beyond a stop, outward motion is forbidden. An inward task can recover over
    /// multiple steps, even when the joint cannot return within one cycle.
    pub const fn barrier_gain(self, barrier_gain: S) -> Self {
        Self { barrier_gain, ..self }
    }

    /// Joint velocity bounds `lower ≤ v ≤ upper` in joint units per second.
    pub const fn velocity_limits(self, lower: Vector<S, N>, upper: Vector<S, N>) -> Self {
        Self { velocity: Bounds { lower, upper }, ..self }
    }

    /// Joint acceleration bounds `lower ≤ (v − previous) / dt ≤ upper`.
    ///
    /// Toward a finite stop at distance `d`, reserve enough room to brake at the
    /// opposing acceleration `a`. Unless the next command can stop the joint
    /// (`|v| ≤ a dt`), require `|v| dt / β + v² / (2a) ≤ d`.
    /// A per-step rounding reserve protects slow approaches in single precision.
    /// Without braking authority, motion toward that stop is forbidden.
    pub const fn acceleration_limits(
        self,
        previous: Vector<S, N>,
        lower: Vector<S, N>,
        upper: Vector<S, N>,
    ) -> Self {
        Self { acceleration: Some((previous, Bounds { lower, upper })), ..self }
    }

    /// Additional velocity inequalities `aᵀ v ≤ b`, one [halfspace](Halfspace) per row.
    pub const fn inequalities(self, inequalities: &'a [Halfspace<S, N>]) -> Self {
        Self { inequalities, ..self }
    }

    /// Minimize `Σ wᵢ ‖Jᵢ v + kᵢ rᵢ‖² + λ ‖v‖²` subject to all velocity constraints.
    ///
    /// Returns the velocity and task residual norms. Advance with `q += v * dt` and rebuild
    /// the linearizations at the next configuration.
    ///
    /// # Errors
    ///
    /// Returns [`DifferentialError`] for invalid inputs, inconsistent limits or a failed QP.
    /// In particular, a joint arriving too fast to stop can make the bounds infeasible.
    /// Velocity, acceleration and linear inequalities remain hard constraints during recovery.
    pub fn solve<const M: usize>(
        &self,
        tasks: &[Objective<'_, S, N>; M],
    ) -> Result<(Vector<S, N>, Report<S, M>), DifferentialError> {
        let bounds = self.bounds()?;
        let groups = tasks.each_ref().map(core::slice::from_ref);
        let (solution, residuals) = self.minimize(&groups, &bounds, &[], None)?;
        let report = Report {
            residuals,
            active_count: solution.active_count(),
            iterations: solution.iterations(),
        };
        Ok((solution.x(), report))
    }

    /// Intersect the two stop envelopes with velocity bounds and `v_prev + a_limit dt`.
    fn bounds(&self) -> Result<Bounds<S, N>, DifferentialError> {
        let (dt, beta) = (self.dt, self.barrier_gain);
        if !dt.is_finite() || dt <= S::ZERO {
            return Err(DifferentialError::TimeStep);
        }
        if !(beta > S::ZERO && beta <= S::ONE) {
            return Err(DifferentialError::BarrierGain);
        }
        if !self.damping.is_finite() || self.damping < S::ZERO {
            return Err(DifferentialError::Coefficient);
        }
        let mut bounds = self.velocity;
        for (i, &q) in self.q.iter().enumerate() {
            if !q.is_finite() {
                return Err(QpError::NonFinite.into());
            }
            bounds.intersect(i, self.lower_stop(i), self.upper_stop(i))?;
            if let Some((previous, acceleration)) = &self.acceleration {
                if !previous[i].is_finite() {
                    return Err(QpError::NonFinite.into());
                }
                let next = |a: S| previous[i] + dt * a;
                bounds.intersect(i, next(acceleration.lower[i]), next(acceleration.upper[i]))?;
            }
        }
        Ok(bounds)
    }

    /// `v ≥ −u(q − q_min, a_max)` by reflecting the joint coordinate.
    fn lower_stop(&self, i: usize) -> S {
        let braking = self.acceleration.as_ref().map(|(_, a)| a.upper[i]);
        -self.approach(-self.q[i], -self.position.lower[i], braking)
    }

    /// `v ≤ u(q_max − q, −a_min)` toward the upper stop.
    fn upper_stop(&self, i: usize) -> S {
        let braking = self.acceleration.as_ref().map(|(_, a)| -a.lower[i]);
        self.approach(self.q[i], self.position.upper[i], braking)
    }

    /// `u ≤ β d / dt` toward a stop, with zero outward speed beyond it.
    fn approach(&self, q: S, stop: S, braking: Option<S>) -> S {
        let distance = stop - q;
        if distance < S::ZERO && stop.is_finite() {
            return S::ZERO;
        }
        let barrier = self.barrier_gain * distance / self.dt;
        let speed = match braking {
            Some(a) if distance.is_finite() && a.is_finite() => {
                let magnitude = if q.abs() > stop.abs() { q.abs() } else { stop.abs() };
                self.braking_speed(distance, magnitude, barrier, a)
            }
            _ => barrier,
        };
        // Reserve a rounding margin only when the actual integration would cross the stop.
        if speed.is_finite() && q + speed * self.dt > stop {
            let inward = speed * (S::ONE - S::lit(4.0) * S::EPSILON);
            if inward == speed { S::ZERO } else { inward }
        } else {
            speed
        }
    }

    /// `u T + u² / (2a) ≤ d` when braking takes more than one cycle.
    fn braking_speed(&self, distance: S, magnitude: S, barrier: S, a: S) -> S {
        let reduction = a * self.dt;
        if reduction <= S::ZERO {
            return S::ZERO;
        }
        if barrier <= reduction {
            return barrier;
        }
        // Reducing speed by a dt leaves a dt (T − dt/2) beyond the current travel.
        // Reserve an ulp of position and roundoff in two successive speed bounds.
        let rounding = S::EPSILON * magnitude + (S::lit(16.0) * S::EPSILON) * distance;
        let horizon = S::HALF * self.dt + rounding / reduction;
        let rate = if horizon > self.dt / self.barrier_gain { distance / horizon } else { barrier };
        let root = braking_root(rate, a.sqrt() * distance.sqrt());
        // At or below a dt the next command can be zero without crossing the stop.
        if root < reduction { reduction } else { root }
    }

    /// `H = λ I + Σ wᵢ Jᵢᵀ Jᵢ`, `g = Σ wᵢ kᵢ Jᵢᵀ rᵢ`.
    ///
    /// Each group contributes one residual norm. All groups share one QP.
    fn minimize<const M: usize>(
        &self,
        groups: &[Level<'_, S, N>; M],
        bounds: &Bounds<S, N>,
        equalities: &[Halfspace<S, N>],
        initial: Option<&Vector<S, N>>,
    ) -> Result<(qp::Solution<S, N>, Vector<S, M>), DifferentialError> {
        let mut h = Matrix::identity() * self.damping;
        let mut g = Vector::zeros();
        let mut g_error = Vector::zeros();
        let mut residuals = Vector::zeros();
        for (norm, &tasks) in residuals.iter_mut().zip(groups) {
            for task in tasks {
                let (w, k) = (task.weight, task.gain);
                if !w.is_finite() || !k.is_finite() || w < S::ZERO || k < S::ZERO {
                    return Err(DifferentialError::Coefficient);
                }
                for (&r, &row) in task.residual.iter().zip(task.jacobian) {
                    let j = Vector(row);
                    h += j.outer(&j) * w;
                    // Rounding the product and the running sum can leave a
                    // component in ker J. Scale each term before addition to
                    // keep the error finite even for opposite, near-maximum rows.
                    let gradient = j * (w * k * r);
                    g += gradient;
                    g_error += gradient.map(S::abs) * S::EPSILON + g.map(S::abs) * S::EPSILON;
                }
            }
            // Restoring the scale after each row would round subnormal partial norms.
            *norm = scaled_norm(tasks.iter().flat_map(|task| task.residual).copied());
            if !norm.is_finite() {
                return Err(QpError::NonFinite.into());
            }
        }
        let constraints = qp::Constraints {
            lower: &bounds.lower,
            upper: &bounds.upper,
            inequalities: self.inequalities,
        };
        let solution = constraints.solve(&h, &g, &g_error, equalities, initial.copied())?;
        Ok((solution, residuals))
    }
}

/// Positive solution of `u / rate + ½ (u / scale)² = 1` for `rate = d/T` and `scale = √(a d)`.
fn braking_root<S: Scalar>(rate: S, scale: S) -> S {
    // Normalize by the smaller speed to avoid cancellation and squaring a large value.
    if rate < scale {
        let ratio = rate / scale;
        rate / (S::HALF + (S::HALF.squared() + S::HALF * ratio.squared()).sqrt())
    } else {
        let ratio = S::HALF * (scale / rate);
        scale / (ratio + (S::HALF + ratio.squared()).sqrt())
    }
}
