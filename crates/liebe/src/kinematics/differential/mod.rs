//! Allocation-free differential inverse kinematics for up to 40 joints.
//!
//! Each control cycle solves for the joint velocity `v = q̇` that minimizes
//! `Σ wᵢ ‖Jᵢ v − kᵢ eᵢ‖² + λ ‖v‖²`. The correction `eᵢ = −rᵢ(q)` uses the
//! same residuals as [geometric IK](super::task). Joint ranges, velocity and
//! acceleration bounds, and linear inequalities are enforced by the [active set](qp).
//!
//! ```
//! use liebe::{Se3, Vector, Vec3};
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
//! assert!((q[0] - 0.251).abs() < 1e-15);
//! # Ok::<(), DifferentialError>(())
//! ```

use core::fmt;

use liebe_core::{Matrix, Scalar, Vector};
use qp::QpError;

use super::{Chain, Kinematics};

mod hierarchy;
pub mod qp;
mod task;

pub use hierarchy::Level;
pub use task::{Linearization, Objective, Task};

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

/// Diagnostics for a velocity command with `M` tasks.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Report<S, const M: usize> {
    errors: Vector<S, M>,
    active_count: usize,
    iterations: usize,
}

impl<S: Scalar, const M: usize> Report<S, M> {
    /// Unweighted residual norms `‖rᵢ(q)‖` before integration, in input order.
    pub const fn task_errors(&self) -> Vector<S, M> {
        self.errors
    }

    /// Number of tight inequalities and joints at a velocity bound.
    pub const fn active_count(&self) -> usize {
        self.active_count
    }

    /// Active-set iterations, including the feasibility phase.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }
}

/// A single control cycle, including the pose and Jacobians shared by all tasks.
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
    inequalities: &'a [(Vector<S, N>, S)],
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
        let infinity = S::lit(f64::INFINITY);
        Self {
            q: *q,
            tip: chain.kinematics(q),
            dt,
            damping: S::EPSILON.sqrt(),
            barrier_gain: S::ONE,
            position: Bounds { lower, upper },
            velocity: Bounds { lower: Vector([-infinity; N]), upper: Vector([infinity; N]) },
            acceleration: None,
            inequalities: &[],
        }
    }

    /// The nonnegative coefficient `λ` in `λ ‖v‖²`. Zero allows a singular task Hessian.
    pub const fn damping(self, damping: S) -> Self {
        Self { damping, ..self }
    }

    /// The fraction `β ∈ (0, 1]` of the remaining joint range available in this step.
    /// The default `β = 1` allows the joint to reach its stop in one step.
    pub const fn barrier_gain(self, barrier_gain: S) -> Self {
        Self { barrier_gain, ..self }
    }

    /// Joint velocity bounds `lower ≤ v ≤ upper` in joint units per second.
    pub const fn velocity_limits(self, lower: Vector<S, N>, upper: Vector<S, N>) -> Self {
        Self { velocity: Bounds { lower, upper }, ..self }
    }

    /// Joint acceleration bounds `lower ≤ (v − previous) / dt ≤ upper`.
    pub const fn acceleration_limits(
        self,
        previous: Vector<S, N>,
        lower: Vector<S, N>,
        upper: Vector<S, N>,
    ) -> Self {
        Self { acceleration: Some((previous, Bounds { lower, upper })), ..self }
    }

    /// Additional velocity inequalities `aᵀ v ≤ b` given as pairs `(a, b)`.
    pub const fn inequalities(self, inequalities: &'a [(Vector<S, N>, S)]) -> Self {
        Self { inequalities, ..self }
    }

    /// Minimize `Σ wᵢ ‖Jᵢ v + kᵢ rᵢ‖² + λ ‖v‖²` subject to all velocity constraints.
    ///
    /// Returns the velocity and task errors. Advance with `q += v * dt` and rebuild
    /// the linearizations at the next configuration.
    ///
    /// # Errors
    ///
    /// Returns [`DifferentialError`] for invalid inputs, inconsistent limits or a failed QP.
    pub fn solve<const M: usize>(
        &self,
        tasks: &[Objective<'_, S, N>; M],
    ) -> Result<(Vector<S, N>, Report<S, M>), DifferentialError> {
        let bounds = self.bounds()?;
        let mut errors = Vector::zeros();
        let solution =
            self.minimize(tasks, &bounds, &[], None, |index, error| errors[index] = error)?;
        let report = Report {
            errors,
            active_count: solution.active_count(),
            iterations: solution.iterations(),
        };
        Ok((solution.x(), report))
    }

    /// Intersect velocity bounds with `β (q_limit − q) / dt` and `v_prev + a_limit dt`.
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
            let limit = |stop: S, sign: S| {
                let v = beta * (stop - q) / dt;
                let next = q + v * dt;
                // Rounded subtraction and division can put q + v dt past
                // the stop. Reserve an ulp for each operation only then.
                if v.is_finite() && sign * q <= sign * stop && sign * next > sign * stop {
                    let inward = v * (S::ONE - S::lit(4.0) * S::EPSILON);
                    if inward == v { S::ZERO } else { inward }
                } else {
                    v
                }
            };
            let lower = limit(self.position.lower[i], -S::ONE);
            let upper = limit(self.position.upper[i], S::ONE);
            bounds.intersect(i, lower, upper)?;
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

    /// `H = λ I + Σ wᵢ Jᵢᵀ Jᵢ`, `g = Σ wᵢ kᵢ Jᵢᵀ rᵢ`.
    fn minimize(
        &self,
        tasks: &[Objective<'_, S, N>],
        bounds: &Bounds<S, N>,
        equalities: &[(Vector<S, N>, S)],
        initial: Option<&Vector<S, N>>,
        mut report: impl FnMut(usize, S),
    ) -> Result<qp::Solution<S, N>, DifferentialError> {
        let mut h = Matrix::identity() * self.damping;
        let mut g = Vector::zeros();
        for (index, task) in tasks.iter().enumerate() {
            let (w, k) = (task.weight, task.gain);
            if !w.is_finite() || !k.is_finite() || w < S::ZERO || k < S::ZERO {
                return Err(DifferentialError::Coefficient);
            }
            let mut error_squared = S::ZERO;
            for (&r, &row) in task.residual.iter().zip(task.jacobian) {
                let j = Vector(row);
                h += j.outer(&j) * w;
                g += j * (w * k * r);
                error_squared += r.squared();
            }
            if !error_squared.is_finite() {
                return Err(QpError::NonFinite.into());
            }
            report(index, error_squared.sqrt());
        }
        if let Some(previous) = initial {
            return Ok(qp::solve_from(
                &h,
                &g,
                &bounds.lower,
                &bounds.upper,
                self.inequalities,
                equalities,
                previous,
            )?);
        }
        Ok(qp::solve(&h, &g, &bounds.lower, &bounds.upper, self.inequalities, equalities)?)
    }
}
