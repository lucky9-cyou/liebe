//! The Lie-group generalized-α scheme on SE(3) × ℝⁿ, or ℝⁿ with a fixed base.

mod newton;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::mem::swap;
use core::ops::Mul;

use super::{Base, FloatingBase, Link, Multibody, Workspace, World};
use crate::frames::{In, Transform, Twist, Wrench};
use crate::{Manifold, Matrix, Scalar, Se3, Vector};

/// Time, configuration and velocity of a multibody tree.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct MultibodyState<S: Scalar> {
    time: S,
    world_from_base: Transform<World, Base, Se3<S>>,
    velocity: Twist<Base, S>,
    q: Vec<S>,
    qd: Vec<S>,
}

impl<S: Scalar> MultibodyState<S> {
    /// Time at this sample.
    pub const fn time(&self) -> S {
        self.time
    }

    /// Base pose in world coordinates, identity for a fixed base.
    pub const fn world_from_base(&self) -> Transform<World, Base, Se3<S>> {
        self.world_from_base
    }

    /// Body velocity `T⁻¹ Ṫ` at the base origin, zero for a fixed base.
    pub const fn base_velocity(&self) -> Twist<Base, S> {
        self.velocity
    }

    /// Joint coordinates `q` in tree order.
    pub const fn joint_positions(&self) -> &[S] {
        self.q.as_slice()
    }

    /// Joint rates `q̇` in tree order.
    pub const fn joint_velocities(&self) -> &[S] {
        self.qd.as_slice()
    }

    /// Compose the full increment from the last accepted pose, limiting Study drift.
    fn moved(&self, increment: Twist<Base, S>) -> Transform<World, Base, Se3<S>> {
        let pose = self.world_from_base.boxplus(In::new(increment.into_inner()));
        Transform::new(pose.get().normalized())
    }

    fn check(&self) -> Result<(), AlphaError> {
        let pose = self.world_from_base.get();
        finite(&pose.motor().to_array())?;
        finite(&pose.translation().0)?;
        finite(&self.velocity.get().0)?;
        finite(&self.q)?;
        finite(&self.qd)
    }
}

/// An invalid integration input or a failed endpoint evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum AlphaError {
    /// Joint positions and velocities must both match the tree.
    Dimension,
    /// The step must advance the finite sample time by a positive, finite interval.
    Time,
    /// The high-frequency spectral radius must be in `[0, 1]`.
    SpectralRadius,
    /// A state, load or Newton calculation has a non-finite component.
    NonFinite,
    /// The articulated inertia is degenerate or forward dynamics failed.
    Dynamics,
    /// The linearized endpoint balance has a numerically singular Jacobian.
    SingularJacobian,
}

impl fmt::Display for AlphaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Dimension => "expected one position and velocity per joint",
            Self::Time => "time must advance to a later finite value",
            Self::SpectralRadius => "the high-frequency spectral radius must lie in [0, 1]",
            Self::NonFinite => "non-finite state, load or Newton calculation",
            Self::Dynamics => "degenerate inertia or failed forward dynamics",
            Self::SingularJacobian => "singular endpoint Jacobian",
        })
    }
}

impl core::error::Error for AlphaError {}

/// The Newton solve at one attempted time step.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct AlphaReport<S: Scalar> {
    iterations: u32,
    relative_residual: S,
}

impl<S: Scalar> AlphaReport<S> {
    /// Whether the residual met the tolerance and the step was accepted.
    pub fn converged(&self) -> bool {
        // Leave room for accumulated ABA round-off below the O(ε^(2/3)) derivative error.
        let root_epsilon = S::EPSILON.sqrt();
        self.relative_residual <= root_epsilon * root_epsilon.sqrt()
    }

    /// Number of Newton corrections. A successful predictor alone costs zero corrections.
    pub const fn iterations(&self) -> u32 {
        self.iterations
    }

    /// Largest `|xᵢ − Fᵢ| / (1 + |xᵢ| + |Fᵢ|)` for endpoint acceleration `x` and ABA result `F`.
    pub const fn relative_residual(&self) -> S {
        self.relative_residual
    }
}

/// A second-order implicit generalized-α integrator for an open multibody tree.
///
/// Implements [Brüls, Cardona and Arnold (2012), §4, equations (27)–(32)](https://orbi.uliege.be/handle/2268/119869)
/// with no algebraic constraints. For velocity `v`, physical acceleration `v̇` and
/// algorithmic acceleration `a`, solve at the new endpoint (prime) for
///
/// ```text
/// v̇′ = ABA(t + h, Q′, v′, loads)
/// (1 − αₘ) a′ + αₘ a = (1 − α_f) v̇′ + α_f v̇
/// δ  = h v + h² ((½ − β) a + β a′)
/// Q′ = Q exp(δ)
/// v′ = v + h ((1 − γ) a + γ a′)
/// ```
///
/// The base uses the full right increment on SE(3) and joints use addition. With the
/// [Chung–Hulbert parameters](https://doi.org/10.1115/1.2900803), `rho_inf` controls
/// high-frequency dissipation. Zero gives the strongest damping and one gives the
/// average-acceleration method. The step size stays constant through the trajectory.
///
/// The integrator owns its state, both acceleration histories and the workspace.
/// Each Newton correction needs a pair of ABA samples per velocity coordinate,
/// one dense solve and a new residual evaluation. A step allocates nothing
/// unless the load function does.
///
/// ```
/// use liebe::dynamics::multibody::{GeneralizedAlpha, Multibody, SpatialInertia};
/// use liebe::frames::Wrench;
/// use liebe::kinematics::{Screw, Tree};
/// use liebe::{Se3, Vec3};
///
/// let mut tree = Tree::new();
/// let _slider = tree.add(None, Screw::prismatic(Vec3::unit(0)), Se3::IDENTITY)?;
/// let cart = SpatialInertia::<f64>::point(1.0, Vec3::zeros());
/// let model = Multibody::new(&tree, &[cart], Vec3::zeros());
/// let mut motion = GeneralizedAlpha::try_new(&model, 0.0, &[1.0], &[0.0], 0.01, 0.7)?;
/// for _ in 0..10 {
///     let report = motion.step(|state, tau, _| {
///         tau[0] = state.time() - 4.0 * state.joint_positions()[0];
///         Wrench::ZERO
///     })?;
///     assert!(report.converged());
/// }
/// assert!(motion.state().joint_positions()[0] < 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
#[derive(Debug)]
pub struct GeneralizedAlpha<'m, S: Scalar> {
    dynamics: Dynamics<'m, S>,
    scheme: Scheme<S>,
    current: Endpoint<S>,
    trial: Endpoint<S>,
    probe: MultibodyState<S>,
    started: bool,
    time_correction: S,
    max_iterations: u32,
    residual: Vec<S>,
    correction: Vec<S>,
    jacobian: Vec<S>,
}

#[derive(Clone, Debug)]
struct Endpoint<S: Scalar> {
    state: MultibodyState<S>,
    physical: Vec<S>,
    filtered: Vec<S>,
}

#[derive(Debug)]
enum Model<'m, S: Scalar> {
    Fixed(&'m Multibody<S>),
    Floating(&'m FloatingBase<S>),
}

#[derive(Debug)]
struct Dynamics<'m, S: Scalar> {
    model: Model<'m, S>,
    ws: Workspace<S>,
    tau: Vec<S>,
    external: Vec<Wrench<Link, S>>,
}

type Forcing<'a, S> =
    dyn FnMut(&MultibodyState<S>, &mut [S], &mut [Wrench<Link, S>]) -> Wrench<Base, S> + 'a;

impl<'m, S: Scalar> GeneralizedAlpha<'m, S> {
    /// Starts a fixed-base tree at `(time, q, q̇)` with interval `h` and spectral radius `rho_inf`.
    ///
    /// # Errors
    ///
    /// Rejects invalid lengths, non-finite state, a step that fails to advance time to a
    /// finite value or a spectral radius outside `[0, 1]`.
    pub fn try_new(
        model: &'m Multibody<S>,
        time: S,
        q: &[S],
        qd: &[S],
        h: S,
        rho_inf: S,
    ) -> Result<Self, AlphaError> {
        Self::start(
            Model::Fixed(model),
            time,
            (Transform::new(Se3::IDENTITY), q),
            (Twist::ZERO, qd),
            h,
            rho_inf,
        )
    }

    /// Starts a floating tree with pose and rates in [`FloatingBase`] conventions.
    ///
    /// # Errors
    ///
    /// Same checks as [`try_new`](Self::try_new), including finiteness of the base state.
    pub fn try_floating(
        model: &'m FloatingBase<S>,
        time: S,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
        velocity: (Twist<Base, S>, &[S]),
        h: S,
        rho_inf: S,
    ) -> Result<Self, AlphaError> {
        Self::start(Model::Floating(model), time, configuration, velocity, h, rho_inf)
    }

    fn start(
        model: Model<'m, S>,
        time: S,
        (world_from_base, q): (Transform<World, Base, Se3<S>>, &[S]),
        (velocity, qd): (Twist<Base, S>, &[S]),
        h: S,
        rho_inf: S,
    ) -> Result<Self, AlphaError> {
        let scheme = Scheme::try_new(h, rho_inf)?;
        scheme.next_time(time, S::ZERO)?;
        let (joints, n, ws) = match model {
            Model::Fixed(m) => (m.len(), m.len(), m.workspace()),
            Model::Floating(m) => (m.joint_count(), m.dof(), m.workspace()),
        };
        if q.len() != joints || qd.len() != joints {
            return Err(AlphaError::Dimension);
        }
        let state =
            MultibodyState { time, world_from_base, velocity, q: q.to_vec(), qd: qd.to_vec() };
        state.check()?;
        let current = Endpoint { state, physical: vec![S::ZERO; n], filtered: vec![S::ZERO; n] };
        let dynamics = Dynamics {
            model,
            ws,
            tau: vec![S::ZERO; joints],
            external: vec![Wrench::ZERO; joints],
        };
        Ok(Self {
            dynamics,
            scheme,
            probe: current.state.clone(),
            trial: current.clone(),
            current,
            started: false,
            time_correction: S::ZERO,
            max_iterations: 32,
            residual: vec![S::ZERO; n],
            correction: vec![S::ZERO; n],
            jacobian: vec![S::ZERO; n.checked_mul(n).ok_or(AlphaError::Dimension)?],
        })
    }

    /// Limits the number of Newton corrections per step. The default is 32 as in LGVI.
    pub const fn with_max_iterations(mut self, max_iterations: u32) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// The latest accepted state, or the initial state before the first successful step.
    pub const fn state(&self) -> &MultibodyState<S> {
        &self.current.state
    }

    /// Attempts one step, advancing only when [`AlphaReport::converged`] is true.
    ///
    /// `loads(state, tau, external)` fills joint efforts and link-local wrenches
    /// in zeroed slices, then returns a base-local wrench. All loads must be finite.
    /// A fixed base absorbs the base wrench without moving.
    /// The same state must give the same loads. The initial sample sets `a₀ = v̇₀`.
    /// Later calls evaluate loads at the new endpoint, including Newton trials,
    /// and reuse the previous accepted endpoint's acceleration.
    ///
    /// The tolerance on [`AlphaReport::relative_residual`] is `ε^(3/4)`. Exhausting
    /// the iteration budget returns an unconverged report.
    ///
    /// # Errors
    ///
    /// Returns [`AlphaError`] if time stalls, a non-finite value occurs, forward
    /// dynamics fails or the Newton Jacobian is singular. Both models check joint
    /// pivots as in [`FloatingBase::forward_dynamics_into`]. The state stays unchanged.
    pub fn step(
        &mut self,
        mut loads: impl FnMut(&MultibodyState<S>, &mut [S], &mut [Wrench<Link, S>]) -> Wrench<Base, S>,
    ) -> Result<AlphaReport<S>, AlphaError> {
        let (time, correction) =
            self.scheme.next_time(self.current.state.time, self.time_correction)?;
        self.trial.state.time = time;
        if !self.started {
            self.dynamics.acceleration(
                &self.current.state,
                &mut loads,
                &mut self.current.physical,
            )?;
            self.current.filtered.copy_from_slice(&self.current.physical);
        }
        let mut increment = self.scheme.predict(&self.current, &mut self.trial);
        let mut iterations = 0;
        loop {
            let relative_residual = self.evaluate(&mut loads)?;
            let report = AlphaReport { iterations, relative_residual };
            if report.converged() {
                swap(&mut self.current, &mut self.trial);
                self.time_correction = correction;
                self.started = true;
                return Ok(report);
            }
            if iterations == self.max_iterations {
                return Ok(report);
            }
            self.newton(&mut increment, &mut loads)?;
            iterations += 1;
        }
    }

    /// `r(x) = x − ABA(t′, Q′(x), v′(x))` with true endpoint acceleration `x`.
    fn evaluate(&mut self, loads: &mut Forcing<'_, S>) -> Result<S, AlphaError> {
        finite(&self.trial.filtered)?;
        self.trial.state.check()?;
        self.dynamics.acceleration(&self.trial.state, loads, &mut self.residual)?;
        let mut worst = S::ZERO;
        for (&x, acceleration) in self.trial.physical.iter().zip(&mut self.residual) {
            let scale = S::ONE + x.abs() + acceleration.abs();
            *acceleration = x - *acceleration;
            if !scale.is_finite() || !acceleration.is_finite() {
                return Err(AlphaError::NonFinite);
            }
            let relative = acceleration.abs() / scale;
            if relative > worst {
                worst = relative;
            }
        }
        Ok(worst)
    }
}

#[derive(Debug)]
struct Scheme<S> {
    h: S,
    rho_inf: S,
    alpha_m: S,
    alpha_f: S,
    beta: S,
    gamma: S,
    difference: S,
}

impl<S: Scalar> Scheme<S> {
    /// Chung–Hulbert parameters for high-frequency spectral radius `ρ∞`.
    fn try_new(h: S, rho_inf: S) -> Result<Self, AlphaError> {
        if !(S::ZERO..=S::ONE).contains(&rho_inf) {
            return Err(AlphaError::SpectralRadius);
        }
        let inverse = S::ONE / (S::ONE + rho_inf);
        let alpha_m = (S::TWO * rho_inf - S::ONE) * inverse;
        let alpha_f = rho_inf * inverse;
        let beta = inverse.squared();
        let gamma = S::HALF + alpha_f - alpha_m;
        // Balance central difference truncation O(d²) with round-off O(ε/d).
        let difference = (S::EPSILON.ln() / S::lit(3.0)).exp();
        Ok(Self { h, rho_inf, alpha_m, alpha_f, beta, gamma, difference })
    }

    /// Kahan accumulation keeps small steps from drifting at large absolute times.
    fn next_time(&self, time: S, correction: S) -> Result<(S, S), AlphaError> {
        let step = self.h - correction;
        let next = time + step;
        if time.is_finite() && next.is_finite() && next > time {
            Ok((next, (next - time) - step))
        } else {
            Err(AlphaError::Time)
        }
    }

    /// Equation (32), rearranged to preserve constant acceleration exactly.
    fn filter(&self, current: &Endpoint<S>, trial: &mut Endpoint<S>) {
        for i in 0..trial.physical.len() {
            let x = trial.physical[i];
            let history =
                self.alpha_f * (current.physical[i] - x) + self.alpha_m * (x - current.filtered[i]);
            trial.filtered[i] = x + history / (S::ONE - self.alpha_m);
        }
    }

    /// A constant-velocity displacement predictor `δ = h v` avoids adding an
    /// enormous `h²a` to a small position and losing it before the first correction.
    /// Solving (30) gives `a′ = (1 − 1/(2β))a`. Substitution into (31) and (32)
    /// gives the following consistent velocity and physical acceleration guesses.
    fn predict(&self, current: &Endpoint<S>, trial: &mut Endpoint<S>) -> Twist<Base, S> {
        let rho = self.rho_inf;
        let weight = S::HALF * (S::ONE - rho.squared());
        for i in 0..trial.physical.len() {
            trial.physical[i] = -rho * (current.physical[i] + weight * current.filtered[i]);
        }
        self.filter(current, trial);
        let (now, next) = (&current.state, &mut trial.state);
        let base_dof = current.filtered.len() - now.q.len();
        let dt = self.h * (S::HALF * (S::ONE - rho)).squared();
        let increment = now.velocity * self.h;
        if base_dof != 0 {
            let a = Twist::new(Vector::from_fn(|i| current.filtered[i]));
            next.world_from_base = now.moved(increment);
            next.velocity = now.velocity + a * dt;
        }
        for i in 0..now.q.len() {
            next.q[i] = now.q[i] + self.h * now.qd[i];
            next.qd[i] = now.qd[i] + dt * current.filtered[base_dof + i];
        }
        increment
    }

    /// `Δa = (1 − α_f)/(1 − αₘ) Δx`, `Δδ = β h² Δa`, `Δv = γ h Δa`.
    fn correction<V: Copy + Mul<S, Output = V>>(&self, dx: V) -> (V, V) {
        let da = dx * ((S::ONE - self.alpha_f) / (S::ONE - self.alpha_m));
        (da * (self.h * self.beta) * self.h, da * (self.h * self.gamma))
    }
}

impl<S: Scalar> Dynamics<'_, S> {
    /// `F(t, Q, v) = ABA(Q, v, loads(t, Q, v))` in base-first order.
    fn acceleration(
        &mut self,
        state: &MultibodyState<S>,
        loads: &mut Forcing<'_, S>,
        acceleration: &mut [S],
    ) -> Result<(), AlphaError> {
        self.tau.fill(S::ZERO);
        self.external.fill(Wrench::ZERO);
        let force = loads(state, &mut self.tau, &mut self.external);
        finite(&force.get().0)?;
        finite(&self.tau)?;
        for wrench in &self.external {
            finite(&wrench.get().0)?;
        }
        match self.model {
            Model::Fixed(model) => {
                model.forward_dynamics_into(
                    &mut self.ws,
                    &state.q,
                    &state.qd,
                    &self.tau,
                    Some(&self.external),
                    acceleration,
                );
                if !model.has_resolved_pivots(&mut self.ws, Matrix::zeros()) {
                    return Err(AlphaError::Dynamics);
                }
            }
            Model::Floating(model) => {
                let (base, joints) = acceleration.split_at_mut(6);
                let a = model
                    .forward_dynamics_into(
                        &mut self.ws,
                        (state.world_from_base, &state.q),
                        (state.velocity, &state.qd),
                        (force, &self.tau),
                        Some(&self.external),
                        joints,
                    )
                    .ok_or(AlphaError::Dynamics)?;
                base.copy_from_slice(&a.get().0);
            }
        }
        finite(acceleration)
    }
}

fn finite<S: Scalar>(values: &[S]) -> Result<(), AlphaError> {
    if values.iter().all(|x| x.is_finite()) { Ok(()) } else { Err(AlphaError::NonFinite) }
}
