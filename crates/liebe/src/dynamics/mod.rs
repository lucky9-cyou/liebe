//! Rigid-body dynamics on `SO(3) × ℝ³` with Lie-group integrators (design roadmap: dynamics).
//!
//! The state is a rigid body whose frame origin sits at its centre of mass. The attitude
//! `R ∈ SO(3)` maps body to world, the position `x` is in the world frame, the angular
//! momentum `Π = J Ω` is in the body frame, and the linear momentum `p = m ẋ` is in the world
//! frame. The equations of motion are
//!
//! ```text
//! Ṙ = R Ω̂,  Π̇ = Π × Ω + τ,  ẋ = p / m,  ṗ = f
//! ```
//!
//! where `τ` (body torque) and `f` (world force) come from [`Loads::load`], which depends
//! only on the configuration `(R, x)`. A pure attitude problem, such as a top about a fixed pivot,
//! leaves `x` and `p` at zero and applies no force.
//!
//! The integrators share one interface, [`Integrator::step`]:
//!
//! | Integrator | Order | Structure |
//! | :--- | :---: | :--- |
//! | [`Lgvi`] | 2 | Variational: conserves momentum maps exactly, energy error bounded |
//! | [`RkMk4`] | 4 | Runge–Kutta–Munthe-Kaas: stays on `SO(3)`, energy drifts slowly |
//! | [`CrouchGrossman3`] | 3 | Commutator-free: stays on `SO(3)`, energy drifts slowly |
//!
//! Every integrator keeps `R` exactly on `SO(3)`. Only [`Lgvi`] is symplectic. Its energy
//! error oscillates without secular drift, and the angular momentum about any symmetry axis
//! of the loads is conserved to round-off.
//!
//! Articulated multibody dynamics (RNEA, CRBA, ABA, centroidal momentum) lives in
//! [`multibody`]. [`multibody::GeneralizedAlpha`] integrates fixed and floating trees
//! under time-, configuration- and velocity-dependent loads.

mod explicit;
mod lgvi;
pub mod multibody;

pub use explicit::{CrouchGrossman3, RkMk4};
pub use lgvi::Lgvi;

use crate::{LieGroup, Mat3, Scalar, Se3, So3, Vec3};

/// Mass properties of a rigid body about its centre of mass.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody<S: Scalar> {
    inertia: Mat3<S>,
    inertia_inv: Option<Mat3<S>>,
    mass: S,
}

impl<S: Scalar> RigidBody<S> {
    /// A body with the symmetric positive-definite inertia tensor `J` (body frame) and mass `m`.
    ///
    /// # Panics
    ///
    /// Debug builds check symmetry and require `m > 0`. Release builds skip these checks.
    pub fn new(inertia: Mat3<S>, mass: S) -> Self {
        debug_assert!(
            (inertia - inertia.transpose()).max_abs()
                <= S::lit(64.0) * S::EPSILON * inertia.max_abs()
        );
        debug_assert!(mass > S::ZERO, "mass must be positive");
        Self { inertia, inertia_inv: inertia.try_inverse(), mass }
    }

    /// A body with principal moments `J = diag(j)` and mass `m`.
    ///
    /// # Panics
    ///
    /// Debug builds check symmetry and require `m > 0`. Release builds skip these checks.
    pub fn principal(moments: Vec3<S>, mass: S) -> Self {
        Self::new(Mat3::diagonal(&moments), mass)
    }

    /// The inertia tensor `J` about the centre of mass, in the body frame.
    pub const fn inertia(&self) -> Mat3<S> {
        self.inertia
    }

    /// The mass `m`.
    pub const fn mass(&self) -> S {
        self.mass
    }

    /// The body angular velocity `Ω = J⁻¹ Π`.
    ///
    /// If the inverse or the product overflows, solve `J Ω = Π` directly.
    /// A failed solve returns NaN.
    pub fn angular_velocity(&self, state: &State<S>) -> Vec3<S> {
        if let Some(inverse) = self.inertia_inv {
            let omega = inverse * state.angular_momentum;
            if omega.is_finite() {
                return omega;
            }
        }
        self.inertia
            .solve(state.angular_momentum)
            .unwrap_or_else(|| Vec3::from_fn(|_| S::lit(f64::NAN)))
    }

    /// The kinetic energy `½ Π·J⁻¹Π + ½ |p|²/m`.
    pub fn kinetic_energy(&self, state: &State<S>) -> S {
        let rotation = state.angular_momentum.dot(&self.angular_velocity(state));
        let translation = state.linear_momentum.norm_squared() / self.mass;
        S::HALF * (rotation + translation)
    }
}

/// The state of a rigid body: configuration `(R, x)` and momenta `(Π, p)`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State<S: Scalar> {
    /// Attitude `R`, body to world.
    pub attitude: So3<S>,
    /// Centre-of-mass position `x`, world frame.
    pub position: Vec3<S>,
    /// Angular momentum `Π = J Ω`, body frame.
    pub angular_momentum: Vec3<S>,
    /// Linear momentum `p = m ẋ`, world frame.
    pub linear_momentum: Vec3<S>,
}

impl<S: Scalar> State<S> {
    /// A body spinning with angular momentum `Π` (body frame) at the origin, at rest otherwise.
    pub const fn spinning(attitude: So3<S>, angular_momentum: Vec3<S>) -> Self {
        Self { attitude, position: Vec3::zeros(), angular_momentum, linear_momentum: Vec3::zeros() }
    }

    /// The pose `(R, x)` as a rigid motion.
    pub fn pose(&self) -> Se3<S> {
        Se3::new(self.attitude, self.position)
    }

    /// The angular momentum about the world origin, `R Π + x × p` (world frame).
    ///
    /// Conserved when the loads are invariant under rotations about the origin.
    pub fn spatial_angular_momentum(&self) -> Vec3<S> {
        self.attitude * self.angular_momentum + self.position.cross(&self.linear_momentum)
    }
}

/// A torque `τ` in the body frame and a force `f` in the world frame, both through the
/// centre of mass.
///
/// To express both components in a single link frame, use [`Wrench`](crate::frames::Wrench).
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExternalLoad<S: Scalar> {
    /// Torque about the centre of mass, body frame.
    pub torque: Vec3<S>,
    /// Force at the centre of mass, world frame.
    pub force: Vec3<S>,
}

impl<S: Scalar> ExternalLoad<S> {
    /// No torque and no force.
    pub const ZERO: Self = Self { torque: Vec3::zeros(), force: Vec3::zeros() };

    /// A pure body-frame torque.
    pub const fn torque(torque: Vec3<S>) -> Self {
        Self { torque, force: Vec3::zeros() }
    }

    /// A pure world-frame force.
    pub const fn force(force: Vec3<S>) -> Self {
        Self { torque: Vec3::zeros(), force }
    }
}

/// Configuration-dependent loads, for example gravity or a potential field.
///
/// Implemented for closures `Fn(&So3<S>, &Vec3<S>) -> ExternalLoad<S>` taking the attitude and the
/// position.
pub trait Loads<S: Scalar> {
    /// Body torque and world force acting at configuration `(R, x)`.
    fn load(&self, attitude: &So3<S>, position: &Vec3<S>) -> ExternalLoad<S>;
}

impl<S: Scalar, F: Fn(&So3<S>, &Vec3<S>) -> ExternalLoad<S>> Loads<S> for F {
    #[inline]
    fn load(&self, attitude: &So3<S>, position: &Vec3<S>) -> ExternalLoad<S> {
        self(attitude, position)
    }
}

/// No loads: the body moves freely.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Free;

impl<S: Scalar> Loads<S> for Free {
    #[inline]
    fn load(&self, _: &So3<S>, _: &Vec3<S>) -> ExternalLoad<S> {
        ExternalLoad::ZERO
    }
}

/// The result of one integration step.
///
/// The convergence report belongs to the state that the integrator returned.
///
/// ```compile_fail,E0616
/// # use liebe::dynamics::{State, Step};
/// # fn replace_state(mut step: Step<f64>, state: State<f64>) {
/// step.state = state;
/// # }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step<S: Scalar> {
    state: State<S>,
    iterations: u32,
    converged: bool,
}

impl<S: Scalar> Step<S> {
    const fn explicit(state: State<S>) -> Self {
        Self { state, iterations: 0, converged: true }
    }

    /// The state after the step.
    pub const fn state(&self) -> State<S> {
        self.state
    }

    /// Newton iteration count, zero for an explicit step.
    pub const fn iterations(&self) -> u32 {
        self.iterations
    }

    /// Whether the implicit equation was solved to tolerance (always `true` for explicit steps).
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// A one-step integrator for [`State`].
pub trait Integrator<S: Scalar> {
    /// Advances `state` by `h` under `loads`.
    fn step(&self, body: &RigidBody<S>, loads: &impl Loads<S>, state: &State<S>, h: S) -> Step<S>;

    /// Advances `state` by `steps` steps of size `h`, returning the final state.
    ///
    /// Stops early and returns the last step if an implicit step fails to converge.
    fn integrate(
        &self,
        body: &RigidBody<S>,
        loads: &impl Loads<S>,
        state: &State<S>,
        h: S,
        steps: usize,
    ) -> Step<S> {
        let mut last = Step::explicit(*state);
        for _ in 0..steps {
            last = self.step(body, loads, &last.state, h);
            if !last.converged() {
                break;
            }
        }
        last
    }
}

/// `R` composed with the rotation `exp(φ)`, `R · exp(φ)`.
#[inline]
fn advance<S: Scalar>(attitude: &So3<S>, phi: Vec3<S>) -> So3<S> {
    *attitude * So3::exp(phi)
}
