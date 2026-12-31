//! Explicit Lie-group Runge–Kutta methods: Munthe-Kaas (RK-MK) and Crouch–Grossman.
//!
//! Both integrate the attitude on `SO(3)` and the momenta and position in `ℝ³`.
//!
//! - RK-MK writes `R(t) = R_k exp(σ(t))` and integrates `σ̇ = J_r(σ)⁻¹ Ω` with classical RK4
//!   in the Lie algebra. The exact right Jacobian keeps the full fourth order.
//! - Crouch–Grossman composes frozen flows, `R_{k+1} = R_k ∏ exp(h bⱼ Ωⱼ)`, with the
//!   third-order coefficients of Crouch & Grossman (1993). It needs no Jacobian at all.

use super::{Integrator, Loads, RigidBody, State, Step, advance};
use crate::{LieJacobian, Scalar, So3, Vec3};

/// The classical fourth-order Runge–Kutta–Munthe-Kaas method.
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RkMk4;

/// The third-order Crouch–Grossman method.
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrouchGrossman3;

/// The time derivative of `(σ or R, x, Π, p)` at one stage.
#[derive(Clone, Copy)]
struct Rate<S: Scalar> {
    /// Body angular velocity `Ω`.
    omega: Vec3<S>,
    velocity: Vec3<S>,
    torque_rate: Vec3<S>,
    force: Vec3<S>,
}

/// Evaluates the equations of motion at `(R, x, Π, p)`.
fn rate<S: Scalar>(body: &RigidBody<S>, loads: &impl Loads<S>, state: &State<S>) -> Rate<S> {
    let omega = body.angular_velocity(state);
    let wrench = loads.wrench(&state.attitude, &state.position);
    Rate {
        omega,
        velocity: state.linear_momentum * (S::ONE / body.mass()),
        torque_rate: state.angular_momentum.cross(&omega) + wrench.torque,
        force: wrench.force,
    }
}

/// `x + Σ aⱼ kⱼ` for the Euclidean parts of a state, with the step size folded into `aⱼ`.
fn euclidean<S: Scalar>(
    base: &State<S>,
    stages: impl IntoIterator<Item = (S, Rate<S>)>,
) -> (Vec3<S>, Vec3<S>, Vec3<S>) {
    stages
        .into_iter()
        .fold((base.position, base.angular_momentum, base.linear_momentum), |(x, pi, p), (a, k)| {
            (x + k.velocity * a, pi + k.torque_rate * a, p + k.force * a)
        })
}

impl<S: Scalar> Integrator<S> for RkMk4 {
    fn step(&self, body: &RigidBody<S>, loads: &impl Loads<S>, state: &State<S>, h: S) -> Step<S> {
        let half = S::HALF * h;
        // Stage i sits at σ = h Σ aᵢⱼ σ̇ⱼ, and its algebra rate is σ̇ = J_r(σ)⁻¹ Ω.
        let at = |sigma: Vec3<S>, stages: &[(S, Rate<S>)]| {
            let (position, angular_momentum, linear_momentum) =
                euclidean(state, stages.iter().copied());
            let attitude = advance(&state.attitude, sigma);
            let k =
                rate(body, loads, &State { attitude, position, angular_momentum, linear_momentum });
            (So3::right_jacobian_inv(sigma) * k.omega, k)
        };

        let (s1, k1) = at(Vec3::zeros(), &[]);
        let (s2, k2) = at(s1 * half, &[(half, k1)]);
        let (s3, k3) = at(s2 * half, &[(half, k2)]);
        let (s4, k4) = at(s3 * h, &[(h, k3)]);

        let sixth = h / S::lit(6.0);
        let third = h / S::lit(3.0);
        let sigma = (s1 + s4) * sixth + (s2 + s3) * third;
        let (position, angular_momentum, linear_momentum) =
            euclidean(state, [(sixth, k1), (third, k2), (third, k3), (sixth, k4)]);
        let attitude = advance(&state.attitude, sigma);
        Step::explicit(State { attitude, position, angular_momentum, linear_momentum })
    }
}

/// Crouch–Grossman (1993) third-order tableau.
const CG3_A: [[f64; 2]; 3] = [[0.0, 0.0], [0.75, 0.0], [119.0 / 216.0, 17.0 / 108.0]];
const CG3_B: [f64; 3] = [13.0 / 51.0, -2.0 / 3.0, 24.0 / 17.0];

impl<S: Scalar> Integrator<S> for CrouchGrossman3 {
    fn step(&self, body: &RigidBody<S>, loads: &impl Loads<S>, state: &State<S>, h: S) -> Step<S> {
        // Each stage, and the update, flows along the frozen body velocities in turn.
        let flow = |weights: &[f64], rates: &[Rate<S>]| {
            let stages = weights.iter().zip(rates).map(|(&w, k)| (S::lit(w) * h, *k));
            let attitude =
                stages.clone().fold(state.attitude, |r, (a, k)| advance(&r, k.omega * a));
            let (position, angular_momentum, linear_momentum) = euclidean(state, stages);
            State { attitude, position, angular_momentum, linear_momentum }
        };

        let mut rates = [rate(body, loads, state); 3];
        for i in 1..3 {
            rates[i] = rate(body, loads, &flow(&CG3_A[i][..i], &rates[..i]));
        }
        Step::explicit(flow(&CG3_B, &rates))
    }
}
