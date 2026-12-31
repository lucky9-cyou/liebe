//! The Lie-group variational integrator of Lee, Leok and McClamroch (2005, 2007).
//!
//! With the nonstandard inertia `J_d = ½ tr(J) I − J`, one step reads
//!
//! ```text
//! (F J_d − J_d Fᵀ)^∨ = h Π_k + (h²/2) τ_k             (implicit in F ∈ SO(3))
//! R_{k+1} = R_k F
//! Π_{k+1} = Fᵀ Π_k + (h/2) Fᵀ τ_k + (h/2) τ_{k+1}
//! x_{k+1} = x_k + (h/m)(p_k + (h/2) f_k)
//! p_{k+1} = p_k + (h/2)(f_k + f_{k+1})
//! ```
//!
//! The implicit equation is solved by Newton's method on the Cayley parameter `φ`, with
//! `F = (I + φ̂)(I − φ̂)⁻¹`, which turns it into the polynomial
//!
//! ```text
//! G(φ) = g + g × φ + (g·φ) φ − 2 J φ = 0,   g = h Π_k + (h²/2) τ_k
//! ```
//!
//! with the closed-form Jacobian `∂G/∂φ = ĝ + (g·φ) I + φ gᵀ − 2J`. The Cayley map is used
//! instead of `exp` because both `G` and its Jacobian are polynomial, so each Newton
//! iteration needs no transcendental function. `F` is the unit quaternion `(1, φ)/√(1 + |φ|²)`,
//! which is exactly on `SO(3)`. The Cayley parameter covers rotations below a half turn per
//! step, which any sensible step size satisfies.

use super::{Integrator, Loads, RigidBody, State, Step};
use crate::{LieGroup, Mat3, Scalar, So3, Vec3};

/// The second-order Lie-group variational integrator.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lgvi<S: Scalar> {
    /// Relative tolerance on the Newton update, `|Δφ| ≤ tolerance · (1 + |φ|)`.
    pub tolerance: S,
    /// Newton iteration cap per step.
    pub max_iterations: u32,
}

impl<S: Scalar> Default for Lgvi<S> {
    /// A tolerance of `16 ε`, a few rounding errors of the `O(1)` Cayley parameter, and at
    /// most 32 iterations; quadratic convergence usually needs 2–4.
    fn default() -> Self {
        Self { tolerance: S::lit(16.0) * S::EPSILON, max_iterations: 32 }
    }
}

impl<S: Scalar> Integrator<S> for Lgvi<S> {
    fn step(&self, body: &RigidBody<S>, loads: &impl Loads<S>, state: &State<S>, h: S) -> Step<S> {
        let half_h = S::HALF * h;
        let now = loads.wrench(&state.attitude, &state.position);

        let g = (state.angular_momentum + now.torque * half_h) * h;
        let (phi, iterations, converged) = self.solve_cayley(&body.inertia(), &g);
        let f = So3::from_quaternion([S::ONE, phi[0], phi[1], phi[2]]);

        let attitude = state.attitude * f;
        let position =
            state.position + (state.linear_momentum + now.force * half_h) * (h / body.mass());
        let next = loads.wrench(&attitude, &position);

        let f_inverse = f.inverse();
        let angular_momentum =
            f_inverse * (state.angular_momentum + now.torque * half_h) + next.torque * half_h;
        let linear_momentum = state.linear_momentum + (now.force + next.force) * half_h;

        let state = State { attitude, position, angular_momentum, linear_momentum };
        Step { state, iterations, converged }
    }
}

impl<S: Scalar> Lgvi<S> {
    /// Solves `G(φ) = 0` by Newton's method from the linearized guess `φ₀ = (2J)⁻¹ g`.
    fn solve_cayley(&self, inertia: &Mat3<S>, g: &Vec3<S>) -> (Vec3<S>, u32, bool) {
        let two_j = *inertia * S::TWO;
        let mut phi = solve(&two_j, g);
        for iteration in 1..=self.max_iterations {
            let g_dot_phi = g.dot(&phi);
            let residual = *g + g.cross(&phi) + phi * g_dot_phi - two_j * phi;
            let jacobian = g.skew() + Mat3::identity() * g_dot_phi + phi.outer(g) - two_j;
            let delta = solve(&jacobian, &residual);
            phi -= delta;
            if !delta.norm().is_finite() {
                return (phi, iteration, false);
            }
            if delta.norm() <= self.tolerance * (S::ONE + phi.norm()) {
                return (phi, iteration, true);
            }
        }
        (phi, self.max_iterations, false)
    }
}

/// Solves `M x = b` for a 3×3 `M` by Cramer's rule on its columns.
#[inline]
fn solve<S: Scalar>(m: &Mat3<S>, b: &Vec3<S>) -> Vec3<S> {
    let (c0, c1, c2) = (m.column(0), m.column(1), m.column(2));
    let inv_det = S::ONE / c0.dot(&c1.cross(&c2));
    Vec3::new(b.dot(&c1.cross(&c2)), c0.dot(&b.cross(&c2)), c0.dot(&c1.cross(b))) * inv_det
}
