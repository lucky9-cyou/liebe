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
///
/// A failed linear solve returns the input state with [`Step::converged`] false.
/// At the iteration cap the step uses the last finite approximation and also
/// reports non-convergence.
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
        let now = loads.load(&state.attitude, &state.position);

        // G is homogeneous in (J, Π, τ). Protect h Π for subnormal moments
        // and 2J for moments near the largest finite value.
        let inertia = body.inertia();
        let largest = inertia.max_abs();
        let scale = if largest < S::MIN_POSITIVE {
            S::ONE / S::MIN_POSITIVE
        } else if largest > S::MAX * S::HALF {
            S::HALF
        } else {
            S::ONE
        };
        // For small steps scale h/2 instead of τ. Either τ / MIN_POSITIVE
        // or the unscaled half impulse can lie outside the floating-point range.
        let half_impulse = |torque: Vec3<S>| {
            if scale > S::ONE && half_h.abs() < S::ONE {
                torque * ((scale * S::HALF) * h)
            } else {
                torque * scale * half_h
            }
        };
        let half_momentum = state.angular_momentum + now.torque * half_h;
        let scaled_half_momentum = state.angular_momentum * scale + half_impulse(now.torque);
        let g = if scale > S::ONE && !scaled_half_momentum.is_finite() {
            // The product h Π may fit even when scaling Π alone overflows.
            half_momentum * (scale * h)
        } else {
            scaled_half_momentum * h
        };
        let (phi, iterations, converged) = match self.solve_cayley(inertia * scale, g) {
            Ok(solution) => solution,
            Err(iterations) => return Step { state: *state, iterations, converged: false },
        };
        let [x, y, z] = phi.0;
        let Some(f) = So3::try_from_quaternion([S::ONE, x, y, z]) else {
            return Step { state: *state, iterations, converged: false };
        };

        let attitude = state.attitude * f;
        let position =
            state.position + (state.linear_momentum + now.force * half_h) * (h / body.mass());
        let next = loads.load(&attitude, &position);

        let f_inverse = f.inverse();
        let mut angular_momentum = f_inverse * half_momentum + next.torque * half_h;
        if scale > S::ONE {
            // Round subnormal impulses only after adding both halves. The
            // second torque can be too large to scale even if the first fits.
            let scaled = f_inverse * scaled_half_momentum + half_impulse(next.torque);
            // Only the overflowing component needs its unscaled value.
            angular_momentum = scaled.zip_map(angular_momentum, |p, unscaled| {
                if p.is_finite() { p * S::MIN_POSITIVE } else { unscaled }
            });
        }
        let linear_momentum = state.linear_momentum + (now.force + next.force) * half_h;

        let state = State { attitude, position, angular_momentum, linear_momentum };
        Step { state, iterations, converged }
    }
}

impl<S: Scalar> Lgvi<S> {
    /// Solves `G(φ) = 0` by Newton's method from the linearized guess `φ₀ = (2J)⁻¹ g`.
    fn solve_cayley(&self, inertia: Mat3<S>, g: Vec3<S>) -> Result<(Vec3<S>, u32, bool), u32> {
        let two_j = inertia * S::TWO;
        let mut phi = two_j.solve(g).ok_or(0_u32)?;
        for iteration in 1..=self.max_iterations {
            let g_dot_phi = g.dot(&phi);
            let residual = g + g.cross(&phi) + phi * g_dot_phi - two_j * phi;
            let jacobian = g.skew() + Mat3::identity() * g_dot_phi + phi.outer(&g) - two_j;
            let delta = jacobian.solve(residual).ok_or(iteration)?;
            phi -= delta;
            let (update, magnitude) = (delta.norm(), phi.norm());
            if !update.is_finite() || !magnitude.is_finite() {
                return Err(iteration);
            }
            if update <= self.tolerance * (S::ONE + magnitude) {
                return Ok((phi, iteration, true));
            }
        }
        Ok((phi, self.max_iterations, false))
    }
}
