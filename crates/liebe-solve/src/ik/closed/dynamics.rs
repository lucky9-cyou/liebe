//! Constrained dynamics in the tangent space of a closed mechanism.

use liebe::dynamics::multibody::{Multibody, SpatialInertia};
use liebe::{Matrix, Scalar, Vec3, Vector};

use super::{Basis, ClosedChain, ClosureError, Equation};
use crate::{DenseLdlt, LinearSolver, SymmetricMatrix};

/// The dynamics of a closed mechanism under a uniform gravitational field.
#[must_use]
#[derive(Clone, Debug)]
pub struct ClosedDynamics<'a, S: Scalar, const N: usize> {
    mechanism: &'a ClosedChain<S, N>,
    bodies: Multibody<S>,
}

/// A constrained acceleration and the generalized reaction `Cᵀλ`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstrainedAcceleration<S, const N: usize> {
    acceleration: Vector<S, N>,
    reaction: Vector<S, N>,
}

impl<S: Scalar, const N: usize> ConstrainedAcceleration<S, N> {
    /// Joint accelerations `q̈` in tree order.
    pub const fn acceleration(&self) -> Vector<S, N> {
        self.acceleration
    }

    /// Joint forces `M q̈ + h − τ` exerted by the ideal constraints.
    pub const fn reaction(&self) -> Vector<S, N> {
        self.reaction
    }
}

impl<S: Scalar, const N: usize> ClosedChain<S, N> {
    /// Attaches one inertia per tree link and gravity in the space frame.
    pub fn dynamics(
        &self,
        inertias: &[SpatialInertia<S>; N],
        gravity: Vec3<S>,
    ) -> ClosedDynamics<'_, S, N> {
        ClosedDynamics { mechanism: self, bodies: Multibody::new(&self.tree, inertias, gravity) }
    }
}

impl<S: Scalar, const N: usize> ClosedDynamics<'_, S, N> {
    /// `M q̈ + h = τ + Cᵀλ` and `C q̈ = −Ċ q̇` for an assembled configuration.
    ///
    /// With `q̈ = a₀ + Z z` and `Z` spanning `ker C`, solve
    /// `(Zᵀ M Z) z = Zᵀ(τ − h − M a₀)`. This keeps redundant closures and allows
    /// links with zero inertia if the mechanism still has positive inertia on
    /// every free motion. Joint stops and impacts are outside this bilateral model.
    ///
    /// # Errors
    /// An open or non-finite state, a velocity or acceleration inconsistent with
    /// closure, or a singular reduced mass matrix.
    pub fn forward_dynamics(
        &self,
        q: &Vector<S, N>,
        velocity: &Vector<S, N>,
        torque: &Vector<S, N>,
    ) -> Result<ConstrainedAcceleration<S, N>, ClosureError> {
        let rows = self.mechanism.equations(q, velocity)?;
        let basis = Basis::new(&self.mechanism.tree, &rows)?;
        for row in &rows {
            row.check_rate(velocity, S::ZERO)?;
        }
        let entries = self.bodies.mass_matrix(&q.0);
        let mass = Matrix::<S, N, N>::from_fn(|i, j| entries[i * N + j]);
        let bias = self.bodies.bias_forces(&q.0, &velocity.0);
        let applied = *torque - Vector::from_fn(|j| bias[j]);
        if !mass.max_abs().is_finite() || !applied.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        let particular = basis.particular;
        let tangent = basis.tangent();
        let free = tangent.len();
        let mut reduced = SymmetricMatrix::zeros(free);
        let rhs = applied - mass * particular;
        let mut forces = Vec::with_capacity(free);
        for (j, z) in tangent.iter().enumerate() {
            let momentum = mass * *z;
            forces.push(z.dot(&rhs));
            for (i, axis) in tangent.iter().enumerate() {
                reduced[(i, j)] = axis.dot(&momentum);
            }
        }
        let mut rates = vec![S::ZERO; free];
        DenseLdlt::new()
            .solve(&reduced, &vec![S::ZERO; free], &forces, &mut rates)
            .map_err(|_| ClosureError::SingularInertia)?;
        let acceleration = tangent.iter().zip(rates).fold(particular, |a, (&z, rate)| a + z * rate);
        let reaction = mass * acceleration - applied;
        if !acceleration.is_finite() || !reaction.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        // At a singular configuration a dropped row can still forbid a motion
        // at second order, such as rotation through a dead-centre linkage.
        for row in &rows {
            row.check_rate(&acceleration, row.curvature)?;
        }
        Ok(ConstrainedAcceleration { acceleration, reaction })
    }
}

impl<S: Scalar, const N: usize> Equation<S, N> {
    /// Checks `C x + b = 0` for a velocity or an acceleration.
    fn check_rate(&self, motion: &Vector<S, N>, bias: S) -> Result<(), ClosureError> {
        let residual = self.jacobian.dot(motion) + bias;
        let scale = self.jacobian.map(S::abs).dot(&motion.map(S::abs)) + bias.abs();
        if !residual.is_finite() || !scale.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        if residual.abs() > S::EPSILON.sqrt() * self.scale + S::EPSILON.sqrt() * scale {
            return Err(ClosureError::InconsistentMotion);
        }
        Ok(())
    }
}
