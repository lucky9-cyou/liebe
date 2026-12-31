//! Constrained dynamics in the tangent space of a closed mechanism.

use liebe::dynamics::multibody::{Multibody, SpatialInertia, Workspace};
use liebe::{Matrix, Scalar, Vec3, Vector};

use super::{Basis, ClosedChain, ClosureError, Equation};
use crate::DenseLdlt;

/// The dynamics of a closed mechanism under a uniform gravitational field.
///
/// Reuse a mutable instance across time steps. Construction allocates the
/// scratch buffers once. Clones have independent buffers for parallel solves.
#[must_use]
#[derive(Debug)]
pub struct ClosedDynamics<'a, S: Scalar, const N: usize> {
    mechanism: &'a ClosedChain<S, N>,
    bodies: Multibody<S>,
    workspace: Workspace<S>,
    rows: Vec<Equation<S, N>>,
    basis: Basis<S, N>,
}

impl<S: Scalar, const N: usize> Clone for ClosedDynamics<'_, S, N> {
    fn clone(&self) -> Self {
        // A freshly constructed instance has empty buffers. Cloning those
        // vectors directly would lose their capacity on the first step.
        Self::new(self.mechanism, self.bodies.clone())
    }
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
        ClosedDynamics::new(self, Multibody::new(&self.tree, inertias, gravity))
    }
}

impl<'a, S: Scalar, const N: usize> ClosedDynamics<'a, S, N> {
    fn new(mechanism: &'a ClosedChain<S, N>, bodies: Multibody<S>) -> Self {
        // A weld has six scalar rows, the most of any closure.
        let capacity = 6 * mechanism.loops.len();
        Self {
            mechanism,
            workspace: bodies.workspace(),
            bodies,
            rows: Vec::with_capacity(capacity),
            basis: Basis::with_capacity(&mechanism.tree, capacity),
        }
    }

    /// `M q̈ + h = τ + Cᵀλ` and `C q̈ = −Ċ q̇` for an assembled configuration.
    ///
    /// With `q̈ = a₀ + Z z` and `Z` spanning `ker C`, solve
    /// `(Zᵀ M Z) z = Zᵀ(τ − h − M a₀)`. This keeps redundant closures and allows
    /// links with zero inertia if the mechanism still has positive inertia on
    /// every free motion. Joint stops and impacts are outside this bilateral model.
    /// The solve uses fixed-size matrices and reuses the workspace without allocation.
    ///
    /// # Errors
    /// An open or non-finite state, a velocity or acceleration inconsistent with
    /// closure, or a singular reduced mass matrix.
    pub fn forward_dynamics(
        &mut self,
        q: &Vector<S, N>,
        velocity: &Vector<S, N>,
        torque: &Vector<S, N>,
    ) -> Result<ConstrainedAcceleration<S, N>, ClosureError> {
        self.mechanism.equations_into(q, velocity, &mut self.rows)?;
        self.basis.update(&self.rows)?;
        for row in &self.rows {
            row.check_rate(velocity, S::ZERO)?;
        }

        let mut mass = Matrix::zeros();
        let mut bias = Vector::zeros();
        self.bodies.mass_matrix_into(&mut self.workspace, q.as_slice(), mass.as_flattened_mut());
        self.bodies.inverse_dynamics_into(
            &mut self.workspace,
            q.as_slice(),
            velocity.as_slice(),
            &[S::ZERO; N],
            None,
            bias.as_mut_slice(),
        );
        let applied = *torque - bias;
        if !mass.max_abs().is_finite() || !applied.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        let acceleration = self.basis.acceleration(&mass, applied)?;
        let reaction = mass * acceleration - applied;
        if !acceleration.is_finite() || !reaction.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        // At a singular configuration a dropped row can still forbid a motion
        // at second order, such as rotation through a dead-centre linkage.
        for row in &self.rows {
            row.check_rate(&acceleration, row.curvature)?;
        }
        Ok(ConstrainedAcceleration { acceleration, reaction })
    }
}

impl<S: Scalar, const N: usize> Basis<S, N> {
    /// `q̈ = a₀ + Z (Zᵀ M Z)⁻¹ Zᵀ (τ − h − M a₀)`.
    fn acceleration(
        &mut self,
        mass: &Matrix<S, N, N>,
        applied: Vector<S, N>,
    ) -> Result<Vector<S, N>, ClosureError> {
        let particular = self.particular;
        let tangent = self.tangent();
        let rhs = applied - *mass * particular;
        let mut reduced = Matrix::<S, N, N>::zeros();
        let mut forces = Vector::zeros();
        for (j, &z) in tangent.iter().enumerate() {
            let momentum = *mass * z;
            forces[j] = z.dot(&rhs);
            // LDLᵀ reads only the lower triangle of the free block.
            for (i, axis) in tangent.iter().enumerate().skip(j) {
                reduced[i][j] = axis.dot(&momentum);
            }
        }
        let rates = DenseLdlt::solve_leading(&reduced, tangent.len(), forces)
            .map_err(|_| ClosureError::SingularInertia)?;
        Ok(tangent.iter().zip(rates.iter()).fold(particular, |a, (&z, &rate)| a + z * rate))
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
