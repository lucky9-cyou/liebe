//! Strict task priorities with the same hard constraints at every level.

use liebe_core::{Scalar, Vector};

use super::qp::Equalities;
use super::{DifferentialError, DifferentialIk, Objective};

/// Tasks sharing one priority and trading errors according to their weights.
pub type Level<'a, S, const N: usize> = &'a [Objective<'a, S, N>];

impl<S: Scalar, const N: usize> DifferentialIk<'_, S, N> {
    /// Solve highest priority first, locking each achieved task velocity `Jᵢ vᵢ`.
    ///
    /// Every lower level must satisfy `Jᵢ v = Jᵢ vᵢ` for each positive-weight task
    /// above it. This preserves the full residual even for a blocked or unreachable
    /// target. Regularization picks a velocity at each level, but only task rows
    /// become equalities. Set [`damping`](Self::damping) to zero for unregularized
    /// least squares. With no levels the solve only enforces the hard constraints.
    ///
    /// ```
    /// use liebe::{Se3, Vector, Vec3};
    /// use liebe::kinematics::{Chain, Screw};
    /// use liebe::kinematics::differential::{DifferentialIk, DifferentialError};
    ///
    /// let joint = Screw::prismatic(Vec3::unit(0));
    /// let arm = Chain::new([joint, joint], Se3::IDENTITY);
    /// let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64).damping(0.0);
    /// let hold_tip = step.linearize(&Se3::IDENTITY);
    /// let extend_first = step.linearize(&Vector([1.0, 0.0]));
    /// let v = step.solve_hierarchy(&[
    ///     &[hold_tip.objective()],
    ///     &[extend_first.objective()],
    /// ])?;
    /// assert!((v - Vector([0.5, -0.5])).norm() < 1e-14);
    /// # Ok::<(), DifferentialError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DifferentialError`] for invalid inputs, infeasible constraints,
    /// or a numerical failure while solving a level or preserving earlier tasks.
    pub fn solve_hierarchy(
        &self,
        levels: &[Level<'_, S, N>],
    ) -> Result<Vector<S, N>, DifferentialError> {
        let Some((last, higher)) = levels.split_last() else {
            return self.solve(&[]).map(|(v, _)| v);
        };
        let bounds = self.bounds()?;
        let mut locked = Equalities::new();
        let mut initial = None;
        for &tasks in higher {
            let v =
                self.minimize(tasks, &bounds, locked.as_slice(), initial.as_ref(), |_, _| {})?.x();
            initial = Some(v);
            // Keep the rows in the active set so the same solver handles box and
            // coupled constraints. An orthonormal basis stores at most N rows,
            // even when several tasks constrain exactly the same motion.
            for task in tasks.iter().filter(|task| task.weight > S::ZERO) {
                for &row in task.jacobian {
                    let j = Vector(row);
                    locked.insert_through(j, &v)?;
                }
            }
        }
        Ok(self.minimize(last, &bounds, locked.as_slice(), initial.as_ref(), |_, _| {})?.x())
    }
}
