//! Strict task priorities with the same hard constraints at every level.

use liebe_core::{Scalar, Vector};

use super::qp::Equalities;
use super::{DifferentialError, DifferentialIk, Objective, Report};

/// Tasks sharing one priority, with weights that trade off their residuals.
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
    /// Returns the velocity and a [`Report`] with one unweighted residual norm per
    /// level, highest priority first. An empty level contributes a zero norm.
    ///
    /// ```
    /// use liebe::{Se3, Vector, Vec3, assert_close};
    /// use liebe::kinematics::{Chain, Screw};
    /// use liebe::kinematics::differential::{DifferentialIk, DifferentialError};
    ///
    /// let joint = Screw::prismatic(Vec3::unit(0));
    /// let arm = Chain::new([joint, joint], Se3::IDENTITY);
    /// let step = DifferentialIk::new(&arm, &Vector::zeros(), 0.002_f64).damping(0.0);
    /// let hold_tip = step.linearize(&Se3::IDENTITY);
    /// let extend_first = step.linearize(&Vector([1.0, 0.0]));
    /// let (v, report) = step.solve_hierarchy(&[
    ///     &[hold_tip.objective()],
    ///     &[extend_first.objective()],
    /// ])?;
    /// // Two projections with short dot products on unit-scale velocities.
    /// assert_close!((v - Vector([0.5, -0.5])).norm(), 0.0, 32.0 * f64::EPSILON);
    /// assert_eq!(report.task_residuals(), Vector([0.0, 1.0]));
    /// # Ok::<(), DifferentialError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DifferentialError`] for invalid inputs, infeasible constraints,
    /// or a numerical failure while solving a level or preserving earlier tasks.
    pub fn solve_hierarchy<const L: usize>(
        &self,
        levels: &[Level<'_, S, N>; L],
    ) -> Result<(Vector<S, N>, Report<S, L>), DifferentialError> {
        let bounds = self.bounds()?;
        let mut locked = Equalities::new();
        let mut initial = None;
        let mut residuals = Vector::zeros();
        let mut iterations = 0;
        let mut higher = levels.iter().copied();
        // Even an empty hierarchy needs one QP to enforce the hard constraints.
        let last = higher.next_back().unwrap_or_default();
        for (tasks, norm) in higher.zip(residuals.iter_mut()) {
            let (solution, Vector([residual])) =
                self.minimize(&[tasks], &bounds, locked.as_slice(), initial.as_ref())?;
            *norm = residual;
            iterations += solution.iterations();
            let v = solution.x();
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
        let (solution, Vector([residual])) =
            self.minimize(&[last], &bounds, locked.as_slice(), initial.as_ref())?;
        if let Some(norm) = residuals.last_mut() {
            *norm = residual;
        }
        let report = Report {
            residuals,
            active_count: solution.active_count(),
            iterations: iterations + solution.iterations(),
        };
        Ok((solution.x(), report))
    }
}
