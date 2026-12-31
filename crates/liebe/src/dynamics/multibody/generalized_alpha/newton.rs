//! Newton correction for the implicit endpoint acceleration.

use super::{AlphaError, Base, Forcing, GeneralizedAlpha, finite};
use crate::frames::Twist;
use crate::{Scalar, Vector};

impl<S: Scalar> GeneralizedAlpha<'_, S> {
    /// `J Δx = r(x)`, `x ← x − Δx`, updating the Lie algebra increment at the same time.
    pub(super) fn newton(
        &mut self,
        increment: &mut Twist<Base, S>,
        loads: &mut Forcing<'_, S>,
    ) -> Result<(), AlphaError> {
        self.correction.copy_from_slice(&self.residual);
        self.linearize(*increment, loads)?;
        solve(&mut self.jacobian, &mut self.correction, self.scheme.difference.squared())?;
        self.correct(increment);
        Ok(())
    }

    /// `J = I − ∂ABA/∂x`. Differencing the entire trial includes feedback and
    /// the differential of the right exponential for arbitrary loads.
    fn linearize(
        &mut self,
        increment: Twist<Base, S>,
        loads: &mut Forcing<'_, S>,
    ) -> Result<(), AlphaError> {
        let n = self.residual.len();
        for j in 0..n {
            let d = self.scheme.difference * (S::ONE + self.trial.physical[j].abs());
            self.sample(increment, j, d, loads)?;
            for i in 0..n {
                self.jacobian[i * n + j] = self.residual[i];
            }
            self.sample(increment, j, -d, loads)?;
            for i in 0..n {
                let difference = self.jacobian[i * n + j] - self.residual[i];
                let identity = if i == j { S::ONE } else { S::ZERO };
                self.jacobian[i * n + j] = identity - difference / (S::TWO * d);
            }
        }
        Ok(())
    }

    /// `F(x + d eⱼ)` in a separate buffer so each difference starts at the same point.
    fn sample(
        &mut self,
        increment: Twist<Base, S>,
        j: usize,
        d: S,
        loads: &mut Forcing<'_, S>,
    ) -> Result<(), AlphaError> {
        let trial = &self.trial.state;
        self.probe.time = trial.time;
        self.probe.world_from_base = trial.world_from_base;
        self.probe.velocity = trial.velocity;
        self.probe.q.copy_from_slice(&trial.q);
        self.probe.qd.copy_from_slice(&trial.qd);
        let base_dof = self.residual.len() - trial.q.len();
        if let Some(i) = j.checked_sub(base_dof) {
            let (dq, dv) = self.scheme.correction(d);
            self.probe.q[i] += dq;
            self.probe.qd[i] += dv;
        } else {
            let (dq, dv) = self.scheme.correction(Twist::new(Vector::unit(j) * d));
            self.probe.world_from_base = self.current.state.moved(increment + dq);
            self.probe.velocity += dv;
        }
        self.probe.check()?;
        self.dynamics.acceleration(&self.probe, loads, &mut self.residual)
    }

    /// Incremental correction (Brüls et al., Table 1). Rebuilding a small displacement
    /// from large, opposing acceleration terms at every iteration can stall stiff modes.
    fn correct(&mut self, increment: &mut Twist<Base, S>) {
        let state = &mut self.trial.state;
        let base_dof = self.correction.len() - state.q.len();
        for (x, &delta) in self.trial.physical.iter_mut().zip(&self.correction) {
            *x -= delta;
        }
        if base_dof != 0 {
            let dx = Twist::new(Vector::from_fn(|i| self.correction[i]));
            let (dq, dv) = self.scheme.correction(dx);
            *increment -= dq;
            state.world_from_base = self.current.state.moved(*increment);
            state.velocity -= dv;
        }
        for i in 0..state.q.len() {
            let (dq, dv) = self.scheme.correction(self.correction[base_dof + i]);
            state.q[i] -= dq;
            state.qd[i] -= dv;
        }
        self.scheme.filter(&self.current, &mut self.trial);
    }
}

/// In-place elimination with row equilibration and partial pivoting for nonsymmetric feedback.
fn solve<S: Scalar>(matrix: &mut [S], rhs: &mut [S], tolerance: S) -> Result<(), AlphaError> {
    let n = rhs.len();
    finite(matrix)?;
    for i in 0..n {
        let row = &mut matrix[i * n..(i + 1) * n];
        // The identity in J = I − ∂F/∂x sets the minimum scale for a cancelled row.
        let mut largest = S::ZERO;
        for x in row.iter() {
            if x.abs() > largest {
                largest = x.abs();
            }
        }
        let scale = S::ONE + largest;
        for x in row {
            *x /= scale;
        }
        rhs[i] /= scale;
    }
    for j in 0..n {
        let mut pivot = j;
        for i in j + 1..n {
            if matrix[i * n + j].abs() > matrix[pivot * n + j].abs() {
                pivot = i;
            }
        }
        // Reject pivots at or below the finite-difference error floor d².
        if matrix[pivot * n + j].abs() <= tolerance {
            return Err(AlphaError::SingularJacobian);
        }
        rhs.swap(j, pivot);
        for k in j..n {
            matrix.swap(j * n + k, pivot * n + k);
        }
        for i in j + 1..n {
            let factor = matrix[i * n + j] / matrix[j * n + j];
            for k in j + 1..n {
                matrix[i * n + k] -= factor * matrix[j * n + k];
            }
            rhs[i] -= factor * rhs[j];
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            rhs[i] -= matrix[i * n + j] * rhs[j];
        }
        rhs[i] /= matrix[i * n + i];
    }
    finite(rhs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::multibody::{FloatingBase, Multibody, SpatialInertia};
    use crate::frames::{Transform, Wrench};
    use crate::kinematics::Tree;
    use crate::{LieGroup, LieJacobian, Mat3, Matrix, Se3, So3, Vec3, assert_close};

    #[test]
    fn endpoint_derivative_includes_the_full_right_jacobian() {
        let sphere = SpatialInertia::new(1.0_f64, Vec3::zeros(), Mat3::identity());
        let model = FloatingBase::new(Multibody::new(&Tree::new(), &[], Vec3::zeros()), sphere);
        let pose = Transform::new(Se3::new(So3::exp(Vec3::unit(1)), Vec3::unit(0)));
        let v = Twist::from_velocity(Vec3::unit(2), Vec3::new(-0.4, 0.6, 0.9));
        let mut step =
            GeneralizedAlpha::try_floating(&model, 0.0, (pose, &[]), (v, &[]), 0.5, 0.5).unwrap();
        let increment = step.scheme.predict(&step.current, &mut step.trial);
        step.linearize(increment, &mut |state, _, _| {
            // Cancel ω × v so ABA gives [−Rᵀp − v; −ω].
            let (v, omega) = (state.velocity.linear(), state.velocity.angular());
            let offset = state.world_from_base.inverse().get().translation();
            Wrench::from_load(offset - v + omega.cross(&v), -omega)
        })
        .unwrap();

        // D(Rᵀp) = [I, [Rᵀp]×]. At ρ∞ = h = 1/2, ∂δ/∂x = 2/27 and ∂v'/∂x = 5/18.
        let offset = -step.trial.state.world_from_base.inverse().get().translation();
        let mut gradient = Matrix::<_, 6, 6>::zeros();
        gradient.set_block(0, 0, &Mat3::identity());
        gradient.set_block(0, 3, &offset.skew());
        let expected = Matrix::identity() * (1.0 + 5.0 / 18.0)
            + gradient * Se3::right_jacobian(increment.into_inner()) * (2.0 / 27.0);
        let actual = Matrix::from_fn(|i, j| step.jacobian[6 * i + j]);
        // The pose composition, ABA and two samples contribute O(ε^(2/3)) each.
        assert_close!(actual, expected, 16.0 * f64::EPSILON.cbrt().powi(2));
    }
}
