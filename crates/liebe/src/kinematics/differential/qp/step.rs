//! Reduced quadratic on the current face.

use liebe_core::linalg::{LdltError, PivotedLdlt, compensated_dot};
use liebe_core::{Matrix, Scalar, Vector};

use super::{Active, QpError, Step, absolute_product, precision};

impl<S: Scalar, const N: usize> Active<S, N> {
    /// `B H Bᵀ` for free rows `Bᵢ = Qᵢ / sᵢ`, with `sᵢ² = |Qᵢ| |H| |Qᵢ|ᵀ`.
    /// The absolute values protect the scale when projection nearly cancels a row.
    fn reduced_hessian(&self, h: &Matrix<S, N, N>) -> (Matrix<S, N, N>, Vector<S, N>) {
        let mut reduced = Matrix::zeros();
        let mut scale = Vector::zeros();
        for i in self.rank..N {
            let z = Vector(self.q[i]);
            let hz = *h * z;
            let magnitude = if self.rank == 0 {
                h[i][i].abs()
            } else {
                let absolute = z.map(S::abs);
                absolute.dot(&absolute_product(h, &absolute))
            };
            scale[i] = if magnitude > S::ZERO { magnitude.sqrt() } else { S::ONE };
            for j in self.rank..=i {
                reduced[i][j] = Vector(self.q[j]).dot(&hz) / scale[i] / scale[j];
            }
        }
        (reduced, scale)
    }

    /// `L D Lᵀ p = −B ∇f` in pivot order, with `B H Bᵀ = L D Lᵀ`.
    pub(super) fn step(
        &mut self,
        h: &Matrix<S, N, N>,
        gradient: &Vector<S, N>,
        gradient_scale: &Vector<S, N>,
        g_error: &Vector<S, N>,
        reblocked: bool,
    ) -> Result<Step<S, N>, QpError> {
        if self.rank == 0 {
            self.q = Matrix::identity();
        }
        let (reduced, mut scale) = self.reduced_hessian(h);
        let mut rhs = Vector::zeros();
        let mut error = Vector::zeros();
        let tolerance = precision::<S, N>();
        for i in self.rank..N {
            let z = Vector(self.q[i]);
            rhs[i] = -z.dot(gradient) / scale[i];
            error[i] = tolerance * z.map(S::abs).dot(gradient_scale) / scale[i];
        }
        if !rhs.is_finite() {
            return Err(QpError::NumericalFailure);
        }

        let factor =
            PivotedLdlt::try_trailing(reduced, self.rank, tolerance).map_err(|e| match e {
                LdltError::Indefinite => QpError::NonConvex,
                LdltError::NonFinite | LdltError::InvalidArgument => QpError::NumericalFailure,
            })?;
        factor.permute(&mut self.q);
        factor.permute(&mut scale);
        factor.permute(&mut rhs);
        factor.permute(&mut error);
        factor.solve_lower_with_error(&mut rhs, &mut error);
        if !rhs.is_finite() || !error.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        let system = Reduced { active: self, h, factor: &factor, scale, rhs, error };
        system.newton_or_ray(gradient, gradient_scale, g_error, reblocked)
    }
}

/// `D Lᵀ p = rhs` with a componentwise error bound on `rhs = −L⁻¹ B ∇f`.
struct Reduced<'a, S, const N: usize> {
    active: &'a Active<S, N>,
    h: &'a Matrix<S, N, N>,
    factor: &'a PivotedLdlt<S, N>,
    scale: Vector<S, N>,
    rhs: Vector<S, N>,
    error: Vector<S, N>,
}

impl<S: Scalar, const N: usize> Reduced<'_, S, N> {
    /// Positive pivots follow the working rows and precede the kernel.
    const fn pivots(&self) -> core::ops::Range<usize> {
        self.active.rank..self.active.rank + self.factor.rank()
    }

    /// `d = Bᵀ p`, the face minimizer or a descent direction along the kernel.
    fn newton_or_ray(
        &self,
        gradient: &Vector<S, N>,
        gradient_scale: &Vector<S, N>,
        g_error: &Vector<S, N>,
        reblocked: bool,
    ) -> Result<Step<S, N>, QpError> {
        let ray = self.kernel_descent(gradient, gradient_scale, g_error)?;
        let coordinates = if ray {
            // A blocker of one basis vector can obscure descent in the other
            // flat directions. Move along the full reduced descent.
            let mut descent = self.rhs;
            descent[self.pivots()].fill(S::ZERO);
            let length = descent.max_abs();
            for v in &mut descent[self.pivots().end..] {
                *v /= length;
            }
            descent
        } else {
            self.factor.solve_diagonal(self.rhs)
        };
        let direction = self.back_substitute(coordinates);
        if !direction.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        // Only an immediate reblock after a release needs full propagation.
        // Applying the bound unconditionally could hide a weak negative multiplier.
        let correction_error =
            if reblocked && !ray { self.correction_error() } else { Vector::zeros() };
        Ok(Step { direction, ray, correction_error })
    }

    /// A nonzero slope on `ker(B H Bᵀ)` precludes a finite face minimum.
    fn kernel_descent(
        &self,
        gradient: &Vector<S, N>,
        gradient_scale: &Vector<S, N>,
        g_error: &Vector<S, N>,
    ) -> Result<bool, QpError> {
        for index in self.pivots().end..N {
            if self.rhs[index].abs() <= self.error[index] {
                continue;
            }
            if self.factor.rank() == 0 {
                // The entire face is flat, so no positive pivot needs correction.
                let assembly =
                    Vector(self.active.q[index]).map(S::abs).dot(g_error) / self.scale[index];
                if !assembly.is_finite() {
                    return Err(QpError::NumericalFailure);
                }
                if self.rhs[index].abs() - self.error[index] <= assembly {
                    continue;
                }
                return Ok(true);
            }
            let z = self.kernel_vector(index)?;
            let slope = gradient.dot(&z);
            let bound = self.error[index]
                + precision::<S, N>() * gradient_scale.dot(&z.map(S::abs))
                + g_error.dot(&z.map(S::abs));
            if !slope.is_finite() || !bound.is_finite() {
                return Err(QpError::NumericalFailure);
            }
            if slope.abs() > bound {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// A small positive pivot can amplify roundoff enough to rotate a computed
    /// null vector into the range of H. Refine against the original H, keeping
    /// the chosen free kernel coordinate fixed throughout.
    fn kernel_vector(&self, index: usize) -> Result<Vector<S, N>, QpError> {
        let mut z = self.back_substitute(Vector::unit(index));
        if !z.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        // Reuse the positive pivots to remove the projected residual H z.
        // Cap refinement even if the residual stagnates near numerical rank.
        for _ in 0..16 {
            let hz = Vector::from_fn(|i| compensated_dot(Vector(self.h[i]), z));
            let correction = self.forward_substitute(|row| -row.dot(&hz));
            let update = self.back_substitute(self.factor.solve_diagonal(correction));
            z += update;
            if !z.is_finite() {
                return Err(QpError::NumericalFailure);
            }
            if update.max_abs() <= S::EPSILON * z.max_abs() {
                break;
            }
        }
        Ok(z)
    }

    /// `|Q₁ H Bᵀ L⁻ᵀ| D⁻¹ e` bounds the effect of reduced gradient error on `Q₁ H d`.
    fn correction_error(&self) -> Vector<S, N> {
        let mut bound = Vector::zeros();
        let uncertainty = self.factor.solve_diagonal(self.error);
        for k in self.active.fixed..self.active.rank {
            let hq = *self.h * Vector(self.active.q[k]);
            let coupling = self.forward_substitute(|z| z.dot(&hq));
            for i in self.pivots() {
                bound[k] += coupling[i].abs() * uncertainty[i];
            }
        }
        bound
    }

    /// `L⁻¹ B v` on the positive pivots of the scaled free block.
    fn forward_substitute(&self, projection: impl Fn(Vector<S, N>) -> S) -> Vector<S, N> {
        let mut projected = Vector::zeros();
        for i in self.pivots() {
            projected[i] = projection(Vector(self.active.q[i])) / self.scale[i];
        }
        self.factor.solve_lower(projected)
    }

    /// `Bᵀ L⁻ᵀ u` maps the scaled free coordinates to x.
    fn back_substitute(&self, coordinates: Vector<S, N>) -> Vector<S, N> {
        let mut coordinates = self.factor.solve_upper(coordinates);
        for i in self.active.rank..N {
            coordinates[i] /= self.scale[i];
        }
        self.active.free(&coordinates)
    }
}
