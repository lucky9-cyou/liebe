//! Rank-revealing row orthogonalization for redundant closures.

use liebe::kinematics::JointId;
use liebe::{Matrix, Scalar, Vector};

use super::{ClosureError, Equation};

/// Orthonormal rows spanning `C` and the minimum-norm solution of `C q̈ = −Ċ q̇`.
pub(super) struct Basis<S, const N: usize> {
    normals: Vec<Vector<S, N>>,
    pub(super) particular: Vector<S, N>,
}

impl<S: Scalar, const N: usize> Basis<S, N> {
    pub(super) fn new(rows: &[Equation<S, N>]) -> Result<Self, ClosureError> {
        let mut basis = Self { normals: Vec::with_capacity(N), particular: Vector::zeros() };
        // The local geometry must be evaluated on the constraint manifold.
        if rows.iter().any(|row| row.residual.abs() > S::EPSILON.sqrt() * row.scale) {
            return Err(ClosureError::OpenLoop);
        }
        let scale =
            liebe::linalg::max_abs(rows.iter().map(|row| row.jacobian.max_abs() / row.scale));
        if !scale.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        if scale == S::ZERO {
            return Ok(basis);
        }

        // Pivot on the largest remaining row. An exact planar ball joint, for
        // instance, contributes two independent equations instead of three.
        let mut remaining: Vec<_> = rows
            .iter()
            .map(|row| {
                // For tiny rods, Ċq̇ / ℓ can overflow even when Ċq̇ / (ℓ s)
                // is representable. Combine the scales before dividing.
                let divisor = row.scale * scale;
                let normalize = |x: S| {
                    if divisor >= S::MIN_POSITIVE && divisor.is_finite() {
                        x / divisor
                    } else {
                        (x / row.scale) / scale
                    }
                };
                (row.jacobian.map(normalize), normalize(-row.curvature))
            })
            .collect();
        while basis.normals.len() < N {
            let mut pivot = None;
            // Squared rank threshold, relative to the largest coefficient of C.
            let mut largest = S::EPSILON;
            for (i, (row, _)) in remaining.iter().enumerate() {
                let squared = row.norm_squared();
                if squared > largest {
                    largest = squared;
                    pivot = Some(i);
                }
            }
            let Some(i) = pivot else { break };
            let (row, rhs) = remaining.swap_remove(i);
            let length = largest.sqrt();
            let normal = row * (S::ONE / length);
            let target = rhs / length;
            if !target.is_finite() {
                return Err(ClosureError::NonFinite);
            }
            basis.normals.push(normal);
            basis.particular += normal * target;
            for (other, value) in &mut remaining {
                // Reorthogonalization keeps redundant near-parallel rows harmless.
                for _ in 0..2 {
                    let weight = other.dot(&normal);
                    *other -= normal * weight;
                    *value -= target * weight;
                }
            }
        }
        Ok(basis)
    }

    /// `P = I − Σ uᵢ uᵢᵀ`, independent of the row ordering.
    pub(super) fn projector(&self) -> Matrix<S, N, N> {
        self.normals.iter().fold(Matrix::identity(), |p, u| p - u.outer(u))
    }

    /// Unit direction and length of `(I − Σ uᵢ uᵢᵀ)eⱼ` for an independent coordinate.
    fn projected_coordinate(&self, j: usize) -> Option<(Vector<S, N>, S)> {
        let mut row = Vector::unit(j);
        for _ in 0..2 {
            for u in &self.normals {
                let coefficient = row.dot(u);
                row -= *u * coefficient;
            }
        }
        let squared = row.norm_squared();
        // As in the closure rank test, here relative to the unit coordinate.
        if squared <= S::EPSILON {
            return None;
        }
        let length = squared.sqrt();
        Some((row * (S::ONE / length), length))
    }

    /// Completes an orthonormal basis with vectors spanning `ker C`.
    pub(super) fn tangent(mut self) -> Vec<Vector<S, N>> {
        let rank = self.normals.len();
        for j in 0..N {
            if self.normals.len() == N {
                break;
            }
            if let Some((direction, _)) = self.projected_coordinate(j) {
                self.normals.push(direction);
            }
        }
        self.normals.split_off(rank)
    }

    /// Enforce each actuator row of `T` along a direction orthogonal to all earlier rows.
    pub(super) fn actuation<const A: usize>(
        mut self,
        driven: [JointId; A],
    ) -> Result<Matrix<S, N, A>, ClosureError> {
        if self.normals.len() + A != N {
            return Err(ClosureError::SingularActuation);
        }
        let mut t = Matrix::zeros();
        for (i, drive) in driven.into_iter().enumerate() {
            let j = drive.index();
            if j >= N {
                return Err(ClosureError::UnknownLink);
            }
            let (direction, length) =
                self.projected_coordinate(j).ok_or(ClosureError::SingularActuation)?;
            self.normals.push(direction);
            let error = Vector::unit(i) - Vector(t[j]);
            t += direction.outer(&error) * (S::ONE / length);
        }
        if !t.max_abs().is_finite() {
            return Err(ClosureError::NonFinite);
        }
        Ok(t)
    }
}
