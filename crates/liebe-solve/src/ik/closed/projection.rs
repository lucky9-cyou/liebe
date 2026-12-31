//! Rank-revealing row orthogonalization for redundant closures.

use liebe::kinematics::{JointId, Tree};
use liebe::linalg::max_abs;
use liebe::{Matrix, Scalar, Vector};

use super::{ClosureError, Equation};

/// Orthonormal rows spanning `C` and the minimum-norm solution of `C q̈ = −Ċ q̇`.
#[derive(Debug)]
pub(super) struct Basis<S, const N: usize> {
    normals: Vec<Vector<S, N>>,
    remaining: Vec<Row<S, N>>,
    slides: [bool; N],
    pub(super) particular: Vector<S, N>,
}

/// A row in joint coordinates, with separate column weights for the rank test.
#[derive(Debug)]
struct Row<S, const N: usize> {
    jacobian: Vector<S, N>,
    rhs: S,
    slide: S,
    angle: S,
}

impl<S: Scalar, const N: usize> Row<S, N> {
    /// Measure displacements in loop lengths and rotations in radians. The
    /// Euclidean projector itself must still use the original coordinates.
    fn relative_norm(&self, slides: &[bool; N]) -> S {
        Vector::<_, N>::from_fn(|j| {
            self.jacobian[j] * if slides[j] { self.slide } else { self.angle }
        })
        .scaled_norm()
    }

    /// For this loop, use the peak of `Cᵢⱼ Dⱼ / Lᵢ` as the common reference.
    /// `Dⱼ = L` for a slide and one radian for a rotating joint.
    fn append_loop(
        rows: &[Equation<S, N>],
        slides: &[bool; N],
        remaining: &mut Vec<Self>,
    ) -> Result<(), ClosureError> {
        let length = rows[0].scale;
        let resolved = || rows.iter().filter(|row| row.resolved);
        let scale = max_abs(resolved().flat_map(|row| {
            row.jacobian.iter().zip(slides).map(move |(&x, &slide)| {
                if slide { x * (length / row.scale) } else { x / row.scale }
            })
        }));
        if !scale.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        if scale == S::ZERO {
            return Ok(());
        }
        for row in resolved() {
            // Divide the physical row and curvature together before taking
            // norms. Dividing curvature by a tiny loop length can overflow.
            let magnitude = row.jacobian.max_abs();
            remaining.push(Self {
                jacobian: row.jacobian.map(|x| x / magnitude),
                rhs: -row.curvature / magnitude,
                slide: (magnitude / scale) * (length / row.scale),
                angle: (magnitude / row.scale) / scale,
            });
        }
        Ok(())
    }
}

impl<S: Scalar, const N: usize> Basis<S, N> {
    pub(super) fn with_capacity(tree: &Tree<S>, equations: usize) -> Self {
        let mut slides = [false; N];
        for j in tree.joints() {
            slides[j.index()] = tree.screw(j).omega().max_abs() == S::ZERO;
        }
        Self {
            normals: Vec::with_capacity(N),
            remaining: Vec::with_capacity(equations),
            slides,
            particular: Vector::zeros(),
        }
    }

    pub(super) fn new(tree: &Tree<S>, rows: &[Equation<S, N>]) -> Result<Self, ClosureError> {
        let mut basis = Self::with_capacity(tree, rows.len());
        basis.update(rows)?;
        Ok(basis)
    }

    /// Rebuild the row space and particular acceleration for the new state.
    pub(super) fn update(&mut self, rows: &[Equation<S, N>]) -> Result<(), ClosureError> {
        let Self { normals, remaining, slides, particular } = self;
        normals.clear();
        remaining.clear();
        *particular = Vector::zeros();
        // The local geometry must be evaluated on the constraint manifold.
        if rows.iter().any(|row| row.residual.abs() > S::EPSILON.sqrt() * row.scale) {
            return Err(ClosureError::OpenLoop);
        }
        for block in rows.split_inclusive(|row| row.ends_loop) {
            Row::append_loop(block, slides, remaining)?;
        }

        // Pivot on the largest remaining row. An exact planar ball joint, for
        // instance, contributes two independent equations instead of three.
        while normals.len() < N {
            let mut pivot = None;
            let mut largest = S::EPSILON.sqrt();
            for (i, row) in remaining.iter().enumerate() {
                let size = row.relative_norm(slides);
                if !size.is_finite() {
                    return Err(ClosureError::NonFinite);
                }
                if size > largest {
                    largest = size;
                    pivot = Some(i);
                }
            }
            let Some(i) = pivot else { break };
            let row = remaining.swap_remove(i);
            let length = row.jacobian.scaled_norm();
            let normal = row.jacobian.map(|x| x / length);
            let target = row.rhs / length;
            if !target.is_finite() {
                return Err(ClosureError::NonFinite);
            }
            normals.push(normal);
            *particular += normal * target;
            for other in remaining.iter_mut() {
                // Reorthogonalization keeps redundant near-parallel rows harmless.
                for _ in 0..2 {
                    let weight = other.jacobian.dot(&normal);
                    other.jacobian -= normal * weight;
                    other.rhs -= target * weight;
                }
            }
        }
        Ok(())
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
    pub(super) fn tangent(&mut self) -> &[Vector<S, N>] {
        let rank = self.normals.len();
        for j in 0..N {
            if self.normals.len() == N {
                break;
            }
            if let Some((direction, _)) = self.projected_coordinate(j) {
                self.normals.push(direction);
            }
        }
        &self.normals[rank..]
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
