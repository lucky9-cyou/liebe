//! Rank-revealing row orthogonalization for redundant closures.

use liebe::kinematics::{JointId, Tree};
use liebe::linalg::max_abs;
use liebe::{Matrix, Scalar, Vector};

use super::{ClosureError, Equation};
use crate::global::binary_scale;

/// Largest power of two no greater than the peak of a nonzero row.
fn row_scale<S: Scalar>(peak: S) -> S {
    let peak = peak.to_f64();
    // Direct division needs no finite reciprocal. Rounding a subnormal
    // peak up to MIN_POSITIVE can overflow the angular weight of a short rod.
    if peak.is_subnormal() {
        S::lit(binary_scale([peak / f64::MIN_POSITIVE]) * f64::MIN_POSITIVE)
    } else {
        S::lit(binary_scale([peak]))
    }
}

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
    fn relative_norm(&self, row: &Vector<S, N>, slides: &[bool; N]) -> Result<S, ClosureError> {
        let size =
            Vector::<_, N>::from_fn(|j| row[j] * if slides[j] { self.slide } else { self.angle })
                .scaled_norm();
        if !size.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        Ok(size)
    }

    /// Rescale around the largest entry. A resolved angular difference
    /// can still be subnormal, even when both original rows are O(1).
    fn rescale_pivot(&mut self) -> usize {
        let column = (1..N)
            .fold(0, |k, j| if self.jacobian[j].abs() > self.jacobian[k].abs() { j } else { k });
        let scale = row_scale(self.jacobian[column].abs());
        self.jacobian = self.jacobian.map(|x| x / scale);
        self.rhs /= scale;
        self.slide *= scale;
        self.angle *= scale;
        column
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
            // A binary scale preserves cancellations between rows. Dividing
            // curvature by a tiny loop length instead could overflow.
            let magnitude = row_scale(row.jacobian.max_abs());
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
                let size = row.relative_norm(&row.jacobian, slides)?;
                if size > largest {
                    largest = size;
                    pivot = Some(i);
                }
            }
            let Some(i) = pivot else { break };
            let mut row = remaining.swap_remove(i);
            let column = row.rescale_pivot();
            let residual = orthogonalize(row.jacobian, normals);
            // Test the orthogonal residual too, since elimination can enlarge a row.
            if row.relative_norm(&residual, slides)? <= S::EPSILON.sqrt() {
                continue;
            }
            let length = residual.norm();
            let normal = residual.map(|x| x / length);
            let target = (row.rhs - row.jacobian.dot(particular)) / length;
            if !target.is_finite() {
                return Err(ClosureError::NonFinite);
            }
            normals.push(normal);
            *particular += normal * target;
            // Eliminate with the unprojected pivot. A rounded unit normal
            // could leave more noise in shared slide terms than the entire
            // angular difference between two short rods.
            for other in remaining.iter_mut() {
                let weight = other.jacobian[column] / row.jacobian[column];
                other.jacobian -= row.jacobian * weight;
                other.jacobian[column] = S::ZERO;
                other.rhs -= row.rhs * weight;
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
        let row = orthogonalize(Vector::unit(j), &self.normals);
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

/// Two passes remove the components along the previously accepted normals.
fn orthogonalize<S: Scalar, const N: usize>(
    mut row: Vector<S, N>,
    normals: &[Vector<S, N>],
) -> Vector<S, N> {
    for _ in 0..2 {
        for u in normals {
            row -= *u * row.dot(u);
        }
    }
    row
}
