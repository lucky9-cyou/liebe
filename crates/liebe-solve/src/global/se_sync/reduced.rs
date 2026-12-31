//! Matrix-free products with the Schur complement of the translation Laplacian.

use core::cell::RefCell;

use liebe::{Se3, So3, Vec3};

use super::super::lifted::{Connection, Lifted, Quadratic};
use super::{PoseGraph, SeSyncError, Translation};
use crate::{Block, Factorization, NormalMatrix, Pattern, ReusableLinearSolver};

/// `Q = L + VᵀΩV − VᵀΩB (BᵀΩB)⁻¹ BᵀΩV`, with the column for `t₀` removed from `B`.
pub(super) struct Reduced<'a, F> {
    graph: &'a PoseGraph,
    connection: Connection,
    // Products are sequential. Only the triangular solve workspace changes.
    workspace: RefCell<Workspace<F>>,
}

struct Workspace<F> {
    factor: F,
    positions: Vec<f64>,
}

impl<'a, F: Factorization<f64>> Reduced<'a, F> {
    /// Factorizes `H = BᵀΩB` once, independent of both rotations and rank.
    pub(super) fn new<L>(graph: &'a PoseGraph, solver: &'a mut L) -> Result<Self, SeSyncError>
    where
        L: ReusableLinearSolver<f64, Factor<'a> = F>,
    {
        let n = graph.len() - 1;
        let couplings = graph
            .rotations
            .edges()
            .iter()
            .filter_map(|edge| Some((edge.from.checked_sub(1)?, edge.to.checked_sub(1)?)));
        let pattern = Pattern::new(core::iter::repeat_n(1, n), couplings);
        let mut h = solver.allocate(&pattern);
        for (edge, translation) in graph.edges() {
            let weight = translation.weight;
            let (i, j) = (edge.from, edge.to);
            for node in [i, j] {
                if node != 0 {
                    h.add(Block { row: node - 1, col: node - 1, cols: 1, values: &[weight] });
                }
            }
            if i != 0 && j != 0 {
                h.add(Block { row: i.min(j) - 1, col: i.max(j) - 1, cols: 1, values: &[-weight] });
            }
        }
        let factor = solver.factorize(&h, &vec![0.0; n]).map_err(|_| SeSyncError::Singular)?;
        let workspace = RefCell::new(Workspace { factor, positions: Vec::new() });
        Ok(Self { graph, connection: graph.rotations.laplacian(), workspace })
    }

    /// `t = H⁻¹ BᵀΩVZ` at the rounded rotations, with `t₀ = 0`.
    pub(super) fn recover(&self, rotations: &[So3<f64>]) -> Vec<Se3<f64>> {
        let mut workspace = self.workspace.borrow_mut();
        let positions = workspace.solve(self.graph, &Lifted::from_rotations(rotations));
        let n = self.graph.len() - 1;
        rotations
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let t = Vec3::from_fn(|axis| position(&positions[axis * n..], i));
                Se3::new(r, t)
            })
            .collect()
    }
}

impl<F: Factorization<f64>> Quadratic for Reduced<'_, F> {
    /// `QX = LX + VᵀΩ(VX − Bt)`. The residual form avoids two large matrix products.
    fn apply(&self, x: &Lifted) -> Lifted {
        let mut out = self.connection.apply(x);
        let mut workspace = self.workspace.borrow_mut();
        let positions = workspace.solve(self.graph, x);
        for (axis, column) in positions.chunks_exact((self.graph.len() - 1).max(1)).enumerate() {
            for (edge, translation) in self.graph.edges() {
                let predicted = translation.prediction(x, edge.from, axis);
                let residual =
                    predicted - (position(column, edge.to) - position(column, edge.from));
                let scaled = translation.offset * (translation.weight * residual);
                let block = out.block_mut(edge.from);
                for row in 0..3 {
                    block[row * x.p + axis] += scaled[row];
                }
            }
        }
        out
    }
}

impl<F: Factorization<f64>> Workspace<F> {
    /// Solves all `p` right-hand sides of `Ht = BᵀΩVX` together in column-major order.
    fn solve(&mut self, graph: &PoseGraph, x: &Lifted) -> &[f64] {
        let n = self.factor.dim();
        self.positions.resize(n * x.p, 0.0);
        for (axis, column) in self.positions.chunks_exact_mut(n.max(1)).enumerate() {
            column.fill(0.0);
            for (edge, translation) in graph.edges() {
                let rhs = translation.weight * translation.prediction(x, edge.from, axis);
                if edge.from != 0 {
                    column[edge.from - 1] -= rhs;
                }
                if edge.to != 0 {
                    column[edge.to - 1] += rhs;
                }
            }
        }
        self.factor.solve_in_place(&mut self.positions);
        &self.positions
    }
}

impl Translation {
    /// `(VX)ₑₖ = t̃ₑᵀ Xᵢ[:, k]` for `e = (i, j)`.
    fn prediction(&self, x: &Lifted, from: usize, axis: usize) -> f64 {
        let block = x.block(from);
        self.offset.dot(&Vec3::from_fn(|row| block[row * x.p + axis]))
    }
}

/// Restores the missing anchor in one column of `t`.
const fn position(column: &[f64], node: usize) -> f64 {
    if node == 0 { 0.0 } else { column[node - 1] }
}
