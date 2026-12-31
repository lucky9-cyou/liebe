//! Sparse dual verification before eliminating positions.

use liebe::{Mat3, Matrix, Se3, Vector};

use super::super::compensated_sum;
use super::super::lifted::{Lifted, Quadratic};
use super::{Centered, PoseCertificate, SeSyncError, Witness};
use crate::{Block, NormalMatrix, Pattern, ReusableLinearSolver};

type Mat4 = Matrix<f64, 4, 4>;

/// The dual slack on `[Z₀, Z₁, t₁, …]` has the original graph's sparsity.
/// Grouping variables by pose preserves the bandwidth on chains and grids.
pub(super) struct Dual<'a, L: ReusableLinearSolver<f64>> {
    centered: &'a Centered<'a>,
    solver: &'a mut L,
    slack: L::Matrix,
    diagonal: Vec<f64>,
    roundoff: f64,
    witness: Option<Witness>,
}

impl<'a, L: ReusableLinearSolver<f64>> Dual<'a, L> {
    pub(super) fn new(centered: &'a Centered<'a>, solver: &'a mut L) -> Self {
        let graph = centered.graph;
        let widths = core::iter::once(3).chain(core::iter::repeat_n(4, graph.len() - 1));
        let couplings = graph.rotations.edges().iter().map(|e| (e.from, e.to));
        let pattern = Pattern::new(widths, couplings);
        let slack = solver.allocate(&pattern);
        Self {
            centered,
            solver,
            slack,
            diagonal: vec![0.0; pattern.dim()],
            roundoff: centered.assembly_roundoff(),
            witness: None,
        }
    }

    /// A shift `s` with `Q − Λ + sI ≻ 0` proves `F* ≥ tr Λ − 3ns`.
    ///
    /// The reduced multipliers depend only on rotations. Subtract the excess
    /// translation cost per rotation coordinate from the shift before testing it.
    pub(super) fn certify(
        mut self,
        reduced: &impl Quadratic,
        poses: &[Se3<f64>],
        relative_tolerance: f64,
    ) -> Result<PoseCertificate, SeSyncError> {
        let cost = self.centered.graph.cost(poses);
        let z = Lifted::from_rotations(&poses.iter().map(Se3::rotation).collect::<Vec<_>>());
        let multipliers = reduced.apply(&z).symmetric_products(&z);
        let dimension = (3 * poses.len()) as f64;
        let eta = relative_tolerance * self.centered.graph.rotations.max_weight();
        let tolerance = dimension * eta;
        let excess = cost - trace(&multipliers);
        if !excess.is_finite()
            || multipliers.iter().any(|block| !block.max_abs().is_finite())
            || !tolerance.is_finite()
            || poses.iter().any(|pose| !pose.to_matrix().max_abs().is_finite())
        {
            return Err(SeSyncError::NonFinite);
        }
        // The optimal positions cannot cost more than the supplied ones.
        // A negative excess is rounding error and must never enlarge the shift.
        // Reserve one rounding step each for the primal and dual costs.
        let budget = tolerance - 2.0 * f64::EPSILON * cost;
        let shift = (if excess > 0.0 { budget - excess } else { budget }) / dimension;
        let certified = poses.len() == 1 || (shift > 0.0 && self.positive(&multipliers, shift));
        let bound = self.witness.as_ref().map_or(0.0, |w| dual_bound(&w.multipliers, w.shift));
        if !bound.is_finite() {
            return Err(SeSyncError::NonFinite);
        }
        if bound > cost {
            return Err(SeSyncError::InconsistentBound);
        }
        let lower_bound = if bound > 0.0 { bound } else { 0.0 };
        let certified = certified && cost - lower_bound <= tolerance;
        Ok(PoseCertificate { cost, lower_bound, tolerance, certified, witness: self.witness })
    }

    /// The position block `H` is positive definite, so the joint matrix is
    /// positive definite exactly when its Schur complement `Q − Λ + sI` is.
    pub(super) fn positive(&mut self, multipliers: &[Mat3<f64>], shift: f64) -> bool {
        // Test a stricter shift. Keep the assembly margin in the public bound.
        let checked_shift = shift - self.roundoff / (3 * multipliers.len()) as f64;
        if !checked_shift.is_finite() || checked_shift <= 0.0 {
            return false;
        }
        self.slack.fill_zero();
        for (edge, offsets) in self.centered.edges() {
            // For Yᵢ = [Zᵢ; uᵢᵀ], the centered residual is MᵀYᵢ − NᵀYⱼ.
            let (i, j) = (edge.from, edge.to);
            let mut m = Mat4::identity();
            let mut n = Mat4::identity();
            m.set_block(0, 0, &edge.rotation.to_matrix());
            for row in 0..3 {
                m[row][3] = offsets.from[row];
                n[row][3] = -offsets.to[row];
            }
            let k = edge.weight;
            let precision = Mat4::diagonal(&Vector([k, k, k, offsets.weight]));
            let weighted = m * precision;
            add(&mut self.slack, i, i, weighted * m.transpose());
            add(&mut self.slack, j, j, n * precision * n.transpose());
            add(&mut self.slack, i, j, -weighted * n.transpose());
        }
        for (i, lambda) in multipliers.iter().enumerate() {
            let start = offset(i);
            self.diagonal[start..start + 3].fill(checked_shift);
            self.slack.add(Block {
                row: start,
                col: start,
                cols: 3,
                values: (-*lambda).as_flattened(),
            });
        }
        if self.solver.factorize(&self.slack, &self.diagonal).is_err() {
            return false;
        }
        // A lifted witness survives rounding even if the rank-three test fails.
        if self.witness.as_ref().is_none_or(|previous| {
            dual_bound(multipliers, shift) > dual_bound(&previous.multipliers, previous.shift)
        }) {
            self.witness = Some(Witness { multipliers: multipliers.to_vec(), shift });
        }
        true
    }
}

/// Subtract `3ns` once to avoid rounding every diagonal individually.
fn dual_bound(multipliers: &[Mat3<f64>], shift: f64) -> f64 {
    (trace(multipliers) - (3 * multipliers.len()) as f64 * shift).next_down()
}

/// Trace of a block-diagonal dual variable.
fn trace(blocks: &[Mat3<f64>]) -> f64 {
    compensated_sum(blocks.iter().flat_map(|m| [m[0][0], m[1][1], m[2][2]]))
}

/// First scalar of `Zᵢ`, omitting `t₀`.
const fn offset(i: usize) -> usize {
    (4 * i).saturating_sub(1)
}

/// Stores the upper triangle, deleting the anchor's translation row and column.
fn add(slack: &mut impl NormalMatrix<f64>, i: usize, j: usize, block: Mat4) {
    let (i, j, block) = if i <= j { (i, j, block) } else { (j, i, block.transpose()) };
    if j == 0 {
        let rotation: Mat3<f64> = block.block(0, 0);
        slack.add(Block { row: 0, col: 0, cols: 3, values: rotation.as_flattened() });
    } else {
        let rows = if i == 0 { 3 } else { 4 };
        slack.add(Block {
            row: offset(i),
            col: offset(j),
            cols: 4,
            values: block[..rows].as_flattened(),
        });
    }
}
