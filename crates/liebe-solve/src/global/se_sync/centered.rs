//! Local origins for the positions in the translation solve and the dual test.

use liebe::{So3, Vec3};

use super::{Edge, PoseGraph, position_residual};

/// `uᵢ = tᵢ + Rᵢ cᵢ − R₀ c₀` preserves the anchor. Changing variables leaves
/// the Schur complement unchanged and cancels common offsets before squaring.
pub(super) struct Centered<'a> {
    pub(super) graph: &'a PoseGraph,
    origins: Vec<Vec3<f64>>,
    offsets: Vec<Offsets>,
}

/// For edge `(i,j)` the centered prediction is `aᵢᵀ Zᵢ + aⱼᵀ Zⱼ`.
pub(super) struct Offsets {
    pub(super) from: Vec3<f64>,
    pub(super) to: Vec3<f64>,
    pub(super) weight: f64,
}

impl<'a> Centered<'a> {
    /// Minimize `Σ τ (‖t̃ − cᵢ‖² + ‖cⱼ‖²)` over the local origins.
    pub(super) fn new(graph: &'a PoseGraph) -> Self {
        let mut origins = vec![Vec3::zeros(); graph.len()];
        let mut weights = vec![0.0; graph.len()];
        for (edge, translation) in graph.edges() {
            // Incremental means preserve identical offsets exactly.
            for (i, offset) in [(edge.from, translation.offset), (edge.to, Vec3::zeros())] {
                weights[i] += translation.weight;
                let share = translation.weight / weights[i];
                let delta = offset - origins[i];
                if delta.iter().all(|x| x.is_finite()) {
                    origins[i] += delta * share;
                } else {
                    // Opposite finite offsets can overflow their difference.
                    origins[i] = origins[i] * (1.0 - share) + offset * share;
                }
            }
        }
        let offsets = graph
            .edges()
            .map(|(edge, translation)| Offsets {
                from: translation.offset - origins[edge.from],
                to: origins[edge.to],
                weight: translation.weight,
            })
            .collect();
        Self { graph, origins, offsets }
    }

    pub(super) fn edges(&self) -> impl Iterator<Item = (&Edge, &Offsets)> {
        self.graph.rotations.edges().iter().zip(&self.offsets)
    }

    /// `tᵢ = uᵢ − Rᵢ cᵢ + R₀ c₀`.
    pub(super) fn position(&self, rotations: &[So3<f64>], i: usize, u: Vec3<f64>) -> Vec3<f64> {
        position_residual(rotations[i], -self.origins[i], u, -(rotations[0] * self.origins[0]))
    }

    /// First-order rounding scale of the rotation diagonals. Allow one
    /// accumulation per incident edge and four operations for the weighted
    /// outer product and diagonal corrections, each with unit roundoff ε/2.
    pub(super) fn assembly_roundoff(&self) -> f64 {
        let mut rows = vec![(0.0, 0.0); self.graph.len()];
        for (edge, offsets) in self.edges() {
            for (i, a) in [(edge.from, offsets.from), (edge.to, offsets.to)] {
                let (degree, energy) = &mut rows[i];
                *degree += 1.0;
                *energy += edge.weight + a.dot(&(a * offsets.weight));
            }
        }
        let assembly: f64 =
            rows.into_iter().map(|(d, energy)| (0.5 * f64::EPSILON * (d + 4.0)) * energy).sum();
        // Centering can remove a baseline completely. Converting the quaternion
        // to a matrix still rounds a few products and sums per row at that scale.
        let rotation: f64 = self
            .graph
            .translations
            .iter()
            .map(|t| {
                let delta = t.offset * (8.0 * f64::EPSILON);
                delta.dot(&(delta * t.weight))
            })
            .sum();
        assembly + rotation
    }
}
