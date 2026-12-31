//! Incomplete LDLᵀ of the scalar graph Laplacian in shared rotation coordinates.
//!
//! Write a tangent block as `Bᵢ Ωᵢ = Zᵢ Ωᵢ` with `Ωᵢ` skew. At a consistent
//! rank-three estimate, `Zᵢ = R̃ᵢⱼ Zⱼ`, so each edge penalizes exactly
//! `κᵢⱼ ‖Ωᵢ − Ωⱼ‖²`. The scalar graph therefore serves all generator pairs.
//! At higher ranks `Bᵢ` is still onto, so `B M⁻¹ Bᵀ` stays positive definite
//! on the tangent space for any positive definite graph approximation `M`.

use super::graph::RotationGraph;
use super::lifted::Lifted;

/// `M = (I − T) D (I − T)ᵀ` with strictly lower triangular `T`.
#[derive(Debug)]
pub(super) struct Preconditioner {
    lower: Vec<Vec<(usize, f64)>>,
    pivots: Vec<f64>,
}

impl Preconditioner {
    /// IC(0) keeps only graph edges, even if the exact factor would be dense.
    pub(super) fn new(graph: &RotationGraph) -> Self {
        let n = graph.len();
        let mut lower = vec![Vec::new(); n];
        let mut pivots = vec![0.0; n];
        let scale = graph.weight_scale();
        for edge in graph.edges() {
            let (i, j) = (edge.from.max(edge.to), edge.from.min(edge.to));
            let weight = edge.weight / scale;
            lower[i].push((j, weight));
            pivots[i] += weight;
            pivots[j] += weight;
        }
        // λ_max ≤ 2 d_max. A common shift bounds the condition number even
        // across weak cuts, where a local degree shift amplifies gauge roundoff.
        let max_degree = pivots
            .iter()
            .fold(0.0, |largest, &d| if d.is_nan() || d > largest { d } else { largest });
        let shift = if graph.edges().is_empty() { 1.0 } else { f64::EPSILON.sqrt() * max_degree };
        for d in &mut pivots {
            *d += shift;
        }
        let mut row = vec![0.0; n];
        for i in 0..n {
            let (previous, rest) = lower.split_at_mut(i);
            let entries = &mut rest[0];
            for &(j, weight) in entries.iter() {
                row[j] += weight;
            }
            entries.sort_unstable_by_key(|&(j, _)| j);
            entries.dedup_by_key(|(j, _)| *j);
            // row[k] = Tᵢₖ Dₖ on the already eliminated neighbors of i, zero elsewhere.
            for pos in 0..entries.len() {
                let (prefix, rest) = entries.split_at_mut(pos);
                let (j, t) = &mut rest[0];
                let mut w = row[*j];
                let neighbors = &previous[*j];
                // Visit the shorter row to avoid quadratic work at high-degree hubs.
                if prefix.len() < neighbors.len() {
                    for &(k, _) in prefix.iter() {
                        if let Ok(index) = neighbors.binary_search_by_key(&k, |&(v, _)| v) {
                            w += row[k] * neighbors[index].1;
                        }
                    }
                } else {
                    for &(k, t) in neighbors {
                        w += row[k] * t;
                    }
                }
                row[*j] = w;
                *t = w / pivots[*j];
                pivots[i] -= w * *t;
            }
            for &(j, _) in entries.iter() {
                row[j] = 0.0;
            }
        }
        Self { lower, pivots }
    }

    /// Solves `M x = b` in place.
    fn solve(&self, x: &mut [f64]) {
        for (i, row) in self.lower.iter().enumerate() {
            for &(j, t) in row {
                x[i] += t * x[j];
            }
        }
        for (xi, d) in x.iter_mut().zip(&self.pivots) {
            *xi /= d;
        }
        for (i, row) in self.lower.iter().enumerate().rev() {
            for &(j, t) in row {
                x[j] += t * x[i];
            }
        }
    }

    /// `out = B M⁻¹ Bᵀ r` in the skew basis `Eₐᵦ − Eᵦₐ`.
    pub(super) fn apply(&self, z: &Lifted, r: &Lifted, out: &mut Lifted, x: &mut [f64]) {
        let p = z.p;
        out.data.fill(0.0);
        for a in 0..p {
            for b in a + 1..p {
                for (i, xi) in x.iter_mut().enumerate() {
                    *xi = 0.0;
                    for (u, v) in z.block(i).chunks_exact(p).zip(r.block(i).chunks_exact(p)) {
                        *xi += u[a] * v[b] - u[b] * v[a];
                    }
                }
                self.solve(x);
                for (i, &xi) in x.iter().enumerate() {
                    for (u, v) in
                        z.block(i).chunks_exact(p).zip(out.block_mut(i).chunks_exact_mut(p))
                    {
                        v[a] -= u[b] * xi;
                        v[b] += u[a] * xi;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use liebe::{Mat3, Matrix, So3, Vec3};

    use super::*;

    #[test]
    fn no_fill_factor_solves_the_shifted_graph_with_parallel_edges_and_an_isolate() {
        // Eliminating 0 first leaves an existing (2, 3) edge, so IC(0) is exact.
        let mut graph = RotationGraph::new(5);
        for (i, j, w) in [(0, 2, 2.0), (3, 0, 1.0), (2, 3, 3.0), (1, 2, 1.0), (2, 1, 0.5)] {
            graph.add(i, j, So3::IDENTITY, w);
        }
        let b = [0.5, -1.0, 1.5, -1.0, 2.0];
        let mut x = b;
        Preconditioner::new(&graph).solve(&mut x);

        // Vertex 2 has maximum degree 2 + 3 + 1 + 0.5.
        let shift = 6.5 * f64::EPSILON.sqrt();
        let mut ax = x.map(|xi| shift * xi);
        for edge in graph.edges() {
            let (i, j) = (edge.from, edge.to);
            ax[i] += edge.weight * (x[i] - x[j]);
            ax[j] += edge.weight * (x[j] - x[i]);
        }
        // κ_max = 3. Check the backward error of both triangular sweeps.
        for (actual, expected) in ax.into_iter().zip(b) {
            assert!((actual / 3.0 - expected).abs() <= 32.0 * f64::EPSILON);
        }
    }

    #[test]
    fn lifted_inverse_matches_the_two_node_skew_and_normal_modes() {
        // Z = [I 0] gives B Bᵀ [Ω v] = [2Ω v]. Opposite blocks see the
        // nonconstant eigenvalue 2 + √ε of the normalized two-node graph.
        let mut graph = RotationGraph::new(2);
        graph.add(0, 1, So3::IDENTITY, 2.0);
        let z = Lifted::from_rotations(&[Mat3::identity(); 2]).widened();
        let omega = Vec3::new(0.5, 1.0, -0.25).skew();
        let v = Vec3::new(0.25, -1.0, 0.5);
        let block = |k: f64| {
            Matrix::<f64, 3, 4>::from_fn(|i, j| if j == 3 { v[i] } else { k * omega[i][j] })
        };
        let mut r = Lifted::zeros(2, 4);
        r.block_mut(0).copy_from_slice(block(1.0).as_flattened());
        r.block_mut(1).copy_from_slice((-block(1.0)).as_flattened());
        let mut y = Lifted::zeros(2, 4);
        Preconditioner::new(&graph).apply(&z, &r, &mut y, &mut [0.0; 2]);
        assert!(y.dot(&r) > 0.0);
        let eigenvalue = 2.0 + f64::EPSILON.sqrt();
        for ((a, b), expected) in y.block(0).iter().zip(y.block(1)).zip(block(2.0).as_flattened()) {
            // Differencing cancels any roundoff in the constant gauge mode.
            assert!((0.5 * eigenvalue * (a - b) - expected).abs() <= 32.0 * f64::EPSILON);
        }
        for normal in y.symmetric_products(&z) {
            assert!(normal.as_flattened().iter().all(|&x| x == 0.0));
        }
    }
}
