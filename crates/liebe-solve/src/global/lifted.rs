//! Points of the lifted search space `St(3, p)ⁿ` and the connection Laplacian.
//!
//! A lifted estimate is a `3n × p` matrix `Z`, stored row-major, whose block
//! `Zᵢ` (rows `3i..3i + 3`) has orthonormal rows, `Zᵢ Zᵢᵀ = I₃`. At `p = 3`,
//! `Zᵢ = Rᵢᵀ`; for `p > 3` the blocks are the Shonan relaxation of rotations.
//! Every product below works block by block, so all costs are `O(n p)` plus
//! one pass over the edges.

use liebe::{Mat3, Matrix, So3, Vec3, Vector};

/// A `3n × p` matrix, row-major, viewed as `n` blocks of `3 × p`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Lifted {
    pub(crate) p: usize,
    pub(crate) data: Vec<f64>,
}

impl Lifted {
    /// The `3n × p` zero matrix.
    pub(crate) fn zeros(n: usize, p: usize) -> Self {
        Self { p, data: vec![0.0; 3 * n * p] }
    }

    /// Number of blocks `n`.
    pub(crate) const fn blocks(&self) -> usize {
        self.data.len() / (3 * self.p)
    }

    /// Block `Zᵢ`, three rows of `p`.
    pub(crate) fn block(&self, i: usize) -> &[f64] {
        let size = 3 * self.p;
        &self.data[i * size..(i + 1) * size]
    }

    pub(crate) fn block_mut(&mut self, i: usize) -> &mut [f64] {
        let size = 3 * self.p;
        &mut self.data[i * size..(i + 1) * size]
    }

    /// `⟨self, other⟩ = tr(selfᵀ other)`.
    pub(crate) fn dot(&self, other: &Self) -> f64 {
        self.data.iter().zip(&other.data).map(|(a, b)| a * b).sum()
    }

    /// `‖self‖_F`.
    pub(crate) fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    /// `self += k · other`.
    pub(crate) fn add_scaled(&mut self, k: f64, other: &Self) {
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += k * b;
        }
    }

    /// `k · self`.
    pub(crate) fn scaled(&self, k: f64) -> Self {
        Self { p: self.p, data: self.data.iter().map(|a| k * a).collect() }
    }

    /// `[self | 0]`: the same blocks with one more zero column.
    pub(crate) fn widened(&self) -> Self {
        let (n, p) = (self.blocks(), self.p);
        let mut out = Self::zeros(n, p + 1);
        for (row, wide) in self.data.chunks_exact(p).zip(out.data.chunks_exact_mut(p + 1)) {
            wide[..p].copy_from_slice(row);
        }
        out
    }

    /// Rotations `Rᵢ = Zᵢᵀ` lifted to `p = 3`.
    pub(crate) fn from_rotations(rotations: &[So3<f64>]) -> Self {
        let mut z = Self::zeros(rotations.len(), 3);
        for (i, r) in rotations.iter().enumerate() {
            z.block_mut(i).copy_from_slice(r.to_matrix().transpose().as_flattened());
        }
        z
    }

    // ---- The Stiefel geometry, block by block ---------------------------------------------

    /// `sym(Aᵢ Zᵢᵀ)` for every block: the multipliers of the constraints `Zᵢ Zᵢᵀ = I`.
    pub(crate) fn symmetric_products(&self, z: &Self) -> Vec<Mat3<f64>> {
        (0..self.blocks()).map(|i| symmetric_product(self.block(i), z.block(i), self.p)).collect()
    }

    /// `P_Z(V)ᵢ = Vᵢ − sym(Vᵢ Zᵢᵀ) Zᵢ`: the projection onto the tangent space at `z`.
    pub(crate) fn project_onto_tangent(&mut self, z: &Self) {
        let p = self.p;
        for i in 0..self.blocks() {
            let s = symmetric_product(self.block(i), z.block(i), p);
            subtract_product(&s, z.block(i), self.block_mut(i), p);
        }
    }

    /// `(Λ V)ᵢ = Λᵢ Vᵢ` for block-diagonal `Λ`.
    pub(crate) fn times_block_diagonal(&self, lambda: &[Mat3<f64>]) -> Self {
        let mut out = Self::zeros(self.blocks(), self.p);
        for (i, l) in lambda.iter().enumerate() {
            add_product(l, self.block(i), out.block_mut(i), self.p);
        }
        out
    }

    /// The polar retraction `Zᵢ ↦ (Mᵢ Mᵢᵀ)^{−½} Mᵢ` with `Mᵢ = Zᵢ + ξᵢ`.
    pub(crate) fn retract(&self, xi: &Self) -> Self {
        let mut out = self.clone();
        out.add_scaled(1.0, xi);
        for i in 0..out.blocks() {
            let m = out.block(i).to_vec();
            let gram = symmetric_product(&m, &m, self.p);
            let block = out.block_mut(i);
            block.fill(0.0);
            add_product(&inverse_square_root(&gram), &m, block, self.p);
        }
        out
    }
}

/// `sym(A Bᵀ)` for `3 × p` blocks.
fn symmetric_product(a: &[f64], b: &[f64], p: usize) -> Mat3<f64> {
    let ab = Matrix::from_fn(|r, s| {
        a[r * p..(r + 1) * p].iter().zip(&b[s * p..(s + 1) * p]).map(|(x, y)| x * y).sum()
    });
    (ab + ab.transpose()) * 0.5
}

/// `out += M X` for a `3 × 3` `M` and `3 × p` blocks.
pub(crate) fn add_product(m: &Mat3<f64>, x: &[f64], out: &mut [f64], p: usize) {
    for r in 0..3 {
        for k in 0..3 {
            let mrk = m[r][k];
            for (o, xk) in out[r * p..(r + 1) * p].iter_mut().zip(&x[k * p..(k + 1) * p]) {
                *o += mrk * xk;
            }
        }
    }
}

/// `out −= M X`.
fn subtract_product(m: &Mat3<f64>, x: &[f64], out: &mut [f64], p: usize) {
    add_product(&(-*m), x, out, p);
}

/// `G^{−½}` of a symmetric positive definite `3 × 3` matrix, through its SVD `G = V Σ Vᵀ`.
fn inverse_square_root(g: &Mat3<f64>) -> Mat3<f64> {
    let svd = g.svd();
    let scale: Vec3<f64> = Vector(svd.sigma.0.map(|s| 1.0 / s.sqrt()));
    svd.v * Mat3::diagonal(&scale) * svd.v.transpose()
}

/// The connection Laplacian `L` of a rotation graph.
///
/// The cost `Σ κₑ ‖Rᵢ R̃ₑ − Rⱼ‖²_F` equals `tr(Zᵀ L Z)` with `Zᵢ = Rᵢᵀ`, where
/// `Lᵢᵢ = (Σ κ) I`, `Lᵢⱼ = −κ R̃ₑ` and `Lⱼᵢ = −κ R̃ₑᵀ`.
#[derive(Clone, Debug)]
pub(crate) struct Connection {
    pub(crate) degree: Vec<f64>,
    /// Off-diagonal blocks `Lᵢⱼ`, listed per row `i`.
    pub(crate) neighbors: Vec<Vec<(usize, Mat3<f64>)>>,
}

impl Connection {
    pub(crate) fn new(
        n: usize,
        edges: impl IntoIterator<Item = (usize, usize, Mat3<f64>, f64)>,
    ) -> Self {
        let mut degree = vec![0.0; n];
        let mut neighbors = vec![Vec::new(); n];
        for (i, j, rotation, weight) in edges {
            degree[i] += weight;
            degree[j] += weight;
            neighbors[i].push((j, rotation * -weight));
            neighbors[j].push((i, rotation.transpose() * -weight));
        }
        Self { degree, neighbors }
    }

    /// Number of nodes `n`.
    pub(crate) const fn len(&self) -> usize {
        self.degree.len()
    }
}

/// Symmetric operator `Q` in the lifted objective `tr(Zᵀ Q Z)`.
pub(super) trait Quadratic {
    /// `Q X`, including the translation Schur complement for pose graphs.
    fn apply(&self, x: &Lifted) -> Lifted;

    /// `S = Q − Λ` applied to `x`, the certificate matrix of a critical point.
    fn certificate_apply(&self, lambda: &[Mat3<f64>], x: &Lifted) -> Lifted {
        let mut out = self.apply(x);
        out.add_scaled(-1.0, &x.times_block_diagonal(lambda));
        out
    }
}

impl Quadratic for Connection {
    /// `L X`.
    fn apply(&self, x: &Lifted) -> Lifted {
        let p = x.p;
        let mut out = Lifted::zeros(self.len(), p);
        for (i, row) in self.neighbors.iter().enumerate() {
            let block = out.block_mut(i);
            for (o, xi) in block.iter_mut().zip(x.block(i)) {
                *o = self.degree[i] * xi;
            }
            for (j, lij) in row {
                add_product(lij, x.block(*j), block, p);
            }
        }
        out
    }
}
