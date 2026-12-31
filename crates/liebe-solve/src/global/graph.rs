//! Rotation graphs, their chordal cost and chordal initialization.

use liebe::rot::Rot9D;
use liebe::{LieGroup, Mat3, So3};

use super::compensated_sum;
use super::lifted::{Connection, Lifted, Quadratic};
use super::shonan::ShonanOptions;
use super::trust_region::{self, Stopping};

/// A relative-rotation measurement `R̃ ≈ R_from⁻¹ R_to` with confidence `weight`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    /// Index of the first rotation.
    pub from: usize,
    /// Index of the second rotation.
    pub to: usize,
    /// The measured relative rotation `R̃ ≈ R_from⁻¹ R_to`.
    pub rotation: So3<f64>,
    /// Weight `κ > 0` of the term `κ ‖R_from R̃ − R_to‖²_F`.
    pub weight: f64,
}

impl Edge {
    /// Terms of `κ ‖Rᵢ R̃ − Rⱼ‖²_F`. Weight before squaring to preserve tiny residuals.
    pub(super) fn cost_terms(&self, from: So3<f64>, to: So3<f64>) -> impl Iterator<Item = f64> {
        let residual = (from * self.rotation).to_matrix() - to.to_matrix();
        residual.0.into_iter().flatten().map(|d| d * (self.weight * d))
    }
}

/// A rotation-averaging problem: `n` unknown rotations and relative measurements.
///
/// The cost is the chordal one, `Σ κₑ ‖R_from R̃ₑ − R_to‖²_F`, invariant under the gauge
/// `Rᵢ ↦ G Rᵢ`. Every solution this module returns is fixed by `R₀ = I`.
#[derive(Clone, Debug, Default, PartialEq)]
#[must_use]
pub struct RotationGraph {
    len: usize,
    edges: Vec<Edge>,
}

impl RotationGraph {
    /// A graph over `len` rotations with no measurements yet.
    pub const fn new(len: usize) -> Self {
        Self { len, edges: Vec::new() }
    }

    /// Adds the measurement `R̃ ≈ R_from⁻¹ R_to` with weight `κ`.
    ///
    /// # Panics
    /// If an index is out of range, `from == to`, or `weight` is not positive and finite.
    pub fn add(&mut self, from: usize, to: usize, rotation: So3<f64>, weight: f64) {
        assert!(
            from < self.len && to < self.len,
            "edge ({from}, {to}) outside {} rotations",
            self.len
        );
        assert!(from != to, "self-loop at {from}");
        assert!(
            weight > 0.0 && weight.is_finite(),
            "edge weight {weight} is not positive and finite"
        );
        self.edges.push(Edge { from, to, rotation, weight });
    }

    /// Number of rotations.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// `true` if there are no rotations.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The measurements.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// The chordal cost `Σ κₑ ‖R_from R̃ₑ − R_to‖²_F`.
    ///
    /// # Panics
    /// If `rotations.len() != self.len()`.
    pub fn cost(&self, rotations: &[So3<f64>]) -> f64 {
        assert_eq!(rotations.len(), self.len, "one rotation per node");
        compensated_sum(
            self.edges.iter().flat_map(|e| e.cost_terms(rotations[e.from], rotations[e.to])),
        )
    }

    /// Chordal initialization (Martinec & Pajdla 2007): the linear least-squares solution
    /// of `Rᵢ R̃ₑ = Rⱼ` over all `3 × 3` matrices with `R₀ = I`, projected onto `SO(3)`
    /// block by block. Solved by preconditioned conjugate gradients on the connection
    /// Laplacian. If roundoff makes the anchored operator singular, projects
    /// the last iterate before the CG breakdown.
    ///
    /// # Panics
    /// If the graph is not connected (the gauge would not be fixed by `R₀`).
    pub fn chordal(&self) -> Vec<So3<f64>> {
        assert!(self.is_connected(), "chordal initialization needs a connected graph");
        // A common precision must not be squared in the CG residual norm.
        let laplacian = self.scaled_laplacian(self.weight_scale());
        let n = self.len;
        // Unknowns Zᵢ = Rᵢᵀ for i ≥ 1; the anchor Z₀ = I moves to the right-hand side.
        let mut anchor = Lifted::zeros(n, 3);
        anchor.block_mut(0).copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let mut b = laplacian.apply(&anchor).scaled(-1.0);
        b.block_mut(0).fill(0.0);
        let apply = |x: &Lifted| {
            let mut y = laplacian.apply(x);
            y.block_mut(0).fill(0.0);
            y
        };
        let precondition = |r: &Lifted| {
            let mut z = r.clone();
            for (i, d) in laplacian.degree.iter().enumerate() {
                // A single node or underflow of every incident scaled weight
                // leaves a zero row and residual. Keep that block zero.
                if *d != 0.0 {
                    z.block_mut(i).iter_mut().for_each(|x| *x /= d);
                }
            }
            z
        };
        let mut z = conjugate_gradient(apply, precondition, &b, 1e-12, 10 * n.max(10));
        z.add_scaled(1.0, &anchor);
        (0..n).map(|i| nearest_rotation(&block_transpose(z.block(i)))).collect()
    }

    /// Locally minimizes the chordal cost from `initial` (Riemannian trust region on
    /// `SO(3)ⁿ`), with `R₀ = I` in the result. It uses the preconditioned truncated CG
    /// of [`Shonan`](super::Shonan) with default settings. From a poor start it can stop
    /// at a non-global critical point. Shonan tests for optimality and can escape saddles.
    ///
    /// # Panics
    /// If `initial.len() != self.len()`.
    pub fn refine(&self, initial: &[So3<f64>]) -> Vec<So3<f64>> {
        assert_eq!(initial.len(), self.len, "one rotation per node");
        self.refine_with(initial, &self.laplacian(), &ShonanOptions::default().stopping(self))
    }

    pub(super) fn refine_with(
        &self,
        initial: &[So3<f64>],
        laplacian: &impl Quadratic,
        stop: &Stopping,
    ) -> Vec<So3<f64>> {
        let z = Lifted::from_rotations(initial);
        let minimum = trust_region::minimize(laplacian, z, stop);
        anchored(
            &(0..self.len)
                .map(|i| nearest_rotation(&block_transpose(minimum.z.block(i))))
                .collect::<Vec<_>>(),
        )
    }

    pub(crate) fn laplacian(&self) -> Connection {
        self.scaled_laplacian(1.0)
    }

    /// Connection Laplacian in cost units of `scale`.
    fn scaled_laplacian(&self, scale: f64) -> Connection {
        Connection::new(
            self.len,
            self.edges.iter().map(|e| (e.from, e.to, e.rotation.to_matrix(), e.weight / scale)),
        )
    }

    pub(crate) fn max_weight(&self) -> f64 {
        liebe::linalg::max_abs(self.edges.iter().map(|e| e.weight))
    }

    /// Cost unit for trust-region arithmetic, including an edgeless graph.
    pub(super) fn weight_scale(&self) -> f64 {
        if self.edges.is_empty() { 1.0 } else { self.max_weight() }
    }

    pub(crate) fn is_connected(&self) -> bool {
        let mut parent: Vec<usize> = (0..self.len).collect();
        const fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let mut components = self.len;
        for e in &self.edges {
            let (a, b) = (root(&mut parent, e.from), root(&mut parent, e.to));
            if a != b {
                parent[a] = b;
                components -= 1;
            }
        }
        components <= 1
    }
}

/// The rotations re-expressed so that `R₀ = I` (left gauge `Rᵢ ↦ R₀⁻¹ Rᵢ`).
pub(crate) fn anchored(rotations: &[So3<f64>]) -> Vec<So3<f64>> {
    let gauge = rotations.first().map_or(So3::IDENTITY, |r| r.inverse());
    // A non-unit product scales translations when packed into an SE(3) motor.
    rotations
        .iter()
        .enumerate()
        .map(
            |(i, &r)| {
                if i == 0 { So3::IDENTITY } else { So3::from_quaternion((gauge * r).quaternion()) }
            },
        )
        .collect()
}

/// `Bᵀ` of a `3 × 3` block stored row-major.
pub(crate) fn block_transpose(block: &[f64]) -> Mat3<f64> {
    Mat3::from_fn(|r, c| block[3 * c + r])
}

/// The rotation closest to `m` in the Frobenius norm.
pub(crate) fn nearest_rotation(m: &Mat3<f64>) -> So3<f64> {
    So3::from_matrix(&Rot9D::from_matrix(m).project().rotation())
}

/// Preconditioned conjugate gradients for the symmetric positive definite `apply`.
fn conjugate_gradient(
    apply: impl Fn(&Lifted) -> Lifted,
    precondition: impl Fn(&Lifted) -> Lifted,
    b: &Lifted,
    tolerance: f64,
    iterations: usize,
) -> Lifted {
    let mut x = Lifted::zeros(b.blocks(), b.p);
    let mut r = b.clone();
    let mut z = precondition(&r);
    let mut d = z.clone();
    let mut rz = r.dot(&z);
    let target = tolerance * b.norm();
    for _ in 0..iterations {
        if r.norm() <= target {
            break;
        }
        let ad = apply(&d);
        // The anchor weight can round away in a larger diagonal sum.
        let curvature = d.dot(&ad);
        if curvature <= 0.0 || rz <= 0.0 {
            break;
        }
        let alpha = rz / curvature;
        if !alpha.is_finite() {
            break;
        }
        x.add_scaled(alpha, &d);
        r.add_scaled(-alpha, &ad);
        z = precondition(&r);
        let rz_next = r.dot(&z);
        let beta = rz_next / rz;
        if !beta.is_finite() {
            break;
        }
        d = d.scaled(beta);
        d.add_scaled(1.0, &z);
        rz = rz_next;
    }
    x
}
