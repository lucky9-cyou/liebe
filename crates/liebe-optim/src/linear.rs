//! Linear solvers for the damped normal equations `(H + diag(d)) δ = b`.

use core::fmt;
use core::ops::{Index, IndexMut};

use liebe_core::Scalar;

/// A dense symmetric `n × n` matrix, row-major with both triangles stored.
#[derive(Clone, Debug, PartialEq)]
pub struct SymmetricMatrix<S> {
    n: usize,
    data: Vec<S>,
}

impl<S: Scalar> SymmetricMatrix<S> {
    /// The `n × n` zero matrix.
    pub fn zeros(n: usize) -> Self {
        Self { n, data: vec![S::ZERO; n * n] }
    }

    /// The dimension `n`.
    #[inline(always)]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Row `i`.
    #[inline(always)]
    pub fn row(&self, i: usize) -> &[S] {
        &self.data[i * self.n..(i + 1) * self.n]
    }

    /// Resets every entry to zero, keeping the allocation.
    #[inline]
    pub fn fill_zero(&mut self) {
        self.data.fill(S::ZERO);
    }
}

impl<S> Index<(usize, usize)> for SymmetricMatrix<S> {
    type Output = S;

    #[inline(always)]
    fn index(&self, (i, j): (usize, usize)) -> &S {
        &self.data[i * self.n + j]
    }
}

impl<S> IndexMut<(usize, usize)> for SymmetricMatrix<S> {
    #[inline(always)]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut S {
        &mut self.data[i * self.n + j]
    }
}

/// The shifted matrix `H + diag(d)` is not (numerically) positive definite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotPositiveDefinite;

impl fmt::Display for NotPositiveDefinite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("matrix is not positive definite")
    }
}

impl core::error::Error for NotPositiveDefinite {}

/// Solves `(H + diag(d)) x = b` for symmetric `H`.
///
/// The solver owns its workspace, so repeated solves of the same size do not allocate.
pub trait LinearSolver<S: Scalar> {
    /// Writes the solution into `x`.
    ///
    /// # Errors
    /// [`NotPositiveDefinite`] if a pivot is not positive; the caller raises the damping.
    fn solve(
        &mut self,
        h: &SymmetricMatrix<S>,
        d: &[S],
        b: &[S],
        x: &mut [S],
    ) -> Result<(), NotPositiveDefinite>;
}

/// Dense `L D Lᵀ` factorization (no square roots), `O(n³/3)`.
#[derive(Clone, Debug, Default)]
pub struct DenseLdlt<S> {
    /// Unit lower-triangular `L`, row-major; the upper triangle is unused.
    l: Vec<S>,
    /// The pivots `D`.
    pivots: Vec<S>,
    /// Row `i` of `L D`, reused while factorizing row `i`.
    ld: Vec<S>,
}

impl<S: Scalar> DenseLdlt<S> {
    /// A solver with empty workspace; it grows on first use.
    pub const fn new() -> Self {
        Self { l: Vec::new(), pivots: Vec::new(), ld: Vec::new() }
    }

    /// Factorizes `A = H + diag(d) = L D Lᵀ` row by row:
    /// `Lᵢⱼ = (Aᵢⱼ − Σₖ Lᵢₖ Dₖ Lⱼₖ) / Dⱼ` and `Dᵢ = Aᵢᵢ − Σₖ Lᵢₖ Dₖ Lᵢₖ`.
    fn factorize(&mut self, h: &SymmetricMatrix<S>, d: &[S]) -> Result<(), NotPositiveDefinite> {
        let n = h.dim();
        self.l.resize(n * n, S::ZERO);
        self.pivots.resize(n, S::ZERO);
        self.ld.resize(n, S::ZERO);
        let tolerance = S::EPSILON * S::lit(n as f64);

        for i in 0..n {
            let a = h.row(i);
            for j in 0..i {
                let lj = &self.l[j * n..j * n + j];
                let s = a[j] - dot(&self.ld[..j], lj);
                self.ld[j] = s;
                self.l[i * n + j] = s / self.pivots[j];
            }
            let li = &self.l[i * n..i * n + i];
            let pivot = a[i] + d[i] - dot(&self.ld[..i], li);
            // NaN fails `is_finite`; tiny pivots relative to the diagonal mean a singular H.
            if pivot <= tolerance * (a[i] + d[i]).abs() || !pivot.is_finite() {
                return Err(NotPositiveDefinite);
            }
            self.pivots[i] = pivot;
        }
        Ok(())
    }
}

impl<S: Scalar> LinearSolver<S> for DenseLdlt<S> {
    fn solve(
        &mut self,
        h: &SymmetricMatrix<S>,
        d: &[S],
        b: &[S],
        x: &mut [S],
    ) -> Result<(), NotPositiveDefinite> {
        self.factorize(h, d)?;
        let n = h.dim();
        // L y = b, then Lᵀ x = D⁻¹ y.
        for i in 0..n {
            x[i] = b[i] - dot(&self.l[i * n..i * n + i], &x[..i]);
        }
        for i in 0..n {
            x[i] /= self.pivots[i];
        }
        for i in (0..n).rev() {
            let xi = x[i];
            for k in 0..i {
                x[k] -= self.l[i * n + k] * xi;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::ZERO, |acc, (&x, &y)| x.mul_add(y, acc))
}
