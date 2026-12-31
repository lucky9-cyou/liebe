//! Linear solvers for the damped normal equations `(H + diag(d)) δ = b`.
//!
//! A [`LinearSolver`] chooses its own storage for `H` (a [`NormalMatrix`]),
//! allocated once per solve from the block [`Pattern`]; the assembly then adds
//! dense [`Block`]s into it. [`DenseLdlt`] stores `H` densely and suits small
//! problems; [`SparseLdlt`](crate::SparseLdlt) and, with the `faer` feature,
//! `FaerCholesky` store only the pattern.

use core::fmt;
use core::ops::{Index, IndexMut};

use liebe::Scalar;

use crate::pattern::Pattern;

/// A dense row-major block of `H` whose top-left entry is `H[row, col]`.
///
/// Blocks are always at or above the diagonal (`row ≤ col`); a diagonal block
/// (`row == col`) is given in full and is symmetric.
#[derive(Clone, Copy, Debug)]
pub struct Block<'a, S> {
    /// Scalar row of the top-left entry.
    pub row: usize,
    /// Scalar column of the top-left entry.
    pub col: usize,
    /// Number of columns; the row count is `values.len() / cols`.
    pub cols: usize,
    /// The entries, row-major.
    pub values: &'a [S],
}

impl<S: Copy> Block<'_, S> {
    /// Number of rows.
    ///
    /// # Panics
    /// If `cols` is zero.
    #[inline(always)]
    pub const fn rows(&self) -> usize {
        self.values.len() / self.cols
    }

    /// Entry `(i, j)` of the block.
    ///
    /// # Panics
    /// If the computed index is outside `values`.
    #[inline(always)]
    pub const fn get(&self, i: usize, j: usize) -> S {
        self.values[i * self.cols + j]
    }
}

/// Storage for the symmetric normal matrix `H`, filled block by block.
pub trait NormalMatrix<S: Scalar> {
    /// Resets every stored entry to zero, keeping the structure.
    fn fill_zero(&mut self);

    /// The diagonal entry `Hᵢᵢ`.
    ///
    /// # Panics
    /// If `i` is out of range.
    fn diagonal(&self, i: usize) -> S;

    /// `H[block] += block`, mirrored below the diagonal where the storage needs it.
    ///
    /// # Panics
    /// If the block is malformed or outside the allocated pattern.
    fn add(&mut self, block: Block<'_, S>);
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
/// The solver owns its workspace: after [`allocate`](Self::allocate), repeated
/// solves with the same structure do not allocate, and any structural analysis
/// done there is reused by every [`solve`](Self::solve).
pub trait LinearSolver<S: Scalar> {
    /// How this solver stores `H`.
    type Matrix: NormalMatrix<S>;

    /// Cumulative structural analyses and attempted numerical factorizations.
    ///
    /// Dense solvers need no symbolic analysis. A failed pivot still counts as
    /// a numerical attempt, since the next damping trial refactorizes the matrix.
    fn factorizations(&self) -> Factorizations;

    /// Allocates a zero `H` with the given block structure.
    fn allocate(&mut self, pattern: &Pattern) -> Self::Matrix;

    /// Writes the solution into `x`.
    ///
    /// # Panics
    /// The slices must each have length `h.dim()`. Sparse backends also require
    /// `h` to have the pattern from their most recent [`allocate`](Self::allocate).
    ///
    /// # Errors
    /// [`NotPositiveDefinite`] if a pivot is not positive; the caller raises the damping.
    fn solve(
        &mut self,
        h: &Self::Matrix,
        d: &[S],
        b: &[S],
        x: &mut [S],
    ) -> Result<(), NotPositiveDefinite>;
}

/// How many factorizations a solver has performed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Factorizations {
    /// Structural analyses (orderings, elimination trees).
    pub symbolic: usize,
    /// Numerical attempts, including those that fail.
    pub numeric: usize,
}

// ---- Dense ----------------------------------------------------------------------------------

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
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Row `i`.
    ///
    /// # Panics
    /// If `i` is out of range.
    #[inline(always)]
    pub fn row(&self, i: usize) -> &[S] {
        &self.data[i * self.n..(i + 1) * self.n]
    }
}

impl<S: Scalar> NormalMatrix<S> for SymmetricMatrix<S> {
    #[inline]
    fn fill_zero(&mut self) {
        self.data.fill(S::ZERO);
    }

    #[inline(always)]
    fn diagonal(&self, i: usize) -> S {
        self[(i, i)]
    }

    #[inline]
    fn add(&mut self, block: Block<'_, S>) {
        for i in 0..block.rows() {
            for j in 0..block.cols {
                let v = block.get(i, j);
                self[(block.row + i, block.col + j)] += v;
                if block.row != block.col {
                    self[(block.col + j, block.row + i)] += v;
                }
            }
        }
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

/// Dense `L D Lᵀ` factorization (no square roots), `O(n³/3)`.
#[derive(Clone, Debug, Default)]
pub struct DenseLdlt<S> {
    /// Unit lower-triangular `L`, row-major; the upper triangle is unused.
    l: Vec<S>,
    /// The pivots `D`.
    pivots: Vec<S>,
    /// Row `i` of `L D`, reused while factorizing row `i`.
    ld: Vec<S>,
    numeric: usize,
}

impl<S: Scalar> DenseLdlt<S> {
    /// A solver with empty workspace; it grows on first use.
    pub const fn new() -> Self {
        Self { l: Vec::new(), pivots: Vec::new(), ld: Vec::new(), numeric: 0 }
    }

    /// Factorizes `A = H + diag(d) = L D Lᵀ` row by row:
    /// `Lᵢⱼ = (Aᵢⱼ − Σₖ Lᵢₖ Dₖ Lⱼₖ) / Dⱼ` and `Dᵢ = Aᵢᵢ − Σₖ Lᵢₖ Dₖ Lᵢₖ`.
    fn factorize(&mut self, h: &SymmetricMatrix<S>, d: &[S]) -> Result<(), NotPositiveDefinite> {
        let n = h.dim();
        self.numeric += 1;
        self.l.resize(n * n, S::ZERO);
        self.pivots.resize(n, S::ZERO);
        self.ld.resize(n, S::ZERO);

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
            check_pivot(pivot, a[i] + d[i], n)?;
            self.pivots[i] = pivot;
        }
        Ok(())
    }
}

impl<S: Scalar> LinearSolver<S> for DenseLdlt<S> {
    type Matrix = SymmetricMatrix<S>;

    fn factorizations(&self) -> Factorizations {
        Factorizations { symbolic: 0, numeric: self.numeric }
    }

    fn allocate(&mut self, pattern: &Pattern) -> SymmetricMatrix<S> {
        SymmetricMatrix::zeros(pattern.dim())
    }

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

/// Rejects a pivot that is not positive, not finite, or negligible next to the
/// diagonal entry `a` it came from (which signals a singular `H`).
#[inline(always)]
pub(crate) fn check_pivot<S: Scalar>(pivot: S, a: S, n: usize) -> Result<(), NotPositiveDefinite> {
    let tolerance = S::EPSILON * S::lit(n as f64);
    // NaN fails `is_finite`.
    if pivot <= tolerance * a.abs() || !pivot.is_finite() {
        Err(NotPositiveDefinite)
    } else {
        Ok(())
    }
}

#[inline(always)]
fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::ZERO, |acc, (&x, &y)| x.mul_add(y, acc))
}
