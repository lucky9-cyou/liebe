//! Linear solvers for the damped normal equations `(H + diag(d)) δ = b`.
//!
//! A [`LinearSolver`] chooses its own storage for `H` (a [`NormalMatrix`]),
//! allocated once per solve from the block [`Pattern`]; the assembly then adds
//! dense [`Block`]s into it. [`DenseLdlt`] stores `H` densely and suits small
//! problems; [`SparseLdlt`](crate::SparseLdlt) and, with the `faer` feature,
//! `FaerCholesky` store only the pattern.

use core::fmt;
use core::ops::{Index, IndexMut};

use liebe::{Matrix, Scalar, Vector};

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
/// The solver owns its workspace. Each [`solve`](Self::solve) reuses the
/// structural analysis from [`allocate`](Self::allocate) and factors the
/// current values. Once the workspace has grown to fit the matrix, repeated
/// solves with that structure do not allocate. For a fixed matrix and several
/// right-hand sides, use [`ReusableLinearSolver::factorize`].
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
    /// [`NotPositiveDefinite`] if a shifted diagonal is non-finite or the
    /// backend rejects a pivot. LM raises the damping after a failed trial
    /// solve. A failed undamped convergence check can trigger a retry with
    /// a diagonal shift at the numerical rank threshold.
    fn solve(
        &mut self,
        h: &Self::Matrix,
        d: &[S],
        b: &[S],
        x: &mut [S],
    ) -> Result<(), NotPositiveDefinite>;
}

/// A solver that can reuse the numeric factors of `H + diag(d)`.
///
/// The factors borrow the solver's workspace. They remain valid if `H` or
/// `d` changes, and the borrow ends before the next factorization can start.
///
/// ```
/// use liebe_solve::{DenseLdlt, Factorization, LinearSolver, ReusableLinearSolver, SymmetricMatrix};
///
/// let mut solver = DenseLdlt::<f64>::new();
/// let mut h = SymmetricMatrix::zeros(2);
/// h[(0, 1)] = 2.0;
/// h[(1, 0)] = 2.0;
/// let mut factor = solver.factorize(&h, &[4.0, 3.0])?;
///
/// let mut x = [0.0; 2];
/// factor.solve(&[6.0, 5.0], &mut x);
/// assert_eq!(x, [1.0, 1.0]);
/// let mut columns = [4.0, 2.0, 2.0, 3.0];
/// factor.solve_in_place(&mut columns);
/// assert_eq!(columns, [1.0, 0.0, 0.0, 1.0]);
/// assert_eq!(solver.factorizations().numeric, 1);
/// # Ok::<(), liebe_solve::NotPositiveDefinite>(())
/// ```
///
/// Even a failed attempt to refactor would invalidate the previous factors.
///
/// ```compile_fail,E0499
/// use liebe_solve::{DenseLdlt, Factorization, ReusableLinearSolver, SymmetricMatrix};
///
/// let mut solver = DenseLdlt::<f64>::new();
/// let h = SymmetricMatrix::zeros(1);
/// let mut first = solver.factorize(&h, &[1.0]).unwrap();
/// assert!(solver.factorize(&h, &[-1.0]).is_err());
/// first.solve_in_place(&mut [2.0]);
/// ```
pub trait ReusableLinearSolver<S: Scalar>: LinearSolver<S> {
    /// Numeric factors borrowing the solver's workspace.
    type Factor<'a>: Factorization<S>
    where
        Self: 'a;

    /// Factors `H + diag(d)` once for any number of right-hand sides.
    ///
    /// # Panics
    /// If `d.len() != h.dim()` or a sparse matrix does not match the pattern
    /// from the most recent [`allocate`](LinearSolver::allocate).
    ///
    /// # Errors
    /// [`NotPositiveDefinite`] if a shifted diagonal is non-finite or the
    /// backend rejects a pivot.
    fn factorize<'a>(
        &'a mut self,
        h: &Self::Matrix,
        d: &[S],
    ) -> Result<Self::Factor<'a>, NotPositiveDefinite>;
}

/// Numeric factors of a fixed `n × n` matrix `A = H + diag(d)`.
///
/// Each consecutive group of `n` entries is one right-hand side, so a
/// matrix of right-hand sides is column-major. Empty slices are valid.
/// The built-in backends reuse their workspace for any number of columns.
pub trait Factorization<S: Scalar> {
    /// The dimension `n` of `A`.
    fn dim(&self) -> usize;

    /// Solves `A X = B`, writing the result into `x`.
    ///
    /// # Panics
    /// If the slices differ in length or do not contain whole columns.
    fn solve(&mut self, b: &[S], x: &mut [S]) {
        x.copy_from_slice(b);
        self.solve_in_place(x);
    }

    /// Solves `A X = B`, overwriting the columns of `B` with `X`.
    ///
    /// # Panics
    /// If the slice does not contain whole columns.
    fn solve_in_place(&mut self, x: &mut [S]);
}

/// Single right-hand side required by [`LinearSolver::solve`].
pub(crate) fn solve_once<S: Scalar, L: ReusableLinearSolver<S>>(
    solver: &mut L,
    h: &L::Matrix,
    d: &[S],
    b: &[S],
    x: &mut [S],
) -> Result<(), NotPositiveDefinite> {
    assert_eq!(b.len(), d.len());
    assert_eq!(x.len(), d.len());
    solver.factorize(h, d)?.solve(b, x);
    Ok(())
}

/// A zero-dimensional system admits only the empty slice.
pub(crate) fn rhs_columns<S>(x: &mut [S], n: usize) -> core::slice::ChunksExactMut<'_, S> {
    assert!(x.len().is_multiple_of(n), "expected whole right-hand sides");
    x.chunks_exact_mut(n.max(1))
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

    /// `A x = b` on the leading `n × n` block, leaving the rest of `b` unchanged.
    pub(crate) fn solve_leading<const N: usize>(
        a: &Matrix<S, N, N>,
        n: usize,
        mut b: Vector<S, N>,
    ) -> Result<Vector<S, N>, NotPositiveDefinite> {
        let rows = a[..n].iter().map(|row| (&row[..n], S::ZERO));
        // Pack the leading block with stride n, as in the runtime-size solver.
        let mut l = [[S::ZERO; N]; N];
        let mut pivots = [S::ZERO; N];
        let mut ld = [S::ZERO; N];
        let mut factor = DenseFactors::factorize(
            rows,
            &mut l.as_flattened_mut()[..n * n],
            &mut pivots[..n],
            &mut ld,
        )?;
        factor.solve_in_place(&mut b[..n]);
        Ok(b)
    }
}

impl<S: Scalar> ReusableLinearSolver<S> for DenseLdlt<S> {
    type Factor<'a> = DenseFactors<'a, S>;

    fn factorize<'a>(
        &'a mut self,
        h: &SymmetricMatrix<S>,
        d: &[S],
    ) -> Result<Self::Factor<'a>, NotPositiveDefinite> {
        let n = h.dim();
        assert_eq!(d.len(), n);
        self.numeric += 1;
        self.l.resize(n * n, S::ZERO);
        self.pivots.resize(n, S::ZERO);
        self.ld.resize(n, S::ZERO);

        let rows = d.iter().enumerate().map(|(i, &shift)| (h.row(i), shift));
        DenseFactors::factorize(rows, &mut self.l, &mut self.pivots, &mut self.ld)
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
        solve_once(self, h, d, b, x)
    }
}

/// The `L D Lᵀ` factors of a dense matrix.
#[must_use]
pub struct DenseFactors<'a, S> {
    l: &'a [S],
    pivots: &'a [S],
}

impl<'a, S: Scalar> DenseFactors<'a, S> {
    /// `A + diag(d) = L D Lᵀ` with one diagonal shift alongside each input row.
    fn factorize<'m>(
        rows: impl Iterator<Item = (&'m [S], S)>,
        l: &'a mut [S],
        pivots: &'a mut [S],
        ld: &mut [S],
    ) -> Result<Self, NotPositiveDefinite> {
        let n = pivots.len();
        // Storing row i of L D lets both sums use the same dot product.
        // Lᵢⱼ = (Aᵢⱼ − Σₖ Lᵢₖ Dₖ Lⱼₖ) / Dⱼ and Dᵢ = Aᵢᵢ + dᵢ − Σₖ Lᵢₖ Dₖ Lᵢₖ.
        for (i, (a, shift)) in rows.enumerate() {
            let (previous, rest) = l.split_at_mut(i * n);
            let li = &mut rest[..i];
            for (j, lj) in previous.chunks_exact(n).enumerate() {
                let s = a[j] - dot(&ld[..j], &lj[..j]);
                ld[j] = s;
                li[j] = s / pivots[j];
            }
            let diagonal = a[i] + shift;
            let pivot = diagonal - dot(&ld[..i], li);
            check_pivot(pivot, diagonal, n)?;
            pivots[i] = pivot;
        }
        Ok(Self { l, pivots })
    }
}

impl<S: Scalar> Factorization<S> for DenseFactors<'_, S> {
    fn dim(&self) -> usize {
        self.pivots.len()
    }

    fn solve_in_place(&mut self, x: &mut [S]) {
        let n = self.dim();
        // L y = b, then Lᵀ x = D⁻¹ y.
        for column in rhs_columns(x, n) {
            let rows = self.l.chunks_exact(n).enumerate();
            for (i, row) in rows.clone() {
                let s = dot(&row[..i], &column[..i]);
                column[i] -= s;
            }
            for (xi, &pivot) in column.iter_mut().zip(self.pivots) {
                *xi /= pivot;
            }
            for (i, row) in rows.rev() {
                let xi = column[i];
                for k in 0..i {
                    column[k] -= row[k] * xi;
                }
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_ldlt_uses_the_leading_dimension_for_the_pivot_threshold() {
        // The second pivot is 3ε, resolvable for the 2 × 2 system but below
        // a threshold incorrectly computed from the full storage dimension.
        let mut a = Matrix([[f64::NAN; 4]; 4]);
        let d = 3.0 * f64::EPSILON;
        a[0][0] = 1.0;
        a[1][0] = 1.0;
        a[1][1] = 1.0 + d;
        let b = Vector([0.0, d, 3.0, 4.0]);
        assert_eq!(DenseLdlt::solve_leading(&a, 2, b), Ok(Vector([-1.0, 1.0, 3.0, 4.0])));
        a[1][1] = 1.0 + f64::EPSILON;
        assert_eq!(DenseLdlt::solve_leading(&a, 2, b), Err(NotPositiveDefinite));
    }
}
