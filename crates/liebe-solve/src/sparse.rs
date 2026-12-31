//! Sparse storage of `H` and a dependency-free sparse `L D Lᵀ` solver.
//!
//! [`SparseSymmetric`] holds the upper triangle of `H` in compressed sparse
//! column (CSC) form with rows sorted in every column. Its structure comes from
//! the block [`Pattern`]: scalar column `j` of block `c` stores, in order, the
//! rows of every block in `above(c)` and then the rows of block `c` up to `j`.
//! Because each scalar column of a block repeats the same row structure, a
//! block's position inside a column is a per-block offset computed once.

mod ordering;
#[cfg(test)]
mod tests;

use liebe::Scalar;

use crate::linear::{
    Block, Factorization, Factorizations, LinearSolver, NormalMatrix, NotPositiveDefinite,
    ReusableLinearSolver, check_pivot, rhs_columns, solve_once,
};
use crate::pattern::Pattern;

/// The upper triangle of a symmetric matrix, CSC, with a block [`Pattern`].
#[derive(Clone, Debug, PartialEq)]
pub struct SparseSymmetric<S> {
    pattern: Pattern,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<S>,
    /// For block column `c`: where each block of `above(c)` starts inside one of
    /// its scalar columns, then where the diagonal block starts.
    offsets: Vec<Vec<usize>>,
}

impl<S: Scalar> SparseSymmetric<S> {
    /// The zero matrix with the structure of `pattern`.
    pub fn new(pattern: &Pattern) -> Self {
        let (n, nnz) = (pattern.dim(), pattern.nnz());
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(nnz);
        let mut offsets = Vec::with_capacity(pattern.blocks());
        col_ptr.push(0);

        for c in 0..pattern.blocks() {
            let rows_above = pattern.above(c).iter().flat_map(|&r| {
                let start = pattern.start(r);
                start..start + pattern.width(r)
            });
            let block_offsets: Vec<usize> = pattern
                .above(c)
                .iter()
                .scan(0, |offset, &r| {
                    let start = *offset;
                    *offset += pattern.width(r);
                    Some(start)
                })
                .chain(core::iter::once(pattern.above(c).iter().map(|&r| pattern.width(r)).sum()))
                .collect();

            let first = pattern.start(c);
            for column in first..first + pattern.width(c) {
                row_idx.extend(rows_above.clone());
                row_idx.extend(first..=column);
                col_ptr.push(row_idx.len());
            }
            offsets.push(block_offsets);
        }

        debug_assert_eq!(row_idx.len(), nnz);
        Self { pattern: pattern.clone(), col_ptr, row_idx, values: vec![S::ZERO; nnz], offsets }
    }

    /// The dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.pattern.dim()
    }

    /// Stored (structural) nonzeros; independent of the values.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Column pointers, `n + 1` entries.
    #[inline]
    pub fn col_ptr(&self) -> &[usize] {
        &self.col_ptr
    }

    /// Row index of every stored entry, sorted within each column.
    #[inline]
    pub fn row_idx(&self) -> &[usize] {
        &self.row_idx
    }

    /// Value of every stored entry.
    #[inline]
    pub fn values(&self) -> &[S] {
        &self.values
    }

    /// The block structure.
    #[inline]
    pub const fn pattern(&self) -> &Pattern {
        &self.pattern
    }

    /// Position of each diagonal entry: the last entry of its column.
    #[inline]
    fn diagonal_index(&self, i: usize) -> usize {
        self.col_ptr[i + 1] - 1
    }
}

impl<S: Scalar> NormalMatrix<S> for SparseSymmetric<S> {
    #[inline]
    fn fill_zero(&mut self) {
        self.values.fill(S::ZERO);
    }

    #[inline(always)]
    fn diagonal(&self, i: usize) -> S {
        self.values[self.diagonal_index(i)]
    }

    /// Adds the upper triangle of a diagonal block or a rectangular block above it.
    ///
    /// Scalar offsets need not coincide with variable boundaries. A diagonal
    /// block must be square and is assumed symmetric.
    ///
    /// # Panics
    /// If the block is empty, has an incomplete row, is neither square on the
    /// diagonal nor strictly above it, or lies outside the pattern.
    #[inline]
    fn add(&mut self, block: Block<'_, S>) {
        let cols = block.cols;
        assert!(
            cols > 0 && !block.values.is_empty() && block.values.len().is_multiple_of(cols),
            "malformed block"
        );
        let rows = block.rows();
        let row_end = block.row.checked_add(rows).expect("block outside the pattern");
        let col_end = block.col.checked_add(cols).expect("block outside the pattern");
        let diagonal = block.row == block.col;
        assert!(row_end <= block.col || (diagonal && rows == cols), "malformed block");
        assert!(col_end <= self.dim(), "block outside the pattern");

        // Inside one variable pair the same offset works for every scalar column.
        let (r, c) = (self.pattern.block_at(block.row), self.pattern.block_at(block.col));
        let offset = if row_end <= self.pattern.start(r + 1) && col_end <= self.pattern.start(c + 1)
        {
            let above = self.pattern.above(c);
            let k = if r == c {
                above.len()
            } else {
                above.binary_search(&r).expect("block outside the pattern")
            };
            Some(self.offsets[c][k] + (block.row - self.pattern.start(r)))
        } else {
            None
        };
        for j in 0..cols {
            let column = block.col + j;
            let len = if diagonal { j + 1 } else { rows };
            let start = self.col_ptr[column];
            let offset = offset.unwrap_or_else(|| {
                let indices = &self.row_idx[start..self.col_ptr[column + 1]];
                let first = indices.binary_search(&block.row).expect("block outside the pattern");
                // Since the row indices increase strictly, the last row detects any gap.
                assert_eq!(
                    indices.get(first + len - 1),
                    Some(&(block.row + len - 1)),
                    "block outside the pattern"
                );
                first
            });
            let base = start + offset;
            for i in 0..len {
                self.values[base + i] += block.get(i, j);
            }
        }
    }
}

/// Sparse up-looking `P (H + diag(d)) Pᵀ = L D Lᵀ` (Davis' LDL).
///
/// By default, eliminate a block of minimum scalar degree at each step to
/// reduce fill. Ties favour earlier blocks. [`allocate`](LinearSolver::allocate)
/// computes this permutation, the elimination tree and column counts once.
/// Use [`ReusableLinearSolver::factorize`] to reuse the numeric factors.
/// Matrix assembly, damping, right-hand sides and solutions all keep the
/// original variable order. Use [`natural_order`](Self::natural_order) to
/// skip the ordering step when a good elimination order is already known.
///
/// ```
/// use liebe_solve::{LinearSolver, Pattern, SparseLdlt};
///
/// // A star with the centre first. Eliminating it first links every pair of leaves.
/// let star = Pattern::new([1; 5], (1..5).map(|i| (0, i)));
/// let mut solver = SparseLdlt::<f64>::new();
/// solver.allocate(&star);
/// assert_eq!(solver.factor_nnz(), 4);
/// let mut natural = SparseLdlt::<f64>::natural_order();
/// natural.allocate(&star);
/// assert_eq!(natural.factor_nnz(), 10);
/// ```
#[derive(Clone, Debug, Default)]
pub struct SparseLdlt<S> {
    pattern: Option<Pattern>,
    natural_order: bool,
    /// Original scalar index of each factor column.
    order: Vec<usize>,
    /// Strictly upper entries of `P H Pᵀ` as (row, original value index).
    columns: Vec<Vec<(usize, usize)>>,
    /// Elimination-tree parent of each column, `None` at a root.
    parent: Vec<Option<usize>>,
    /// Column pointers of `L` (strictly lower part).
    l_ptr: Vec<usize>,
    l_idx: Vec<usize>,
    l_val: Vec<S>,
    pivots: Vec<S>,
    /// Workspace: the dense row being eliminated, the nonzero pattern of that
    /// row, per-column fill counters and visit marks.
    y: Vec<S>,
    reach: Vec<usize>,
    filled: Vec<usize>,
    mark: Vec<usize>,
    count: Factorizations,
}

impl<S: Scalar> SparseLdlt<S> {
    /// A solver with deterministic minimum-degree ordering.
    pub const fn new() -> Self {
        Self {
            pattern: None,
            natural_order: false,
            order: Vec::new(),
            columns: Vec::new(),
            parent: Vec::new(),
            l_ptr: Vec::new(),
            l_idx: Vec::new(),
            l_val: Vec::new(),
            pivots: Vec::new(),
            y: Vec::new(),
            reach: Vec::new(),
            filled: Vec::new(),
            mark: Vec::new(),
            count: Factorizations { symbolic: 0, numeric: 0 },
        }
    }

    /// A solver that eliminates variables in their original block order.
    pub const fn natural_order() -> Self {
        let mut solver = Self::new();
        solver.natural_order = true;
        solver
    }

    /// Nonzeros of `L` (strictly lower part).
    pub const fn factor_nnz(&self) -> usize {
        self.l_idx.len()
    }

    /// Builds the elimination tree and the column counts of `L` from the
    /// structure of the upper triangle: row `k` of `L` is the set of tree
    /// paths from each `i < k` with `(P H Pᵀ)ᵢₖ ≠ 0` up to `k`.
    fn analyze(&mut self, a: &SparseSymmetric<S>) {
        let n = a.dim();
        self.order = if self.natural_order {
            (0..n).collect()
        } else {
            ordering::minimum_degree(a.pattern())
        };
        self.columns = ordering::columns(a, &self.order);
        self.parent = vec![None; n];
        self.mark = vec![usize::MAX; n];
        let mut counts = vec![0; n];
        for k in 0..n {
            self.mark[k] = k;
            for &(row, _) in &self.columns[k] {
                let mut i = row;
                while i < k && self.mark[i] != k {
                    if self.parent[i].is_none() {
                        self.parent[i] = Some(k);
                    }
                    counts[i] += 1;
                    self.mark[i] = k;
                    i = self.parent[i].unwrap_or(k);
                }
            }
        }
        self.l_ptr = core::iter::once(0)
            .chain(counts.iter().scan(0, |end, &count| {
                *end += count;
                Some(*end)
            }))
            .collect();
        let l_nnz = self.l_ptr[n];
        self.l_idx = vec![0; l_nnz];
        self.l_val = vec![S::ZERO; l_nnz];
        self.pivots = vec![S::ZERO; n];
        self.y = vec![S::ZERO; n];
        self.reach = vec![0; n];
        self.filled = vec![0; n];
        self.count.symbolic += 1;
    }
}

impl<S: Scalar> ReusableLinearSolver<S> for SparseLdlt<S> {
    type Factor<'a> = SparseFactors<'a, S>;

    /// Factorizes `P (H + diag(d)) Pᵀ = L D Lᵀ`, one row of `L` at a time.
    fn factorize<'a>(
        &'a mut self,
        a: &SparseSymmetric<S>,
        d: &[S],
    ) -> Result<Self::Factor<'a>, NotPositiveDefinite> {
        let n = a.dim();
        assert_eq!(d.len(), n);
        assert_eq!(self.pattern.as_ref(), Some(a.pattern()), "matrix pattern mismatch");
        self.count.numeric += 1;
        self.y.fill(S::ZERO);
        self.filled.fill(0);
        self.mark.fill(usize::MAX);

        for k in 0..n {
            // Scatter column k of the upper triangle into y and find, by walking
            // the elimination tree, the rows of L that row k depends on, in
            // topological order (stacked from the top of `reach`).
            let mut top = n;
            self.mark[k] = k;
            for &(mut i, p) in &self.columns[k] {
                self.y[i] = a.values[p];
                let mut len = 0;
                while self.mark[i] != k {
                    self.reach[len] = i;
                    len += 1;
                    self.mark[i] = k;
                    i = self.parent[i].unwrap_or(k);
                }
                while len > 0 {
                    len -= 1;
                    top -= 1;
                    self.reach[top] = self.reach[len];
                }
            }

            let original = self.order[k];
            let diagonal = a.diagonal(original) + d[original];
            let mut pivot = diagonal;
            for &i in &self.reach[top..n] {
                let yi = self.y[i];
                self.y[i] = S::ZERO;
                let (start, end) = (self.l_ptr[i], self.l_ptr[i] + self.filled[i]);
                for p in start..end {
                    let row = self.l_idx[p];
                    self.y[row] = (-yi).mul_add(self.l_val[p], self.y[row]);
                }
                let l_ki = yi / self.pivots[i];
                pivot = (-yi).mul_add(l_ki, pivot);
                self.l_idx[end] = k;
                self.l_val[end] = l_ki;
                self.filled[i] += 1;
            }
            check_pivot(pivot, diagonal, n)?;
            self.pivots[k] = pivot;
        }
        Ok(SparseFactors(self))
    }
}

impl<S: Scalar> SparseLdlt<S> {
    /// `x ← Pᵀ L⁻ᵀ D⁻¹ L⁻¹ P x`, using the factorization workspace for `P x`.
    fn solve_column(&mut self, x: &mut [S]) {
        let y = &mut self.y;
        for (yj, &original) in y.iter_mut().zip(&self.order) {
            *yj = x[original];
        }
        for j in 0..y.len() {
            let yj = y[j];
            for p in self.l_ptr[j]..self.l_ptr[j + 1] {
                let row = self.l_idx[p];
                y[row] = (-yj).mul_add(self.l_val[p], y[row]);
            }
        }
        for (yj, &pivot) in y.iter_mut().zip(&self.pivots) {
            *yj /= pivot;
        }
        for j in (0..y.len()).rev() {
            let mut yj = y[j];
            for p in self.l_ptr[j]..self.l_ptr[j + 1] {
                yj = (-self.l_val[p]).mul_add(y[self.l_idx[p]], yj);
            }
            y[j] = yj;
            x[self.order[j]] = yj;
        }
    }
}

impl<S: Scalar> LinearSolver<S> for SparseLdlt<S> {
    type Matrix = SparseSymmetric<S>;

    fn factorizations(&self) -> Factorizations {
        self.count
    }

    fn allocate(&mut self, pattern: &Pattern) -> SparseSymmetric<S> {
        let h = SparseSymmetric::new(pattern);
        self.analyze(&h);
        self.pattern = Some(pattern.clone());
        h
    }

    fn solve(
        &mut self,
        h: &SparseSymmetric<S>,
        d: &[S],
        b: &[S],
        x: &mut [S],
    ) -> Result<(), NotPositiveDefinite> {
        solve_once(self, h, d, b, x)
    }
}

/// The `L D Lᵀ` factors of a sparse matrix.
#[must_use]
pub struct SparseFactors<'a, S>(&'a mut SparseLdlt<S>);

impl<S: Scalar> Factorization<S> for SparseFactors<'_, S> {
    fn dim(&self) -> usize {
        self.0.pivots.len()
    }

    fn solve_in_place(&mut self, x: &mut [S]) {
        for column in rhs_columns(x, self.dim()) {
            self.0.solve_column(column);
        }
    }
}
