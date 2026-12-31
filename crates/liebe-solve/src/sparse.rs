//! Sparse storage of `H` and a dependency-free sparse `L D Lᵀ` solver.
//!
//! [`SparseSymmetric`] holds the upper triangle of `H` in compressed sparse
//! column (CSC) form with rows sorted in every column. Its structure comes from
//! the block [`Pattern`]: scalar column `j` of block `c` stores, in order, the
//! rows of every block in `above(c)` and then the rows of block `c` up to `j`.
//! Because each scalar column of a block repeats the same row structure, a
//! block's position inside a column is a per-block offset computed once.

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

    /// # Panics
    /// If the block lies outside the pattern.
    #[inline]
    fn add(&mut self, block: Block<'_, S>) {
        let (r, c) = (self.pattern.block_at(block.row), self.pattern.block_at(block.col));
        let offsets = &self.offsets[c];
        if r == c {
            let offset = offsets[offsets.len() - 1];
            for j in 0..block.cols {
                let base = self.col_ptr[block.col + j] + offset;
                for i in 0..=j {
                    self.values[base + i] += block.get(i, j);
                }
            }
        } else {
            let k = self.pattern.above(c).binary_search(&r).expect("block outside the pattern");
            for j in 0..block.cols {
                let base = self.col_ptr[block.col + j] + offsets[k];
                for i in 0..block.rows() {
                    self.values[base + i] += block.get(i, j);
                }
            }
        }
    }
}

/// Sparse up-looking `L D Lᵀ` (Davis' LDL) in the natural variable order.
///
/// The elimination tree and the column counts of `L` are computed once, in
/// [`allocate`](LinearSolver::allocate). Use [`ReusableLinearSolver::factorize`]
/// to reuse the numeric factors too. The variable order determines the fill.
/// Chains and grids added row by row stay banded. For general graphs, enable
/// the `faer` feature and use `FaerCholesky` for approximate minimum degree
/// ordering.
#[derive(Clone, Debug, Default)]
pub struct SparseLdlt<S> {
    pattern: Option<Pattern>,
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
    /// A solver with empty workspace.
    pub const fn new() -> Self {
        Self {
            pattern: None,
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

    /// Nonzeros of `L` (strictly lower part).
    pub const fn factor_nnz(&self) -> usize {
        self.l_idx.len()
    }

    /// Builds the elimination tree and the column counts of `L` from the
    /// structure of the upper triangle: row `k` of `L` is the set of tree
    /// paths from each `i < k` with `Aᵢₖ ≠ 0` up to `k`.
    fn analyze(&mut self, a: &SparseSymmetric<S>) {
        let n = a.dim();
        self.parent = vec![None; n];
        self.mark = vec![usize::MAX; n];
        let mut counts = vec![0; n];
        for k in 0..n {
            self.mark[k] = k;
            for &row in &a.row_idx[a.col_ptr[k]..a.col_ptr[k + 1]] {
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

    fn factorize<'a>(
        &'a mut self,
        a: &SparseSymmetric<S>,
        d: &[S],
    ) -> Result<Self::Factor<'a>, NotPositiveDefinite> {
        let n = a.dim();
        assert_eq!(d.len(), n);
        assert_eq!(self.pattern.as_ref(), Some(a.pattern()), "matrix pattern mismatch");
        self.count.numeric += 1;
        self.filled.fill(0);
        self.mark.fill(usize::MAX);

        for k in 0..n {
            // Scatter column k of the upper triangle into y and find, by walking
            // the elimination tree, the rows of L that row k depends on, in
            // topological order (stacked from the top of `reach`).
            let mut top = n;
            self.mark[k] = k;
            for p in a.col_ptr[k]..a.col_ptr[k + 1] {
                let mut i = a.row_idx[p];
                self.y[i] += a.values[p];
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

            let diagonal = self.y[k] + d[k];
            let mut pivot = diagonal;
            self.y[k] = S::ZERO;
            for &i in &self.reach[top..n] {
                let yi = self.y[i];
                self.y[i] = S::ZERO;
                let (start, end) = (self.l_ptr[i], self.l_ptr[i] + self.filled[i]);
                for p in start..end {
                    self.y[self.l_idx[p]] -= self.l_val[p] * yi;
                }
                let l_ki = yi / self.pivots[i];
                pivot -= l_ki * yi;
                self.l_idx[end] = k;
                self.l_val[end] = l_ki;
                self.filled[i] += 1;
            }
            if let Err(e) = check_pivot(pivot, diagonal, n) {
                self.y.fill(S::ZERO);
                return Err(e);
            }
            self.pivots[k] = pivot;
        }
        Ok(SparseFactors(self))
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
pub struct SparseFactors<'a, S>(&'a SparseLdlt<S>);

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

impl<S: Scalar> SparseLdlt<S> {
    fn solve_column(&self, x: &mut [S]) {
        // L y = b, D z = y, Lᵀ x = z, with L stored by columns.
        for j in 0..x.len() {
            let xj = x[j];
            for p in self.l_ptr[j]..self.l_ptr[j + 1] {
                x[self.l_idx[p]] -= self.l_val[p] * xj;
            }
        }
        for (xj, &pivot) in x.iter_mut().zip(&self.pivots) {
            *xj /= pivot;
        }
        for j in (0..x.len()).rev() {
            let mut xj = x[j];
            for p in self.l_ptr[j]..self.l_ptr[j + 1] {
                xj -= self.l_val[p] * x[self.l_idx[p]];
            }
            x[j] = xj;
        }
    }
}
