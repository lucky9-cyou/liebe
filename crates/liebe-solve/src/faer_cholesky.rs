//! Sparse Cholesky through [`faer`], with an approximate-minimum-degree ordering.
//!
//! The ordering and the symbolic factorization (elimination tree, supernodes)
//! are computed once in [`allocate`](LinearSolver::allocate). A call to
//! [`ReusableLinearSolver::factorize`] then computes the numeric factors.
//! A non-positive pivot in `LLᵀ` tells Levenberg–Marquardt to raise λ.
//!
//! All backends reject non-finite diagonal entries. For finite entries,
//! [`DenseLdlt`](crate::DenseLdlt) and [`SparseLdlt`](crate::SparseLdlt) reject
//! pivots `≤ nε|aᵢᵢ|`, while faer accepts any positive pivot. A nearly singular
//! `H` can therefore give a huge step. LM rejects it through the gain ratio and
//! raises λ. The three backends agree on termination in `tests/backends.rs`,
//! including for a gauge-singular `H`.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltRef, SymbolicCholesky, SymmetricOrdering,
    factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::traits::RealField;
use faer::{Conj, MatMut, Par, Side};
use liebe::Scalar;

use crate::linear::{
    Factorization, Factorizations, LinearSolver, NotPositiveDefinite, ReusableLinearSolver,
    rhs_columns, solve_once,
};
use crate::pattern::Pattern;
use crate::sparse::SparseSymmetric;

/// Sparse `LLᵀ` with AMD ordering and cached symbolic analysis, via `faer`.
#[derive(Default)]
pub struct FaerCholesky<S> {
    analysis: Option<Analysis<S>>,
    count: Factorizations,
}

struct Analysis<S> {
    pattern: Pattern,
    symbolic: SymbolicCholesky<usize>,
    /// Values of `L`, in the layout `symbolic` dictates.
    factor: Vec<S>,
    /// `H + diag(d)`, sharing the structure of `H`.
    shifted: Vec<S>,
    workspace: MemBuffer,
}

impl<S: Scalar + RealField> FaerCholesky<S> {
    /// A solver with no analysis yet.
    pub const fn new() -> Self {
        Self { analysis: None, count: Factorizations { symbolic: 0, numeric: 0 } }
    }

    /// Nonzeros of the factor `L`, fill included.
    pub fn factor_nnz(&self) -> usize {
        self.analysis.as_ref().map_or(0, |a| a.factor.len())
    }
}

impl<S> core::fmt::Debug for FaerCholesky<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FaerCholesky")
            .field("analyzed", &self.analysis.is_some())
            .field("count", &self.count)
            .finish()
    }
}

/// The structure of `h` as faer sees it.
fn structure<S: Scalar>(h: &SparseSymmetric<S>) -> SymbolicSparseColMatRef<'_, usize> {
    SymbolicSparseColMatRef::new_checked(h.dim(), h.dim(), h.col_ptr(), None, h.row_idx())
}

impl<S: Scalar + RealField> LinearSolver<S> for FaerCholesky<S> {
    type Matrix = SparseSymmetric<S>;

    fn factorizations(&self) -> Factorizations {
        self.count
    }

    /// # Panics
    /// If faer runs out of memory during the analysis.
    fn allocate(&mut self, pattern: &Pattern) -> SparseSymmetric<S> {
        let h = SparseSymmetric::new(pattern);
        let symbolic = factorize_symbolic_cholesky(
            structure(&h),
            Side::Upper,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams::default(),
        )
        .expect("symbolic Cholesky analysis failed");
        let scratch = StackReq::or(
            symbolic.factorize_numeric_llt_scratch::<S>(Par::Seq, Default::default()),
            symbolic.solve_in_place_scratch::<S>(1, Par::Seq),
        );
        self.analysis = Some(Analysis {
            pattern: pattern.clone(),
            factor: vec![S::ZERO; symbolic.len_val()],
            shifted: vec![S::ZERO; h.nnz()],
            workspace: MemBuffer::new(scratch),
            symbolic,
        });
        self.count.symbolic += 1;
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

impl<S: Scalar + RealField> ReusableLinearSolver<S> for FaerCholesky<S> {
    type Factor<'a> = FaerFactors<'a, S>;

    fn factorize<'a>(
        &'a mut self,
        h: &SparseSymmetric<S>,
        d: &[S],
    ) -> Result<Self::Factor<'a>, NotPositiveDefinite> {
        let a = self.analysis.as_mut().expect("factorize before allocate");
        assert_eq!(d.len(), h.dim());
        assert_eq!(&a.pattern, h.pattern(), "matrix pattern mismatch");
        self.count.numeric += 1;
        a.shifted.copy_from_slice(h.values());
        for (i, &di) in d.iter().enumerate() {
            let diagonal = &mut a.shifted[h.col_ptr()[i + 1] - 1];
            *diagonal += di;
            // Faer's positive-pivot test accepts +∞ and would yield a zero step.
            if !Scalar::is_finite(*diagonal) {
                return Err(NotPositiveDefinite);
            }
        }

        let stack = MemStack::new(&mut a.workspace);
        let llt = a
            .symbolic
            .factorize_numeric_llt(
                &mut a.factor,
                SparseColMatRef::new(structure(h), &a.shifted),
                Side::Upper,
                LltRegularization::default(),
                Par::Seq,
                stack,
                Default::default(),
            )
            .map_err(|_| NotPositiveDefinite)?;

        Ok(FaerFactors { llt, workspace: &mut a.workspace })
    }
}

/// The `L Lᵀ` factors of a sparse matrix with faer's fill-reducing permutation.
#[must_use]
pub struct FaerFactors<'a, S> {
    llt: LltRef<'a, usize, S>,
    workspace: &'a mut MemBuffer,
}

impl<S: Scalar + RealField> Factorization<S> for FaerFactors<'_, S> {
    fn dim(&self) -> usize {
        self.llt.nrows()
    }

    fn solve_in_place(&mut self, x: &mut [S]) {
        let n = self.dim();
        // A single column of scratch suffices regardless of the batch size.
        for column in rhs_columns(x, n) {
            self.llt.solve_in_place_with_conj(
                Conj::No,
                MatMut::from_column_major_slice_mut(column, n, 1),
                Par::Seq,
                MemStack::new(self.workspace),
            );
        }
    }
}
