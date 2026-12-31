//! Sparse Cholesky through [`faer`], with an approximate-minimum-degree ordering.
//!
//! The ordering and the symbolic factorization (elimination tree, supernodes)
//! are computed once in [`allocate`](LinearSolver::allocate); every solve
//! refactorizes the values only. `LLᵀ` rather than `LDLᵀ` is used on purpose: it
//! fails on a non-positive pivot, which tells Levenberg–Marquardt to raise λ.
//!
//! The pivot test is looser than in [`DenseLdlt`](crate::DenseLdlt) and
//! [`SparseLdlt`](crate::SparseLdlt), which also reject pivots `≤ nε|aᵢᵢ|`:
//! faer rejects only `≤ 0`. On a nearly singular `H` faer may therefore return a
//! huge step where the `LDLᵀ` backends fail; LM rejects that step through its gain
//! ratio and raises λ either way, and `tests/backends.rs` checks that all three
//! backends reach the same termination, including on a gauge-singular `H`.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymbolicCholesky, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::traits::RealField;
use faer::{Conj, MatMut, Par, Side};
use liebe_core::Scalar;

use crate::linear::{Factorizations, LinearSolver, NotPositiveDefinite};
use crate::pattern::Pattern;
use crate::sparse::SparseSymmetric;

/// Sparse `LLᵀ` with AMD ordering and cached symbolic analysis, via `faer`.
#[derive(Default)]
pub struct FaerCholesky<S> {
    analysis: Option<Analysis<S>>,
    count: Factorizations,
}

struct Analysis<S> {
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

    /// Factorizations performed so far.
    pub const fn factorizations(&self) -> Factorizations {
        self.count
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
        let a = self.analysis.as_mut().expect("solve before allocate");
        a.shifted.copy_from_slice(h.values());
        for (i, &di) in d.iter().enumerate() {
            a.shifted[h.col_ptr()[i + 1] - 1] += di;
        }

        self.count.numeric += 1;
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

        x.copy_from_slice(b);
        let n = x.len();
        llt.solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(x, n, 1),
            Par::Seq,
            MemStack::new(&mut a.workspace),
        );
        Ok(())
    }
}
