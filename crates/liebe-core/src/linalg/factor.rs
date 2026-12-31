//! Fixed-size factorizations of symmetric matrices.

use core::fmt;

use super::{Matrix, Scalar, Vector, max_abs};

/// `A = L Lᵀ` for a symmetric positive-definite matrix.
///
/// ```
/// use liebe_core::{Matrix, Vector, linalg::Cholesky};
///
/// let a = Matrix([[4., 2.], [2., 5.]]);
/// let factor = Cholesky::try_new(a).unwrap();
/// assert_eq!(factor.solve(Vector([6., 7.])), Vector([1., 1.]));
/// ```
#[must_use]
#[derive(Clone, Debug)]
pub struct Cholesky<S, const N: usize> {
    l: Matrix<S, N, N>,
}

impl<S: Scalar, const N: usize> Cholesky<S, N> {
    /// Factors the lower triangle of `a`, returning `None` for a nonpositive or non-finite pivot.
    #[inline]
    pub fn try_new(mut a: Matrix<S, N, N>) -> Option<Self> {
        for j in 0..N {
            let pivot = (a[j][j] - (0..j).fold(S::ZERO, |acc, k| acc + a[j][k].squared())).sqrt();
            if !pivot.is_finite() || pivot <= S::ZERO {
                return None;
            }
            a[j][j] = pivot;
            for i in j + 1..N {
                let dot = (0..j).fold(S::ZERO, |acc, k| acc + a[i][k] * a[j][k]);
                a[i][j] = (a[i][j] - dot) / pivot;
            }
        }
        Some(Self { l: a })
    }

    /// `x = L⁻ᵀ L⁻¹ b`, the solution of `A x = b`.
    #[inline]
    pub fn solve(&self, mut b: Vector<S, N>) -> Vector<S, N> {
        let l = &self.l;
        for i in 0..N {
            b[i] = (b[i] - (0..i).fold(S::ZERO, |acc, k| acc + l[i][k] * b[k])) / l[i][i];
        }
        for i in (0..N).rev() {
            b[i] = (b[i] - (i + 1..N).fold(S::ZERO, |acc, k| acc + l[k][i] * b[k])) / l[i][i];
        }
        b
    }
}

/// Why a diagonal-pivoted factorization failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LdltError {
    /// A negative pivot or nonzero coupling rules out positive semidefiniteness.
    Indefinite,
    /// A matrix entry or an intermediate result was non-finite.
    NonFinite,
    /// The first index exceeded the dimension or the tolerance was negative or non-finite.
    InvalidArgument,
}

impl fmt::Display for LdltError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Indefinite => "matrix is not positive semidefinite",
            Self::NonFinite => "non-finite entry in LDLᵀ factorization",
            Self::InvalidArgument => "invalid LDLᵀ starting index or tolerance",
        })
    }
}

impl core::error::Error for LdltError {}

/// `P A Pᵀ = L D Lᵀ` with diagonal pivoting for a positive semidefinite matrix.
///
/// The largest remaining diagonal is eliminated first. `L` has unit diagonal
/// and `D` holds the positive pivots followed by zeros. For a truncated
/// factorization the omitted Schur complement is treated as zero.
///
/// ```
/// use liebe_core::{Matrix, Vector, linalg::PivotedLdlt};
///
/// let a = Matrix([[2., 2.], [2., 4.]]);
/// let factor = PivotedLdlt::try_new(a).unwrap();
/// assert_eq!(factor.rank(), 2);
/// assert_eq!(factor.solve(Vector([6., 10.])), Some(Vector([1., 2.])));
/// ```
#[must_use]
#[derive(Clone, Debug)]
pub struct PivotedLdlt<S, const N: usize> {
    ld: Matrix<S, N, N>,
    swaps: [usize; N],
    first: usize,
    end: usize,
}

impl<S: Scalar, const N: usize> PivotedLdlt<S, N> {
    /// Factors the lower triangle of `a` with zero tolerance.
    ///
    /// # Errors
    ///
    /// Rejects non-finite entries, negative pivots (even from roundoff)
    /// and any nonzero coupling to a zero diagonal.
    #[inline]
    pub fn try_new(a: Matrix<S, N, N>) -> Result<Self, LdltError> {
        Self::try_trailing(a, 0, S::ZERO)
    }

    /// Factors the lower triangle of `a[first.., first..]` with absolute tolerance `τ`.
    ///
    /// Stops when every remaining entry has magnitude at most `τ`. All
    /// substitutions and permutations leave the prefix `0..first` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`LdltError`] for invalid parameters, non-finite entries or
    /// negative curvature beyond the tolerance.
    #[inline]
    pub fn try_trailing(
        mut a: Matrix<S, N, N>,
        first: usize,
        tolerance: S,
    ) -> Result<Self, LdltError> {
        if first > N || !tolerance.is_finite() || tolerance < S::ZERO {
            return Err(LdltError::InvalidArgument);
        }
        for i in first..N {
            for j in first..=i {
                if !a[i][j].is_finite() {
                    return Err(LdltError::NonFinite);
                }
                a[j][i] = a[i][j];
            }
        }
        let mut factor = Self { ld: a, swaps: [0; N], first, end: first };
        for k in first..N {
            let Some(pivot) = factor.pivot(k, tolerance)? else { break };
            factor.swaps[k] = pivot;
            if pivot != k {
                factor.ld.swap(pivot, k);
                for row in &mut factor.ld[k..] {
                    row.swap(pivot, k);
                }
            }
            factor.eliminate(k, tolerance)?;
            factor.end += 1;
        }
        Ok(factor)
    }

    /// Select the largest diagonal unless the entire Schur complement is negligible.
    fn pivot(&self, k: usize, tolerance: S) -> Result<Option<usize>, LdltError> {
        let a = &self.ld;
        let pivot = (k + 1..N).fold(k, |p, i| if a[i][i] > a[p][p] { i } else { p });
        let diagonal = a[pivot][pivot];
        if diagonal <= tolerance {
            let peak = max_abs(a[k..].iter().flat_map(|row| row[k..].iter().copied()));
            if peak <= tolerance {
                return Ok(None);
            }
            // A coupling c gives a Rayleigh quotient at most d − |c| along
            // (eᵢ ± eⱼ)/√2. A marginally larger coupling alone does not prove
            // negative curvature. Eliminate d and test the next complement.
            if peak > diagonal + tolerance {
                return Err(LdltError::Indefinite);
            }
        }
        Ok(Some(pivot))
    }

    /// `Lᵢₖ = Aᵢₖ / Dₖ`, then `Aᵢⱼ ← Aᵢⱼ − Lᵢₖ Aₖⱼ`.
    fn eliminate(&mut self, k: usize, tolerance: S) -> Result<(), LdltError> {
        let a = &mut self.ld;
        for i in k + 1..N {
            // Check exact zeros before squaring a tiny coupling can erase it.
            if tolerance == S::ZERO && a[i][i] == S::ZERO && a[i][k] != S::ZERO {
                return Err(LdltError::Indefinite);
            }
            // Dividing first keeps |Lᵢₖ| ≤ 1 for a positive semidefinite matrix.
            let l = a[i][k] / a[k][k];
            for j in k + 1..=i {
                let reduced = a[i][j] - l * a[k][j];
                if !reduced.is_finite() {
                    return Err(LdltError::NonFinite);
                }
                a[i][j] = reduced;
                a[j][i] = reduced;
            }
            a[i][k] = l;
        }
        Ok(())
    }

    /// The number of positive pivots in the factored block.
    pub const fn rank(&self) -> usize {
        self.end - self.first
    }

    /// The positive entries of `D` in elimination order.
    pub fn pivots(&self) -> impl ExactSizeIterator<Item = S> + '_ {
        (self.first..self.end).map(|i| self.ld[i][i])
    }

    /// `B ← P B` for a vector or the rows of a matrix.
    pub fn permute<T>(&self, rows: &mut [T; N]) {
        for k in self.first..self.end {
            rows.swap(k, self.swaps[k]);
        }
    }

    /// `x = L⁻¹ b` in pivot order.
    pub fn solve_lower(&self, mut b: Vector<S, N>) -> Vector<S, N> {
        for i in self.first..N {
            let previous =
                (self.first..self.end.min(i)).fold(S::ZERO, |sum, j| sum + self.ld[i][j] * b[j]);
            b[i] -= previous;
        }
        b
    }

    /// `b ← L⁻¹ b` and `eᵢ ← eᵢ + Σⱼ<ᵢ |Lᵢⱼ| eⱼ` in pivot order.
    ///
    /// Propagates componentwise input error bounds alongside the successive
    /// subtractions. The caller budgets for rounding of the solve itself.
    pub fn solve_lower_with_error(&self, b: &mut Vector<S, N>, error: &mut Vector<S, N>) {
        for j in self.first..self.end {
            for i in j + 1..N {
                let l = self.ld[i][j];
                b[i] = b[i] - l * b[j];
                error[i] = error[i] + l.abs() * error[j];
            }
        }
    }

    /// `x = D⁺ b` in pivot order, with zero in the null coordinates.
    pub fn solve_diagonal(&self, mut b: Vector<S, N>) -> Vector<S, N> {
        for i in self.first..self.end {
            b[i] /= self.ld[i][i];
        }
        b[self.end..].fill(S::ZERO);
        b
    }

    /// `x = L⁻ᵀ b` in pivot order.
    pub fn solve_upper(&self, mut b: Vector<S, N>) -> Vector<S, N> {
        for i in (self.first..self.end).rev() {
            let next = (i + 1..N).fold(S::ZERO, |sum, j| sum + self.ld[j][i] * b[j]);
            b[i] -= next;
        }
        b
    }

    /// `x = Pᵀ L⁻ᵀ D⁻¹ L⁻¹ P b` in the original order, or `None` for a singular block.
    pub fn solve(&self, mut b: Vector<S, N>) -> Option<Vector<S, N>> {
        if self.end != N {
            return None;
        }
        self.permute(&mut b);
        let mut x = self.solve_upper(self.solve_diagonal(self.solve_lower(b)));
        for k in (self.first..self.end).rev() {
            x.swap(k, self.swaps[k]);
        }
        Some(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assert_close;

    #[test]
    fn cholesky_solves_the_original_system() {
        let a = Matrix([[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]]);
        let b = Vector([1.0, 2.0, 3.0]);
        // Three pivots, two triangular solves and the final product at scale ‖b‖.
        let error = a * Cholesky::try_new(a).unwrap().solve(b) - b;
        assert_close!(error.norm(), 0.0, 10.0 * f64::EPSILON * b.norm());
    }

    #[test]
    fn cholesky_requires_finite_positive_pivots_in_the_lower_triangle() {
        let a = Matrix([[4., f32::NAN], [2., 5.]]);
        assert_eq!(Cholesky::try_new(a).unwrap().solve(Vector([6., 7.])), Vector([1., 1.]));
        for d in [1., 0., f32::INFINITY, f32::NAN] {
            assert!(Cholesky::try_new(Matrix([[4., 2.], [2., d]])).is_none());
        }
    }

    #[test]
    fn ldlt_undoes_successive_pivot_swaps_in_reverse_order() {
        let a = Matrix([[3., 2., 2.], [2., 8., 0.], [2., 0., 4.]]);
        let factor = PivotedLdlt::try_new(a).unwrap();
        let mut order = [0, 1, 2];
        factor.permute(&mut order);
        assert_eq!(order, [1, 2, 0]);
        assert!(factor.pivots().eq([8., 4., 1.5]));
        for i in 0..3 {
            let x = Vector::unit(i);
            assert_eq!(factor.solve(a * x), Some(x));
        }
    }

    #[test]
    fn ldlt_trailing_block_preserves_the_prefix_and_exposes_the_kernel() {
        let a = Matrix([[f32::NAN; 3], [0., 1., -2.], [0., -2., 4.]]);
        let factor = PivotedLdlt::try_trailing(a, 1, 0.).unwrap();
        assert_eq!(factor.rank(), 1);
        assert_eq!(factor.solve(Vector::zeros()), None);
        let z = factor.solve_upper(Vector::unit(2));
        assert_eq!(z, Vector([0., 0.5, 1.]));
        let mut b = Vector([7., 4., 2.]);
        let mut error = Vector([3., 1., 2.]);
        factor.permute(&mut b);
        factor.permute(&mut error);
        factor.solve_lower_with_error(&mut b, &mut error);
        assert_eq!(b, Vector([7., 2., 5.]));
        assert_eq!(error, Vector([3., 2., 2.]));
        assert_eq!(factor.solve_diagonal(b), Vector([7., 0.5, 0.]));
    }

    #[test]
    fn ldlt_truncates_only_when_the_entire_remainder_is_small() {
        let factor = |c| PivotedLdlt::try_trailing(Matrix([[1., c], [c, 1.]]), 0, 1.);
        assert_eq!(factor(1.).unwrap().rank(), 0);
        assert_eq!(factor(1.25).unwrap().rank(), 1);
        assert_eq!(factor(2.5).unwrap_err(), LdltError::Indefinite);
    }

    #[test]
    fn ldlt_rejects_zero_diagonal_couplings_even_if_the_square_underflows() {
        let c = f64::MIN_POSITIVE;
        for d in [0., 1.] {
            let a = Matrix([[d, c], [c, 0.]]);
            assert_eq!(PivotedLdlt::try_new(a).unwrap_err(), LdltError::Indefinite);
        }
    }

    #[test]
    fn ldlt_rejects_nonfinite_entries_and_intermediates() {
        for c in [f64::NAN, f64::INFINITY, f64::MAX] {
            let a = Matrix([[1., c], [c, 1.]]);
            assert_eq!(PivotedLdlt::try_new(a).unwrap_err(), LdltError::NonFinite);
        }
    }

    #[test]
    fn ldlt_accepts_an_empty_block_but_rejects_invalid_parameters() {
        let factor = |i, t| PivotedLdlt::try_trailing(Matrix([[1.]]), i, t);
        assert_eq!(factor(1, 0.).unwrap().solve(Vector([7.])), Some(Vector([7.])));
        for (first, tolerance) in [(2, 0.), (0, -1.), (0, f64::NAN), (0, f64::INFINITY)] {
            assert_eq!(factor(first, tolerance).unwrap_err(), LdltError::InvalidArgument);
        }
    }
}
