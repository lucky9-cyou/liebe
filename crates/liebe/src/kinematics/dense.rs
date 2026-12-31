//! The two small dense kernels IK needs: an SPD factorization and a determinant.

use liebe_core::{Matrix, Scalar, Vector};

/// Cholesky factor `A = L Lᵀ` of a symmetric positive-definite matrix.
pub(crate) struct Cholesky<S, const K: usize> {
    l: Matrix<S, K, K>,
}

impl<S: Scalar, const K: usize> Cholesky<S, K> {
    /// Factors `a`, reading only its lower triangle.
    #[inline]
    pub(crate) fn new(mut a: Matrix<S, K, K>) -> Self {
        for j in 0..K {
            let pivot = (a[j][j] - (0..j).fold(S::ZERO, |acc, k| acc + a[j][k].squared())).sqrt();
            a[j][j] = pivot;
            for i in j + 1..K {
                let dot = (0..j).fold(S::ZERO, |acc, k| acc + a[i][k] * a[j][k]);
                a[i][j] = (a[i][j] - dot) / pivot;
            }
        }
        Self { l: a }
    }

    /// Whether every diagonal pivot was finite and strictly positive.
    #[inline]
    pub(crate) fn has_positive_pivots(&self) -> bool {
        (0..K).all(|i| self.l[i][i].is_finite() && self.l[i][i] > S::ZERO)
    }

    /// Solves `A x = b` by forward and back substitution.
    #[inline]
    pub(crate) fn solve(&self, mut b: Vector<S, K>) -> Vector<S, K> {
        let l = &self.l;
        for i in 0..K {
            b[i] = (b[i] - (0..i).fold(S::ZERO, |acc, k| acc + l[i][k] * b[k])) / l[i][i];
        }
        for i in (0..K).rev() {
            b[i] = (b[i] - (i + 1..K).fold(S::ZERO, |acc, k| acc + l[k][i] * b[k])) / l[i][i];
        }
        b
    }
}

/// `det A` by Gaussian elimination with partial pivoting.
#[inline]
pub(crate) fn determinant<S: Scalar, const K: usize>(mut a: Matrix<S, K, K>) -> S {
    let mut det = S::ONE;
    for j in 0..K {
        let p = (j..K).fold(j, |p, i| if a[i][j].abs() > a[p][j].abs() { i } else { p });
        if a[p][j] == S::ZERO {
            // An early zero pivot can bypass a non-finite entry in a later column.
            return if a.max_abs().is_finite() { S::ZERO } else { S::lit(f64::NAN) };
        }
        if p != j {
            a.swap(p, j);
            det = -det;
        }
        let pivot_row = a[j];
        det *= pivot_row[j];
        for row in &mut a[j + 1..] {
            let f = row[j] / pivot_row[j];
            for k in j..K {
                row[k] -= f * pivot_row[k];
            }
        }
    }
    det
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves_and_determinant_matches_cofactors() {
        let a = Matrix([[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]]);
        let b = Vector([1.0, 2.0, 3.0]);
        assert!((a * Cholesky::new(a).solve(b) - b).norm() < 1e-14);
        let expected = 4.0 * (15.0 - 1.0) - 2.0 * (6.0 - 0.6) + 0.6 * (2.0 - 3.0);
        assert!((determinant(a) - expected).abs() < 1e-12);
        assert_eq!(determinant(Matrix([[1.0, 2.0], [2.0, 4.0]])), 0.0);
    }
}
