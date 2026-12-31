//! Determinant for the manipulability index.

use liebe_core::{Matrix, Scalar};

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
    use crate::assert_close;

    #[test]
    fn determinant_matches_cofactors() {
        let a = Matrix([[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]]);
        let expected = 4.0 * (15.0 - 1.0) - 2.0 * (6.0 - 0.6) + 0.6 * (2.0 - 3.0);
        // Both elimination and the cofactor sum have three products on
        // the determinant scale. The absolute cofactor sum is < 68.
        assert_close!(determinant(a), expected, 16.0 * f64::EPSILON * 68.0);
    }

    #[test]
    fn dependent_rows_have_zero_determinant() {
        assert_eq!(determinant(Matrix([[1.0, 2.0], [2.0, 4.0]])), 0.0);
    }
}
