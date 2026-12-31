//! Complex Gaussian elimination with partial pivoting, for the small systems of Newton steps.

use liebe_core::Scalar;

use super::Complex;

/// Solves `A x = b` in place: `a` is row-major `n × n`, `b` becomes `x`.
///
/// Returns the pivot ratio `min |pᵢ| / max |pᵢ|` — a cheap conditioning estimate, `0` when
/// `A` is singular — or `None` if a pivot is zero or not finite.
pub(crate) fn solve_in_place<S: Scalar>(a: &mut [Complex<S>], b: &mut [Complex<S>]) -> Option<S> {
    let n = b.len();
    debug_assert_eq!(a.len(), n * n);
    let (mut smallest, mut largest) = (S::MAX, S::ZERO);
    for k in 0..n {
        let pivot_row = (k..n)
            .max_by(|&i, &j| a[i * n + k].norm_squared().total(a[j * n + k].norm_squared()))?;
        if pivot_row != k {
            for j in 0..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            b.swap(k, pivot_row);
        }
        let pivot = a[k * n + k];
        let size = pivot.abs();
        if !size.is_finite() || size <= S::ZERO {
            return None;
        }
        (smallest, largest) = (smallest.min(size), largest.max(size));
        let inverse = pivot.recip();
        for i in k + 1..n {
            let factor = a[i * n + k] * inverse;
            if factor == Complex::ZERO {
                continue;
            }
            for j in k + 1..n {
                let ukj = a[k * n + j];
                a[i * n + j] -= factor * ukj;
            }
            let bk = b[k];
            b[i] -= factor * bk;
        }
    }
    for k in (0..n).rev() {
        let mut sum = b[k];
        for j in k + 1..n {
            sum -= a[k * n + j] * b[j];
        }
        b[k] = sum / a[k * n + k];
    }
    Some(if n == 0 { S::ONE } else { smallest / largest })
}

/// `A x = b` for a fixed-size system; see [`solve_in_place`].
pub(crate) fn solve<S: Scalar, const N: usize>(
    a: &[[Complex<S>; N]; N],
    b: &[Complex<S>; N],
) -> Option<([Complex<S>; N], S)> {
    let mut lu = a.as_flattened().to_vec();
    let mut x = *b;
    let ratio = solve_in_place(&mut lu, &mut x)?;
    Some((x, ratio))
}

/// A total order on magnitudes in which NaN sorts first, so it is never chosen as a pivot.
trait Total {
    fn total(self, other: Self) -> core::cmp::Ordering;
}

impl<S: Scalar> Total for S {
    #[inline(always)]
    fn total(self, other: Self) -> core::cmp::Ordering {
        match (self.is_nan(), other.is_nan()) {
            (true, true) => core::cmp::Ordering::Equal,
            (true, false) => core::cmp::Ordering::Less,
            (false, true) => core::cmp::Ordering::Greater,
            (false, false) => self.partial_cmp(&other).unwrap_or(core::cmp::Ordering::Equal),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::solve;
    use crate::homotopy::Complex;

    #[test]
    fn solves_complex_systems_and_reports_singularity() {
        let c = Complex::new;
        let a = [[c(0.0, 1.0), c(2.0, 0.0)], [c(1.0, 0.0), c(1.0, -1.0)]];
        let x = [c(1.0, -2.0), c(0.5, 0.25)];
        let b = [a[0][0] * x[0] + a[0][1] * x[1], a[1][0] * x[0] + a[1][1] * x[1]];
        let (solved, ratio) = solve(&a, &b).unwrap();
        assert!((solved[0] - x[0]).abs() + (solved[1] - x[1]).abs() < 1e-14);
        assert!(ratio > 0.1);
        let singular = [[c(1.0, 1.0), c(2.0, 2.0)], [c(0.5, 0.5), c(1.0, 1.0)]];
        assert!(solve(&singular, &b).is_none());
    }
}
