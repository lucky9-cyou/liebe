//! Complex Gaussian elimination with partial pivoting, for the small systems of Newton steps.

use liebe::Scalar;

use super::Complex;

/// Solves `A x = b` in place: `a` is row-major `n × n`, `b` becomes `x`.
///
/// Returns the pivot ratio `min |pᵢ| / max |pᵢ|`, a cheap conditioning estimate,
/// or `None` if a pivot is zero or the elimination or solution is nonfinite.
pub(crate) fn solve_in_place<S: Scalar>(a: &mut [Complex<S>], b: &mut [Complex<S>]) -> Option<S> {
    let n = b.len();
    debug_assert_eq!(a.len(), n * n);
    let mut smallest = Complex::new(S::MAX, S::MAX);
    let mut largest = Complex::ZERO;
    for k in 0..n {
        let mut pivot_row = k;
        for i in k..n {
            let candidate = a[i * n + k];
            if !candidate.is_finite() {
                return None;
            }
            if at_least_as_large(candidate, a[pivot_row * n + k]) {
                pivot_row = i;
            }
        }
        if pivot_row != k {
            for j in 0..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            b.swap(k, pivot_row);
        }
        let pivot = a[k * n + k];
        if pivot == Complex::ZERO {
            return None;
        }
        if at_least_as_large(smallest, pivot) {
            smallest = pivot;
        }
        if at_least_as_large(pivot, largest) {
            largest = pivot;
        }
        for i in k + 1..n {
            let entry = a[i * n + k];
            if entry == Complex::ZERO {
                continue;
            }
            // Partial pivoting bounds the quotient by one. The reciprocal
            // alone can overflow or lose a representable component.
            let factor = entry / pivot;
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
        if !b[k].is_finite() {
            return None;
        }
    }
    Some(if n == 0 { S::ONE } else { magnitude_ratio(smallest, largest) })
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

/// `|x| ≥ |y|` for finite entries. Subnormal or overflowing squares
/// may tie even though the two magnitudes differ by many orders.
fn at_least_as_large<S: Scalar>(x: Complex<S>, y: Complex<S>) -> bool {
    let (a, b) = (x.norm_squared(), y.norm_squared());
    if a == b && (a < S::MIN_POSITIVE || !a.is_finite()) {
        y == Complex::ZERO || magnitude_ratio(x, y) >= S::ONE
    } else {
        a >= b
    }
}

/// `|x| / |y|` for finite pivots, `y ≠ 0`. Either magnitude can be
/// unrepresentable even when their ratio is well conditioned.
fn magnitude_ratio<S: Scalar>(x: Complex<S>, y: Complex<S>) -> S {
    let scale = liebe::linalg::max_abs([x.re, x.im, y.re, y.im]);
    let scaled = |z: Complex<S>| Complex::new(z.re / scale, z.im / scale).abs();
    scaled(x) / scaled(y)
}

#[cfg(test)]
mod tests {
    use super::solve;
    use crate::homotopy::Complex;

    #[test]
    fn huge_pivots_do_not_erase_a_finite_newton_step() {
        let z = Complex::new(1e200, 1e200);
        let (step, ratio) = solve(&[[z]], &[Complex::new(1.0, 1.0)]).unwrap();
        assert_eq!(step, [Complex::real(1e-200)]);
        assert_eq!(ratio, 1.0);
    }

    #[test]
    fn elimination_does_not_need_a_representable_pivot_reciprocal() {
        let z = Complex::real(f64::from_bits(1));
        let a = [[z, z], [z, -z]];
        let (x, ratio) = solve(&a, &[z, z]).unwrap();
        assert_eq!(x, [Complex::ONE, Complex::ZERO]);
        assert_eq!(ratio, 0.5);
    }

    #[test]
    fn elimination_preserves_a_multiplier_when_one_reciprocal_component_underflows() {
        let large = 2.0_f64.powi(900);
        let small = 2.0_f64.powi(-100);
        let pivot = Complex::new(large, small);
        let row = Complex::real(0.5 * large);
        let a = [[pivot, Complex::ZERO], [row, Complex::ONE]];
        let (x, _) = solve(&a, &[Complex::real(large), row]).unwrap();
        assert_eq!(x[1], Complex::new(0.0, 0.5 * small));
    }

    #[test]
    fn pivoting_distinguishes_magnitudes_whose_squares_overflow() {
        let large = Complex::real(2.0_f64.powi(900));
        let small = Complex::real(2.0_f64.powi(600));
        let a = [[large, large], [small, -small]];
        let (x, ratio) = solve(&a, &[large, small]).unwrap();
        assert_eq!(x, [Complex::ONE, Complex::ZERO]);
        assert_eq!(ratio, 2.0_f64.powi(-299));
    }

    #[test]
    fn a_nonfinite_step_cannot_be_successful() {
        let z = Complex::real(f64::from_bits(1));
        assert!(solve(&[[z]], &[Complex::ONE]).is_none());
    }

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
