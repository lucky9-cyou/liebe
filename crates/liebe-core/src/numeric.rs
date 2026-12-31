//! Finite differences in local coordinates and numerical comparisons.

use crate::{Manifold, Matrix, Scalar, Vector};

/// `J[:, k] = (f(h eₖ) ⊟ f(−h eₖ)) / (2h)`, the Jacobian of `f` at zero.
///
/// To differentiate at `x`, pass `|delta| f(x.boxplus(delta))` or, in Euclidean space,
/// `|delta| f(x + delta)`. Vector outputs use subtraction. Lie group outputs use
/// `log(f(−h eₖ)⁻¹ f(h eₖ))`, giving the derivative in body coordinates. For a general
/// manifold, each column uses the chart at its negative sample. Return a vector in a
/// fixed chart when the basis varies across samples.
///
/// Choose a nonzero finite `h` with representable `2h` and keep both samples in the
/// smooth part of the function. Each column costs exactly two evaluations.
///
/// ```
/// use liebe_core::{Matrix, Vector, assert_close};
/// use liebe_core::numeric::central_difference;
///
/// let x = Vector([2.0_f64, 3.0]);
/// let f = |Vector([a, b])| Vector([a * b, a + b, b * b]);
/// let h = 1e-5;
/// let j = central_difference(|delta| f(x + delta), h);
/// // Centered differences are exact on quadratics in exact arithmetic.
/// // Adding the increment and multiplying round on a function scale of nine.
/// let tolerance = 4.0 * f64::EPSILON * 9.0 / h;
/// assert_close!(j, Matrix([[3.0, 2.0], [1.0, 1.0], [0.0, 6.0]]), tolerance);
/// ```
#[inline]
pub fn central_difference<S: Scalar, const R: usize, const C: usize, Y>(
    mut f: impl FnMut(Vector<S, C>) -> Y,
    h: S,
) -> Matrix<S, R, C>
where
    Y: Manifold<Scalar = S, Tangent = Vector<S, R>>,
{
    let mut jacobian = Matrix::zeros();
    for k in 0..C {
        let delta = Vector::unit(k) * h;
        let difference = f(delta).boxminus(&f(-delta));
        jacobian.set_column(k, &difference.map(|x| x / (S::TWO * h)));
    }
    jacobian
}

/// Maximum absolute component difference used by [`crate::assert_close!`].
///
/// The difference is computed in the input precision. A NaN in either
/// operand propagates. Slices of different lengths have infinite distance.
pub trait Distance {
    /// `‖self − other‖∞`.
    fn distance(&self, other: &Self) -> f64;
}

impl Distance for f64 {
    fn distance(&self, other: &Self) -> f64 {
        (self - other).abs()
    }
}

impl Distance for f32 {
    fn distance(&self, other: &Self) -> f64 {
        f64::from((self - other).abs())
    }
}

impl<S: Scalar, const N: usize> Distance for Vector<S, N> {
    fn distance(&self, other: &Self) -> f64 {
        (*self - *other).max_abs().to_f64()
    }
}

impl<S: Scalar, const R: usize, const C: usize> Distance for Matrix<S, R, C> {
    fn distance(&self, other: &Self) -> f64 {
        (*self - *other).max_abs().to_f64()
    }
}

impl<S: Scalar> Distance for &[S] {
    fn distance(&self, other: &Self) -> f64 {
        if self.len() != other.len() {
            return f64::INFINITY;
        }
        crate::linalg::max_abs(self.iter().zip(*other).map(|(&x, &y)| x - y)).to_f64()
    }
}

/// Asserts `‖a − b‖∞ ≤ tol` using [`numeric::Distance`](crate::numeric::Distance).
///
/// Both operands must have the same type. Scalars, vectors, matrices and
/// slices are supported. The optional message uses the syntax of `assert!`.
///
/// # Panics
///
/// Panics if the tolerance is nonfinite, the distance exceeds it, or the
/// distance is NaN.
///
/// ```
/// use liebe_core::{Vector, assert_close};
///
/// // One rounding in each product and sum for the two-term dot product.
/// let v = Vector([0.6_f32, 0.8]);
/// assert_close!(v.dot(&v), 1.0, 4.0 * f32::EPSILON);
/// ```
#[macro_export]
macro_rules! assert_close {
    ($a:expr, $b:expr, $tol:expr $(,)?) => {
        $crate::assert_close!($a, $b, $tol, "")
    };
    ($a:expr, $b:expr, $tol:expr, $($message:tt)+) => {{
        // Keep temporaries alive for borrowed components, as in `assert_eq!`.
        match (&$a, &$b, f64::from($tol)) {
            (a, b, tol) => {
                let err = $crate::numeric::Distance::distance(a, b);
                assert!(
                    tol.is_finite() && err <= tol,
                    "expected ‖a − b‖∞ ≤ {tol:e}, got {err:e}\n  a = {a:?}\n  b = {b:?}\n{}",
                    format_args!($($message)+),
                );
            }
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "nonfinite entry 1")]
    fn a_nan_in_a_slice_fails_the_comparison() {
        let x = [1.0_f32, f32::NAN, 0.0];
        assert_close!(&x[..], &x[..], f32::EPSILON, "nonfinite entry {}", 1);
    }

    #[test]
    #[should_panic(expected = "got inf")]
    fn slices_must_agree_in_length() {
        let x = [1.0_f64, 0.0];
        assert_close!(&x[..1], &x[..], 0.0);
    }

    #[test]
    fn each_input_axis_needs_just_two_evaluations() {
        let mut count = 0;
        let j = central_difference(
            |Vector([x, y, z])| {
                count += 1;
                Vector([x + y, z - y])
            },
            0.25_f32,
        );
        assert_eq!(count, 6);
        assert_eq!(j, Matrix([[1.0, 1.0, 0.0], [0.0, -1.0, 1.0]]));
    }
}
