//! Finite differences in local coordinates.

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
/// use liebe_core::{Matrix, Vector};
/// use liebe_core::numeric::central_difference;
///
/// let x = Vector([2.0_f64, 3.0]);
/// let f = |Vector([a, b])| Vector([a * b, a + b, b * b]);
/// let j = central_difference(|delta| f(x + delta), 1e-5);
/// assert!((j - Matrix([[3.0, 2.0], [1.0, 1.0], [0.0, 6.0]])).max_abs() < 1e-9);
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
        for i in 0..R {
            jacobian[i][k] = difference[i] / (S::TWO * h);
        }
    }
    jacobian
}

#[cfg(test)]
mod tests {
    use super::*;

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
