//! Power-of-two changes of units for covariance arithmetic near underflow.

use crate::{Mat3, Matrix, Scalar, Vector};

/// A variance's ε-relative error can be subnormal below this threshold.
fn tiny<S: Scalar>(variance: S) -> bool {
    variance.abs() < S::MIN_POSITIVE / S::EPSILON
}

/// A coordinate scale whose square raises the smallest variance to ε.
fn unit_scale<S: Scalar>() -> S {
    S::ONE / S::MIN_POSITIVE.sqrt()
}

/// `|Pᵢⱼ − Pⱼᵢ| > 64 ε σᵢ σⱼ` in correlation units. Keep the budget
/// normal even if it falls between two representable covariance values.
pub(super) fn excessive_skew<S: Scalar>(skew: S, sigma_i: S, sigma_j: S) -> bool {
    let scale = if tiny(sigma_i * sigma_j) { unit_scale() } else { S::ONE };
    skew * scale > S::lit(64.) * S::EPSILON * (sigma_i * scale) * sigma_j
}

/// `D P D` for a positive diagonal `D` preserves definiteness. Scale before
/// the first pivot since even a large pivot can leave a tiny Schur complement.
pub(super) fn equilibrate<S: Scalar, const N: usize>(mut p: Matrix<S, N, N>) -> Matrix<S, N, N> {
    for i in 0..N {
        if p[i][i] > S::ZERO && tiny(p[i][i]) {
            let scale = unit_scale::<S>();
            for j in 0..N {
                p[i][j] *= scale;
                p[j][i] *= scale;
            }
        }
    }
    p
}

/// Each diagonal contribution `aⱼ² Pⱼⱼ` is tiny before any cancellation.
/// Multiply by the variance first to avoid overflowing `aⱼ²` for a long lever.
fn tiny_projection<S: Scalar, const N: usize>(row: Vector<S, N>, p: &Matrix<S, N, N>) -> bool {
    (0..N).all(|j| tiny(row[j] * p[j][j] * row[j]))
}

/// `D A` for a change of output units. A coefficient too large to scale in
/// a tiny projection can only multiply a zero-variance input. Leave it finite.
fn scale_rows<S: Scalar, const R: usize, const N: usize>(
    a: Matrix<S, R, N>,
    scale: Vector<S, R>,
) -> Matrix<S, R, N> {
    Matrix::from_fn(|i, j| {
        let coefficient = a[i][j];
        if coefficient.abs() > S::MAX / scale[i] { coefficient } else { coefficient * scale[i] }
    })
}

/// `(c H, c² N, c)`. A common scale preserves the relative innovation rank test.
pub(super) fn observation_units<S: Scalar, const D: usize>(
    p: &Matrix<S, D, D>,
    h: Matrix<S, 3, D>,
    noise: Mat3<S>,
) -> (Matrix<S, 3, D>, Mat3<S>, S) {
    if (0..3).all(|i| tiny(noise[i][i]) && tiny_projection(Vector(h[i]), p)) {
        let c = unit_scale::<S>();
        (scale_rows(h, Vector([c; 3])), noise * c.squared(), c)
    } else {
        (h, noise, S::ONE)
    }
}

/// `A P Aᵀ` with a single source of uncertainty.
pub(super) fn transport<S: Scalar, const R: usize, const N: usize>(
    a: Matrix<S, R, N>,
    p: Matrix<S, N, N>,
) -> Matrix<S, R, R> {
    ScaledCovariance::sum(a, p, Matrix::<_, R, 0>::zeros(), Matrix::zeros()).to_matrix()
}

/// `D P D` with `D` retained until the last change of tangent space.
#[must_use]
pub(super) struct ScaledCovariance<S, const R: usize> {
    scaled: Matrix<S, R, R>,
    scale: Option<Vector<S, R>>,
}

impl<S: Scalar, const R: usize> ScaledCovariance<S, R> {
    /// `A P Aᵀ + B Q Bᵀ` for independent errors. Use separate output units
    /// to keep unrelated large variances in range while adding tiny terms.
    pub(super) fn sum<const M: usize, const N: usize>(
        a: Matrix<S, R, M>,
        p: Matrix<S, M, M>,
        b: Matrix<S, R, N>,
        q: Matrix<S, N, N>,
    ) -> Self {
        let small =
            |i: usize| tiny_projection(Vector(a[i]), &p) && tiny_projection(Vector(b[i]), &q);
        let scale = (0..R)
            .any(small)
            .then(|| Vector::from_fn(|i| if small(i) { unit_scale() } else { S::ONE }));
        let (a, b) = match scale {
            Some(d) => (scale_rows(a, d), scale_rows(b, d)),
            None => (a, b),
        };
        Self { scaled: a * p * a.transpose() + b * q * b.transpose(), scale }
    }

    /// `P = D⁻¹ (D P D) D⁻¹`, rounding to the original units only once.
    pub(super) fn to_matrix(&self) -> Matrix<S, R, R> {
        match self.scale {
            Some(d) => Matrix::from_fn(|i, j| self.scaled[i][j] / (d[i] * d[j])),
            None => self.scaled,
        }
    }

    /// `J P Jᵀ = (J D⁻¹) (D P D) (J D⁻¹)ᵀ` avoids rounding Joseph's result
    /// to subnormal units before adding the contribution from the reset.
    pub(super) fn reset(self, j: Matrix<S, R, R>) -> Matrix<S, R, R> {
        let jacobian = match self.scale {
            Some(d) => Matrix::from_fn(|r, c| j[r][c] / d[c]),
            None => j,
        };
        transport(jacobian, self.scaled)
    }
}
