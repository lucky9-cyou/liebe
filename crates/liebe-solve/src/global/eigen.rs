//! Symmetric eigenvalue problems: dense Jacobi for small matrices and Lanczos for the
//! smallest eigenpair of a large sparse operator.

use liebe::linalg::max_abs;

/// Eigenvalues (ascending) and eigenvectors (columns of the row-major `n × n` result) of a
/// dense symmetric matrix, by cyclic Jacobi rotations.
///
/// Intended for small matrices such as a lifted Gram matrix or a Lanczos
/// tridiagonal, where the `O(n³)` sweeps are inexpensive.
///
/// # Panics
/// If `a` contains fewer than `n²` entries.
pub fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    // Dividing all entries by the largest exponent would erase small
    // eigenvalues that are still representable in the original coordinates.
    let mut a = a[..n * n].to_vec();
    let scale = binary_scale(a.iter().copied());
    let mut v: Vec<f64> = (0..n * n).map(|k| f64::from(u8::from(k / n == k % n))).collect();
    for _ in 0..64 {
        // Subtracting diagonal energy from the total loses couplings below √ε.
        // The rotations below read only the upper triangle when choosing a pivot.
        let mut diagonal = 0.0;
        let mut upper = 0.0;
        for i in 0..n {
            let row = &a[i * n..(i + 1) * n];
            diagonal += (row[i] / scale).powi(2);
            upper += row[i + 1..].iter().map(|x| (x / scale).powi(2)).sum::<f64>();
        }
        let off = 2.0 * upper;
        if off <= f64::EPSILON.powi(2) * (diagonal + off) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                // The rotation that zeroes a_pq: t = tan φ, the smaller root of t² + 2τt − 1 = 0.
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                let pivot_scale = binary_scale([app, aqq, apq]);
                let tau = if app == aqq {
                    0.0
                } else {
                    (aqq / pivot_scale - app / pivot_scale) / (2.0 * (apq / pivot_scale))
                };
                let t = 1.0_f64.copysign(tau) / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let values = order.iter().map(|&i| a[i * n + i]).collect();
    let vectors = (0..n * n).map(|k| v[(k / n) * n + order[k % n]]).collect();
    (values, vectors)
}

/// Power of two near the largest absolute entry. The floor keeps the
/// reciprocal finite even for a sequence of subnormal numbers.
pub(crate) fn binary_scale(entries: impl IntoIterator<Item = f64>) -> f64 {
    let exponent = entries
        .into_iter()
        .map(|x| x.to_bits() & f64::INFINITY.to_bits())
        .fold(f64::MIN_POSITIVE.to_bits(), u64::max);
    f64::from_bits(exponent)
}

/// A Ritz pair and its residual from [`smallest_eigenpair`].
///
/// The value, vector and residual describe the same Lanczos iterate.
///
/// ```compile_fail,E0616
/// use liebe_solve::global::Eigenpair;
///
/// fn replace_value(pair: &mut Eigenpair) {
///     pair.value = -1.0;
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_solve::global::Eigenpair;
///
/// fn clear_vector(pair: &mut Eigenpair) {
///     pair.vector.clear();
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_solve::global::Eigenpair;
///
/// fn reset_residual(pair: &mut Eigenpair) {
///     pair.residual = 0.0;
/// }
/// ```
#[derive(Clone, Debug)]
#[must_use]
pub struct Eigenpair {
    value: f64,
    vector: Vec<f64>,
    residual: f64,
}

impl Eigenpair {
    /// The Ritz value `θ`, an upper bound on `λ_min` in exact arithmetic.
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// The unit Ritz vector `x` associated with [`Self::value`].
    pub const fn vector(&self) -> &[f64] {
        self.vector.as_slice()
    }

    /// Lanczos estimate of the residual norm `‖A x − θ x‖₂`.
    pub const fn residual(&self) -> f64 {
        self.residual
    }
}

/// The smallest eigenpair of the symmetric operator `apply` on `ℝ^dim`, by Lanczos with
/// full reorthogonalization and explicit restarts from the current Ritz vector.
///
/// Any finite nonzero `start` is normalized before the first operator application.
/// Each pass uses `basis` vectors at most, with `basis` clamped to `1..=dim`.
/// The first pass and up to `restarts` further passes stop at
/// `‖A x − θ x‖ ≤ tolerance · max(1, |θ|)`. The smallest Ritz value is retained.
///
/// In exact arithmetic a Ritz value is always `≥ λ_min`, so `pair.value() < 0` reveals a
/// direction of negative curvature even before convergence.
/// A non-finite Ritz value or residual is propagated immediately.
///
/// # Panics
/// If `start` is empty. The operator must preserve the input dimension.
pub fn smallest_eigenpair(
    apply: impl Fn(&[f64]) -> Vec<f64>,
    start: &[f64],
    basis: usize,
    restarts: usize,
    tolerance: f64,
) -> Eigenpair {
    let dim = start.len();
    let basis = basis.clamp(1, dim);
    // The direction is well defined even if ‖start‖ overflows or its square underflows.
    let scale = binary_scale(start.iter().copied());
    let mut x = normalized(start.iter().map(|x| x / scale).collect());
    let mut best = Eigenpair { value: f64::INFINITY, vector: x.clone(), residual: f64::INFINITY };
    for _ in 0..=restarts {
        let mut vectors: Vec<Vec<f64>> = vec![x.clone()];
        let (mut alpha, mut beta) = (Vec::new(), Vec::new());
        let mut last = 0.0;
        while vectors.len() <= basis {
            let v = &vectors[vectors.len() - 1];
            let mut w = apply(v);
            alpha.push(dot(&w, v));
            // Full reorthogonalization, twice, keeps the basis orthonormal to rounding.
            for _ in 0..2 {
                for u in &vectors {
                    let c = dot(&w, u);
                    axpy(&mut w, -c, u);
                }
            }
            last = norm(&w);
            if vectors.len() == basis
                || last <= f64::EPSILON * max_abs(alpha.iter().copied().chain([1.0]))
            {
                break;
            }
            beta.push(last);
            vectors.push(w.iter().map(|wi| wi / last).collect());
        }
        let m = alpha.len();
        let mut t = vec![0.0; m * m];
        for k in 0..m {
            t[k * m + k] = alpha[k];
            if k + 1 < m {
                t[k * m + k + 1] = beta[k];
                t[(k + 1) * m + k] = beta[k];
            }
        }
        let (values, s) = symmetric_eigen(&t, m);
        let theta = values[0];
        x = normalized((0..dim).map(|r| (0..m).map(|k| s[k * m] * vectors[k][r]).sum()).collect());
        let residual = (last * s[(m - 1) * m]).abs();
        if !theta.is_finite() || !residual.is_finite() {
            return Eigenpair { value: theta, vector: x, residual };
        }
        if theta < best.value() {
            best = Eigenpair { value: theta, vector: x.clone(), residual };
        }
        if residual <= tolerance * max_abs([1.0, theta]) {
            break;
        }
    }
    best
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn axpy(y: &mut [f64], k: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += k * xi;
    }
}

fn normalized(mut v: Vec<f64>) -> Vec<f64> {
    let n = norm(&v);
    v.iter_mut().for_each(|x| *x /= n);
    v
}
