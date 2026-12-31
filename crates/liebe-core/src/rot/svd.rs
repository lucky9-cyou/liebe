//! 3 × 3 singular value decomposition by one-sided Jacobi (Hestenes).
//!
//! Rotations act on the columns of `M` directly, never on `MᵀM`, so small singular
//! values keep full relative accuracy (§3.5, audit P1-4).

use crate::Scalar;
use crate::linalg::{Mat3, Vec3, Vector};

/// `M = U diag(σ) Vᵀ` with `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0` and orthogonal `U`, `V`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Svd3<S: Scalar> {
    /// Left singular vectors (columns).
    pub u: Mat3<S>,
    /// Singular values, descending.
    pub sigma: Vec3<S>,
    /// Right singular vectors (columns).
    pub v: Mat3<S>,
}

/// One-sided Jacobi converges quadratically; 3 × 3 needs about five sweeps in `f64`.
const MAX_SWEEPS: usize = 16;

impl<S: Scalar> Mat3<S> {
    /// The singular value decomposition of `self`.
    ///
    /// Null singular directions (`σᵢ ≤ ε σ₁`) are completed to a right-handed basis, so `U`
    /// is always orthogonal, including for rank-deficient and zero matrices, and
    /// `det U = +1` whenever `σ₃` is null.
    ///
    /// The sweeps work on squared column norms, which overflow or underflow long before `M`
    /// does (`‖M‖ ≳ 1e19` in `f32`), so `M` is first scaled by a power of two near its largest
    /// entry. That scaling is exact: `U` and `V` are bit-identical to the unscaled run wherever
    /// it did not overflow, and `σ` is scaled back.
    pub fn svd(&self) -> Svd3<S> {
        let scale = power_of_two_near(self.max_abs());
        let inv_scale = S::ONE / scale;
        let mut a = [0, 1, 2].map(|j| self.column(j) * inv_scale);
        let mut v = [0, 1, 2].map(Vec3::unit);

        for _ in 0..MAX_SWEEPS {
            let rotated = [(0, 1), (0, 2), (1, 2)]
                .into_iter()
                .fold(false, |any, (p, q)| orthogonalize(&mut a, &mut v, p, q) | any);
            if !rotated {
                break;
            }
        }

        let mut sigma = a.map(|column| column.norm());
        for (p, q) in [(0, 1), (1, 2), (0, 1)] {
            if sigma[p] < sigma[q] {
                sigma.swap(p, q);
                a.swap(p, q);
                v.swap(p, q);
            }
        }

        let zero = sigma[0] * S::EPSILON;
        let u1 = if sigma[0] > S::ZERO { a[0] * (S::ONE / sigma[0]) } else { Vec3::unit(0) };
        let u2 = if sigma[1] > zero { a[1] * (S::ONE / sigma[1]) } else { orthonormal_to(&u1) };
        // A null third direction carries no sign information (`⟨a₃, n⟩` is rounding noise or
        // `−0.0`), so it completes `U` to a right-handed basis as documented.
        let normal = u1.cross(&u2);
        let u3 = if sigma[2] > zero { normal * S::ONE.copysign(a[2].dot(&normal)) } else { normal };

        Svd3 {
            u: Mat3::from_columns(&u1, &u2, &u3),
            sigma: Vector(sigma) * scale,
            v: Mat3::from_columns(&v[0], &v[1], &v[2]),
        }
    }
}

/// Rotates columns `p`, `q` of `a` (and of `v`) to be orthogonal. Returns whether it rotated.
///
/// With `α = ‖a_p‖²`, `β = ‖a_q‖²`, `γ = ⟨a_p, a_q⟩` and `ζ = (β − α) / 2γ`, the smaller root
/// `t = sgn ζ / (|ζ| + √(1 + ζ²))` of `t² + 2ζt − 1 = 0` gives `c = 1/√(1 + t²)`, `s = ct`.
#[inline(always)]
fn orthogonalize<S: Scalar>(
    a: &mut [Vec3<S>; 3],
    v: &mut [Vec3<S>; 3],
    p: usize,
    q: usize,
) -> bool {
    let (alpha, beta, gamma) = (a[p].norm_squared(), a[q].norm_squared(), a[p].dot(&a[q]));
    if gamma.abs() <= S::EPSILON * (alpha * beta).sqrt() {
        return false;
    }
    let zeta = (beta - alpha) / (S::TWO * gamma);
    let t = S::ONE.copysign(zeta) / (zeta.abs() + hypot1(zeta));
    let c = S::ONE / hypot1(t);
    let s = c * t;
    for columns in [a, v] {
        let (x, y) = (columns[p], columns[q]);
        columns[p] = x * c - y * s;
        columns[q] = x * s + y * c;
    }
    true
}

/// The power of two `2ᵏ ≤ x < 2ᵏ⁺¹`, or one when `x` is zero, not finite, or so small that `2⁻ᵏ`
/// would overflow (dividing by it must stay exact and finite).
#[inline(always)]
fn power_of_two_near<S: Scalar>(x: S) -> S {
    const EXPONENT: u64 = 0x7ff0_0000_0000_0000;
    if !(x > S::ZERO && x.is_finite()) {
        return S::ONE;
    }
    let p = S::lit(f64::from_bits(x.to_f64().to_bits() & EXPONENT));
    if p > S::ZERO && (S::ONE / p).is_finite() { p } else { S::ONE }
}

/// `√(1 + x²)` without overflow for large `|x|`.
#[inline(always)]
fn hypot1<S: Scalar>(x: S) -> S {
    let r = x.abs().max(S::ONE);
    r * ((S::ONE / r).squared() + (x / r).squared()).sqrt()
}

/// A unit vector orthogonal to the unit vector `u`, built from its least parallel axis.
#[inline(always)]
pub(crate) fn orthonormal_to<S: Scalar>(u: &Vec3<S>) -> Vec3<S> {
    let [x, y, z] = u.map(S::abs).0;
    let k = if x <= y && x <= z {
        0
    } else if y <= z {
        1
    } else {
        2
    };
    (Vec3::unit(k) - *u * u[k]).normalized()
}
