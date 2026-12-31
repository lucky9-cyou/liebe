//! 3 × 3 singular value decomposition by one-sided Jacobi (Hestenes).
//!
//! Rotations act on the columns of `M` directly, never on `MᵀM`, so small singular
//! values keep full relative accuracy (§3.5, audit P1-4).

use crate::Scalar;
use crate::linalg::{Mat3, Vec3, Vector};
use crate::scalar::power_of_two_near;

/// `M = U diag(σ) Vᵀ` with `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0` and orthogonal `U`, `V`.
///
/// ```
/// use liebe_core::{Mat3, Vec3};
///
/// let m = Mat3::diagonal(&Vec3::new(2.0, -1.0, 4.0));
/// let svd = m.svd();
/// assert_eq!(svd.sigma(), Vec3::new(4.0, 2.0, 1.0));
/// assert_eq!(svd.u() * Mat3::diagonal(&svd.sigma()) * svd.v().transpose(), m);
/// ```
///
/// ```compile_fail,E0616
/// # use liebe_core::Mat3;
/// let mut svd = Mat3::<f64>::identity().svd();
/// svd.sigma[0] = -1.0;
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Svd3<S: Scalar> {
    u: Mat3<S>,
    sigma: Vec3<S>,
    v: Mat3<S>,
}

impl<S: Scalar> Svd3<S> {
    /// `U` with the left singular vectors as columns.
    #[inline]
    pub const fn u(&self) -> Mat3<S> {
        self.u
    }

    /// Singular values `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0`.
    #[inline]
    pub const fn sigma(&self) -> Vec3<S> {
        self.sigma
    }

    /// `V` with the right singular vectors as columns.
    #[inline]
    pub const fn v(&self) -> Mat3<S> {
        self.v
    }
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
    /// entry. Where both runs stay in range, `U` and `V` are bit-identical to the unscaled
    /// result. A singular value too large for the scalar can overflow when scaled back.
    pub fn svd(&self) -> Svd3<S> {
        let (mut svd, scale) = self.scaled_svd();
        svd.sigma *= scale;
        svd
    }

    /// `M = scale · U diag(σ) Vᵀ` with the scale kept separate for the projection VJP.
    pub(super) fn scaled_svd(&self) -> (Svd3<S>, S) {
        // The smallest subnormal becomes ε, so its square and the reciprocal scale fit.
        let scale = power_of_two_near(Vector([self.max_abs(), S::MIN_POSITIVE]).max_abs());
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

        let svd = Svd3 {
            u: Mat3::from_columns(&u1, &u2, &u3),
            sigma: Vector(sigma),
            v: Mat3::from_columns(&v[0], &v[1], &v[2]),
        };
        (svd, scale)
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

/// `√(1 + x²)` without overflow for large `|x|`.
#[inline(always)]
fn hypot1<S: Scalar>(x: S) -> S {
    // A subnormal column product can make the Jacobi ratio infinite.
    Vector([S::ONE, x]).scaled_norm()
}

/// Project the least aligned axis onto `u⊥` to complete the zero input to the identity.
#[inline(always)]
pub(crate) fn orthonormal_to<S: Scalar>(u: &Vec3<S>) -> Vec3<S> {
    u.any_perpendicular().cross(u).normalized()
}
