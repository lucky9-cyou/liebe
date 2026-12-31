//! Robust kernels `ρ(s)` on the squared residual norm `s = ‖r‖²` (§6.1).
//!
//! The cost of a factor is `½ ρ(s)`. Linearization uses IRLS: the factor is
//! weighted by `ρ'(s)`, without the second-order Triggs correction (deferred).

use liebe::Scalar;

/// A robust kernel. The scale `k` must be positive and finite: `Cauchy(0)` is
/// `0/0` at `s = 0` and `Huber(k < 0)` has a negative cost.
/// [`Problem::add_robust_factor`](crate::Problem::add_robust_factor) checks it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Loss<S> {
    /// `ρ(s) = s`.
    #[default]
    Squared,
    /// Quadratic for `‖r‖ ≤ k`, linear beyond: `ρ(s) = 2k√s − k²`.
    Huber(S),
    /// `ρ(s) = k² ln(1 + s/k²)`.
    Cauchy(S),
}

impl<S: Scalar> Loss<S> {
    /// Whether the scale `k` (if any) is positive and finite.
    #[inline]
    pub fn is_valid(self) -> bool {
        match self {
            Self::Squared => true,
            Self::Huber(k) | Self::Cauchy(k) => k > S::ZERO && k.is_finite(),
        }
    }

    /// `ρ(s)`.
    #[inline]
    pub fn rho(self, s: S) -> S {
        let (a, b) = self.rho_factors(s);
        a * b
    }

    /// `ρ(s) = a b`, with room to scale b before rounding a tiny product.
    #[inline]
    fn rho_factors(self, s: S) -> (S, S) {
        match self {
            Self::Squared => (s, S::ONE),
            Self::Huber(k) => {
                let norm = s.sqrt();
                if norm <= k { (s, S::ONE) } else { (k, S::TWO * norm - k) }
            }
            Self::Cauchy(k) => {
                // t = s/k² can be representable even when k² is not.
                let t = s / k / k;
                if t == S::ZERO {
                    (s, S::ONE)
                } else if t.is_finite() {
                    (s, t.ln_1p() / t)
                } else {
                    // At overflow, ln(1 + 1/t) is below the rounding error in ln t.
                    (k, k * (s.ln() - S::TWO * k.ln()))
                }
            }
        }
    }

    /// The IRLS weight `ρ'(s)`.
    #[inline]
    pub fn weight(self, s: S) -> S {
        match self {
            Self::Squared => S::ONE,
            Self::Huber(k) => {
                let norm = s.sqrt();
                if norm <= k { S::ONE } else { k / norm }
            }
            Self::Cauchy(k) => {
                let t = s / k / k;
                // At overflow the reciprocal may still be a nonzero subnormal.
                if t.is_finite() { S::ONE / (S::ONE + t) } else { (k / s.sqrt()).squared() }
            }
        }
    }
}

/// `½ Σᵢ ρᵢ(sᵢ)`, halving before summation to keep the sum in range.
pub(crate) fn total_cost<S: Scalar>(terms: impl Iterator<Item = (Loss<S>, S)>) -> S {
    let (mut cost, mut scaled) = (S::ZERO, S::ZERO);
    for (loss, s) in terms {
        let (a, b) = loss.rho_factors(s);
        let rho = a * b;
        if rho < S::TWO * S::MIN_POSITIVE {
            // ρ/2 would be subnormal. Dividing by ε lifts one subnormal unit
            // to the smallest normal, so fractions of a unit can add up.
            scaled += a * (b / S::EPSILON);
        } else {
            cost += S::HALF * rho;
        }
    }
    cost + (S::HALF * S::EPSILON) * scaled
}
