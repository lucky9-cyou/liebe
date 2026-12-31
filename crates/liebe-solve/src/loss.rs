//! Robust kernels `ρ(s)` on the squared residual norm `s = ‖r‖²` (§6.1).
//!
//! The cost of a factor is `½ ρ(s)`. Linearization uses IRLS: the factor is
//! weighted by `ρ'(s)`, without the second-order Triggs correction (deferred).

use liebe_core::Scalar;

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
        match self {
            Self::Squared => s,
            Self::Huber(k) if s <= k * k => s,
            Self::Huber(k) => S::TWO * k * s.sqrt() - k * k,
            Self::Cauchy(k) => k * k * (s / (k * k)).ln_1p(),
        }
    }

    /// The IRLS weight `ρ'(s)`.
    #[inline]
    pub fn weight(self, s: S) -> S {
        match self {
            Self::Squared => S::ONE,
            Self::Huber(k) if s <= k * k => S::ONE,
            Self::Huber(k) => k / s.sqrt(),
            Self::Cauchy(k) => S::ONE / (S::ONE + s / (k * k)),
        }
    }
}
