//! The uniform cumulative cubic B-spline basis (§5.1).

use liebe_core::{Scalar, Vector};

/// `B̃₁..₃(u)` with its first two derivatives in time, for `u ∈ [0, 1]`.
///
/// `B̃₀ ≡ 1` carries no information and is left out: `B̃ⱼ` weighs the `j`-th
/// relative increment `Ωⱼ` of a segment.
pub(crate) struct Basis<S> {
    /// `B̃ⱼ(u)`.
    pub value: [S; 3],
    /// `dB̃ⱼ/dt`.
    pub rate: [S; 3],
    /// `d²B̃ⱼ/dt²`.
    pub curvature: [S; 3],
}

impl<S: Scalar> Basis<S> {
    /// The basis at `u` for knot spacing `step`.
    ///
    /// ```text
    /// B̃₁ = (5 + 3u − 3u² + u³)/6    B̃₁' = (1 − u)²/2         B̃₁'' = u − 1
    /// B̃₂ = (1 + 3u + 3u² − 2u³)/6   B̃₂' = (1 + 2u − 2u²)/2   B̃₂'' = 1 − 2u
    /// B̃₃ = u³/6                     B̃₃' = u²/2               B̃₃'' = u
    /// ```
    #[inline(always)]
    pub fn at(u: S, step: S) -> Self {
        let (one, two, three) = (S::ONE, S::TWO, S::lit(3.0));
        let sixth = S::lit(1.0 / 6.0);
        let (uu, uuu) = (u * u, u * u * u);
        let per_second = one / step;
        let per_second_sq = per_second * per_second;
        Self {
            value: [
                (S::lit(5.0) + three * u - three * uu + uuu) * sixth,
                (one + three * u + three * uu - two * uuu) * sixth,
                uuu * sixth,
            ],
            rate: [
                (one - u).squared() * S::HALF * per_second,
                (one + two * u - two * uu) * S::HALF * per_second,
                uu * S::HALF * per_second,
            ],
            curvature: [
                (u - one) * per_second_sq,
                (one - two * u) * per_second_sq,
                u * per_second_sq,
            ],
        }
    }
}

impl<S: Scalar> Basis<S> {
    /// The ordinary weights of the four control points, for vector-valued
    /// splines `p = Σₖ wₖ pₖ` and their time derivatives.
    ///
    /// With `B̃₀ ≡ 1`, `wₖ = B̃ₖ − B̃ₖ₊₁`: `w = (1 − B̃₁, B̃₁ − B̃₂, B̃₂ − B̃₃, B̃₃)`.
    #[inline(always)]
    pub fn weights(&self) -> Weights<S> {
        let [a, b, c] = self.value;
        let [start, _, end] = self.curvature;
        Weights {
            position: [S::ONE - a, a - b, b - c, c],
            first: Vector(self.rate),
            second: Vector([-start, end]),
        }
    }
}

/// Weights of the four control points of a vector-valued cubic B-spline.
///
/// A Euclidean spline is the cumulative spline on the translation group, where
/// `exp` is the identity, so it is linear in its control points:
/// `p(t) = Σₖ wₖ(t) pₖ`. The derivatives act on first and second differences
/// of the controls. Their accessors expand the coefficients for Jacobians.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weights<S> {
    position: [S; 4],
    first: Vector<S, 3>,
    second: Vector<S, 2>,
}

impl<S: Scalar> Weights<S> {
    /// `p(t) = Σₖ position[k] pₖ`.
    #[inline]
    pub const fn position(&self) -> [S; 4] {
        self.position
    }

    /// `ṗ(t) = Σₖ velocity[k] pₖ`.
    #[inline]
    pub fn velocity(&self) -> [S; 4] {
        let Vector([a, b, c]) = self.first;
        [-a, a - b, b - c, c]
    }

    /// `p̈(t) = Σₖ acceleration[k] pₖ`.
    #[inline]
    pub fn acceleration(&self) -> [S; 4] {
        let Vector([a, b]) = self.second;
        [a, b - S::TWO * a, a - S::TWO * b, b]
    }

    /// Coefficients of `Δp₀, Δp₁, Δp₂` in `ṗ`.
    #[inline]
    pub(super) const fn first_difference_weights(&self) -> Vector<S, 3> {
        self.first
    }

    /// Coefficients of `Δ²p₀, Δ²p₁` in `p̈`.
    #[inline]
    pub(super) const fn second_difference_weights(&self) -> Vector<S, 2> {
        self.second
    }

    /// The weights at `u ∈ [0, 1]` for knot spacing `step`.
    #[inline(always)]
    pub fn at(u: S, step: S) -> Self {
        Basis::at(u, step).weights()
    }
}

#[cfg(test)]
mod tests {
    use super::oracle::Case;
    use super::*;
    use crate::{Vector, assert_close};

    #[test]
    fn weights_sum_to_one_and_their_derivatives_to_zero() {
        let w = Basis::<f64>::at(0.37, 0.5).weights();
        // The four differences telescope. Curvature weights can reach 2/Δt².
        let tolerance = 4.0 * f64::EPSILON;
        assert_close!(w.position().iter().sum::<f64>(), 1.0, tolerance);
        assert_close!(w.velocity().iter().sum::<f64>(), 0.0, tolerance);
        assert_close!(w.acceleration().iter().sum::<f64>(), 0.0, 8.0 * tolerance);
    }

    #[test]
    fn segments_meet_with_two_continuous_derivatives() {
        // Segment i at u = 1 weighs (Ωᵢ₊₁, Ωᵢ₊₂, Ωᵢ₊₃); segment i + 1 at u = 0 starts
        // from Tᵢ₊₁ = Tᵢ·exp(Ωᵢ₊₁) and weighs (Ωᵢ₊₂, Ωᵢ₊₃, Ωᵢ₊₄). They agree iff
        // the end weights are (1, start₁, start₂) and Ωᵢ₊₄ gets no weight yet.
        let (end, start) = (Basis::<f64>::at(1.0, 0.5), Basis::<f64>::at(0.0, 0.5));
        let shifted = |s: [f64; 3], first: f64| [first, s[0], s[1]];
        // Endpoint powers are exact. Only the cubic coefficients round.
        let tolerance = 4.0 * f64::EPSILON;
        assert_close!(Vector(end.value), Vector(shifted(start.value, 1.0)), tolerance);
        assert_close!(Vector(end.rate), Vector(shifted(start.rate, 0.0)), tolerance);
        assert_close!(Vector(end.curvature), Vector(shifted(start.curvature, 0.0)), tolerance);
        assert_eq!([start.value[2], start.rate[2], start.curvature[2]], [0.0; 3]);
    }

    /// Lean's `Basis.jet (Basis.cumulative j) u` gives derivatives in `u`. Power-of-two
    /// steps make the conversion to time exact, leaving 4 ulp for rounding the input
    /// and evaluating the cubic polynomials.
    fn replay_basis<S: Scalar>(
        input_scalar: fn(&Case, &str) -> S,
        output: fn(&Case, &str) -> [S; 3],
        assert_ulps: fn(&[S], &[S], f64, &str),
    ) {
        for c in &oracle::load("spline_basis").cases {
            let u = input_scalar(c, "u");
            for step in [S::ONE, S::lit(0.25)] {
                let basis = Basis::at(u, step);
                let rate = output(c, "du").map(|x| x / step);
                let curvature = output(c, "du2").map(|x| x / (step * step));
                let what = |key: &str| format!("{} `{key}` (step {step:?})", c.name);
                assert_ulps(&basis.value, &output(c, "value"), 4.0, &what("value"));
                assert_ulps(&basis.rate, &rate, 4.0, &what("rate"));
                assert_ulps(&basis.curvature, &curvature, 4.0, &what("curvature"));
            }
            for key in ["value", "du", "du2"] {
                c.checked::<S>(key);
            }
        }
    }

    #[test]
    fn basis_matches_the_lean_oracle() {
        replay_basis(Case::input_scalar, Case::output, oracle::assert_ulps);
    }

    #[test]
    fn basis_matches_the_lean_oracle_in_f32() {
        replay_basis(Case::input_scalar_f32, Case::output_f32, oracle::assert_ulps_f32);
    }
}

/// The fixture loader shared with liebe-core's oracle tests.
#[cfg(test)]
#[path = "../../../liebe-core/tests/common/oracle.rs"]
#[expect(dead_code, reason = "spline tests use only part of the shared geometry oracle")]
mod oracle;
