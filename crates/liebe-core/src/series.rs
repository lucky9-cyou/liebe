//! Removable-singularity coefficient functions of the rotation angle `θ`.
//!
//! Every branch on `θ` in the crate lives here, so call sites read as formulas.
//! Two regimes (see `docs/decisions.md`):
//! - no cancellation (`sin θ / θ`): the series only avoids `0/0`, switch at `SMALL_EPS_LOW`;
//! - cancellation (`θ − sin θ`, `γ`): the closed form loses `~ε/θ²` relative accuracy,
//!   so switch at `SMALL_EPS_HIGH` and carry the series to `O(θ⁶)`.

use crate::Scalar;

/// Horner evaluation of `c₀ + c₁x + c₂x² + …`.
#[inline(always)]
fn horner<S: Scalar, const N: usize>(x: S, coefficients: [f64; N]) -> S {
    coefficients.iter().rev().fold(S::ZERO, |acc, &c| acc.mul_add(x, S::lit(c)))
}

/// `sin θ / θ`.
#[inline(always)]
pub fn sinc<S: Scalar>(theta: S) -> S {
    if theta.abs() < S::SMALL_EPS_LOW {
        horner(theta.squared(), [1.0, -1.0 / 6.0, 1.0 / 120.0])
    } else {
        theta.sin() / theta
    }
}

/// `(1 − cos θ) / θ²`, computed as `½ sinc²(θ/2)` so it never cancels.
#[inline(always)]
pub fn one_minus_cos_over_sq<S: Scalar>(theta: S) -> S {
    S::HALF * sinc(S::HALF * theta).squared()
}

/// `(θ − sin θ) / θ³`.
#[inline(always)]
pub fn theta_minus_sin_over_cube<S: Scalar>(theta: S) -> S {
    if theta.abs() < S::SMALL_EPS_HIGH {
        horner(theta.squared(), [1.0 / 6.0, -1.0 / 120.0, 1.0 / 5040.0, -1.0 / 362_880.0])
    } else {
        (theta - theta.sin()) / (theta * theta.squared())
    }
}

/// `γ(θ) = (1 − (θ/2) cot(θ/2)) / θ²`, the `[ω]×²` coefficient of `J_l⁻¹` on `SO(3)`.
///
/// Smooth on `[0, 2π)`; `γ(π) = 1/π²`. Diverges as `θ → 2π`.
#[inline(always)]
pub fn jl_inv_gamma<S: Scalar>(theta: S) -> S {
    if theta.abs() < S::SMALL_EPS_HIGH {
        horner(theta.squared(), [1.0 / 12.0, 1.0 / 720.0, 1.0 / 30_240.0, 1.0 / 1_209_600.0])
    } else {
        let (sin, cos) = (S::HALF * theta).sin_cos();
        (S::ONE - S::HALF * theta * cos / sin) / theta.squared()
    }
}

/// `atan2(y, x) / y` for `y ≥ 0`, `x ≥ 0`, not both zero.
///
/// The quaternion logarithm reads `θ/‖u‖ = 2 atan2(‖u‖, w)/‖u‖`; this is its
/// removable singularity at `‖u‖ = 0`, expanded in `r = y/x` as `(1 − r²/3 + r⁴/5)/x`.
#[inline(always)]
pub fn atan2_over_y<S: Scalar>(y: S, x: S) -> S {
    if y < S::SMALL_EPS_LOW * x {
        horner((y / x).squared(), [1.0, -1.0 / 3.0, 1.0 / 5.0]) / x
    } else {
        y.atan2(x) / y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference values from the closed forms evaluated well away from the switch.
    fn closed_sinc(t: f64) -> f64 {
        t.sin() / t
    }

    #[test]
    fn series_meet_closed_forms_at_the_switch() {
        for &t in &[f64::SMALL_EPS_LOW, f64::SMALL_EPS_HIGH] {
            for t in [t * (1.0 - 1e-9), t * (1.0 + 1e-9)] {
                assert!((sinc(t) - closed_sinc(t)).abs() < 1e-15);
            }
        }
        let t = f64::SMALL_EPS_HIGH;
        let below = theta_minus_sin_over_cube(t * (1.0 - 1e-12));
        let above = theta_minus_sin_over_cube(t * (1.0 + 1e-12));
        assert!((below - above).abs() / above < 1e-12);
        let below = jl_inv_gamma(t * (1.0 - 1e-12));
        let above = jl_inv_gamma(t * (1.0 + 1e-12));
        assert!((below - above).abs() / above < 1e-12);
    }

    #[test]
    fn gamma_at_pi_is_inverse_pi_squared() {
        let pi = core::f64::consts::PI;
        assert!((jl_inv_gamma(pi) - 1.0 / (pi * pi)).abs() < 1e-15);
    }

    #[test]
    fn f32_switches_are_continuous() {
        let t = f32::SMALL_EPS_HIGH;
        let below = theta_minus_sin_over_cube(t * (1.0 - 1e-6));
        let above = theta_minus_sin_over_cube(t * (1.0 + 1e-6));
        assert!((below - above).abs() / above < 1e-5);
    }

    #[test]
    fn atan2_over_y_is_continuous_and_exact_away_from_zero() {
        let x = 0.75;
        let y = f64::SMALL_EPS_LOW * x;
        let below = atan2_over_y(y * (1.0 - 1e-9), x);
        let above = atan2_over_y(y * (1.0 + 1e-9), x);
        assert!((below - above).abs() / above < 1e-12);
        assert!((atan2_over_y(0.0, 2.0) - 0.5).abs() < 1e-16);
        assert!((atan2_over_y(1.0, 0.0) - core::f64::consts::FRAC_PI_2).abs() < 1e-16);
    }
}
