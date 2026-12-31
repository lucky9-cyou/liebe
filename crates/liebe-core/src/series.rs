//! Removable-singularity coefficient functions of the rotation angle `θ`.
//!
//! Every branch on `θ` in the crate lives here, so call sites read as formulas.
//! Two regimes (see `docs/decisions.md`):
//! - no cancellation (`sin θ / θ`): the series only avoids `0/0`, switch at `SMALL_EPS_LOW`;
//! - cancellation (`θ − sin θ`, `γ`): the closed form loses `~ε/θ²` relative accuracy,
//!   so switch at `SMALL_EPS_HIGH` and carry the series to `O(θ⁶)`.

// Qualify Lanes to keep Scalar::abs unambiguous.
use crate::{Scalar, lanes};

/// Horner evaluation of `c₀ + c₁x + c₂x² + …`.
#[inline(always)]
fn horner<V: lanes::Lanes, const N: usize>(x: V, coefficients: [f64; N]) -> V {
    coefficients
        .iter()
        .rev()
        .fold(V::splat(Scalar::ZERO), |acc, &c| acc.mul_add(x, V::splat(Scalar::lit(c))))
}

/// `sin θ / θ` with the sine supplied lazily or read from a paired `sin_cos`.
#[inline(always)]
fn sinc_with<V: lanes::Lanes>(theta: V, sin: impl FnOnce() -> V) -> V {
    V::select_with(
        theta.abs().less_than(V::splat(Scalar::SMALL_EPS_LOW)),
        || horner(theta.squared(), [1.0, -1.0 / 6.0, 1.0 / 120.0]),
        || sin() / theta,
    )
}

/// `sin θ / θ`.
#[inline(always)]
pub fn sinc<V: lanes::Lanes>(theta: V) -> V {
    sinc_with(theta, || theta.map(Scalar::sin))
}

/// `(sinc θ, cos θ)` from a single paired call to [`Scalar::sin_cos`] per lane.
#[inline(always)]
pub fn sinc_cos<V: lanes::Lanes>(theta: V) -> (V, V) {
    let (sin, cos) = theta.sin_cos();
    (sinc_with(theta, || sin), cos)
}

/// `(1 − cos θ) / θ²`, computed as `½ sinc²(θ/2)` so it never cancels.
#[inline(always)]
pub fn one_minus_cos_over_sq<V: lanes::Lanes>(theta: V) -> V {
    let half = V::splat(Scalar::HALF);
    half * sinc(half * theta).squared()
}

/// `(θ − sin θ) / θ³`.
#[inline(always)]
pub fn theta_minus_sin_over_cube<V: lanes::Lanes>(theta: V) -> V {
    V::select_with(
        theta.abs().less_than(V::splat(Scalar::SMALL_EPS_HIGH)),
        || horner(theta.squared(), [1.0 / 6.0, -1.0 / 120.0, 1.0 / 5040.0, -1.0 / 362_880.0]),
        || (theta - theta.map(Scalar::sin)) / (theta * theta.squared()),
    )
}

/// `(sin u − u cos u) / u³`, the screw coupling of the PGA bivector exponential.
#[inline(always)]
pub fn sin_minus_cos_over_cube<V: lanes::Lanes>(u: V) -> V {
    let (sin, cos) = u.sin_cos();
    sin_minus_cos_over_cube_of(u, sin, cos)
}

/// [`sin_minus_cos_over_cube`] when `sin u` and `cos u` are already known, e.g. read off a unit
/// motor as `‖b‖` and `s`, so no further trigonometry is evaluated.
#[inline(always)]
pub fn sin_minus_cos_over_cube_of<V: lanes::Lanes>(u: V, sin: V, cos: V) -> V {
    V::select_with(
        u.abs().less_than(V::splat(Scalar::SMALL_EPS_HIGH)),
        || horner(u.squared(), [1.0 / 3.0, -1.0 / 30.0, 1.0 / 840.0, -1.0 / 45_360.0]),
        || (sin - u * cos) / (u * u.squared()),
    )
}

/// `γ(θ) = (1 − (θ/2) cot(θ/2)) / θ²`, the `[ω]×²` coefficient of `J_l⁻¹` on `SO(3)`.
///
/// Smooth on `[0, 2π)`; `γ(π) = 1/π²`. Diverges as `θ → 2π`.
#[inline(always)]
pub fn jl_inv_gamma<V: lanes::Lanes>(theta: V) -> V {
    V::select_with(
        theta.abs().less_than(V::splat(Scalar::SMALL_EPS_HIGH)),
        || horner(theta.squared(), [1.0 / 12.0, 1.0 / 720.0, 1.0 / 30_240.0, 1.0 / 1_209_600.0]),
        || {
            let half_angle = V::splat(Scalar::HALF) * theta;
            let (sin, cos) = half_angle.sin_cos();
            (V::splat(Scalar::ONE) - half_angle * cos / sin) / theta.squared()
        },
    )
}

/// `atan2(y, x) / y` for `y ≥ 0`, not both zero; `x` may be negative.
///
/// The quaternion logarithm reads `θ/‖u‖ = 2 atan2(‖u‖, w)/‖u‖`; this is its
/// removable singularity at `‖u‖ = 0`, expanded in `r = y/x` as `(1 − r²/3 + r⁴/5)/x`.
/// For `x < 0` the angle tends to `π` and nothing cancels, so the closed form is
/// used; `y = 0` there is a true singularity (`+∞`, the antipode of a sphere log).
#[inline(always)]
pub fn atan2_over_y<V: lanes::Lanes>(y: V, x: V) -> V {
    V::select_with(
        y.less_than(V::splat(Scalar::SMALL_EPS_LOW) * x),
        || horner((y / x).squared(), [1.0, -1.0 / 3.0, 1.0 / 5.0]) / x,
        || y.zip_map(x, Scalar::atan2) / y,
    )
}

/// `(eˣ − 1) / x`. `exp_m1` does not cancel, so the series only avoids `0/0`.
#[inline(always)]
pub fn exp_m1_over_x<V: lanes::Lanes>(x: V) -> V {
    V::select_with(
        x.abs().less_than(V::splat(Scalar::SMALL_EPS_LOW)),
        || horner(x, [1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0]),
        || x.map(Scalar::exp_m1) / x,
    )
}

/// Coefficients `(A, B, C)` of the `Sim(3)` translation factor
/// `W(σ, ω) = ∫₀¹ e^{στ} exp(τ[ω]×) dτ = A I + B [ω]× + C [ω]×²`, with `θ = ‖ω‖`.
///
/// With `z = σ + iθ` and `φ(z) = (eᶻ − 1)/z`: `A = φ(σ)`, `B = Im φ(z)/θ` and
/// `C = (φ(σ) − Re φ(z))/θ²`. In closed form, with `s = e^σ`,
/// `B = (σ(s sinc θ − A) + sθ² (1 − cos θ)/θ²)/|z|²` and `C = (sσ (1 − cos θ)/θ² + A − s sinc θ)/|z|²`.
///
/// The closed forms cancel as `|z| → 0` (`B → ½`, `C → ⅙`, relative error `~ε/|z|²` in `C`),
/// so inside the unit disc the power series of `φ` is summed instead: it converges to machine
/// precision in a fixed number of terms and never divides by `σ` or `θ`. Outside the disc
/// `σ → 0` and `θ → 0` are separately safe because `A`, `sinc` and `(1 − cos θ)/θ²` guard their
/// own removable singularities.
#[inline]
pub fn sim3_w<V: lanes::Lanes>(sigma: V, theta: V) -> (V, V, V) {
    let one = V::splat(Scalar::ONE);
    let a = exp_m1_over_x(sigma);
    let theta_sq = theta.squared();
    let modulus_sq = sigma.squared() + theta_sq;
    let (b, c) = V::select_pair_with(
        modulus_sq.less_than(one),
        || sim3_w_series(sigma, theta_sq),
        || {
            // Factor out s = e^σ before multiplying: σ·s overflows long before
            // s/σ ≈ A does (σ ≈ 85 in f32).
            let (s, inv) = (sigma.map(Scalar::exp), one / modulus_sq);
            let (sinc, cosc) = (sinc(theta), one_minus_cos_over_sq(theta));
            let b = s * ((sigma * sinc + theta_sq * cosc) * inv) - sigma * a * inv;
            let c = s * ((sigma * cosc - sinc) * inv) + a * inv;
            (b, c)
        },
    );
    (a, b, c)
}

/// The coefficients `(c₂, c₃, c₄)` of Barfoot's `Q(v, ω)` in the `SE(3)` left Jacobian:
///
/// `c₂ = (θ − sin θ)/θ³`, `c₃ = (θ² + 2 cos θ − 2)/(2θ⁴)`, `c₄ = (2θ − 3 sin θ + θ cos θ)/(2θ⁵)`.
///
/// `c₃` and `c₄` cancel like `ε/θ⁴` in closed form, so inside the unit interval they are summed
/// from their power series `c₃ = Σ (−θ²)ⁿ/(2n + 4)!` and `c₄ = Σ (n + 1)(−θ²)ⁿ/(2n + 5)!`,
/// which reach machine precision in eight terms at `θ = 1`. Outside it the closed forms lose
/// at most `~80ε`.
#[inline]
pub fn se3_q<V: lanes::Lanes>(theta: V) -> (V, V, V) {
    let one = V::splat(Scalar::ONE);
    let c2 = theta_minus_sin_over_cube(theta);
    let theta_sq = theta.squared();
    let (c3, c4) = V::select_pair_with(
        theta_sq.less_than(one),
        || se3_q_series(theta_sq),
        || {
            let two = V::splat(Scalar::TWO);
            let three = V::splat(Scalar::lit(3.0));
            let (sin, cos) = theta.sin_cos();
            let c3 = (theta_sq + two * (cos - one)) / (two * theta_sq.squared());
            let c4 = (two * theta - three * sin + theta * cos) / (two * theta_sq.squared() * theta);
            (c3, c4)
        },
    );
    (c2, c3, c4)
}

/// `(c₁′(θ), c₂′(θ), c₃′(θ)) / θ` for the first two integrated rotations.
///
/// Here `c₁` is [`one_minus_cos_over_sq`] and `c₂`, `c₃` come from [`se3_q`].
/// Multiplying each result by `ω` gives the gradient of `cⱼ(‖ω‖)`, including at zero.
/// The last closed numerator cancels through order four, so for `|θ| < 2` we sum
/// `−Σ (2n+2)(−θ²)ⁿ/(2n+j+3)!` through `n = 11`. The next term is below `1.5e−21`.
#[inline]
pub fn se3_q_derivatives<V: lanes::Lanes>(theta: V) -> (V, V, V) {
    let two = V::splat(Scalar::TWO);
    V::select_triple_with(
        theta.abs().less_than(two),
        || {
            let x = -theta.squared();
            (
                horner(x, const { radial_coefficients(1) }),
                horner(x, const { radial_coefficients(2) }),
                horner(x, const { radial_coefficients(3) }),
            )
        },
        || {
            // Use reciprocal powers so θ⁶ never overflows.
            let one = V::splat(Scalar::ONE);
            let (sin, cos) = theta.sin_cos();
            let inv = one / theta;
            let inv_sq = inv.squared();
            let sinc = sin * inv;
            let twice_c1 = two * (one - cos) * inv_sq;
            let d1 = (sinc - twice_c1) * inv_sq;
            // θ⁻⁴ alone can underflow before the product does.
            let d2 = (V::splat(Scalar::lit(3.0)) * sinc - cos - two) * inv_sq * inv_sq;
            let d3 = (two * twice_c1 - one - sinc) * inv_sq * inv_sq;
            (d1, d2, d3)
        },
    )
}

/// Coefficients of `cⱼ′(θ)/θ` in powers of `−θ²`.
const fn radial_coefficients(j: usize) -> [f64; 12] {
    let mut coefficients = [0.0; 12];
    let mut n = 0;
    while n < coefficients.len() {
        coefficients[n] = -((2 * n + 2) as f64) * INV_FACTORIAL[2 * n + j + 3];
        n += 1;
    }
    coefficients
}

/// The power series of `(c₃, c₄)` in [`se3_q`], summed over `n = 0..8`.
#[inline(always)]
fn se3_q_series<V: lanes::Lanes>(theta_sq: V) -> (V, V) {
    let zero = V::splat(Scalar::ZERO);
    let (mut c3, mut c4, mut power) = (zero, zero, V::splat(Scalar::ONE));
    for n in 0..8 {
        let a = V::splat(Scalar::lit(INV_FACTORIAL[2 * n + 4]));
        let b = V::splat(Scalar::lit((n + 1) as f64 * INV_FACTORIAL[2 * n + 5]));
        c3 = power.mul_add(a, c3);
        c4 = power.mul_add(b, c4);
        power = power * -theta_sq;
    }
    (c3, c4)
}

/// `B = Σ bₙ/(n+1)!` and `C = Σ cₙ/(n+1)!` for `n ≥ 1`, where `zⁿ = aₙ + iθ bₙ` and
/// `cₙ = (σⁿ − aₙ)/θ²`. Multiplying by `z = σ + iθ` gives a recurrence free of divisions:
/// `aₙ₊₁ = σaₙ − θ²bₙ`, `bₙ₊₁ = aₙ + σbₙ`, `cₙ₊₁ = σcₙ + bₙ`.
#[inline(always)]
fn sim3_w_series<V: lanes::Lanes>(sigma: V, theta_sq: V) -> (V, V) {
    let zero = V::splat(Scalar::ZERO);
    let (mut a, mut b, mut c) = (sigma, V::splat(Scalar::ONE), zero);
    let (mut sum_b, mut sum_c) = (zero, zero);
    // On the unit disc both summands are bounded by n²/(n+1)!.
    for &weight in &INV_FACTORIAL[2..=V::Scalar::SIM3_W_TERMS + 1] {
        let weight = V::splat(Scalar::lit(weight));
        sum_b = b.mul_add(weight, sum_b);
        sum_c = c.mul_add(weight, sum_c);
        (a, b, c) = (sigma * a - theta_sq * b, a + sigma * b, sigma * c + b);
    }
    (sum_b, sum_c)
}

/// `1/n!` for `n = 0..=28`.
const INV_FACTORIAL: [f64; 29] = {
    let mut table = [1.0; 29];
    let mut n = 1;
    while n < table.len() {
        table[n] = table[n - 1] / n as f64;
        n += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim3_translation_series_tail_is_below_roundoff() {
        fn check<S: Scalar>() {
            // n²/(n+1)! decreases by at least a factor of two throughout the tail.
            let n = S::SIM3_W_TERMS + 1;
            let first_omitted = (n * n) as f64 * INV_FACTORIAL[n + 1];
            assert!(2.0 * first_omitted < S::EPSILON.to_f64());
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn scaled_sim3_jacobian_tail_is_below_roundoff_per_unit_translation() {
        fn check<S: Scalar>() {
            // The majorant n·2¹⁻ⁿ/(n+1)! falls by more than half at each step.
            let n = S::SIM3_JACOBIAN_TERMS + 1;
            let first_omitted = n as f64 * INV_FACTORIAL[n + 1] / f64::from(1_u32 << (n - 1));
            assert!(2.0 * first_omitted < S::EPSILON.to_f64());
        }
        check::<f32>();
        check::<f64>();
    }

    #[cfg(feature = "simd")]
    #[test]
    fn mixed_lanes_match_scalar_bits_at_the_switch() {
        use core::simd::f64x4;

        let eps = f64::SMALL_EPS_LOW;
        let angles = [0.0, -0.0, eps.next_down(), eps];
        let x = [1.0, 1.0, 1.0, 0.0];
        let theta = f64x4::from_array(angles);
        let (s, c) = sinc_cos(theta);
        let ratio = atan2_over_y(theta, f64x4::from_array(x));
        for (i, angle) in angles.into_iter().enumerate() {
            let (si, ci) = sinc_cos(angle);
            assert_eq!(s[i].to_bits(), si.to_bits());
            assert_eq!(c[i].to_bits(), ci.to_bits());
            assert_eq!(ratio[i].to_bits(), atan2_over_y(angle, x[i]).to_bits());
        }
    }

    #[cfg(feature = "simd")]
    #[test]
    fn coupled_series_select_per_lane_and_use_scalar_precision() {
        use core::simd::f32x4;

        let angles = [0.0, f32::SMALL_EPS_HIGH, 0.999, 1.0];
        let scales = [0.0, -0.75, 0.05, 0.0];
        let theta = f32x4::from_array(angles);
        let (a, b, c) = sim3_w(f32x4::from_array(scales), theta);
        let (c2, c3, c4) = se3_q(theta);
        for (i, angle) in angles.into_iter().enumerate() {
            assert_eq!((a[i], b[i], c[i]), sim3_w(scales[i], angle));
            assert_eq!((c2[i], c3[i], c4[i]), se3_q(angle));
            assert_eq!(jl_inv_gamma(theta)[i], jl_inv_gamma(angle));
            assert_eq!(sin_minus_cos_over_cube(theta)[i], sin_minus_cos_over_cube(angle));
        }
    }

    #[test]
    fn series_meet_closed_forms_at_the_switch() {
        for &t in &[f64::SMALL_EPS_LOW, f64::SMALL_EPS_HIGH] {
            for t in [t * (1.0 - 1e-9), t * (1.0 + 1e-9)] {
                // Neither sin(t)/t nor its series cancels. Both round near one.
                assert!((sinc(t) - t.sin() / t).abs() < 4.0 * f64::EPSILON);
            }
        }
        let t = f64::SMALL_EPS_HIGH;
        // The closed numerators are ~t²/6 and ~t²/12 after scaling.
        // Allow three rounding errors at the worse condition number.
        let relative = 3.0 * f64::EPSILON * 12.0 / (t * t);
        let below = theta_minus_sin_over_cube(t * (1.0 - 1e-12));
        let above = theta_minus_sin_over_cube(t * (1.0 + 1e-12));
        assert!((below - above).abs() / above < relative);
        let below = jl_inv_gamma(t * (1.0 - 1e-12));
        let above = jl_inv_gamma(t * (1.0 + 1e-12));
        assert!((below - above).abs() / above < relative);
    }

    #[test]
    fn gamma_at_pi_is_inverse_pi_squared() {
        let pi = core::f64::consts::PI;
        // At π the numerator is one up to the rounding of cos(π/2).
        assert!((jl_inv_gamma(pi) - 1.0 / (pi * pi)).abs() < 4.0 * f64::EPSILON / (pi * pi));
    }

    #[test]
    fn f32_switches_are_continuous() {
        let t = f32::SMALL_EPS_HIGH;
        let below = theta_minus_sin_over_cube(t * (1.0 - 1e-6));
        let above = theta_minus_sin_over_cube(t * (1.0 + 1e-6));
        // The sine error is amplified by ~6/t². Include the small change in angle.
        assert!((below - above).abs() / above < 2.0 * f32::EPSILON * 6.0 / (t * t));
    }

    #[test]
    fn atan2_over_y_is_continuous_and_exact_away_from_zero() {
        let x = 0.75;
        let y = f64::SMALL_EPS_LOW * x;
        let below = atan2_over_y(y * (1.0 - 1e-9), x);
        let above = atan2_over_y(y * (1.0 + 1e-9), x);
        // The first correction is quadratic in y/x, so this step moves it by < ε.
        assert!((below - above).abs() / above < 8.0 * f64::EPSILON);
        assert_eq!(atan2_over_y(0.0, 2.0), 0.5);
        assert_eq!(atan2_over_y(1.0, 0.0), core::f64::consts::FRAC_PI_2);
        // For x < 0, allow one rounding per atan2, division and rescaling near π.
        assert!(
            (atan2_over_y(1.0, -1.0) - 0.75 * core::f64::consts::PI).abs() < 4.0 * f64::EPSILON
        );
        assert!(
            (atan2_over_y(1e-300, -1.0) * 1e-300 - core::f64::consts::PI).abs()
                < 4.0 * f64::EPSILON
        );
        assert_eq!(atan2_over_y(0.0, -1.0), f64::INFINITY);
    }

    #[test]
    fn exp_m1_over_x_is_continuous() {
        let x = f64::SMALL_EPS_LOW;
        // Four ulps at one cover the cubic series, exp_m1 and final division.
        for x in [x, -x] {
            let below = exp_m1_over_x(x * (1.0 - f64::EPSILON));
            let above = exp_m1_over_x(x * (1.0 + f64::EPSILON));
            assert!((below - above).abs() < 4.0 * f64::EPSILON);
        }
        assert_eq!(exp_m1_over_x(0.0), 1.0);
    }

    #[test]
    fn sim3_w_is_continuous_across_the_unit_circle() {
        // The two-variable recurrence and closed form combine unit-scale
        // exponentials and trigonometric terms over about thirty operations.
        let tolerance = 32.0 * f64::EPSILON;
        for angle in [0.0, 0.3, 0.8, 1.2, 2.0, 2.6, 3.1, 3.6, 4.4, 5.5] {
            let (cos, sin) = (f64::cos(angle), f64::sin(angle));
            let at = |r: f64| sim3_w(r * cos, (r * sin).abs());
            let ((_, b0, c0), (_, b1, c1)) = (at(1.0 - f64::EPSILON), at(1.0 + f64::EPSILON));
            assert!((b0 - b1).abs() < tolerance, "B jumps by {:e} at angle {angle}", b0 - b1);
            assert!((c0 - c1).abs() < tolerance, "C jumps by {:e} at angle {angle}", c0 - c1);
        }
    }

    #[test]
    fn sim3_w_reduces_to_so3_at_zero_scale() {
        for theta in [0.0, 1e-9, 1e-4, 0.5, 0.999, 1.0, 2.0, core::f64::consts::PI] {
            let (a, b, c) = sim3_w(0.0, theta);
            // A is exact. B and C follow separate series below the unit circle.
            assert_eq!(a, 1.0);
            assert!((b - one_minus_cos_over_sq(theta)).abs() < 4.0 * f64::EPSILON);
            assert!((c - theta_minus_sin_over_cube(theta)).abs() < 4.0 * f64::EPSILON);
        }
    }

    #[test]
    fn sim3_w_matches_pure_scaling_closed_forms() {
        for sigma in [-3.0, -0.9, -0.5, 0.5, 0.9, 3.0] {
            let s = f64::exp(sigma);
            let b_ref = ((sigma - 1.0) * s + 1.0) / (sigma * sigma);
            let c_ref = (s * (0.5 * sigma * sigma - sigma + 1.0) - 1.0) / (sigma * sigma * sigma);
            let (_, b, c) = sim3_w(sigma, 0.0);
            // At |σ| ≥ 0.5, cancellation amplifies the ≤ 8 rounded operations
            // in the reference by at most 24 (B) and 160 (C) on these samples.
            assert!((b - b_ref).abs() / b_ref < 8.0 * f64::EPSILON * 24.0, "B at σ = {sigma}");
            assert!((c - c_ref).abs() / c_ref < 8.0 * f64::EPSILON * 160.0, "C at σ = {sigma}");
        }
        let (a, b, c) = sim3_w(0.0, 0.0);
        assert_eq!((a, b, c), (1.0, 0.5, 1.0 / 6.0));
    }

    #[test]
    fn se3_q_derivatives_have_the_radial_limits_at_zero() {
        assert_eq!(se3_q_derivatives(0.0_f64), (-1.0 / 12.0, -1.0 / 60.0, -1.0 / 360.0));
        assert_eq!(se3_q_derivatives(0.0_f32), (-1.0 / 12.0, -1.0 / 60.0, -1.0 / 360.0));
    }

    #[test]
    fn se3_q_derivatives_are_continuous_at_both_switches() {
        fn check<S: Scalar>(theta: S) {
            let (a, b, c) = se3_q_derivatives(theta * (S::ONE - S::EPSILON));
            let (d, e, f) = se3_q_derivatives(theta * (S::ONE + S::EPSILON));
            // The closed numerators amplify rounding by < 5, 18, 75 at |θ| = 2.
            // Eight operations per term, plus four ulps for Horner and the step.
            for (below, above, condition) in [(a, d, 5.0), (b, e, 18.0), (c, f, 75.0)] {
                let relative = S::lit(8.0 * condition + 4.0) * S::EPSILON;
                assert!((above - below).abs() <= relative * below.abs());
            }
        }
        for sign in [-1.0, 1.0] {
            check(f64::lit(sign) * 2.0);
            check(f32::lit(sign) * 2.0);
        }
    }

    #[test]
    fn se3_q_derivatives_match_the_differentiated_closed_forms() {
        for theta in [1.5_f64, 2.0, core::f64::consts::PI, 5.0] {
            let (sin, cos) = theta.sin_cos();
            let c1 = (1.0 - cos) / theta.powi(2);
            let c2 = (theta - sin) / theta.powi(3);
            let c3 = (theta * theta + 2.0 * cos - 2.0) / (2.0 * theta.powi(4));
            let (d1, d2, d3) = se3_q_derivatives(theta);
            // Undo the quotient rule. The identities only add terms of order cⱼ.
            for (j, c, d, previous) in
                [(2.0, c1, d1, sin / theta), (3.0, c2, d2, c1), (4.0, c3, d3, c2)]
            {
                assert!(
                    (theta * theta * d + j * c - previous).abs()
                        <= 32.0 * f64::EPSILON * (j * c.abs() + previous.abs())
                );
            }
        }
    }

    #[test]
    fn se3_q_derivatives_do_not_overflow_at_large_finite_angles() {
        // At the largest finite angle all three true values are below half a subnormal.
        assert_eq!(se3_q_derivatives(f64::MAX), (0.0, 0.0, 0.0));
        assert_eq!(se3_q_derivatives(f32::MAX), (0.0, 0.0, 0.0));
    }

    #[test]
    fn se3_q_derivatives_retain_the_last_subnormal_in_d2() {
        // θ⁻⁴ rounds to zero, but d₂ is about −1.21 and −0.98 subnormals respectively.
        assert_eq!(se3_q_derivatives(8.4e80_f64).1, -f64::from_bits(1));
        assert_eq!(se3_q_derivatives(2.11e11_f32).1, -f32::from_bits(1));
    }

    #[test]
    fn se3_q_derivatives_propagate_nan() {
        let (d1, d2, d3) = se3_q_derivatives(f64::NAN);
        assert!(d1.is_nan() && d2.is_nan() && d3.is_nan());
    }

    #[cfg(feature = "simd")]
    #[test]
    fn se3_q_derivatives_select_per_lane() {
        use core::simd::f32x4;
        let angles = [0.0, -1.5, 2.0, 3.0];
        let (a, b, c) = se3_q_derivatives(f32x4::from_array(angles));
        for (i, theta) in angles.into_iter().enumerate() {
            assert_eq!((a[i], b[i], c[i]), se3_q_derivatives(theta));
        }
    }

    // At θ = 1 the closed numerators are ≈0.081 and ≈0.016. Before cancellation
    // their terms are of order one. The same conditioning applies in both precisions.
    fn check_q_switch<S: Scalar>(below: S, above: S) {
        let ((_, c3_lo, c4_lo), (_, c3_hi, c4_hi)) = (se3_q(below), se3_q(above));
        assert!((c3_lo - c3_hi).abs() / c3_hi < S::lit(40.0) * S::EPSILON);
        assert!((c4_lo - c4_hi).abs() / c4_hi < S::lit(384.0) * S::EPSILON);
    }

    #[test]
    fn se3_q_is_continuous_at_the_unit_switch() {
        check_q_switch(1.0 - f64::EPSILON, 1.0 + f64::EPSILON);
        assert_eq!(se3_q(0.0), (1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0));
    }

    #[test]
    fn se3_q_series_matches_high_precision_values() {
        // Evaluated with 60-digit decimal arithmetic.
        let reference = [
            (1e-3, 0.0416666652777778, 0.008333332936507945),
            (0.1, 0.041652780257660955, 0.008329365905984456),
            (0.5, 0.04132099024596346, 0.008234642121237716),
            (0.9, 0.040557793431892177, 0.008017275958227781),
        ];
        for (theta, c3_ref, c4_ref) in reference {
            let (_, c3, c4) = se3_q(theta);
            assert!((c3 - c3_ref).abs() / c3_ref < 4.0 * f64::EPSILON, "c₃ at θ = {theta}");
            assert!((c4 - c4_ref).abs() / c4_ref < 4.0 * f64::EPSILON, "c₄ at θ = {theta}");
        }
    }

    #[test]
    fn se3_q_matches_closed_forms_far_from_zero() {
        for theta in [1.5, 2.0, core::f64::consts::PI, 5.0] {
            let (sin, cos) = (f64::sin(theta), f64::cos(theta));
            let (c2, c3, c4) = se3_q(theta);
            // Both forms share the trig inputs. Allow the final regrouping
            // six roundings at the coefficient scale (|c₃|, |c₄| < 1/16).
            let tolerance = 6.0 * f64::EPSILON / 16.0;
            assert_eq!(c2, theta_minus_sin_over_cube(theta));
            assert!(
                (c3 - (theta * theta + 2.0 * cos - 2.0) / (2.0 * theta.powi(4))).abs() < tolerance
            );
            let c4_ref = (2.0 * theta - 3.0 * sin + theta * cos) / (2.0 * theta.powi(5));
            assert!((c4 - c4_ref).abs() < tolerance);
        }
    }

    #[test]
    fn f32_se3_q_is_continuous() {
        check_q_switch(1.0 - f32::EPSILON, 1.0 + f32::EPSILON);
    }

    #[test]
    fn f32_sim3_w_is_continuous() {
        // The shorter f32 recurrence works on coefficients bounded by one.
        let tolerance = 8.0 * f32::EPSILON;
        for angle in [0.0f32, 0.8, 2.0, 3.1, 4.4] {
            let (cos, sin) = (angle.cos(), angle.sin());
            let at = |r: f32| sim3_w(r * cos, (r * sin).abs());
            let ((_, b0, c0), (_, b1, c1)) = (at(1.0 - f32::EPSILON), at(1.0 + f32::EPSILON));
            assert!((b0 - b1).abs() < tolerance, "B jumps by {:e} at angle {angle}", b0 - b1);
            assert!((c0 - c1).abs() < tolerance, "C jumps by {:e} at angle {angle}", c0 - c1);
        }
    }
}
