//! Range-restricted SIMD candidates for the benchmark only.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, SQRT_2};

use liebe_core::Scalar;
use liebe_core::batch::Lanes;

/// The coefficients of cos(x) (offset 0) or sin(x)/x (offset 1) in −x².
const fn reciprocal_factorials(offset: usize) -> [f64; 9] {
    let mut coefficients = [1.0; 9];
    let mut i = 1;
    while i < coefficients.len() {
        let n = 2 * i + offset;
        coefficients[i] = coefficients[i - 1] / (n * (n - 1)) as f64;
        i += 1;
    }
    coefficients
}

const COS: [f64; 9] = reciprocal_factorials(0);
const SINC: [f64; 9] = reciprocal_factorials(1);
const ATAN: [f64; 20] = {
    let mut coefficients = [1.0; 20];
    let mut i = 1;
    while i < coefficients.len() {
        coefficients[i] = 1.0 / (2 * i + 1) as f64;
        i += 1;
    }
    coefficients
};

#[inline(always)]
fn horner<V: Lanes>(x: V, coefficients: &[f64]) -> V {
    coefficients
        .iter()
        .rev()
        .fold(V::splat(Scalar::ZERO), |sum, &c| sum.mul_add(x, V::splat(Scalar::lit(c))))
}

/// (sin t, cos t) for 0 ≤ t ≤ π, reduced to |r| ≤ π/4.
#[inline(always)]
pub(super) fn sin_cos<V: Lanes>(t: V) -> (V, V) {
    let constant = |x| V::splat(Scalar::lit(x));
    let first = t.less_than(constant(FRAC_PI_4));
    let middle = t.less_than(constant(3.0 * FRAC_PI_4));
    let k = V::select(first, constant(0.0), V::select(middle, constant(1.0), constant(2.0)));
    // The low part restores the bits lost when t and kπ/2 nearly cancel.
    let high = V::Scalar::lit(FRAC_PI_2);
    let low = (FRAC_PI_2 - high.to_f64()) + 6.123_233_995_736_766e-17;
    let r = (t - k * V::splat(high)) - k * constant(low);
    let terms = if size_of::<V::Scalar>() == 4 { 6 } else { 9 };
    let sin = r * horner(-r.squared(), &SINC[..terms]);
    let cos = horner(-r.squared(), &COS[..terms]);
    (
        V::select(first, sin, V::select(middle, cos, -sin)),
        V::select(first, cos, V::select(middle, -sin, -cos)),
    )
}

/// atan2(y, x) for y > 0, x ≥ 0, reduced around 0, π/4 or π/2.
#[inline(always)]
pub(super) fn atan2<V: Lanes>(y: V, x: V) -> V {
    let slope = V::splat(Scalar::lit(SQRT_2 - 1.0));
    let lower = y.less_than(slope * x);
    let upper = x.less_than(slope * y);
    let numerator = V::select(lower, y, V::select(upper, -x, y - x));
    let denominator = V::select(lower, x, V::select(upper, y, y + x));
    let offset = V::select(
        lower,
        V::splat(Scalar::ZERO),
        V::select(upper, V::splat(Scalar::lit(FRAC_PI_2)), V::splat(Scalar::lit(FRAC_PI_4))),
    );
    // |r| ≤ tan(π/8), so the first omitted term bounds the alternating tail.
    let r = numerator / denominator;
    let terms = if size_of::<V::Scalar>() == 4 { 9 } else { 20 };
    r.mul_add(horner(-r.squared(), &ATAN[..terms]), offset)
}
