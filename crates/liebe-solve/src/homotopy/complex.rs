//! Complex numbers over a [`Scalar`], just enough for path tracking.

use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use liebe::Scalar;

/// `re + i·im`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[must_use]
pub struct Complex<S> {
    /// Real part.
    pub re: S,
    /// Imaginary part.
    pub im: S,
}

impl<S: Scalar> Complex<S> {
    /// `0`.
    pub const ZERO: Self = Self { re: S::ZERO, im: S::ZERO };
    /// `1`.
    pub const ONE: Self = Self { re: S::ONE, im: S::ZERO };
    /// `i`.
    pub const I: Self = Self { re: S::ZERO, im: S::ONE };

    /// `re + i·im`.
    #[inline(always)]
    pub const fn new(re: S, im: S) -> Self {
        Self { re, im }
    }

    /// The real number `x`.
    #[inline(always)]
    pub const fn real(x: S) -> Self {
        Self { re: x, im: S::ZERO }
    }

    /// `r·e^{iφ}`.
    #[inline(always)]
    pub fn polar(r: S, phi: S) -> Self {
        let (sin, cos) = phi.sin_cos();
        Self { re: r * cos, im: r * sin }
    }

    /// The conjugate `re − i·im`.
    #[inline(always)]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    /// `|z|²`.
    #[inline(always)]
    pub fn norm_squared(self) -> S {
        self.re.mul_add(self.re, self.im * self.im)
    }

    /// `|z|`, without overflow for large parts.
    #[inline(always)]
    pub fn abs(self) -> S {
        let (a, b) = (self.re.abs(), self.im.abs());
        // min/max discard a single NaN. Adding the magnitudes propagates it
        // and also gives infinity when both components are infinite.
        if !a.is_finite() || !b.is_finite() {
            return a + b;
        }
        let (big, small) = (a.max(b), a.min(b));
        if big == S::ZERO { S::ZERO } else { big * (S::ONE + (small / big).squared()).sqrt() }
    }

    /// `1 / z`, even when `|z|²` would overflow or underflow.
    #[inline(always)]
    pub fn recip(self) -> Self {
        Self::ONE / self
    }

    /// Both parts finite.
    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl<S: Scalar> Add for Complex<S> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}

impl<S: Scalar> Sub for Complex<S> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}

impl<S: Scalar> Mul for Complex<S> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re.mul_add(rhs.re, -(self.im * rhs.im)),
            im: self.re.mul_add(rhs.im, self.im * rhs.re),
        }
    }
}

impl<S: Scalar> Mul<S> for Complex<S> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, k: S) -> Self {
        Self { re: self.re * k, im: self.im * k }
    }
}

impl<S: Scalar> Div for Complex<S> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // Products of finite f32 components are exact in f64, even
        // before two nearly equal terms of the determinant cancel.
        let (a, b) = (self.re.to_f64(), self.im.to_f64());
        let (c, d) = (rhs.re.to_f64(), rhs.im.to_f64());
        let n = Scalar::mul_add(c, c, d * d);
        let (bd, ad) = (b * d, a * d);
        let re = Scalar::mul_add(a, c, bd);
        let im = Scalar::mul_add(b, c, -ad);
        // Compensate if cancellation loses half the significant bits.
        // A denominator below one can also magnify an underflowed product.
        let reliable = |sum: f64, term: f64| {
            sum.is_finite()
                && sum.abs() >= f64::EPSILON.sqrt() * term.abs()
                && (n >= 1.0 || sum.abs() >= f64::MIN_POSITIVE)
        };
        if n >= f64::MIN_POSITIVE && n.is_finite() && reliable(re, bd) && reliable(im, ad) {
            return Self::new(S::lit(re / n), S::lit(im / n));
        }
        scaled_div(a, b, c, d)
    }
}

/// `(ac + bd, bc − ad) / (c² + d²)`, aligning each product separately.
/// Even `d / c` may round to zero before multiplication by a large `a`.
#[cold]
fn scaled_div<S: Scalar>(a: f64, b: f64, c: f64, d: f64) -> Complex<S> {
    // Removing the binary exponent of each finite component leaves
    // a magnitude in [1, 2), or [ε, 1) for a nonzero subnormal.
    fn split(x: f64) -> (f64, i32) {
        let bits = (x.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE.to_bits());
        let exponent = (bits >> (f64::MANTISSA_DIGITS - 1)) as i32 - (f64::MAX_EXP - 1);
        (x / f64::from_bits(bits), exponent)
    }

    fn product(x: f64, y: f64) -> (f64, f64, i32) {
        let (a, i) = split(x);
        let (b, j) = split(y);
        let high = a * b;
        (high, a.mul_add(b, -high), i + j)
    }

    fn dot(a: f64, b: f64, c: f64, d: f64) -> (f64, i32) {
        let (ac, error_ac, i) = product(a, c);
        let (bd, error_bd, j) = product(b, d);
        if ac == 0.0 {
            return (bd, j);
        }
        if bd == 0.0 {
            return (ac, i);
        }
        let e = i.max(j);
        let (u, v) = (2.0_f64.powi(i - e), 2.0_f64.powi(j - e));
        // Near proportionality, the low parts of the products can
        // account for the entire imaginary component of the quotient.
        let sum = ac * u + bd * v;
        (sum + (error_ac * u + error_bd * v), e)
    }

    let (denominator, k) = dot(c, d, c, d);
    let quotient = |(numerator, j): (f64, i32)| {
        // Leave the largest representable power of two for the last
        // multiplication so even subnormal quotients round only once.
        let exponent = j - k;
        let last = exponent.clamp(f64::MIN_EXP - 1, f64::MAX_EXP - 1);
        let ratio = numerator / denominator;
        S::lit(if ratio == 0.0 {
            ratio
        } else {
            ratio * 2.0_f64.powi(exponent - last) * 2.0_f64.powi(last)
        })
    };
    Complex::new(quotient(dot(a, b, c, d)), quotient(dot(b, -a, c, d)))
}

impl<S: Scalar> Neg for Complex<S> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self { re: -self.re, im: -self.im }
    }
}

impl<S: Scalar> AddAssign for Complex<S> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<S: Scalar> SubAssign for Complex<S> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

/// `max |zᵢ|` over a complex vector.
#[inline]
pub(crate) fn max_abs<S: Scalar>(z: &[Complex<S>]) -> S {
    liebe::linalg::max_abs(z.iter().map(|c| c.abs()))
}

#[cfg(test)]
mod tests {
    use super::Complex;

    #[test]
    fn a_nonfinite_component_cannot_hide_in_a_path_norm() {
        for other in [0.0, 1.0, f64::INFINITY] {
            for z in [Complex::new(f64::NAN, other), Complex::new(other, f64::NAN)] {
                assert!(z.abs().is_nan());
                assert!(super::max_abs(&[Complex::ONE, z, Complex::ZERO]).is_nan());
            }
        }
        assert_eq!(Complex::new(f64::INFINITY, f64::INFINITY).abs(), f64::INFINITY);
    }

    #[test]
    fn reciprocals_do_not_require_a_representable_squared_norm() {
        for x in [1e-200, 1e200, f64::MAX] {
            assert_eq!(Complex::real(x).recip(), Complex::real(1.0 / x));
            let z = Complex::new(x, x);
            assert_eq!(z.recip(), Complex::new(0.5 / x, -0.5 / x));
        }
    }

    #[test]
    fn division_cancels_common_scales_from_subnormal_to_maximum() {
        fn check<S: liebe::Scalar>() {
            for x in [S::MIN_POSITIVE * S::EPSILON, S::MIN_POSITIVE, S::MAX] {
                let z = Complex::new(x, -x);
                assert_eq!(z / z, Complex::ONE);
                assert_eq!(z.conj() / z, Complex::I);
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn division_preserves_components_with_different_binary_exponents() {
        // The imaginary term is exactly −2⁻⁵⁰⁰ to working precision, but
        // forming the ratio of divisor components first would erase it.
        let z = Complex::new(2.0_f64.powi(300), 2.0_f64.powi(-900));
        let q = Complex::real(2.0_f64.powi(1000)) / z;
        assert_eq!(q, Complex::new(2.0_f64.powi(700), -2.0_f64.powi(-500)));
    }

    #[test]
    fn division_recovers_the_determinant_of_almost_proportional_inputs() {
        // (1 + ε)² − (1 + 2ε) = ε². Rounding the two products
        // before subtracting loses ε², even after rescaling.
        for scale in [1.0, 2.0_f64.powi(600)] {
            let x = Complex::new(scale, scale * (1.0 + f64::EPSILON));
            let y = Complex::new(scale * (1.0 + f64::EPSILON), scale * (1.0 + 2.0 * f64::EPSILON));
            let denominator = 2.0 + 6.0 * f64::EPSILON;
            assert_eq!((x / y).im, f64::EPSILON.powi(2) / denominator);
        }
    }

    #[test]
    fn single_precision_division_preserves_a_small_determinant() {
        let x = 4101.0_f32 / 4096.0;
        let q = Complex::new(x, 1.0) / Complex::new(1.0, x);
        // (1 − x²)/(1 + x²) = (4096² − 4101²)/(4096² + 4101²)
        assert_eq!(q.im, (-40_985.0_f64 / 33_595_417.0) as f32);
    }

    #[test]
    fn division_recovers_a_product_that_underflows_before_the_quotient() {
        let z = Complex::real(2.0_f64.powi(-400));
        let q = Complex::real(2.0_f64.powi(-900)) / z;
        assert_eq!(q, Complex::real(2.0_f64.powi(-500)));
    }

    #[test]
    fn field_operations() {
        let (a, b) = (Complex::new(1.0, 2.0), Complex::new(-0.5, 3.0));
        assert_eq!(a * b, Complex::new(-6.5, 2.0));
        let q = a / b;
        assert!(((q * b) - a).abs() < 1e-15);
        assert_eq!(Complex::<f64>::I * Complex::I, -Complex::ONE);
        assert!(
            (Complex::polar(2.0, core::f64::consts::FRAC_PI_2) - Complex::new(0.0, 2.0)).abs()
                < 1e-15
        );
        assert_eq!(Complex::new(3e300, 4e300).abs(), 5e300);
    }
}
