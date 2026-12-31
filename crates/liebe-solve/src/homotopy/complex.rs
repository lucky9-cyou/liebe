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

    /// `1 / z`.
    #[inline(always)]
    pub fn recip(self) -> Self {
        let n = self.norm_squared();
        Self { re: self.re / n, im: -self.im / n }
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
        let n = rhs.norm_squared();
        Self {
            re: self.re.mul_add(rhs.re, self.im * rhs.im) / n,
            im: self.im.mul_add(rhs.re, -(self.re * rhs.im)) / n,
        }
    }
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
    // A NaN entry must not read as small, so it poisons the result.
    z.iter().fold(S::ZERO, |m, c| {
        let a = c.abs();
        if a.is_nan() || m.is_nan() { a + m } else { m.max(a) }
    })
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
