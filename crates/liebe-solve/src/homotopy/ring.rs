//! The number types a polynomial system is evaluated over.
//!
//! A system is written once, generic over [`Ring`]. Evaluated over [`Complex`] it gives
//! values; over [`Jet`] — a value with `K` first-order partials — one pass gives the value
//! and its derivatives (forward-mode differentiation), so no Jacobian is written by hand.

use core::ops::{Add, Mul, Neg, Sub};

use liebe_core::Scalar;

use super::Complex;

/// A commutative ring containing the complex numbers.
pub trait Ring<S: Scalar>:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    /// The constant `c`.
    fn constant(c: Complex<S>) -> Self;

    /// The real constant `x`.
    #[inline(always)]
    fn real(x: S) -> Self {
        Self::constant(Complex::real(x))
    }

    /// `self²`.
    #[inline(always)]
    fn squared(self) -> Self {
        self * self
    }
}

impl<S: Scalar> Ring<S> for Complex<S> {
    #[inline(always)]
    fn constant(c: Complex<S>) -> Self {
        c
    }
}

/// A value with its partial derivatives along `K` directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet<S, const K: usize> {
    /// The value.
    pub value: Complex<S>,
    /// `∂value/∂uₖ`.
    pub partials: [Complex<S>; K],
}

impl<S: Scalar, const K: usize> Jet<S, K> {
    /// `value + Σₖ partialsₖ εₖ`.
    #[inline(always)]
    pub const fn new(value: Complex<S>, partials: [Complex<S>; K]) -> Self {
        Self { value, partials }
    }

    /// The `k`-th independent variable at `value`: partial `1` along `k`, `0` elsewhere.
    #[inline(always)]
    pub const fn variable(value: Complex<S>, k: usize) -> Self {
        let mut partials = [Complex::ZERO; K];
        partials[k] = Complex::ONE;
        Self { value, partials }
    }
}

impl<S: Scalar, const K: usize> Add for Jet<S, K> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.value + rhs.value,
            core::array::from_fn(|k| self.partials[k] + rhs.partials[k]),
        )
    }
}

impl<S: Scalar, const K: usize> Sub for Jet<S, K> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.value - rhs.value,
            core::array::from_fn(|k| self.partials[k] - rhs.partials[k]),
        )
    }
}

/// The product rule.
impl<S: Scalar, const K: usize> Mul for Jet<S, K> {
    type Output = Self;
    #[inline(always)]
    #[allow(clippy::suspicious_arithmetic_impl, reason = "the product rule sums two products")]
    fn mul(self, rhs: Self) -> Self {
        let (a, b) = (self.value, rhs.value);
        Self::new(a * b, core::array::from_fn(|k| self.partials[k] * b + a * rhs.partials[k]))
    }
}

impl<S: Scalar, const K: usize> Neg for Jet<S, K> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.value, self.partials.map(|d| -d))
    }
}

impl<S: Scalar, const K: usize> Ring<S> for Jet<S, K> {
    #[inline(always)]
    fn constant(c: Complex<S>) -> Self {
        Self::new(c, [Complex::ZERO; K])
    }
}

#[cfg(test)]
mod tests {
    use super::{Jet, Ring};
    use crate::homotopy::Complex;

    #[test]
    fn jets_differentiate_polynomials() {
        // f(x, y) = x²y − 3y at (2, i): ∂x = 2xy = 4i, ∂y = x² − 3 = 1.
        let x = Jet::<f64, 2>::variable(Complex::real(2.0), 0);
        let y = Jet::variable(Complex::I, 1);
        let f = x.squared() * y - Jet::real(3.0) * y;
        assert_eq!(f.value, Complex::new(0.0, 1.0));
        assert_eq!(f.partials, [Complex::new(0.0, 4.0), Complex::ONE]);
    }
}
