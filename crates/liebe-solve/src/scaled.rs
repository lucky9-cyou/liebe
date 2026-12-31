//! Binary scaling for expressions whose intermediate values can exceed the scalar range.

use core::ops::{Add, Div, Mul};

use liebe::Scalar;

/// Products and sums, either directly in `S` or with a separate exponent.
pub(crate) trait Arithmetic<S>:
    Copy + From<S> + Add<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    fn value(self) -> S;
}

impl<S: Scalar> Arithmetic<S> for S {
    #[inline]
    fn value(self) -> S {
        self
    }
}

/// `m Bⁿ`, where `B = 1 / MIN_POSITIVE`. Keeping `1/√B ≤ |m| ≤ √B` leaves room
/// for either a product or a quotient. The exponent stays separate until the
/// final result, e.g. a camera derivative or a ratio of traces.
#[derive(Clone, Copy)]
pub(crate) struct Scaled<S> {
    m: S,
    n: i32,
}

impl<S: Scalar> From<S> for Scaled<S> {
    #[inline]
    fn from(x: S) -> Self {
        Self::normalize(x, 0)
    }
}

impl<S: Scalar> Scaled<S> {
    /// Tests the scaled quantity before it can underflow on conversion.
    #[inline]
    pub(crate) fn is_zero(self) -> bool {
        self.m == S::ZERO
    }

    /// A finite mantissa distinguishes a large value from invalid input.
    #[inline]
    pub(crate) fn is_finite(self) -> bool {
        self.m.is_finite()
    }

    #[inline]
    fn normalize(m: S, n: i32) -> Self {
        let bound = S::MIN_POSITIVE.sqrt();
        if m.abs() > S::ONE / bound {
            Self { m: m * S::MIN_POSITIVE, n: n + 1 }
        } else if m.abs() < bound && m != S::ZERO {
            Self { m: m / S::MIN_POSITIVE, n: n - 1 }
        } else {
            Self { m, n }
        }
    }

    #[inline]
    fn at(self, exponent: i32) -> S {
        let mut m = self.m;
        for _ in self.n..exponent {
            m *= S::MIN_POSITIVE;
        }
        for _ in exponent..self.n {
            m /= S::MIN_POSITIVE;
        }
        m
    }
}

impl<S: Scalar> Arithmetic<S> for Scaled<S> {
    #[inline]
    fn value(self) -> S {
        self.at(0)
    }
}

impl<S: Scalar> Add for Scaled<S> {
    type Output = Self;

    #[inline]
    fn add(self, other: Self) -> Self {
        if self.m == S::ZERO {
            return other;
        }
        if other.m == S::ZERO {
            return self;
        }
        let exponent = self.n.max(other.n);
        Self::normalize(self.at(exponent) + other.at(exponent), exponent)
    }
}

impl<S: Scalar> Mul for Scaled<S> {
    type Output = Self;

    #[inline]
    fn mul(self, other: Self) -> Self {
        Self::normalize(self.m * other.m, self.n + other.n)
    }
}

impl<S: Scalar> Div for Scaled<S> {
    type Output = Self;

    #[inline]
    fn div(self, other: Self) -> Self {
        Self::normalize(self.m / other.m, self.n - other.n)
    }
}
