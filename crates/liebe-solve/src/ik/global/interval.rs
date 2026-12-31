//! Closed intervals for the certificate, including errors in the centre linearization.

use core::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Interval {
    pub(super) lower: f64,
    pub(super) upper: f64,
}

impl Interval {
    pub(super) const ZERO: Self = Self::point(0.0);

    pub(super) const fn point(x: f64) -> Self {
        Self { lower: x, upper: x }
    }

    pub(super) const fn symmetric(radius: f64) -> Self {
        Self { lower: -radius, upper: radius }
    }

    pub(super) const fn midpoint(self) -> f64 {
        self.lower.midpoint(self.upper)
    }

    pub(super) const fn finite(self) -> bool {
        self.lower.is_finite() && self.upper.is_finite()
    }

    pub(super) fn magnitude(self) -> f64 {
        if !self.finite() {
            f64::NAN
        } else if -self.lower > self.upper {
            -self.lower
        } else {
            self.upper
        }
    }
}

impl Add for Interval {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        if self == Self::ZERO {
            return rhs;
        }
        if rhs == Self::ZERO {
            return self;
        }
        Self {
            lower: (self.lower + rhs.lower).next_down(),
            upper: (self.upper + rhs.upper).next_up(),
        }
    }
}

impl Sub for Interval {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + Self { lower: -rhs.upper, upper: -rhs.lower }
    }
}

impl Mul for Interval {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        if !self.finite() || !rhs.finite() {
            return Self::point(f64::NAN);
        }
        // Keeping exact zeros also preserves the zero curvature of a pure slide.
        if self == Self::ZERO || rhs == Self::ZERO {
            return Self::ZERO;
        }
        let mut lower = self.lower * rhs.lower;
        let mut upper = lower;
        for x in [self.lower * rhs.upper, self.upper * rhs.lower, self.upper * rhs.upper] {
            if x < lower {
                lower = x;
            }
            if x > upper {
                upper = x;
            }
        }
        Self { lower: lower.next_down(), upper: upper.next_up() }
    }
}

/// Scale before squaring so a finite length need not have a representable square.
pub(super) fn norm(entries: impl Iterator<Item = Interval> + Clone) -> f64 {
    let scale = entries.clone().fold(0.0, |largest, x| {
        let upper = x.magnitude();
        if upper.is_nan() || upper > largest { upper } else { largest }
    });
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let squared = entries.fold(Interval::ZERO, |sum, x| {
        let ratio = Interval::point((x.magnitude() / scale).next_up());
        sum + ratio * ratio
    });
    (squared.upper.sqrt().next_up() * scale).next_up()
}
