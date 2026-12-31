//! Cramer numerators whose intermediate products exceed the scalar exponent range.

use super::{Mat3, Scalar, Vec3, Vector, compensated_dot, power_of_two_near};

// Unbiased exponents of the smallest and largest normal powers of two.
const MIN_POWER: i32 = f64::MIN_EXP - 1;
const MAX_POWER: i32 = f64::MAX_EXP - 1;

impl<S: Scalar> Mat3<S> {
    /// `xᵢ = det[b, Aᵢ₊₁, Aᵢ₊₂] det D / det(D A)`, with cyclic column indices.
    pub(super) fn cramer_component(&self, i: usize, b: Vec3<S>, scale: Vec3<S>, det: S) -> S {
        let u = self.column((i + 1) % 3).0.map(Binary::new);
        let v = self.column((i + 2) % 3).0.map(Binary::new);
        let cross = core::array::from_fn(|j| {
            let (p, q) = ((j + 1) % 3, (j + 2) % 3);
            let mut cofactor = Binary::dot([u[p], u[q].negated()], [v[q], v[p]]);
            // Divide first, so an exact inverse coefficient stays exact even for b = MAX.
            cofactor.fraction /= det.to_f64();
            cofactor
        });
        let result = Binary::dot(b.0.map(Binary::new), cross);
        let exponent = scale.0.map(|d| Binary::new(d).exponent).into_iter().sum::<i32>();
        S::lit(shift(result.fraction, result.exponent + exponent))
    }
}

/// `fraction · 2^exponent`. Keeping the exponent separate preserves even
/// products of tiny entries that survive after the final column scaling.
#[derive(Clone, Copy)]
struct Binary {
    fraction: f64,
    exponent: i32,
}

impl Binary {
    const ZERO: Self = Self { fraction: 0.0, exponent: 0 };

    fn new<S: Scalar>(x: S) -> Self {
        let x = x.to_f64();
        let (x, adjustment) =
            if x.is_subnormal() { (x / f64::MIN_POSITIVE, MIN_POWER) } else { (x, 0) };
        let scale = power_of_two_near(x.abs());
        Self { fraction: x / scale, exponent: (scale.to_bits() >> 52) as i32 - 1023 + adjustment }
    }

    fn negated(self) -> Self {
        Self { fraction: -self.fraction, ..self }
    }

    /// Align the nonzero products before the compensated summation.
    fn dot<const N: usize>(x: [Self; N], y: [Self; N]) -> Self {
        const { assert!(N <= 3) }
        let power = |i: usize| x[i].exponent + y[i].exponent;
        let nonzero = |i: usize| x[i].fraction != 0.0 && y[i].fraction != 0.0;
        let Some(exponent) = (0..N).filter(|&i| nonzero(i)).map(power).max() else {
            return Self::ZERO;
        };
        // Two leading products can cancel exactly, leaving a third term
        // so small that aligning it with them would round it to zero.
        let mut remainder = Self::ZERO;
        let a = Vector::from_fn(|i| {
            if !nonzero(i) {
                return 0.0;
            }
            let relative = power(i) - exponent;
            if relative < MIN_POWER {
                remainder = Self { fraction: x[i].fraction * y[i].fraction, exponent: power(i) };
                return 0.0;
            }
            shift(x[i].fraction, relative)
        });
        let b = Vector(y.map(|v| v.fraction));
        let fraction = compensated_dot(a, b);
        if fraction == 0.0 { remainder } else { Self { fraction, exponent } }
    }
}

/// `x · 2ᵉ`. Use normal powers, leaving any subnormal rounding for the last product.
fn shift(mut x: f64, mut exponent: i32) -> f64 {
    const STEP: f64 = f64::from_bits((1023 + 512) << 52);
    while exponent < MIN_POWER {
        x /= STEP;
        exponent += 512;
    }
    while exponent > MAX_POWER {
        x *= STEP;
        exponent -= 512;
    }
    x * f64::from_bits(((exponent + 1023) as u64) << 52)
}
