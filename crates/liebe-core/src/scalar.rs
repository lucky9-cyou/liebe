//! Sealed floating-point scalar abstraction (`f32` / `f64` only).

use core::cmp::Ordering;
use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Floating-point scalar, implemented only for `f32` and `f64`.
///
/// [`crate::series`] selects Taylor expansions by the cancellation error of the closed form.
/// The switches use the absolute value of the argument.
///
/// | Constant | `f64` | `f32` | Use |
/// | --- | --- | --- | --- |
/// | [`SMALL_EPS_LOW`](Self::SMALL_EPS_LOW) | `1e-4` | `1e-2` | Avoid `0/0` in stable ratios such as `sin θ / θ`. |
/// | [`SMALL_EPS_HIGH`](Self::SMALL_EPS_HIGH) | `1e-1` | `5e-1` | Avoid cancellation in `(θ − sin θ)/θ³` and `γ(θ)`. |
/// | [`SIM3_W_TERMS`](Self::SIM3_W_TERMS) | `20` | `12` | Sum the translation coefficients for `σ² + θ² < 1`. |
/// | [`SIM3_JACOBIAN_TERMS`](Self::SIM3_JACOBIAN_TERMS) | `14` | `8` | Sum the nonconstant powers of `ad` after scaling to `σ² + θ² ≤ ¼`. |
/// | [`STUDY_TOL`](Self::STUDY_TOL) | `1e-11` | `1e-5` | Bound each Study residual in [`Se3::try_from_motor`](crate::Se3::try_from_motor). |
///
/// The more sensitive `c₃` and `c₄` in [`se3_q`](crate::series::se3_q) use series for
/// `|θ| < 1`. The radial derivatives in [`se3_q_derivatives`](crate::series::se3_q_derivatives)
/// use series for `|θ| < 2`. [`sim3_w`](crate::series::sim3_w) uses a joint expansion for `σ² + θ² < 1`.
pub trait Scalar:
    sealed::Sealed
    + Copy
    + Default
    + Debug
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// `0`.
    const ZERO: Self;
    /// `1`.
    const ONE: Self;
    /// `2`.
    const TWO: Self;
    /// `½`.
    const HALF: Self;
    /// `π`.
    const PI: Self;
    /// Machine epsilon.
    const EPSILON: Self;
    /// Smallest positive normal value.
    const MIN_POSITIVE: Self;
    /// Largest finite value.
    const MAX: Self;
    /// Positive infinity.
    const INFINITY: Self;
    /// Series switch for ratios whose only hazard near zero is division by zero.
    const SMALL_EPS_LOW: Self;
    /// Series switch for coefficients whose relative error grows as `ε/θ²`.
    const SMALL_EPS_HIGH: Self;
    /// Powers `n = 1, …, N` of `σ + iθ` used by [`sim3_w`](crate::series::sim3_w) inside the unit disc.
    const SIM3_W_TERMS: usize;
    /// Powers `n = 1, …, N` of `ad_ζ` in the scaled [`Sim3`](crate::Sim3) left Jacobian.
    const SIM3_JACOBIAN_TERMS: usize;
    /// Tolerance on Motor Study-condition residuals.
    const STUDY_TOL: Self;

    /// Conversion from an `f64` literal coefficient.
    fn lit(x: f64) -> Self;
    /// Widening conversion to `f64`.
    fn to_f64(self) -> f64;

    /// `√self`.
    fn sqrt(self) -> Self;
    /// `sin self`.
    fn sin(self) -> Self;
    /// `cos self`.
    fn cos(self) -> Self;
    /// `(sin self, cos self)`.
    fn sin_cos(self) -> (Self, Self);
    /// Four-quadrant `atan(self / x)`.
    fn atan2(self, x: Self) -> Self;
    /// `eˢᵉˡᶠ`.
    fn exp(self) -> Self;
    /// `eˢᵉˡᶠ − 1`, accurate near zero.
    fn exp_m1(self) -> Self;
    /// `ln self`.
    fn ln(self) -> Self;
    /// `ln(1 + self)`, accurate near zero.
    fn ln_1p(self) -> Self;
    /// `|self|`.
    fn abs(self) -> Self;
    /// `⌊self⌋`, rounded toward negative infinity.
    fn floor(self) -> Self;
    /// `⌈self⌉`, rounded toward positive infinity.
    fn ceil(self) -> Self;
    /// IEEE 754 total order, including signed zeros and NaNs.
    fn total_cmp(&self, other: &Self) -> Ordering;
    /// Larger of two values (NaN-ignoring).
    fn max(self, other: Self) -> Self;
    /// Smaller of two values (NaN-ignoring).
    fn min(self, other: Self) -> Self;
    /// `|self|` with the sign of `sign`.
    fn copysign(self, sign: Self) -> Self;
    /// Neither infinite nor NaN.
    fn is_finite(self) -> bool;
    /// Not a number.
    fn is_nan(self) -> bool;

    /// `self · a + b`: one fused instruction with `std` on FMA targets,
    /// plain multiply-add otherwise (never the slow software `fma`).
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }

    /// `x²`.
    #[inline(always)]
    fn squared(self) -> Self {
        self * self
    }
}

/// Forwards to the inherent `std` method, or to `libm` under `no_std`.
macro_rules! forward {
    ($($name:ident => $libm:ident($($arg:ident),*) -> $ret:ty;)*) => {$(
        #[inline(always)]
        fn $name(self $(, $arg: Self)*) -> $ret {
            #[cfg(feature = "std")]
            { <Self>::$name(self $(, $arg)*) }
            #[cfg(not(feature = "std"))]
            { libm::$libm(self $(, $arg)*) }
        }
    )*};
}

macro_rules! impl_scalar {
    ($t:ident {
        low: $low:expr, high: $high:expr, sim3_w: $w:expr, sim3_jacobian: $j:expr, study: $study:expr
    }, $suffix:ident) => {
        impl Scalar for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const TWO: Self = 2.0;
            const HALF: Self = 0.5;
            const PI: Self = core::$t::consts::PI;
            const EPSILON: Self = $t::EPSILON;
            const MIN_POSITIVE: Self = $t::MIN_POSITIVE;
            const MAX: Self = $t::MAX;
            const INFINITY: Self = $t::INFINITY;
            const SMALL_EPS_LOW: Self = $low;
            const SMALL_EPS_HIGH: Self = $high;
            const SIM3_W_TERMS: usize = $w;
            const SIM3_JACOBIAN_TERMS: usize = $j;
            const STUDY_TOL: Self = $study;

            #[inline(always)]
            fn lit(x: f64) -> Self {
                x as $t
            }

            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }

            paste_libm!($suffix);

            #[inline(always)]
            fn abs(self) -> Self {
                $t::abs(self)
            }

            #[inline(always)]
            fn total_cmp(&self, other: &Self) -> Ordering {
                $t::total_cmp(self, other)
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                $t::max(self, other)
            }

            #[inline(always)]
            fn min(self, other: Self) -> Self {
                $t::min(self, other)
            }

            #[inline(always)]
            fn copysign(self, sign: Self) -> Self {
                $t::copysign(self, sign)
            }

            #[inline(always)]
            fn is_finite(self) -> bool {
                $t::is_finite(self)
            }

            #[inline(always)]
            fn is_nan(self) -> bool {
                $t::is_nan(self)
            }

            /// Compiled once, never inlined: whether LLVM fuses `sin` and `cos` into one
            /// `sincos` call depends on the call site, and glibc's `sincos` differs from
            /// separate `sin`/`cos` by up to 1 ulp. A single body keeps every caller (scalar,
            /// batch, bindings, rayon or serial) bit-identical.
            #[inline(never)]
            fn sin_cos(self) -> (Self, Self) {
                #[cfg(feature = "std")]
                {
                    <$t>::sin_cos(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    sin_cos_libm(self)
                }
            }

            // Without std the inherent method is absent, so this would recurse.
            #[cfg(all(feature = "std", target_feature = "fma"))]
            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                $t::mul_add(self, a, b)
            }
        }
    };
}

/// `libm` names: `f64` functions are bare, `f32` ones carry an `f` suffix.
macro_rules! paste_libm {
    (f64) => {
        forward! {
            sqrt => sqrt() -> Self;
            sin => sin() -> Self;
            cos => cos() -> Self;
            atan2 => atan2(x) -> Self;
            exp => exp() -> Self;
            exp_m1 => expm1() -> Self;
            ln => log() -> Self;
            ln_1p => log1p() -> Self;
            floor => floor() -> Self;
            ceil => ceil() -> Self;
        }
    };
    (f32) => {
        forward! {
            sqrt => sqrtf() -> Self;
            sin => sinf() -> Self;
            cos => cosf() -> Self;
            atan2 => atan2f(x) -> Self;
            exp => expf() -> Self;
            exp_m1 => expm1f() -> Self;
            ln => logf() -> Self;
            ln_1p => log1pf() -> Self;
            floor => floorf() -> Self;
            ceil => ceilf() -> Self;
        }
    };
}

impl_scalar!(f32 { low: 1e-2, high: 5e-1, sim3_w: 12, sim3_jacobian: 8, study: 1e-5 }, f32);
impl_scalar!(f64 { low: 1e-4, high: 1e-1, sim3_w: 20, sim3_jacobian: 14, study: 1e-11 }, f64);

#[cfg(not(feature = "std"))]
#[inline(always)]
fn sin_cos_libm<T: LibmSinCos>(x: T) -> (T, T) {
    x.libm_sin_cos()
}

#[cfg(not(feature = "std"))]
trait LibmSinCos: Sized {
    fn libm_sin_cos(self) -> (Self, Self);
}

#[cfg(not(feature = "std"))]
impl LibmSinCos for f64 {
    #[inline(always)]
    fn libm_sin_cos(self) -> (Self, Self) {
        libm::sincos(self)
    }
}

#[cfg(not(feature = "std"))]
impl LibmSinCos for f32 {
    #[inline(always)]
    fn libm_sin_cos(self) -> (Self, Self) {
        libm::sincosf(self)
    }
}

/// The power of two `2ᵏ ≤ x < 2ᵏ⁺¹`, or one when `x` is zero, not finite, or so small that `2⁻ᵏ`
/// would overflow (dividing by it must stay exact and finite).
#[inline(always)]
pub(crate) fn power_of_two_near<S: Scalar>(x: S) -> S {
    const EXPONENT: u64 = 0x7ff0_0000_0000_0000;
    if !(x > S::ZERO && x.is_finite()) {
        return S::ONE;
    }
    let p = S::lit(f64::from_bits(x.to_f64().to_bits() & EXPONENT));
    if p > S::ZERO && (S::ONE / p).is_finite() { p } else { S::ONE }
}

#[cfg(test)]
mod tests {
    use super::Scalar;

    #[test]
    fn rounding_brackets_signed_fractional_values() {
        fn check<S: Scalar>() {
            assert_eq!((-S::HALF).floor(), -S::ONE);
            assert_eq!(S::HALF.ceil(), S::ONE);
            assert_eq!(S::ONE / (-S::HALF).ceil(), -S::INFINITY);
            assert_eq!(S::ONE / S::HALF.floor(), S::INFINITY);
            assert_eq!(S::MAX.ceil(), S::MAX);
            assert_eq!((-S::MAX).floor(), -S::MAX);
            assert!(S::lit(f64::NAN).floor().is_nan());
            assert!(S::lit(f64::NAN).ceil().is_nan());
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn total_order_distinguishes_signed_zeros_and_nan_payloads() {
        fn check<S: Scalar>(signaling: S, quiet: S) {
            let ordered = [
                -quiet,
                -signaling,
                -S::INFINITY,
                -S::ZERO,
                S::ZERO,
                S::INFINITY,
                signaling,
                quiet,
            ];
            for [a, b] in ordered.array_windows() {
                assert!(a.total_cmp(b).is_lt());
                assert!(b.total_cmp(a).is_gt());
                assert!(a.total_cmp(a).is_eq());
            }
        }
        check(f32::from_bits(0x7f80_0001), f32::NAN);
        check(f64::from_bits(0x7ff0_0000_0000_0001), f64::NAN);
    }

    #[test]
    fn mul_add_matches_target_rounding() {
        fn check<S: Scalar>() {
            // (1 + ε)(1 − ε) rounds to one before the subtraction unless fused.
            let epsilon = S::EPSILON;
            let diff = (S::ONE + epsilon).mul_add(S::ONE - epsilon, -S::ONE);
            let expected = if cfg!(all(feature = "std", target_feature = "fma")) {
                -epsilon.squared()
            } else {
                S::ZERO
            };
            assert_eq!(diff, expected);
        }

        check::<f32>();
        check::<f64>();
    }
}
