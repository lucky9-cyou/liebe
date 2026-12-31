//! One formula, two widths: [`Lanes`] is implemented by the scalars themselves
//! (width 1) and, with the `simd` feature, by `core::simd` vectors.
//!
//! Every operation mirrors the scalar path bit for bit: `+ − × ÷` and `sqrt` are
//! correctly rounded either way, `mul_add` fuses exactly when [`Scalar::mul_add`]
//! does, and transcendentals are evaluated lane by lane through [`Scalar`].

use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::Scalar;

/// A scalar or a fixed-width vector of scalars with lane-wise arithmetic.
pub trait Lanes:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The lane type.
    type Scalar: Scalar;
    /// Lane-wise booleans.
    type Mask: Copy;
    /// Number of lanes.
    const WIDTH: usize;

    /// Every lane set to `x`.
    fn splat(x: Self::Scalar) -> Self;
    /// The first [`WIDTH`](Lanes::WIDTH) elements of `src`; no alignment required.
    fn load(src: &[Self::Scalar]) -> Self;
    /// Writes the lanes to the first [`WIDTH`](Lanes::WIDTH) elements of `dst`.
    fn store(self, dst: &mut [Self::Scalar]);

    /// `self · a + b`, fused exactly when the scalar path fuses.
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `√self`.
    fn sqrt(self) -> Self;
    /// `|self|`.
    fn abs(self) -> Self;
    /// Applies `f` to every lane (for transcendentals).
    fn map(self, f: impl Fn(Self::Scalar) -> Self::Scalar) -> Self;
    /// Combines lanes pairwise with `f` (for two-argument transcendentals).
    fn zip_map(self, rhs: Self, f: impl Fn(Self::Scalar, Self::Scalar) -> Self::Scalar) -> Self;

    /// Lane-wise `self < rhs`.
    fn lt(self, rhs: Self) -> Self::Mask;
    /// Lane-wise `self == rhs`.
    fn eq(self, rhs: Self) -> Self::Mask;
    /// `then` where `mask` holds, `otherwise` elsewhere.
    fn select(mask: Self::Mask, then: Self, otherwise: Self) -> Self;

    /// `x²`.
    #[inline(always)]
    fn squared(self) -> Self {
        self * self
    }
}

/// A [`Scalar`] together with the widest lane type used for its batches.
pub trait BatchScalar: Scalar + Lanes<Scalar = Self> {
    /// `Simd<f32, 8>` / `Simd<f64, 4>` with the `simd` feature, the scalar itself without.
    type Wide: Lanes<Scalar = Self>;
}

macro_rules! scalar_lanes {
    ($($t:ty),*) => {$(
        impl Lanes for $t {
            type Scalar = $t;
            type Mask = bool;
            const WIDTH: usize = 1;

            #[inline(always)]
            fn splat(x: $t) -> $t {
                x
            }

            #[inline(always)]
            fn load(src: &[$t]) -> $t {
                src[0]
            }

            #[inline(always)]
            fn store(self, dst: &mut [$t]) {
                dst[0] = self;
            }

            #[inline(always)]
            fn mul_add(self, a: $t, b: $t) -> $t {
                Scalar::mul_add(self, a, b)
            }

            #[inline(always)]
            fn sqrt(self) -> $t {
                Scalar::sqrt(self)
            }

            #[inline(always)]
            fn abs(self) -> $t {
                Scalar::abs(self)
            }

            #[inline(always)]
            fn map(self, f: impl Fn($t) -> $t) -> $t {
                f(self)
            }

            #[inline(always)]
            fn zip_map(self, rhs: $t, f: impl Fn($t, $t) -> $t) -> $t {
                f(self, rhs)
            }

            #[inline(always)]
            fn lt(self, rhs: $t) -> bool {
                self < rhs
            }

            #[inline(always)]
            fn eq(self, rhs: $t) -> bool {
                self == rhs
            }

            #[inline(always)]
            fn select(mask: bool, then: $t, otherwise: $t) -> $t {
                if mask { then } else { otherwise }
            }
        }
    )*};
}

scalar_lanes!(f32, f64);

#[cfg(not(feature = "simd"))]
impl BatchScalar for f32 {
    type Wide = f32;
}

#[cfg(not(feature = "simd"))]
impl BatchScalar for f64 {
    type Wide = f64;
}

#[cfg(feature = "simd")]
mod wide {
    use core::simd::cmp::{SimdPartialEq, SimdPartialOrd};
    use core::simd::num::SimdFloat;
    use core::simd::{Mask, Select, Simd};
    #[cfg(feature = "std")]
    use std::simd::StdFloat;

    use super::{BatchScalar, Lanes};
    #[cfg(not(feature = "std"))]
    use crate::Scalar;

    macro_rules! simd_lanes {
        ($($t:ty, $lanes:literal, $mask:ty);*) => {$(
            impl Lanes for Simd<$t, $lanes> {
                type Scalar = $t;
                type Mask = Mask<$mask, $lanes>;
                const WIDTH: usize = $lanes;

                #[inline(always)]
                fn splat(x: $t) -> Self {
                    Simd::splat(x)
                }

                #[inline(always)]
                fn load(src: &[$t]) -> Self {
                    Simd::from_slice(src)
                }

                #[inline(always)]
                fn store(self, dst: &mut [$t]) {
                    self.copy_to_slice(dst);
                }

                #[inline(always)]
                fn mul_add(self, a: Self, b: Self) -> Self {
                    #[cfg(all(feature = "std", target_feature = "fma"))]
                    return StdFloat::mul_add(self, a, b);
                    #[cfg(not(all(feature = "std", target_feature = "fma")))]
                    return self * a + b;
                }

                #[inline(always)]
                fn sqrt(self) -> Self {
                    #[cfg(feature = "std")]
                    return StdFloat::sqrt(self);
                    #[cfg(not(feature = "std"))]
                    return self.map(Scalar::sqrt);
                }

                #[inline(always)]
                fn abs(self) -> Self {
                    SimdFloat::abs(self)
                }

                #[inline(always)]
                fn map(self, f: impl Fn($t) -> $t) -> Self {
                    Simd::from_array(self.to_array().map(f))
                }

                #[inline(always)]
                fn zip_map(self, rhs: Self, f: impl Fn($t, $t) -> $t) -> Self {
                    let (a, b) = (self.to_array(), rhs.to_array());
                    Simd::from_array(core::array::from_fn(|i| f(a[i], b[i])))
                }

                #[inline(always)]
                fn lt(self, rhs: Self) -> Self::Mask {
                    self.simd_lt(rhs)
                }

                #[inline(always)]
                fn eq(self, rhs: Self) -> Self::Mask {
                    self.simd_eq(rhs)
                }

                #[inline(always)]
                fn select(mask: Self::Mask, then: Self, otherwise: Self) -> Self {
                    mask.select(then, otherwise)
                }
            }
        )*};
    }

    simd_lanes!(f32, 8, i32; f64, 4, i64);

    impl BatchScalar for f32 {
        type Wide = Simd<f32, 8>;
    }

    impl BatchScalar for f64 {
        type Wide = Simd<f64, 4>;
    }
}
