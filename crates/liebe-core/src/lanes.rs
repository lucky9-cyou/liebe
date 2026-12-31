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
    /// `[Scalar; WIDTH]` in memory, with no alignment beyond the scalar's.
    type Chunk: Copy;
    /// Number of lanes.
    const WIDTH: usize;

    /// Every lane set to `x`.
    fn splat(x: Self::Scalar) -> Self;
    /// `column` as whole chunks, and the remainder that does not fill one.
    fn chunks(column: &[Self::Scalar]) -> (&[Self::Chunk], &[Self::Scalar]);
    /// `column` as whole mutable chunks, and the remainder that does not fill one.
    fn chunks_mut(column: &mut [Self::Scalar]) -> (&mut [Self::Chunk], &mut [Self::Scalar]);
    /// The lanes of `chunk` (an unaligned load).
    fn load(chunk: Self::Chunk) -> Self;
    /// The lanes as a chunk (an unaligned store).
    fn store(self) -> Self::Chunk;

    /// `self · a + b`, fused exactly when the scalar path fuses.
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `√self`.
    fn sqrt(self) -> Self;
    /// `|self|`.
    fn abs(self) -> Self;
    /// `(sin θ, cos θ)` through the same paired scalar operation at every width.
    fn sin_cos(self) -> (Self, Self);
    /// Applies `f` to every lane (for transcendentals).
    fn map(self, f: impl Fn(Self::Scalar) -> Self::Scalar) -> Self;
    /// Combines lanes pairwise with `f` (for two-argument transcendentals).
    fn zip_map(self, rhs: Self, f: impl Fn(Self::Scalar, Self::Scalar) -> Self::Scalar) -> Self;

    /// Lane-wise `self < rhs`.
    fn less_than(self, rhs: Self) -> Self::Mask;
    /// Lane-wise `self == rhs`.
    fn equals(self, rhs: Self) -> Self::Mask;
    /// `then` where `mask` holds, `otherwise` elsewhere.
    fn select(mask: Self::Mask, then: Self, otherwise: Self) -> Self;

    /// Selects between two formulas. A scalar evaluates only the selected branch.
    /// SIMD evaluates both and selects per lane, so each branch must be safe for all inputs.
    #[inline(always)]
    fn select_with(
        mask: Self::Mask,
        then: impl FnOnce() -> Self,
        otherwise: impl FnOnce() -> Self,
    ) -> Self {
        Self::select(mask, then(), otherwise())
    }

    /// The same choice for a pair of coefficients computed together.
    #[inline(always)]
    fn select_pair_with(
        mask: Self::Mask,
        then: impl FnOnce() -> (Self, Self),
        otherwise: impl FnOnce() -> (Self, Self),
    ) -> (Self, Self) {
        let (a, b) = then();
        let (c, d) = otherwise();
        (Self::select(mask, a, c), Self::select(mask, b, d))
    }

    /// A shared branch for three coefficients using the same trigonometric pair.
    #[inline(always)]
    fn select_triple_with(
        mask: Self::Mask,
        then: impl FnOnce() -> (Self, Self, Self),
        otherwise: impl FnOnce() -> (Self, Self, Self),
    ) -> (Self, Self, Self) {
        let (a, b, c) = then();
        let (d, e, f) = otherwise();
        (Self::select(mask, a, d), Self::select(mask, b, e), Self::select(mask, c, f))
    }

    /// `x²`.
    #[inline(always)]
    fn squared(self) -> Self {
        self * self
    }
}

/// A [`Scalar`] together with the widest lane type used for its batches.
pub trait BatchScalar: Scalar + Lanes<Scalar = Self> {
    /// One 256-bit (AVX) or 128-bit vector with the `simd` feature, the scalar itself without.
    type Wide: Lanes<Scalar = Self>;
}

impl<S: Scalar> Lanes for S {
    type Scalar = S;
    type Mask = bool;
    type Chunk = S;
    const WIDTH: usize = 1;

    #[inline(always)]
    fn splat(x: S) -> S {
        x
    }

    #[inline(always)]
    fn chunks(column: &[S]) -> (&[S], &[S]) {
        (column, &[])
    }

    #[inline(always)]
    fn chunks_mut(column: &mut [S]) -> (&mut [S], &mut [S]) {
        (column, &mut [])
    }

    #[inline(always)]
    fn load(chunk: S) -> S {
        chunk
    }

    #[inline(always)]
    fn store(self) -> S {
        self
    }

    #[inline(always)]
    fn mul_add(self, a: S, b: S) -> S {
        Scalar::mul_add(self, a, b)
    }

    #[inline(always)]
    fn sqrt(self) -> S {
        Scalar::sqrt(self)
    }

    #[inline(always)]
    fn abs(self) -> S {
        Scalar::abs(self)
    }

    #[inline(always)]
    fn map(self, f: impl Fn(S) -> S) -> S {
        f(self)
    }

    #[inline(always)]
    fn zip_map(self, rhs: S, f: impl Fn(S, S) -> S) -> S {
        f(self, rhs)
    }

    #[inline(always)]
    fn less_than(self, rhs: S) -> bool {
        self < rhs
    }

    #[inline(always)]
    fn equals(self, rhs: S) -> bool {
        self == rhs
    }

    #[inline(always)]
    fn select(mask: bool, then: S, otherwise: S) -> S {
        if mask { then } else { otherwise }
    }

    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        Scalar::sin_cos(self)
    }

    #[inline(always)]
    fn select_with(
        mask: bool,
        then: impl FnOnce() -> Self,
        otherwise: impl FnOnce() -> Self,
    ) -> Self {
        if mask { then() } else { otherwise() }
    }

    #[inline(always)]
    fn select_pair_with(
        mask: bool,
        then: impl FnOnce() -> (Self, Self),
        otherwise: impl FnOnce() -> (Self, Self),
    ) -> (Self, Self) {
        if mask { then() } else { otherwise() }
    }

    #[inline(always)]
    fn select_triple_with(
        mask: bool,
        then: impl FnOnce() -> (Self, Self, Self),
        otherwise: impl FnOnce() -> (Self, Self, Self),
    ) -> (Self, Self, Self) {
        if mask { then() } else { otherwise() }
    }
}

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
    use crate::Scalar;

    macro_rules! simd_lanes {
        ($($t:ty, $lanes:literal, $mask:ty);*) => {$(
            impl Lanes for Simd<$t, $lanes> {
                type Scalar = $t;
                type Mask = Mask<$mask, $lanes>;
                type Chunk = [$t; $lanes];
                const WIDTH: usize = $lanes;

                #[inline(always)]
                fn splat(x: $t) -> Self {
                    Simd::splat(x)
                }

                #[inline(always)]
                fn chunks(column: &[$t]) -> (&[Self::Chunk], &[$t]) {
                    column.as_chunks()
                }

                #[inline(always)]
                fn chunks_mut(column: &mut [$t]) -> (&mut [Self::Chunk], &mut [$t]) {
                    column.as_chunks_mut()
                }

                #[inline(always)]
                fn load(chunk: Self::Chunk) -> Self {
                    Simd::from_array(chunk)
                }

                #[inline(always)]
                fn store(self) -> Self::Chunk {
                    self.to_array()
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
                fn sin_cos(self) -> (Self, Self) {
                    let pairs = self.to_array().map(Scalar::sin_cos);
                    (Simd::from_array(pairs.map(|(s, _)| s)), Simd::from_array(pairs.map(|(_, c)| c)))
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
                fn less_than(self, rhs: Self) -> Self::Mask {
                    self.simd_lt(rhs)
                }

                #[inline(always)]
                fn equals(self, rhs: Self) -> Self::Mask {
                    self.simd_eq(rhs)
                }

                #[inline(always)]
                fn select(mask: Self::Mask, then: Self, otherwise: Self) -> Self {
                    mask.select(then, otherwise)
                }
            }
        )*};
    }

    simd_lanes!(f32, 4, i32; f32, 8, i32; f64, 2, i64; f64, 4, i64);

    /// Bytes per vector: one AVX register where available, one SSE/NEON register otherwise.
    /// AVX-512 stays at 256 bits: 512-bit lanes measured no faster on Zen 5, and on Intel
    /// server cores they lower the clock, which is why LLVM also prefers 256 there.
    const REGISTER: usize = if cfg!(target_feature = "avx") { 32 } else { 16 };

    /// Exactly one register wide: wider vectors split into register pairs and spill,
    /// narrower ones leave lanes idle.
    impl BatchScalar for f32 {
        type Wide = Simd<f32, { REGISTER / 4 }>;
    }

    impl BatchScalar for f64 {
        type Wide = Simd<f64, { REGISTER / 8 }>;
    }
}

#[cfg(test)]
mod tests {
    use super::Lanes;

    #[test]
    fn lane_comparisons_leave_standard_scalar_methods_visible() {
        let zero = -0.0_f64;
        for rhs in [0.0, 1.0, -1.0, f64::NAN] {
            assert_eq!(zero.equals(rhs), zero.eq(&rhs));
            assert_eq!(zero.less_than(rhs), zero.lt(&rhs));
        }
    }

    #[cfg(feature = "simd")]
    #[test]
    fn comparison_masks_match_scalar_order_in_each_lane() {
        use core::simd::f32x4;

        let x = f32x4::from_array([f32::NAN, -0.0, -1.0, 1.0]);
        let zero = f32x4::splat(0.0);
        assert_eq!(x.equals(zero).to_array(), [false, true, false, false]);
        assert_eq!(x.less_than(zero).to_array(), [false, false, true, false]);
    }

    #[test]
    fn a_scalar_evaluates_only_the_selected_branch() {
        assert_eq!(f64::select_with(true, || 1.0, || unreachable!()), 1.0);
        assert_eq!(f32::select_with(false, || unreachable!(), || 2.0), 2.0);
        assert_eq!(f64::select_pair_with(true, || (1.0, 2.0), || unreachable!()), (1.0, 2.0));
        let triple = (1.0, 2.0, 3.0);
        assert_eq!(f64::select_triple_with(false, || unreachable!(), || triple), triple);
    }
}
