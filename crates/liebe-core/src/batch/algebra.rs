//! Vectors, quaternions and series coefficients over [`Lanes`].
//!
//! Each operation repeats the scalar formula in the same evaluation order as
//! [`crate::linalg`] and [`crate::series`], so a width-1 kernel reproduces the
//! scalar types exactly and a SIMD kernel reproduces them lane by lane.

use core::ops::{Add, Mul, Sub};

use super::lanes::Lanes;
use crate::Scalar;
use crate::linalg::Mat3;

/// A 3-vector whose entries are lanes.
#[derive(Clone, Copy)]
pub(crate) struct V3<V>(pub [V; 3]);

impl<V: Lanes> V3<V> {
    /// `⟨self, rhs⟩`, accumulated like [`Vector::dot`](crate::Vector::dot).
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> V {
        (0..3).fold(V::splat(Scalar::ZERO), |acc, i| self.0[i].mul_add(rhs.0[i], acc))
    }

    /// `‖self‖`.
    #[inline(always)]
    pub fn norm(self) -> V {
        self.dot(self).sqrt()
    }

    /// `self × rhs`.
    #[inline(always)]
    pub fn cross(self, rhs: Self) -> Self {
        let [a, b, c] = self.0;
        let [x, y, z] = rhs.0;
        Self([b * z - c * y, c * x - a * z, a * y - b * x])
    }
}

impl<V: Lanes> Add for V3<V> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}

impl<V: Lanes> Sub for V3<V> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }
}

impl<V: Lanes> Mul<V> for V3<V> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, k: V) -> Self {
        Self(self.0.map(|a| a * k))
    }
}

/// A quaternion `(w, u)` whose entries are lanes.
#[derive(Clone, Copy)]
pub(crate) struct Quat<V> {
    pub w: V,
    pub u: V3<V>,
}

impl<V: Lanes> Quat<V> {
    /// From `[w, x, y, z]`.
    #[inline(always)]
    pub const fn new([w, x, y, z]: [V; 4]) -> Self {
        Self { w, u: V3([x, y, z]) }
    }

    /// `[w, x, y, z]`.
    #[inline(always)]
    pub const fn into_array(self) -> [V; 4] {
        let [x, y, z] = self.u.0;
        [self.w, x, y, z]
    }
}

/// An affine map `p ↦ A p + t` with every entry splatted across the lanes.
#[derive(Clone, Copy)]
pub(crate) struct Affine<V> {
    a: [[V; 3]; 3],
    t: [V; 3],
}

impl<V: Lanes> Affine<V> {
    /// Splats `a` and `t`.
    #[inline(always)]
    pub fn splat(a: &Mat3<V::Scalar>, t: [V::Scalar; 3]) -> Self {
        Self { a: a.0.map(|row| row.map(V::splat)), t: t.map(V::splat) }
    }

    /// `A p + t`, one fused chain per row.
    #[inline(always)]
    pub fn apply(&self, V3([x, y, z]): V3<V>) -> V3<V> {
        V3(core::array::from_fn(|i| {
            let [a0, a1, a2] = self.a[i];
            a0.mul_add(x, a1.mul_add(y, a2.mul_add(z, self.t[i])))
        }))
    }
}

/// Horner evaluation of `c₀ + c₁x + c₂x² + …`, as in [`crate::series`].
#[inline(always)]
fn horner<V: Lanes, const N: usize>(x: V, coefficients: [f64; N]) -> V {
    coefficients
        .iter()
        .rev()
        .fold(V::splat(Scalar::ZERO), |acc, &c| acc.mul_add(x, V::splat(Scalar::lit(c))))
}

/// `(sinc θ, cos θ)`, lane-wise [`series::sinc_cos`](crate::series::sinc_cos): `sin` and
/// `cos` side by side so they fuse into one `sincos` exactly as in the scalar path.
#[inline(always)]
pub(crate) fn sinc_cos<V: Lanes>(theta: V) -> (V, V) {
    let (sin, cos) = (theta.map(Scalar::sin), theta.map(Scalar::cos));
    let series = horner(theta.squared(), [1.0, -1.0 / 6.0, 1.0 / 120.0]);
    let closed = sin / theta;
    (V::select(theta.abs().lt(V::splat(Scalar::SMALL_EPS_LOW)), series, closed), cos)
}

/// `atan2(y, x) / y`, lane-wise [`series::atan2_over_y`](crate::series::atan2_over_y).
#[inline(always)]
pub(crate) fn atan2_over_y<V: Lanes>(y: V, x: V) -> V {
    let series = horner((y / x).squared(), [1.0, -1.0 / 3.0, 1.0 / 5.0]) / x;
    let closed = y.zip_map(x, Scalar::atan2) / y;
    V::select(y.lt(V::splat(Scalar::SMALL_EPS_LOW) * x), series, closed)
}
