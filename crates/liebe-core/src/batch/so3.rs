//! Batched rotations: composition, exp/log and action on vectors.

use alloc::vec::Vec;
use core::ops::{Mul, MulAssign};

use super::{BatchScalar, Columns, Kernel, Lanes, Vec3Batch, run};
use crate::linalg::Mat3;
use crate::so3::Quaternion;
use crate::{So3, Vector};

/// Rotations, stored as columns `w, x, y, z` of unit quaternions.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct So3Batch<S>(Columns<S, 4>);

impl<S: BatchScalar> So3Batch<S> {
    /// Rotations from interleaved `[w₀, x₀, y₀, z₀, w₁, …]`, normalized by [`So3::from_quaternion`].
    ///
    /// # Panics
    ///
    /// If `aos.len()` is not a multiple of 4. In debug builds, a quaternion whose squared
    /// norm is zero or NaN also triggers a panic. Release builds skip the norm check.
    pub fn from_aos(aos: &[S]) -> Self {
        super::rows::<S, 4>(aos).iter().map(|&q| So3::from_quaternion(q)).collect()
    }

    /// Interleaved quaternions `[w₀, x₀, y₀, z₀, w₁, …]`.
    pub fn to_aos(&self) -> Vec<S> {
        self.0.to_aos()
    }

    /// Number of rotations.
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` if there are no rotations.
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The quaternion `[w, x, y, z]` of the `i`-th rotation, exactly as stored.
    ///
    /// # Panics
    ///
    /// If `i >= self.len()`.
    pub fn quaternion(&self, i: usize) -> [S; 4] {
        self.0.row(i)
    }

    /// The `i`-th rotation.
    ///
    /// # Panics
    ///
    /// If `i >= self.len()`. In debug builds, [`So3::from_quaternion`] also panics if
    /// the stored quaternion has zero or NaN squared norm. Release builds skip the norm check.
    pub fn get(&self, i: usize) -> So3<S> {
        So3::from_quaternion(self.quaternion(i))
    }

    /// Element-wise `exp(ωᵢ)`.
    pub fn exp(omegas: &Vec3Batch<S>) -> Self {
        let mut out = Columns::zeros(omegas.len());
        run(&Exp, out.slices_mut(), omegas.columns());
        Self(out)
    }

    /// Element-wise `log(qᵢ)` on the canonical hemisphere, so every `θᵢ ∈ [0, π]`.
    pub fn log(&self) -> Vec3Batch<S> {
        let mut out = Columns::zeros(self.len());
        run(&Log, out.slices_mut(), self.0.slices());
        Vec3Batch(out)
    }

    /// Element-wise inverse `qᵢ* = (wᵢ, −uᵢ)`.
    pub fn inverse(&self) -> Self {
        let mut out = self.clone();
        for column in &mut out.0.0[1..] {
            column.iter_mut().for_each(|x| *x = -*x);
        }
        out
    }
}

impl<S: BatchScalar> FromIterator<So3<S>> for So3Batch<S> {
    fn from_iter<T: IntoIterator<Item = So3<S>>>(iter: T) -> Self {
        let mut columns = Columns(core::array::from_fn(|_| Vec::new()));
        iter.into_iter().for_each(|r| columns.push(r.quaternion()));
        Self(columns)
    }
}

/// Element-wise Hamilton product `qᵢ · rᵢ`.
///
/// # Panics
///
/// If the batches differ in length.
impl<S: BatchScalar> Mul for &So3Batch<S> {
    type Output = So3Batch<S>;

    fn mul(self, rhs: Self) -> So3Batch<S> {
        let mut out = self.clone();
        out *= rhs;
        out
    }
}

/// `qᵢ ← qᵢ · rᵢ` in place.
///
/// # Panics
///
/// If the batches differ in length.
impl<S: BatchScalar> MulAssign<&So3Batch<S>> for So3Batch<S> {
    fn mul_assign(&mut self, rhs: &So3Batch<S>) {
        assert_eq!(self.len(), rhs.len(), "batch lengths differ");
        run(&Compose, self.0.slices_mut(), rhs.0.slices());
    }
}

impl<S: BatchScalar> Vec3Batch<S> {
    /// `vᵢ ← R vᵢ` for one rotation, through its matrix (a few ulp from `r * vᵢ`).
    pub fn rotate(&mut self, r: &So3<S>) {
        run(&Transform(r.to_matrix(), [S::ZERO; 3]), self.0.slices_mut(), []);
    }

    /// `vᵢ ← Rᵢ vᵢ`, bit for bit `rᵢ * vᵢ`.
    ///
    /// # Panics
    ///
    /// If the number of rotations differs from the number of vectors.
    pub fn rotate_each(&mut self, r: &So3Batch<S>) {
        assert_eq!(self.len(), r.len(), "batch lengths differ");
        run(&RotateEach, self.0.slices_mut(), r.0.slices());
    }
}

/// `v ← A v + t` for one affine map shared by all elements.
pub(super) struct Transform<S>(pub Mat3<S>, pub [S; 3]);

impl<S: BatchScalar> Kernel<S, 3, 0> for Transform<S> {
    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, v: [V; 3], _: [V; 0]) -> [V; 3] {
        let [x, y, z] = v;
        core::array::from_fn(|i| {
            let [a, b, c] = self.0[i].map(V::splat);
            a.mul_add(x, b.mul_add(y, c.mul_add(z, V::splat(self.1[i]))))
        })
    }
}

/// `v ← R v + 0`, with `R v = v + w t + u × t` and `t = 2 u × v`.
struct RotateEach;

impl<S: BatchScalar> Kernel<S, 3, 4> for RotateEach {
    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, v: [V; 3], q: [V; 4]) -> [V; 3] {
        (Quaternion::from_array(q) * Vector(v)).0
    }
}

/// `q ← q r = (w₁w₂ − u₁·u₂, w₁u₂ + w₂u₁ + u₁ × u₂)`.
struct Compose;

impl<S: BatchScalar> Kernel<S, 4, 4> for Compose {
    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, q: [V; 4], r: [V; 4]) -> [V; 4] {
        (Quaternion::from_array(q) * Quaternion::from_array(r)).to_array()
    }
}

/// `exp(ω) = (cos(θ/2), ½ sinc(θ/2) ω)`.
struct Exp;

impl<S: BatchScalar> Kernel<S, 4, 3> for Exp {
    const EXPLICIT_LANES: bool = true;

    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, _: [V; 4], omega: [V; 3]) -> [V; 4] {
        Quaternion::exp(Vector(omega)).to_array()
    }
}

/// `log(q) = 2 atan2(‖u‖, w)/‖u‖ · u` after moving `q` to the canonical hemisphere.
struct Log;

impl<S: BatchScalar> Kernel<S, 3, 4> for Log {
    const EXPLICIT_LANES: bool = true;

    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, _: [V; 3], q: [V; 4]) -> [V; 3] {
        Quaternion::from_array(q).log().0
    }
}
