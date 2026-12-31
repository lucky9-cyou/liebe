//! Batched rotations: composition, exp/log and action on vectors.

use alloc::vec::Vec;
use core::ops::{Mul, MulAssign};

use super::algebra::{Affine, Quat, V3, atan2_over_y, sinc_cos};
use super::{BatchScalar, Columns, Kernel, Lanes, Vec3Batch, run};
use crate::linalg::Mat3;
use crate::{Scalar, So3};

/// Rotations, stored as columns `w, x, y, z` of unit quaternions.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct So3Batch<S>(Columns<S, 4>);

impl<S: BatchScalar> So3Batch<S> {
    /// From interleaved quaternions `[w₀, x₀, y₀, z₀, w₁, …]`, each normalized like
    /// [`So3::from_quaternion`]; panics unless the length is a multiple of 4.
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
    pub fn quaternion(&self, i: usize) -> [S; 4] {
        self.0.row(i)
    }

    /// The `i`-th rotation.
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
impl<S: BatchScalar> Mul for &So3Batch<S> {
    type Output = So3Batch<S>;

    fn mul(self, rhs: Self) -> So3Batch<S> {
        let mut out = self.clone();
        out *= rhs;
        out
    }
}

/// `qᵢ ← qᵢ · rᵢ` in place.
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
        Affine::splat(&self.0, self.1).apply(V3(v)).0
    }
}

/// `v ← R v + 0`, with `R v = v + w t + u × t` and `t = 2 u × v`.
struct RotateEach;

impl<S: BatchScalar> Kernel<S, 3, 4> for RotateEach {
    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, v: [V; 3], q: [V; 4]) -> [V; 3] {
        let (Quat { w, u }, v) = (Quat::new(q), V3(v));
        let t = u.cross(v) * V::splat(S::TWO);
        (v + t * w + u.cross(t)).0
    }
}

/// `q ← q r = (w₁w₂ − u₁·u₂, w₁u₂ + w₂u₁ + u₁ × u₂)`.
struct Compose;

impl<S: BatchScalar> Kernel<S, 4, 4> for Compose {
    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, q: [V; 4], r: [V; 4]) -> [V; 4] {
        let (Quat { w: w1, u: u1 }, Quat { w: w2, u: u2 }) = (Quat::new(q), Quat::new(r));
        Quat { w: w1 * w2 - u1.dot(u2), u: u2 * w1 + u1 * w2 + u1.cross(u2) }.into_array()
    }
}

/// `exp(ω) = (cos(θ/2), ½ sinc(θ/2) ω)`.
struct Exp;

impl<S: BatchScalar> Kernel<S, 4, 3> for Exp {
    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, _: [V; 4], omega: [V; 3]) -> [V; 4] {
        let omega = V3(omega);
        let (sinc_half, cos_half) = sinc_cos(V::splat(S::HALF) * omega.norm());
        Quat { w: cos_half, u: omega * (V::splat(S::HALF) * sinc_half) }.into_array()
    }
}

/// `log(q) = 2 atan2(‖u‖, w)/‖u‖ · u` after moving `q` to the canonical hemisphere.
struct Log;

impl<S: BatchScalar> Kernel<S, 3, 4> for Log {
    const EXPLICIT_LANES: bool = true;

    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, _: [V; 3], q: [V; 4]) -> [V; 3] {
        let Quat { w, u } = Quat::new(canonical(q));
        (u * (V::splat(S::TWO) * atan2_over_y(u.norm(), w))).0
    }
}

/// `±q` with `w > 0`, or at `w = 0` the first nonzero of `x, y, z` positive.
#[inline(always)]
fn canonical<V: Lanes>(q: [V; 4]) -> [V; 4] {
    let [w, x, y, z] = q;
    let zero = V::splat(V::Scalar::ZERO);
    let leading = V::select(w.eq(zero), V::select(x.eq(zero), V::select(y.eq(zero), z, y), x), w);
    let flip = leading.lt(zero);
    q.map(|c| V::select(flip, -c, c))
}
