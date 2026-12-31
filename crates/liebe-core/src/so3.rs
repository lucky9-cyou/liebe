//! `SO(3)` as unit quaternions (§3.4).
//!
//! Storage: Hamilton quaternion `q = [w, x, y, z] = (w, u)`, active rotation `v ↦ q v q*`.
//! `q` and `−q` are the same rotation. The PGA rotor lane is `[w, −x, −y, −z]`.

use core::ops::Mul;

#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::lie::{LieAlgebra, LieGroup, LieJacobian};
use crate::linalg::{Mat3, Matrix, Vec3, Vector};
use crate::series::{
    atan2_over_y, jl_inv_gamma, one_minus_cos_over_sq, sinc_cos, theta_minus_sin_over_cube,
};
// Qualify Lanes to keep Scalar::sqrt unambiguous.
use crate::{Scalar, lanes};

/// A rotation, stored as a unit quaternion with the layout of `[w, x, y, z]`.
///
/// ```
/// use liebe_core::{So3, Vec3};
///
/// let half_turn = So3::from_quaternion([0.0, 0.0, 0.0, 1.0]);
/// let r = half_turn.to_matrix();
/// let x = Vec3::new(1.0, 0.0, 0.0);
/// assert_eq!(r * x, -x);
/// assert_eq!(So3::from_matrix(&r) * x, -x);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[repr(transparent)]
pub struct So3<S: Scalar> {
    q: Quaternion<S>,
}

impl<S: Scalar> So3<S> {
    /// The identity rotation.
    pub const IDENTITY: Self = Self { q: Quaternion::new(S::ONE, Vec3::zeros()) };

    /// The rotation represented by `q = [w, x, y, z]`, normalized to unit length.
    ///
    /// # Panics
    ///
    /// Debug builds panic if the squared norm is zero or NaN. Release builds skip
    /// the check. Use [`Self::try_from_quaternion`] for untrusted inputs or when
    /// the sum of squares could overflow or underflow.
    #[inline]
    pub fn from_quaternion(q: [S; 4]) -> Self {
        debug_assert!(Vector(q).norm_squared() > S::ZERO, "zero quaternion");
        Self { q: Quaternion::from_array(q).normalized() }
    }

    /// `q / ‖q‖` for a finite, nonzero quaternion `[w, x, y, z]`, otherwise `None`.
    ///
    /// Matches [`Self::from_quaternion`] bit for bit when `q · q` is normal.
    /// Rescales the input if squaring overflows or underflows.
    ///
    /// ```
    /// use liebe_core::So3;
    ///
    /// let rotation = So3::try_from_quaternion([0.0, f64::MAX, 0.0, 0.0]).unwrap();
    /// assert_eq!(rotation.quaternion(), [0.0, 1.0, 0.0, 0.0]);
    /// assert!(So3::try_from_quaternion([0.0; 4]).is_none());
    /// ```
    #[inline]
    pub fn try_from_quaternion(q: [S; 4]) -> Option<Self> {
        if (S::MIN_POSITIVE..=S::MAX).contains(&Vector(q).norm_squared()) {
            return Some(Self::from_quaternion(q));
        }
        if !Vector(q).is_finite() {
            return None;
        }
        // Direct division keeps the largest component at ±1 even for subnormal inputs
        // whose reciprocal would overflow. The sum of squares then lies in [1, 4].
        let scale = Vector(q).max_abs();
        (scale > S::ZERO).then(|| Self::from_quaternion(q.map(|x| x / scale)))
    }

    /// Wraps a quaternion the caller knows to be unit, skipping the normalization.
    #[inline(always)]
    pub(crate) const fn from_unit_quaternion(q: Quaternion<S>) -> Self {
        Self { q }
    }

    /// The rotation `(cos(θ/2), sin(θ/2) axis / ‖axis‖)` for `θ = angle`.
    ///
    /// Any finite angle and finite nonzero axis are accepted. A zero axis
    /// gives a NaN rotation in all builds.
    #[inline]
    pub fn from_axis_angle(axis: Vec3<S>, angle: S) -> Self {
        // Taking the norm of θ times a unit vector can overflow or lose
        // whole turns of phase before the trigonometric argument reduction.
        let (sin, w) = (S::HALF * angle).sin_cos();
        let scaled = axis * axis.inverse_binary_scale();
        let vector = scaled.normalized() * sin;
        Self::from_unit_quaternion(Quaternion::new(w, vector))
    }

    /// The rotation with matrix `r`, by Shepperd's method.
    ///
    /// `r` must be a rotation matrix up to rounding. Project arbitrary matrices
    /// with [`crate::rot::Rot9D`].
    ///
    /// # Panics
    ///
    /// A non-finite matrix can trigger the debug assertion in [`So3::from_quaternion`].
    /// Release builds skip this check.
    pub fn from_matrix(r: &Mat3<S>) -> Self {
        let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = r.0;
        let trace = m00 + m11 + m22;
        // Each row is 4q_k · q for the pivot k with the largest |q_k|; normalizing removes 4q_k.
        let q = if trace >= m00 && trace >= m11 && trace >= m22 {
            [S::ONE + trace, m21 - m12, m02 - m20, m10 - m01]
        } else if m00 >= m11 && m00 >= m22 {
            [m21 - m12, S::ONE + m00 - m11 - m22, m01 + m10, m02 + m20]
        } else if m11 >= m22 {
            [m02 - m20, m01 + m10, S::ONE - m00 + m11 - m22, m12 + m21]
        } else {
            [m10 - m01, m02 + m20, m12 + m21, S::ONE - m00 - m11 + m22]
        };
        Self::from_quaternion(q)
    }

    /// The quaternion `[w, x, y, z]`.
    #[inline(always)]
    pub const fn quaternion(&self) -> [S; 4] {
        self.q.to_array()
    }

    /// The scalar and vector parts `(w, u)` in Hamilton convention.
    #[inline(always)]
    pub(crate) const fn parts(&self) -> (S, Vec3<S>) {
        (self.q.w, self.q.u)
    }

    /// `q / ‖q‖` removes norm drift after repeated products, preserving the quaternion sign.
    #[inline]
    pub fn normalized(&self) -> Self {
        Self { q: self.q.normalized() }
    }

    /// The rotation matrix `R = I + 2w[u]× + 2[u]×²`, entry by entry.
    ///
    /// Products are taken against the doubled components `2x, 2y, 2z`, so no entry needs
    /// its own factor of two.
    #[inline]
    pub fn to_matrix(&self) -> Mat3<S> {
        let (w, Vector([x, y, z])) = self.parts();
        let [x2, y2, z2] = [x + x, y + y, z + z];
        let (xx, yy, zz) = (x * x2, y * y2, z * z2);
        let (xy, xz, yz) = (x * y2, x * z2, y * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        let one = S::ONE;
        Matrix([
            [one - (yy + zz), xy - wz, xz + wy],
            [xy + wz, one - (xx + zz), yz - wx],
            [xz - wy, yz + wx, one - (xx + yy)],
        ])
    }

    /// The rotation angle `θ ∈ [0, π]`.
    #[inline]
    pub fn angle(&self) -> S {
        let (w, u) = self.parts();
        S::TWO * u.scaled_norm().atan2(w.abs())
    }
}

#[cfg(feature = "serde")]
crate::serialization::coefficients! {
    So3 as Vector<S, 4> => |rotation| Vector(rotation.quaternion()), |q| {
        // Renormalization would round the coefficients again on every round trip.
        let unit = (q.norm_squared() - S::ONE).abs() <= S::STUDY_TOL;
        unit.then_some(Self::from_unit_quaternion(Quaternion::from_array(q.0)))
    };
}

impl<S: Scalar> LieGroup<3> for So3<S> {
    const IDENTITY: Self = Self::IDENTITY;

    /// `q* = (w, −u)`.
    #[inline(always)]
    fn inverse(&self) -> Self {
        let (w, u) = self.parts();
        Self { q: Quaternion::new(w, -u) }
    }

    /// `exp(ω) = (cos(θ/2), sin(θ/2)/θ · ω)` with `sin(θ/2)/θ = ½ sinc(θ/2)`.
    #[inline]
    fn exp(omega: Vec3<S>) -> Self {
        Self { q: Quaternion::exp(omega) }
    }

    /// `log(q) = 2 atan2(‖u‖, w)/‖u‖ · u` on the canonical hemisphere, so `θ ∈ [0, π]`.
    #[inline]
    fn log(&self) -> Vec3<S> {
        self.q.log()
    }

    /// `Ad_R = R`.
    #[inline]
    fn adjoint(&self) -> Mat3<S> {
        self.to_matrix()
    }
}

impl<S: Scalar> LieJacobian<3> for So3<S> {
    /// `J_l(ω) = I + (1 − cos θ)/θ² [ω]× + (θ − sin θ)/θ³ [ω]×²`.
    #[inline]
    fn left_jacobian(omega: Vec3<S>) -> Mat3<S> {
        let theta_sq = omega.norm_squared();
        let theta = theta_sq.sqrt();
        quadratic_in_skew(
            &omega,
            theta_sq,
            one_minus_cos_over_sq(theta),
            theta_minus_sin_over_cube(theta),
        )
    }

    /// `J_l⁻¹(ω) = I − ½[ω]× + γ(θ) [ω]×²`, for `θ < 2π`.
    #[inline]
    fn left_jacobian_inv(omega: Vec3<S>) -> Mat3<S> {
        let theta_sq = omega.norm_squared();
        quadratic_in_skew(&omega, theta_sq, -S::HALF, jl_inv_gamma(theta_sq.sqrt()))
    }
}

impl<S: Scalar> LieAlgebra<3> for So3<S> {
    /// `ad_ω = [ω]×`, since `[ω₁, ω₂] = ω₁ × ω₂`.
    #[inline]
    fn ad(omega: Vec3<S>) -> Mat3<S> {
        omega.skew()
    }
}

/// `RᵀR = I` up to roundoff and `det R > 0`.
#[inline]
pub(crate) fn is_rotation_matrix<S: Scalar>(r: Mat3<S>) -> bool {
    // Normalization, quaternion expansion, scale recovery and three-term dot products.
    let tolerance = S::lit(32.0) * S::EPSILON;
    (r.transpose() * r - Mat3::identity()).max_abs() <= tolerance && r.determinant() > S::ZERO
}

/// `I + a [ω]× + b [ω]×²`, expanded through `[ω]×² = ωωᵀ − θ² I`.
///
/// Forming `[ω]×²` as a matrix product costs 27 multiply-adds and, for `f32`, lets the SLP
/// vectorizer pack the 3-wide rows into shuffle-heavy SSE code; the outer product is 9.
#[inline(always)]
fn quadratic_in_skew<S: Scalar>(omega: &Vec3<S>, theta_sq: S, a: S, b: S) -> Mat3<S> {
    let diagonal = S::ONE - b * theta_sq;
    omega.outer(omega) * b + omega.skew() * a + Mat3::diagonal(&Vector([diagonal; 3]))
}

/// The Hamilton product `(w₁w₂ − u₁·u₂, w₁u₂ + w₂u₁ + u₁ × u₂)`.
impl<S: Scalar> Mul for So3<S> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self { q: self.q * rhs.q }
    }
}

/// `R v = v + w t + u × t` with `t = 2 u × v`.
impl<S: Scalar> Mul<Vec3<S>> for So3<S> {
    type Output = Vec3<S>;

    #[inline]
    fn mul(self, v: Vec3<S>) -> Vec3<S> {
        self.q * v
    }
}

/// Hamilton quaternion `(w, u)`, shared by single rotations and lane-wise kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
// Keep w before u in memory. Vec3 is transparent over [V; 3].
#[repr(C)]
pub(crate) struct Quaternion<V> {
    w: V,
    u: Vec3<V>,
}

impl<S: Scalar> Quaternion<S> {
    /// `(w, u) / ‖q‖`, with the same sum order as the unit check in Serde.
    #[inline(always)]
    fn normalized(self) -> Self {
        let inv = S::ONE / Vector(self.to_array()).norm();
        Self { w: self.w * inv, u: self.u * inv }
    }
}

impl<V: lanes::Lanes> Quaternion<V> {
    /// `q = (w, u)` with no unit-length requirement.
    #[inline(always)]
    pub(crate) const fn new(w: V, u: Vec3<V>) -> Self {
        Self { w, u }
    }

    #[inline(always)]
    pub(crate) const fn from_array([w, x, y, z]: [V; 4]) -> Self {
        Self::new(w, Vector([x, y, z]))
    }

    #[inline(always)]
    pub(crate) const fn to_array(self) -> [V; 4] {
        let [x, y, z] = self.u.0;
        [self.w, x, y, z]
    }

    /// `exp(ω) = (cos(θ/2), ½ sinc(θ/2) ω)`.
    #[inline(always)]
    pub(crate) fn exp(omega: Vec3<V>) -> Self {
        let half = V::splat(Scalar::HALF);
        let (sinc_half, cos_half) = sinc_cos(half * omega.norm());
        Self { w: cos_half, u: omega * (half * sinc_half) }
    }

    /// `log(q) = 2 atan2(‖u‖, w)/‖u‖ · u` on the canonical hemisphere.
    #[inline(always)]
    pub(crate) fn log(self) -> Vec3<V> {
        let Self { w, u } = self.canonical();
        u * (V::splat(Scalar::TWO) * atan2_over_y(u.norm(), w))
    }

    /// Whether the first nonzero of `w, x, y, z` is negative, even at an exact half turn.
    #[inline(always)]
    pub(crate) fn needs_flip(self) -> V::Mask {
        let Self { w, u: Vector([x, y, z]) } = self;
        let zero = V::splat(Scalar::ZERO);
        let yz = V::select(y.equals(zero), z, y);
        let xyz = V::select(x.equals(zero), yz, x);
        let leading = V::select(w.equals(zero), xyz, w);
        leading.less_than(zero)
    }

    /// The representative on the principal hemisphere of the double cover.
    #[inline(always)]
    fn canonical(self) -> Self {
        let flip = self.needs_flip();
        let select = |c: V| V::select(flip, -c, c);
        Self { w: select(self.w), u: self.u.map(select) }
    }
}

impl<V: lanes::Lanes> Mul for Quaternion<V> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let (Self { w: w1, u: u1 }, Self { w: w2, u: u2 }) = (self, rhs);
        Self { w: w1 * w2 - u1.dot(&u2), u: u2 * w1 + u1 * w2 + u1.cross(&u2) }
    }
}

impl<V: lanes::Lanes> Mul<Vec3<V>> for Quaternion<V> {
    type Output = Vec3<V>;

    #[inline(always)]
    fn mul(self, v: Vec3<V>) -> Vec3<V> {
        let Self { w, u } = self;
        let t = u.cross(&v) * V::splat(Scalar::TWO);
        v + t * w + u.cross(&t)
    }
}

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;

    #[test]
    fn rotation_layout_matches_a_hamilton_array() {
        fn check<S: Scalar>() {
            assert_eq!(size_of::<So3<S>>(), size_of::<[S; 4]>());
            assert_eq!(align_of::<So3<S>>(), align_of::<[S; 4]>());
            assert_eq!(offset_of!(So3<S>, q.w), 0);
            assert_eq!(offset_of!(So3<S>, q.u), size_of::<S>());
        }
        check::<f32>();
        check::<f64>();
    }
}
