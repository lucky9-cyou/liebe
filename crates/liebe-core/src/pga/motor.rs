//! Motors: product, inverse, Study normalization, sandwich action, exp/log (§3.2).
//!
//! Every formula is written over the parts `M = s + b·e_jk + c e0123 + m·e0i`.
//! The sandwich `R v R̃` of the rotor lane `(s, b)` on a Euclidean vector is
//! `n² v + 2 h(v × b)` with `n² = s² + ‖b‖²` and `h(v) = s v + v × b`.

use core::ops::{Mul, Neg};

use super::{Bivector, Line, Motor, Plane, Point};
use crate::linalg::{Vec3, Vector, compensated_dot};
use crate::series::{atan2_over_y, sin_minus_cos_over_cube, sin_minus_cos_over_cube_of, sinc_cos};
use crate::so3::Quaternion;
// Qualify Lanes to keep scalar methods such as mul_add unambiguous.
use crate::{Scalar, So3, lanes};

impl<S: Scalar> Motor<S> {
    /// The rigid motion `p ↦ R p + t`, with rotor `R` followed by translation `t`.
    #[inline]
    pub fn new(rotation: So3<S>, translation: Vec3<S>) -> Self {
        let (s, u) = rotation.parts();
        // The translator `1 − ½ t·e0i` times the rotor `(s, b)`.
        let (b, m) = (-u, translation * -S::HALF);
        Self::from_parts(s, b, m.dot(&b), m * s - m.cross(&b))
    }

    /// The rotation quaternion `[w, x, y, z] = [s, −e23, −e31, −e12]`.
    #[inline(always)]
    pub fn quaternion(&self) -> [S; 4] {
        self.rotor().to_array()
    }

    /// Hamilton rotor `(s, −b)`, retaining the magnitude of a non-unit motor.
    #[inline(always)]
    pub(crate) fn rotor(&self) -> Quaternion<S> {
        let (s, b, ..) = self.parts();
        Quaternion::new(s, -b)
    }

    /// The translation `t` of a unit motor, `p ↦ R p + t`: `t = −2 ⟨M R̃⟩_{e0i} = −2 (h(m) + c b)`.
    #[inline]
    pub fn translation(&self) -> Vec3<S> {
        MotorParts::from(*self).translation()
    }

    /// The reverse `M̃ = s − b·e_jk + c e0123 − m·e0i`; the inverse of a unit motor.
    #[inline(always)]
    pub fn reverse(&self) -> Self {
        let (s, b, c, m) = self.parts();
        Self::from_parts(s, -b, c, -m)
    }

    /// `(n², β)` in `M M̃ = n² + 2β e0123`.
    #[inline]
    fn study_terms(&self) -> (S, S) {
        // Match the quaternion sum order used by So3 at the tolerance boundary.
        let q = Vector(self.quaternion());
        (q.norm_squared(), compensated_dot(q, Vector(self.p2)))
    }

    /// `M⁻¹ = M̃ (M M̃)⁻¹`, with `M M̃ = n² + 2β e0123` and `(n² + 2β e0123)⁻¹ = (1 − 2β/n² e0123)/n²`.
    #[inline]
    pub fn inverse(&self) -> Self {
        let (s, b, c, m) = self.parts();
        let (n2, beta) = self.study_terms();
        let (inv_n2, alpha) = (S::ONE / n2, S::TWO * beta / n2);
        // `M̃ e0123 = s e0123 + b·e0i`.
        Self::from_parts(
            s * inv_n2,
            -b * inv_n2,
            (c - alpha * s) * inv_n2,
            -(m + b * alpha) * inv_n2,
        )
    }

    /// The Study residuals `[n² − 1, β]` with `n² = s² + ‖b‖²` and `β = s c − b·m`.
    ///
    /// A rigid motion has both zero since `M M̃ = n² + 2β e0123 = 1`.
    /// The four products in `β` use compensation to retain small residuals
    /// when large translation terms cancel.
    #[inline]
    pub fn study_residuals(&self) -> [S; 2] {
        let (n2, beta) = self.study_terms();
        [n2 - S::ONE, beta]
    }

    /// Study normalization `M (M M̃)^{−1/2}` for a motor with a nonzero rotor (§3.2).
    ///
    /// Since `e0123² = 0`, `(n² + 2β e0123)^{−1/2} = (1 − β/n² e0123)/n` exactly.
    #[inline]
    pub fn normalized(&self) -> Self {
        let (s, b, c, m) = self.parts();
        let (n2, beta) = self.study_terms();
        let r = S::ONE / n2.sqrt();
        let alpha = beta / n2;
        // `M e0123 = s e0123 − b·e0i`.
        Self::from_parts(s * r, b * r, (c - alpha * s) * r, (m + b * alpha) * r)
    }

    /// `M` or `−M` (the same rigid motion), whichever has `⟨p1, reference.p1⟩ ≥ 0`.
    ///
    /// Keeps interpolated or filtered sequences on the shortest path.
    #[inline]
    pub fn align_hemisphere(&self, reference: &Self) -> Self {
        let dot = Vector(self.p1).dot(&Vector(reference.p1));
        if dot < S::ZERO { -*self } else { *self }
    }

    /// The canonical representative of `±M` used by [`Motor::log`] (`docs/decisions.md`).
    ///
    /// Flip when `w < 0`; at exactly `w = 0`, make the first nonzero of `(x, y, z) = −b` positive.
    #[inline]
    pub fn canonical(&self) -> Self {
        if self.rotor().needs_flip() { -*self } else { *self }
    }

    /// `exp(B)` of a bivector `B = d·e_jk + m·e0i`, with `u = ‖d‖` and `w = d·m`:
    ///
    /// `exp(B) = cos u + sinc u (d + m) + w sinc u e0123 − w k(u) d·e0i`,
    /// `k(u) = (sin u − u cos u)/u³`. Pure translations (`u = 0`) give `1 + m·e0i`.
    #[inline]
    pub fn exp(bivector: Bivector<S>) -> Self {
        let Bivector { euclidean: d, ideal: m } = bivector;
        let u = d.norm();
        let w = d.dot(&m);
        let (sinc_u, cos_u) = sinc_cos(u);
        Self::from_parts(
            cos_u,
            d * sinc_u,
            w * sinc_u,
            m * sinc_u - d * (w * sin_minus_cos_over_cube(u)),
        )
    }

    /// The bivector `B` with `exp(B) = M`, for a unit motor, on the canonical branch
    /// (rotation angle `2u ∈ [0, π]`). Inverse of [`Motor::exp`].
    ///
    /// A unit motor already carries `sin u = ‖b‖` and `cos u = s`, so the only transcendental
    /// is `u = atan2(‖b‖, s)`; `u / sin u` is [`atan2_over_y`].
    #[inline]
    pub fn log(&self) -> Bivector<S> {
        let (s, b, c, m) = self.canonical().parts();
        let sin = b.norm();
        let inv_sinc = atan2_over_y(sin, s);
        let u = sin * inv_sinc;
        let d = b * inv_sinc;
        let w = c * inv_sinc;
        Bivector::new(d, (m + d * (w * sin_minus_cos_over_cube_of(u, sin, s))) * inv_sinc)
    }
}

/// `M = s + b·e_jk + c e0123 + m·e0i` for scalar and lane-wise sandwiches.
#[derive(Clone, Copy)]
#[must_use]
pub(crate) struct MotorParts<V> {
    s: V,
    b: Vec3<V>,
    c: V,
    m: Vec3<V>,
}

impl<S: Scalar> From<Motor<S>> for MotorParts<S> {
    #[inline(always)]
    fn from(motor: Motor<S>) -> Self {
        let (s, b, c, m) = motor.parts();
        Self::new(s, b, c, m)
    }
}

impl<V: lanes::Lanes> MotorParts<V> {
    /// Rotor `(s, b)` and ideal part `(c, m)` in PGA storage order.
    #[inline(always)]
    pub(crate) const fn new(s: V, b: Vec3<V>, c: V, m: Vec3<V>) -> Self {
        Self { s, b, c, m }
    }

    /// `n² = s² + ‖b‖²`, the scale retained by a non-unit rotor.
    #[inline(always)]
    fn rotor_norm_squared(self) -> V {
        self.s.squared() + self.b.norm_squared()
    }

    /// `h(v) = s v + v × b`.
    #[inline(always)]
    fn h(self, v: Vec3<V>) -> Vec3<V> {
        v * self.s + v.cross(&self.b)
    }

    /// `R v R̃ = n² v + 2 h(v × b)`.
    #[inline(always)]
    fn rotate(self, v: Vec3<V>) -> Vec3<V> {
        v * self.rotor_norm_squared() + self.h(v.cross(&self.b)) * V::splat(Scalar::TWO)
    }

    /// `t = −2 (h(m) + c b)`.
    #[inline(always)]
    fn translation(self) -> Vec3<V> {
        (self.h(self.m) + self.b * self.c) * -V::splat(Scalar::TWO)
    }

    /// `M X M̃ = (R x R̃ + w t, n² w)`, including ideal points at `w = 0`.
    #[inline(always)]
    pub(crate) fn point(self, x: Vec3<V>, w: V) -> (Vec3<V>, V) {
        (self.rotate(x) + self.translation() * w, self.rotor_norm_squared() * w)
    }
}

impl<S: Scalar> Mul for Motor<S> {
    type Output = Self;

    /// The geometric product: `(M₁ M₂) x = M₁ (M₂ x)`.
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let (s, b, c, m) = self.parts();
        let (t, d, f, n) = rhs.parts();
        Self::from_parts(
            s * t - b.dot(&d),
            d * s + b * t - b.cross(&d),
            s * f + c * t + b.dot(&n) + m.dot(&d),
            n * s + m * t - b * f - d * c - b.cross(&n) - m.cross(&d),
        )
    }
}

impl<S: Scalar> Neg for Motor<S> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        let (s, b, c, m) = self.parts();
        Self::from_parts(-s, -b, -c, -m)
    }
}

impl<S: Scalar> Mul<Point<S>> for Motor<S> {
    type Output = Point<S>;

    /// `M X M̃`: `x ↦ R x + w t` with `t = −2 (h(m) + c b)`, `w ↦ n² w`.
    #[inline]
    fn mul(self, point: Point<S>) -> Point<S> {
        let (x, w) = point.parts();
        let (image, weight) = MotorParts::from(self).point(x, w);
        Point::from_homogeneous(image, weight)
    }
}

impl<S: Scalar> Mul<Plane<S>> for Motor<S> {
    type Output = Plane<S>;

    /// `M P M̃`: `N ↦ R N`, `d ↦ n² d + 2 N·(s m + c b + b × m)`.
    #[inline]
    fn mul(self, plane: Plane<S>) -> Plane<S> {
        let motor = MotorParts::from(self);
        let MotorParts { s, b, c, m } = motor;
        let (normal, offset) = plane.parts();
        let shift = normal.dot(&(m * s + b * c + b.cross(&m))) * S::TWO;
        Plane::from_normal(motor.rotate(normal), motor.rotor_norm_squared() * offset + shift)
    }
}

impl<S: Scalar> Mul<Bivector<S>> for Motor<S> {
    type Output = Bivector<S>;

    /// `M B M̃`: `d ↦ R d`, `k ↦ R k + 2 (h(d × m) + (d·m) b − c h(d))`.
    #[inline]
    fn mul(self, bivector: Bivector<S>) -> Bivector<S> {
        let motor = MotorParts::from(self);
        let MotorParts { b, c, m, .. } = motor;
        let Bivector { euclidean: d, ideal: k } = bivector;
        let coupling = motor.h(d.cross(&m)) + b * d.dot(&m) - motor.h(d) * c;
        Bivector::new(motor.rotate(d), motor.rotate(k) + coupling * S::TWO)
    }
}

impl<S: Scalar> Mul<Line<S>> for Motor<S> {
    type Output = Line<S>;

    /// `M L M̃`; sandwiching preserves simplicity.
    #[inline(always)]
    fn mul(self, line: Line<S>) -> Line<S> {
        let Bivector { euclidean, ideal } = self * line.bivector();
        Line::new_unchecked(euclidean, ideal)
    }
}
