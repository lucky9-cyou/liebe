//! Joint screws `S = [v; ω]` in the core tangent order (design §6.2).

use core::ops::Mul;

use liebe_core::{Bivector, Line, Scalar, Se3, Vec3, Vector};

/// The space-frame screw axis of a one-degree-of-freedom joint, `S = [v; ω]`.
///
/// Moving the joint by `q` applies `exp(S q)`:
/// - revolute: `‖ω‖ = 1`, `v = q₀ × ω` for a point `q₀` on the axis (the radians are `q`);
/// - prismatic: `ω = 0`, `‖v‖ = 1` (the length is `q`);
/// - helical: as revolute plus `h ω`, advancing `h` per radian along the axis.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Screw<S: Scalar>(Vector<S, 6>);

impl<S: Scalar> Screw<S> {
    /// A revolute joint turning about `axis` (any nonzero length) through `point`.
    #[inline]
    pub fn revolute(axis: Vec3<S>, point: Vec3<S>) -> Self {
        Self::helical(axis, point, S::ZERO)
    }

    /// A prismatic joint sliding along `axis` (any nonzero length).
    #[inline]
    pub fn prismatic(axis: Vec3<S>) -> Self {
        Self::from_parts(axis.normalized(), Vec3::zeros())
    }

    /// A helical joint about `axis` through `point`, advancing `pitch` per radian.
    #[inline]
    pub fn helical(axis: Vec3<S>, point: Vec3<S>, pitch: S) -> Self {
        let omega = axis.normalized();
        Self::from_parts(point.cross(&omega) + omega * pitch, omega)
    }

    /// The screw `[v; ω]` from its linear and angular parts.
    #[inline]
    pub fn from_parts(v: Vec3<S>, omega: Vec3<S>) -> Self {
        let mut s = Vector::zeros();
        s.set_segment(0, &v);
        s.set_segment(3, &omega);
        Self(s)
    }

    /// The joint twist `S = [v; ω]` in the space frame.
    #[inline(always)]
    pub const fn twist(&self) -> Vector<S, 6> {
        self.0
    }

    /// The linear part `v`.
    #[inline(always)]
    pub fn v(&self) -> Vec3<S> {
        self.0.segment(0)
    }

    /// The angular part `ω`.
    #[inline(always)]
    pub fn omega(&self) -> Vec3<S> {
        self.0.segment(3)
    }

    /// The pitch `h = ω·v / ‖ω‖²`; zero for revolute joints, undefined for prismatic ones.
    #[inline]
    pub fn pitch(&self) -> S {
        let omega = self.omega();
        omega.dot(&self.v()) / omega.norm_squared()
    }

    /// The joint axis as a PGA line, or `None` for a prismatic joint (an axis at infinity).
    ///
    /// The closest axis point to the origin is `ω × v / ‖ω‖²`, so the line's moment is
    /// `v − h ω`: for a revolute joint the screw *is* its axis line, `(d, m) = (ω, v)`.
    #[inline]
    pub fn axis(&self) -> Option<Line<S>> {
        let omega = self.omega();
        let n2 = omega.norm_squared();
        (n2 > S::ZERO).then(|| Line::through(omega.cross(&self.v()) * (S::ONE / n2), omega))
    }

    /// The screw as a PGA bivector `B`, so that `Motor::exp(B · q)` is the joint motion.
    #[inline]
    pub fn bivector(&self) -> Bivector<S> {
        Bivector::from_twist(self.0)
    }

    /// The joint motion `exp(S q)`.
    #[inline(always)]
    pub fn motion(&self, q: S) -> Se3<S> {
        liebe_core::LieGroup::exp(self.0 * q)
    }
}

/// Re-expresses the joint screw by `Ad_g S`, the PGA sandwich `M B M̃`.
impl<S: Scalar> Mul<Screw<S>> for Se3<S> {
    type Output = Screw<S>;

    #[inline(always)]
    fn mul(self, screw: Screw<S>) -> Screw<S> {
        Screw(transport(&self, screw.twist()))
    }
}

/// `Ad_g ξ`, computed in PGA as the sandwich of the twist's bivector.
#[inline(always)]
pub(crate) fn transport<S: Scalar>(g: &Se3<S>, xi: Vector<S, 6>) -> Vector<S, 6> {
    (*g * Bivector::from_twist(xi)).twist()
}
