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
    /// A revolute joint turning about any finite nonzero `axis` through `point`.
    #[inline]
    pub fn revolute(axis: Vec3<S>, point: Vec3<S>) -> Self {
        Self::helical(axis, point, S::ZERO)
    }

    /// A prismatic joint sliding along any finite nonzero `axis`.
    #[inline]
    pub fn prismatic(axis: Vec3<S>) -> Self {
        Self::new(axis.normalized(), Vec3::zeros())
    }

    /// A helical joint about a finite nonzero `axis` through `point`, advancing `pitch` per radian.
    #[inline]
    pub fn helical(axis: Vec3<S>, point: Vec3<S>, pitch: S) -> Self {
        let omega = axis.normalized();
        Self::new(point.cross(&omega) + omega * pitch, omega)
    }

    /// The screw `[v; ω]` from linear and angular parts, preserving their scale.
    ///
    /// ```
    /// use liebe::kinematics::Screw;
    /// use liebe::{Vec3, Vector};
    ///
    /// let screw = Screw::new(Vec3::new(0.0, -2.0, 0.5), Vec3::new(0.0, 0.0, 2.0));
    /// assert_eq!(screw.twist(), Vector([0.0, -2.0, 0.5, 0.0, 0.0, 2.0]));
    /// assert_eq!(screw.pitch(), 0.25);
    /// ```
    #[inline]
    pub const fn new(v: Vec3<S>, omega: Vec3<S>) -> Self {
        Self(Vector::concat(v, omega))
    }

    /// The joint twist `S = [v; ω]` in the space frame.
    #[inline(always)]
    pub const fn twist(&self) -> Vector<S, 6> {
        self.0
    }

    /// The linear part `v`.
    #[inline(always)]
    pub const fn v(&self) -> Vec3<S> {
        self.0.segment(0)
    }

    /// The angular part `ω`.
    #[inline(always)]
    pub const fn omega(&self) -> Vec3<S> {
        self.0.segment(3)
    }

    /// The pitch `h = ω·v / ‖ω‖²`; zero for revolute joints, undefined for prismatic ones.
    #[inline]
    pub fn pitch(&self) -> S {
        let omega = self.omega();
        omega.dot(&self.v()) / omega.norm_squared()
    }

    /// The axis as a PGA line, or `None` if the axis has no finite point.
    ///
    /// Its moment is `v − h ω`. For a revolute joint the screw itself gives the
    /// line's Plücker coordinates `(ω, v)`. Prismatic joints have no finite axis.
    #[inline]
    pub fn axis(&self) -> Option<Line<S>> {
        Some(Line::through(self.axis_point()?, self.omega()))
    }

    /// Unit axis and closest point `(k, o)` for a revolute joint measured in radians.
    ///
    /// A scaled raw twist changes the joint coordinate in forward kinematics. The
    /// analytic and homotopy solvers therefore require a unit angular part and
    /// zero pitch to roundoff, with a finite point on the axis. Returns `None` otherwise.
    ///
    /// ```
    /// use liebe::{Vec3, kinematics::Screw};
    ///
    /// let z = Vec3::<f64>::unit(2);
    /// let hinge = Screw::revolute(z, Vec3::new(1.0, 0.0, 3.0));
    /// assert_eq!(hinge.revolute_axis(), Some((z, Vec3::unit(0))));
    /// assert!(Screw::helical(z, Vec3::zeros(), 0.25).revolute_axis().is_none());
    /// ```
    #[inline]
    pub fn revolute_axis(&self) -> Option<(Vec3<S>, Vec3<S>)> {
        let omega = self.omega();
        let norm = omega.norm();
        // Normalization and frame changes accumulate a few dozen ulps. The dot
        // product in the pitch scales with ‖v‖. Cap its error at the angular
        // resolution √ε even for axes far from the origin.
        let tolerance = S::lit(64.0) * S::EPSILON;
        let pitch = self.pitch().abs();
        if (norm - S::ONE).abs() <= tolerance
            && pitch <= tolerance * (S::ONE + self.v().norm())
            && pitch <= S::EPSILON.sqrt()
        {
            Some((omega * (S::ONE / norm), self.axis_point()?))
        } else {
            None
        }
    }

    /// Closest point `o = ω × v / ‖ω‖²`, independent of the pitch.
    #[inline]
    fn axis_point(&self) -> Option<Vec3<S>> {
        let omega = self.omega();
        let squared = omega.norm_squared();
        if !squared.is_finite() || squared == S::ZERO {
            return None;
        }
        let point = omega.cross(&self.v()) * (S::ONE / squared);
        point.is_finite().then_some(point)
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
