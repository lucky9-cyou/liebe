//! Even versors: the general [`Versor`], rigid [`Motor`]s and [`Similarity`] versors.
//!
//! A similarity `p ↦ s R p + t` is the versor `T R D` (scale first, as in [`Sim3`]):
//! - translator `T = 1 − ½ t ei` (components `e1i, e2i, e3i` = `−½ t`),
//! - rotor `R = w − (x e23 + y e31 + z e12)` for the quaternion `(w, x, y, z)` (PGA's sign),
//! - dilator `D = cosh(σ/2) + sinh(σ/2) e0i` with `σ = ln s`, scaling about the origin.
//!
//! The rigid part `T R` has exactly PGA's motor components: scalar `s`, `[e23, e31, e12]`,
//! `e123i ↔ e0123` and `[e1i, e2i, e3i] ↔ [e01, e02, e03]`, so [`Motor`] and
//! [`pga::Motor`] convert both ways without arithmetic.

use core::ops::Mul;

use super::{Circle, Line, Motor, Plane, Point, PointPair, Similarity, Sphere, Versor, kernel};
use crate::linalg::{Vec3, Vector};
use crate::{Scalar, Se3, Sim3, So3, pga};

/// Components of an even element that contain `e0`: zero for every rigid motion.
const ORIGIN_COMPONENTS: [usize; 8] = [7, 8, 9, 10, 11, 13, 14, 15];

impl<S: Scalar> Versor<S> {
    /// The identity versor `1`.
    pub const IDENTITY: Self = {
        let mut a = [S::ZERO; 16];
        a[0] = S::ONE;
        Self(a)
    };

    /// An even element `[s; grade 2; grade 4]` in the storage order of [`Versor`].
    #[inline(always)]
    pub const fn from_array(a: [S; 16]) -> Self {
        Self(a)
    }

    /// `[s; e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i; e0123, e123i, e230i, e310i, e120i]`.
    #[inline(always)]
    pub const fn to_array(&self) -> [S; 16] {
        self.0
    }

    /// The reverse `Ṽ`: the inverse of a unit versor.
    #[inline]
    pub fn reverse(&self) -> Self {
        Self(kernel::reverse_even(&self.0))
    }

    /// The rigid part of a unit versor, or `None` for non-finite coefficients or
    /// components containing `e0` larger than `√ε` times the largest absolute coefficient.
    ///
    /// This zeros the accepted `e0` components. The caller must ensure the input
    /// is a unit versor when using [`Self::from_array`].
    #[inline]
    pub fn try_to_motor(&self) -> Option<Motor<S>> {
        let scale = Vector(self.0).max_abs();
        let rigid = scale.is_finite()
            && ORIGIN_COMPONENTS.iter().all(|&k| self.0[k].abs() <= S::EPSILON.sqrt() * scale);
        rigid.then(|| {
            let mut a = self.0;
            ORIGIN_COMPONENTS.iter().for_each(|&k| a[k] = S::ZERO);
            Motor(Self(a))
        })
    }
}

impl<S: Scalar> Motor<S> {
    /// The identity motion.
    pub const IDENTITY: Self = Self(Versor::IDENTITY);

    /// The translator `1 − ½ t ei`.
    #[inline]
    pub fn translator(t: Vec3<S>) -> Self {
        Self::from(pga::Motor::new(So3::IDENTITY, t))
    }

    /// The rotor of `rotation`: `w − (x e23 + y e31 + z e12)`.
    #[inline]
    pub fn rotor(rotation: So3<S>) -> Self {
        Self::from(pga::Motor::new(rotation, Vec3::zeros()))
    }

    /// The even versor.
    #[inline(always)]
    pub const fn versor(&self) -> Versor<S> {
        self.0
    }

    /// The inverse motion `M̃`.
    #[inline]
    pub fn reverse(&self) -> Self {
        Self(self.0.reverse())
    }
}

impl<S: Scalar> Similarity<S> {
    /// The identity similarity.
    pub const IDENTITY: Self = Self(Versor::IDENTITY);

    /// The dilator scaling by `scale > 0` about the origin: `D = cosh(σ/2) + sinh(σ/2) e0i`.
    ///
    /// With `√s = e^{σ/2}`, `cosh(σ/2) = (√s + 1/√s)/2` and `sinh(σ/2) = (√s − 1/√s)/2`.
    ///
    /// # Panics
    ///
    /// In debug builds, if `scale` is not positive and finite. Release builds skip this check.
    #[inline]
    pub fn dilator(scale: S) -> Self {
        debug_assert!(scale > S::ZERO && scale.is_finite(), "dilator scale must be positive");
        let root = scale.sqrt();
        let inv = S::ONE / root;
        let mut a = Versor::IDENTITY.0;
        a[0] = S::HALF * (root + inv);
        a[10] = S::HALF * (root - inv);
        Self(Versor(a))
    }

    /// The even versor.
    #[inline(always)]
    pub const fn versor(&self) -> Versor<S> {
        self.0
    }

    /// The inverse similarity `Ṽ`.
    #[inline]
    pub fn reverse(&self) -> Self {
        Self(self.0.reverse())
    }
}

/// A PGA motor as the rigid versor with the same components.
impl<S: Scalar> From<pga::Motor<S>> for Motor<S> {
    #[inline]
    fn from(m: pga::Motor<S>) -> Self {
        let (s, b, c, ideal) = m.parts();
        let (o, [b1, b2, b3], [m1, m2, m3]) = (S::ZERO, b.0, ideal.0);
        Self(Versor([s, b1, b2, b3, m1, m2, m3, o, o, o, o, o, c, o, o, o]))
    }
}

/// The PGA motor with the same components.
impl<S: Scalar> From<Motor<S>> for pga::Motor<S> {
    #[inline]
    fn from(m: Motor<S>) -> Self {
        let [s, b1, b2, b3, m1, m2, m3, _, _, _, _, _, c, ..] = m.versor().to_array();
        Self::from_parts(s, Vec3::new(b1, b2, b3), c, Vec3::new(m1, m2, m3))
    }
}

impl<S: Scalar> From<Se3<S>> for Motor<S> {
    #[inline]
    fn from(g: Se3<S>) -> Self {
        Self::from(g.motor())
    }
}

/// The similarity versor `T R D` of `p ↦ s R p + t`.
impl<S: Scalar> From<Sim3<S>> for Similarity<S> {
    #[inline]
    fn from(g: Sim3<S>) -> Self {
        let rigid = pga::Motor::new(g.rotation(), g.translation());
        Self::from(Motor::from(rigid)) * Self::dilator(g.scale())
    }
}

/// The similarity `p ↦ s R p + t` of `T R D`.
///
/// The image of the origin is the point `t` with weight `1/s`, and `T̃ V = R D` has scalar and
/// `e_jk` parts `cosh(σ/2) R`.
impl<S: Scalar> From<Similarity<S>> for Sim3<S> {
    #[inline]
    fn from(g: Similarity<S>) -> Self {
        let origin = g * Point::new(Vec3::zeros());
        let (scale, translation) = (S::ONE / origin.weight(), origin.position());
        let rd = Motor::translator(-translation).0 * g.0;
        let [w, b1, b2, b3, ..] = rd.0;
        Self::new(So3::from_quaternion([w, -b1, -b2, -b3]), translation, scale)
    }
}

impl<S: Scalar> From<Motor<S>> for Similarity<S> {
    #[inline(always)]
    fn from(m: Motor<S>) -> Self {
        Self(m.0)
    }
}

impl<S: Scalar> From<Motor<S>> for Versor<S> {
    #[inline(always)]
    fn from(m: Motor<S>) -> Self {
        m.0
    }
}

impl<S: Scalar> From<Similarity<S>> for Versor<S> {
    #[inline(always)]
    fn from(g: Similarity<S>) -> Self {
        g.0
    }
}

/// Composition and the sandwich on every object, forwarded to the even versor.
macro_rules! typed_versor {
    ($($t:ident),*) => {$(
        impl<S: Scalar> Mul for $t<S> {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: Self) -> Self {
                Self(self.0 * rhs.0)
            }
        }

        typed_versor!(@act $t: Point, Sphere, Plane, Circle, Line, PointPair);
    )*};
    (@act $t:ident: $($x:ident),*) => {$(
        impl<S: Scalar> Mul<$x<S>> for $t<S> {
            type Output = $x<S>;

            #[inline]
            fn mul(self, x: $x<S>) -> $x<S> {
                self.0 * x
            }
        }
    )*};
}

typed_versor!(Motor, Similarity);
