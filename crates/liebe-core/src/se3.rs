//! `SE(3)` backed by a unit PGA [`Motor`] (§3.2, §3.4).
//!
//! The tangent `ξ = [v; ω]` maps to the bivector
//! `B = −½ (v_x e01 + v_y e02 + v_z e03 + ω_x e23 + ω_y e31 + ω_z e12)`, and `exp(ξ) = exp(B)`.
//! A motor and its negation are the same rigid motion; `log` picks the canonical one.

use core::ops::Mul;

use crate::Scalar;
use crate::lie::{LieAlgebra, LieGroup, LieJacobian};
use crate::linalg::{Mat3, Matrix, Vec3, Vector};
use crate::pga::{Bivector, Line, Motor, Plane, Point};
use crate::series::se3_q;
use crate::sim3::Sim3;
use crate::so3::So3;

/// A rigid motion `p ↦ R p + t`. Invariant: the motor satisfies the Study condition.
///
/// Products are branch-free and do not renormalize. Rounding drifts off the Study condition
/// by about `ε` per product. After long chains (say `10⁴` products) call [`Se3::normalized`].
///
/// ```
/// use liebe_core::{Matrix, Se3, Vec3};
///
/// let m = Matrix([
///     [0.0, -1.0, 0.0, 1.0],
///     [1.0,  0.0, 0.0, 2.0],
///     [0.0,  0.0, 1.0, 3.0],
///     [0.0,  0.0, 0.0, 1.0],
/// ]);
/// let g = Se3::from_matrix(&m);
/// // A few ulps at unit scale for the quarter turn and again for the point action.
/// let tolerance = 4.0 * f64::EPSILON;
/// assert!((g.to_matrix() - m).max_abs() < tolerance);
/// assert!((g * Vec3::unit(0) - Vec3::new(1.0, 3.0, 3.0)).norm() < 2.0 * tolerance);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
#[must_use]
pub struct Se3<S: Scalar>(Motor<S>);

impl<S: Scalar> Se3<S> {
    /// The identity motion.
    pub const IDENTITY: Self = Self(Motor::IDENTITY);

    /// The motion `p ↦ R p + t`.
    #[inline]
    pub fn new(rotation: So3<S>, translation: Vec3<S>) -> Self {
        Self(Motor::new(rotation, translation))
    }

    /// The pure rotation `p ↦ R p`.
    #[inline]
    pub fn from_rotation(rotation: So3<S>) -> Self {
        Self::new(rotation, Vec3::zeros())
    }

    /// The pure translation `p ↦ p + t`.
    #[inline]
    pub fn from_translation(translation: Vec3<S>) -> Self {
        Self::new(So3::IDENTITY, translation)
    }

    /// The rigid motion obtained by [Study normalization](Motor::normalized) of `motor`.
    #[inline]
    pub fn from_motor(motor: Motor<S>) -> Self {
        Self(motor.normalized())
    }

    /// The unchanged motor if both absolute [Study residuals](Motor::study_residuals)
    /// are at most [`Scalar::STUDY_TOL`] and the translation is finite.
    ///
    /// Returns `None` for invalid inputs. Use [`Self::from_motor`] to project onto
    /// the Study quadric instead.
    ///
    /// ```
    /// use liebe_core::Se3;
    ///
    /// let motor = Se3::<f64>::IDENTITY.motor();
    /// assert_eq!(Se3::try_from_motor(-motor).unwrap().motor(), -motor);
    /// ```
    #[inline]
    pub fn try_from_motor(motor: Motor<S>) -> Option<Self> {
        let valid = motor.study_residuals().into_iter().all(|e| e.abs() <= S::STUDY_TOL)
            && motor.translation().is_finite();
        valid.then_some(Self(motor))
    }

    /// The underlying unit motor.
    #[inline(always)]
    pub const fn motor(&self) -> Motor<S> {
        self.0
    }

    /// The rotation `R`.
    #[inline(always)]
    pub fn rotation(&self) -> So3<S> {
        So3::from_unit_quaternion(self.0.rotor())
    }

    /// The translation `t`.
    #[inline(always)]
    pub fn translation(&self) -> Vec3<S> {
        self.0.translation()
    }

    /// The homogeneous matrix `[[R, t], [0, 1]]`.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<S, 4, 4> {
        homogeneous(self.rotation().to_matrix(), self.translation())
    }

    /// The rigid motion `p ↦ Rp + t` from the top three rows of `[[R, t], [0, 1]]`.
    ///
    /// The last row is ignored. As for [`So3::from_matrix`], the upper-left block must
    /// already be a rotation up to rounding. Project a noisy block with [`crate::rot::Rot9D`].
    ///
    /// # Panics
    ///
    /// A non-finite rotation block can trigger a debug assertion in [`So3::from_matrix`].
    /// Release builds skip this check.
    #[inline]
    pub fn from_matrix(m: &Matrix<S, 4, 4>) -> Self {
        Self::new(So3::from_matrix(&m.block(0, 0)), m.column(3).segment(0))
    }

    /// Projects back onto the Study quadric, removing accumulated rounding drift.
    #[inline]
    pub fn normalized(&self) -> Self {
        Self(self.0.normalized())
    }
}

impl<S: Scalar> LieGroup<6> for Se3<S> {
    const IDENTITY: Self = Self::IDENTITY;

    /// `M⁻¹ = M̃` for a unit motor.
    #[inline(always)]
    fn inverse(&self) -> Self {
        Self(self.0.reverse())
    }

    /// `exp(ξ) = exp(−½ (v·e0i + ω·e_jk))`.
    #[inline]
    fn exp(xi: Vector<S, 6>) -> Self {
        Self(Motor::exp(Bivector::from_twist(xi)))
    }

    /// The twist of the canonical bivector logarithm, rotation angle in `[0, π]`.
    #[inline]
    fn log(&self) -> Vector<S, 6> {
        self.0.log().twist()
    }

    /// `Ad = [[R, [t]×R], [0, R]]` on `[v; ω]`.
    #[inline]
    fn adjoint(&self) -> Matrix<S, 6, 6> {
        let r = self.rotation().to_matrix();
        block_upper_triangular(&r, &(self.translation().skew() * r))
    }
}

impl<S: Scalar> LieJacobian<6> for Se3<S> {
    /// `J_l(ξ) = [[J, Q], [0, J]]` with `J = J_l^{SO(3)}(ω)` and Barfoot's `Q(v, ω)`.
    #[inline]
    fn left_jacobian(xi: Vector<S, 6>) -> Matrix<S, 6, 6> {
        let (v, omega) = split(xi);
        let q = coupling(omega);
        block_upper_triangular(&So3::left_jacobian(omega), &q(v))
    }

    /// `J_l⁻¹(ξ) = [[J⁻¹, −J⁻¹ Q J⁻¹], [0, J⁻¹]]`, for rotation angle `< 2π`.
    #[inline]
    fn left_jacobian_inv(xi: Vector<S, 6>) -> Matrix<S, 6, 6> {
        let (v, omega) = split(xi);
        let j_inv = So3::left_jacobian_inv(omega);
        let q = coupling(omega);
        block_upper_triangular(&j_inv, &-(j_inv * q(v) * j_inv))
    }
}

impl<S: Scalar> LieAlgebra<6> for Se3<S> {
    /// `ad_ξ = [[[ω]×, [v]×], [0, [ω]×]]`.
    #[inline]
    fn ad(xi: Vector<S, 6>) -> Matrix<S, 6, 6> {
        let (v, omega) = split(xi);
        block_upper_triangular(&omega.skew(), &v.skew())
    }
}

/// Motor composition: `(M₁ M₂) p = M₁ (M₂ p)`.
impl<S: Scalar> Mul for Se3<S> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

/// `p ↦ R p + t` on a Euclidean point, straight from the motor parts `(s, b, c, m)`:
/// with `u = p × b − m`, `R p + t = p + 2 (s u + u × b − c b)`.
impl<S: Scalar> Mul<Vec3<S>> for Se3<S> {
    type Output = Vec3<S>;

    #[inline]
    fn mul(self, p: Vec3<S>) -> Vec3<S> {
        let (s, b, c, m) = self.0.parts();
        let u = p.cross(&b) - m;
        p + (u * s + u.cross(&b) - b * c) * S::TWO
    }
}

/// The sandwich `M X M̃` on planes, lines, points and general bivectors.
macro_rules! sandwich {
    ($($x:ident),*) => {$(
        impl<S: Scalar> Mul<$x<S>> for Se3<S> {
            type Output = $x<S>;

            #[inline(always)]
            fn mul(self, x: $x<S>) -> $x<S> {
                self.0 * x
            }
        }
    )*};
}

sandwich!(Point, Plane, Line, Bivector);

/// The rigid motion as a similarity with unit scale.
impl<S: Scalar> From<Se3<S>> for Sim3<S> {
    #[inline]
    fn from(g: Se3<S>) -> Self {
        Sim3::new(g.rotation(), g.translation(), S::ONE)
    }
}

/// Homogeneous matrix `[[A, t], [0, 1]]` of the affine map `p ↦ A p + t`.
#[inline]
pub(crate) fn homogeneous<S: Scalar>(a: Mat3<S>, t: Vec3<S>) -> Matrix<S, 4, 4> {
    let mut m = Matrix::identity();
    m.set_block(0, 0, &a);
    m.set_block(0, 3, &t.to_column());
    m
}

/// Barfoot's `Q(v, ω)` with `V = [v]×`, `W = [ω]×`:
///
/// `Q = ½V + c₂ (WV + VW + WVW) + c₃ (W²V + VW² − 3WVW) + c₄ (WVW² + W²VW)`.
#[inline]
pub(crate) fn coupling<S: Scalar>(omega: Vec3<S>) -> impl Fn(Vec3<S>) -> Mat3<S> {
    let (c2, c3, c4) = se3_q(omega.norm());
    let w = omega.skew();
    // Both columns of SE₂(3) share the angular coefficients.
    move |v| {
        let v = v.skew();
        let (wv, vw) = (w * v, v * w);
        let wvw = wv * w;
        let (wwv, vww) = (w * wv, vw * w);
        v * S::HALF
            + (wv + vw + wvw) * c2
            + (wwv + vww - wvw * S::lit(3.0)) * c3
            + (wvw * w + w * wvw) * c4
    }
}

/// `[[diagonal, corner], [0, diagonal]]`.
#[inline(always)]
fn block_upper_triangular<S: Scalar>(diagonal: &Mat3<S>, corner: &Mat3<S>) -> Matrix<S, 6, 6> {
    let mut m = Matrix::zeros();
    m.set_block(0, 0, diagonal);
    m.set_block(0, 3, corner);
    m.set_block(3, 3, diagonal);
    m
}

/// `ξ ↦ (v, ω)`.
#[inline(always)]
const fn split<S: Scalar>(xi: Vector<S, 6>) -> (Vec3<S>, Vec3<S>) {
    (xi.segment(0), xi.segment(3))
}
