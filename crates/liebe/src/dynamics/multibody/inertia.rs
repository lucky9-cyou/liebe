//! Spatial inertia of a rigid link, in the compact ten-parameter form.

use core::ops::{Add, AddAssign, Mul};

use crate::frames::{Frame, Twist, Wrench, power};
use crate::{Mat3, Matrix, Scalar, Se3, Vec3};

/// The spatial inertia `G` of a rigid body, expressed in some frame `{b}`.
///
/// Stored as its ten parameters: the mass `m`, the first moment `h = m c` of the centre of
/// mass `c`, and the rotational inertia `I_o` about the frame origin. On a twist `[v; ω]` it
/// gives the momentum wrench `[f; τ]`:
///
/// ```text
/// G = [[ m I,  −[h]× ],      f = m v + ω × h
///      [ [h]×,  I_o  ]],     τ = I_o ω + h × v
/// ```
///
/// with `I_o = I_c − m [c]×²` for the inertia `I_c` about the centre of mass. Sums of
/// inertias expressed in the same frame are the inertia of the combined body, so
/// [`ZERO`](Self::ZERO) is the empty body.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialInertia<S: Scalar> {
    mass: S,
    first_moment: Vec3<S>,
    rotational: Mat3<S>,
}

impl<S: Scalar> SpatialInertia<S> {
    /// The empty body: zero mass and inertia.
    pub const ZERO: Self =
        Self { mass: S::ZERO, first_moment: Vec3::zeros(), rotational: Matrix([[S::ZERO; 3]; 3]) };

    /// A body of mass `m` with centre of mass `c` and rotational inertia `I_c` about `c`, all
    /// in the frame `{b}`.
    ///
    /// # Panics
    ///
    /// Debug builds check that `m ≥ 0` and `I_c` is symmetric. Release builds skip
    /// these checks. Use [`try_new`](Self::try_new) for untrusted input.
    pub fn new(mass: S, center_of_mass: Vec3<S>, inertia_about_com: Mat3<S>) -> Self {
        debug_assert!(mass >= S::ZERO, "mass must be non-negative");
        debug_assert!(is_symmetric(&inertia_about_com), "rotational inertia must be symmetric");
        let c = center_of_mass.skew();
        Self {
            mass,
            first_moment: center_of_mass * mass,
            rotational: inertia_about_com - (c * c) * mass,
        }
    }

    /// [`new`](Self::new) for untrusted input. Requires finite inputs, positive mass
    /// and a symmetric inertia about the centre of mass.
    ///
    /// The largest entry of `I_c − I_cᵀ` in absolute value may be at most `64ε` times
    /// that of `I_c`. The original entries are retained.
    pub fn try_new(mass: S, center_of_mass: Vec3<S>, inertia_about_com: Mat3<S>) -> Option<Self> {
        let finite = mass.is_finite()
            && center_of_mass.is_finite()
            && inertia_about_com.iter().flatten().all(|x| x.is_finite());
        (finite && mass > S::ZERO && is_symmetric(&inertia_about_com))
            .then(|| Self::new(mass, center_of_mass, inertia_about_com))
    }

    /// A point mass `m` at `c`.
    ///
    /// # Panics
    ///
    /// Debug builds require `m ≥ 0`. Release builds skip this check.
    pub fn point(mass: S, position: Vec3<S>) -> Self {
        Self::new(mass, position, Mat3::zeros())
    }

    /// The mass `m`.
    pub const fn mass(&self) -> S {
        self.mass
    }

    /// The first moment `h = m c`.
    pub const fn first_moment(&self) -> Vec3<S> {
        self.first_moment
    }

    /// The centre of mass `c = h / m`; NaN for the empty body.
    pub fn center_of_mass(&self) -> Vec3<S> {
        self.first_moment * (S::ONE / self.mass)
    }

    /// The rotational inertia `I_o` about the frame origin.
    pub const fn inertia_about_origin(&self) -> Mat3<S> {
        self.rotational
    }

    /// The rotational inertia `I_c = I_o + m [c]×²` about the centre of mass.
    pub fn inertia_about_com(&self) -> Mat3<S> {
        let c = self.center_of_mass().skew();
        self.rotational + (c * c) * self.mass
    }

    /// The momentum `G V = [m v + ω × h; I_o ω + h × v]` of the twist `V = [v; ω]`.
    ///
    /// The inertia and twist must be expressed in the same coordinates.
    ///
    /// ```compile_fail
    /// use liebe::dynamics::multibody::{Link, SpatialInertia};
    /// use liebe::frames::Wrench;
    ///
    /// let inertia = SpatialInertia::<f64>::ZERO;
    /// let momentum = inertia.momentum(&Wrench::<Link>::ZERO);
    /// ```
    #[inline]
    pub fn momentum<F: Frame>(&self, twist: &Twist<F, S>) -> Wrench<F, S> {
        let (v, omega) = (twist.linear(), twist.angular());
        let force = v * self.mass + omega.cross(&self.first_moment);
        let torque = self.rotational * omega + self.first_moment.cross(&v);
        Wrench::from_load(force, torque)
    }

    /// The kinetic energy `½ Vᵀ G V` of the twist `V`.
    #[inline]
    pub fn kinetic_energy<F: Frame>(&self, twist: &Twist<F, S>) -> S {
        S::HALF * power(*twist, self.momentum(twist))
    }

    /// The 6×6 matrix `G` acting on twists `[v; ω]`.
    pub fn to_matrix(&self) -> Matrix<S, 6, 6> {
        let h = self.first_moment.skew();
        let mut g = Matrix::zeros();
        g.set_block(0, 0, &(Mat3::identity() * self.mass));
        g.set_block(0, 3, &-h);
        g.set_block(3, 0, &h);
        g.set_block(3, 3, &self.rotational);
        g
    }

    /// `diag(G)` drops the cross terms that can cancel when transporting inertia scales.
    pub(super) fn diagonal(self) -> Self {
        let moments = Vec3::from_fn(|i| self.rotational[i][i]);
        Self { mass: self.mass, first_moment: Vec3::zeros(), rotational: Mat3::diagonal(&moments) }
    }

    /// `Ad_{T_ba}ᵀ G Ad_{T_ba}` with `T_ab = (R, p)` already in matrix form.
    #[inline]
    pub(super) fn transported_by(&self, rotation: &Mat3<S>, translation: &Vec3<S>) -> Self {
        let rotated = *rotation * self.first_moment;
        let (p, h) = (translation.skew(), rotated.skew());
        Self {
            mass: self.mass,
            first_moment: rotated + *translation * self.mass,
            rotational: *rotation * self.rotational * rotation.transpose()
                - p * h
                - h * p
                - (p * p) * self.mass,
        }
    }
}

/// `T_ab * G_b = Ad_{T_ba}ᵀ G_b Ad_{T_ba}`, the same inertia expressed in frame `a`.
///
/// This preserves kinetic energy. The transformed parameters satisfy `m′ = m`,
/// `h′ = R h + m p`, and `I_o′ = R I_o Rᵀ − [p]×[R h]× − [R h]×[p]× − m [p]×²`.
impl<S: Scalar> Mul<SpatialInertia<S>> for Se3<S> {
    type Output = SpatialInertia<S>;

    #[inline]
    fn mul(self, inertia: SpatialInertia<S>) -> Self::Output {
        inertia.transported_by(&self.rotation().to_matrix(), &self.translation())
    }
}

impl<S: Scalar> Add for SpatialInertia<S> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            mass: self.mass + rhs.mass,
            first_moment: self.first_moment + rhs.first_moment,
            rotational: self.rotational + rhs.rotational,
        }
    }
}

impl<S: Scalar> AddAssign for SpatialInertia<S> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

/// The two triangles of `R I Rᵀ` accumulate different roundoff in the short dot products.
fn is_symmetric<S: Scalar>(m: &Mat3<S>) -> bool {
    let tolerance = S::lit(64.0) * S::EPSILON * m.max_abs();
    (*m - m.transpose()).max_abs() <= tolerance
}
