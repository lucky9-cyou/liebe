//! Spatial inertia of a rigid link, in the compact ten-parameter form.

use core::ops::{Add, AddAssign};

use crate::{Mat3, Matrix, Scalar, Se3, Vec3, Vector};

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
    /// In debug builds, if `m < 0` or `I_c` is not symmetric. Use [`try_new`](Self::try_new)
    /// for untrusted input.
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

    /// [`new`](Self::new) for untrusted input: `None` unless `m` is positive and finite and
    /// `I_c` is finite and symmetric.
    pub fn try_new(mass: S, center_of_mass: Vec3<S>, inertia_about_com: Mat3<S>) -> Option<Self> {
        let finite = mass.is_finite()
            && center_of_mass.iter().all(|x| x.is_finite())
            && inertia_about_com.iter().flatten().all(|x| x.is_finite());
        (finite && mass > S::ZERO && is_symmetric(&inertia_about_com))
            .then(|| Self::new(mass, center_of_mass, inertia_about_com))
    }

    /// A point mass `m` at `c`.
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
    #[inline]
    pub fn momentum(&self, twist: &Vector<S, 6>) -> Vector<S, 6> {
        let (v, omega) = split(twist);
        let force = v * self.mass + omega.cross(&self.first_moment);
        let torque = self.rotational * omega + self.first_moment.cross(&v);
        join(force, torque)
    }

    /// The kinetic energy `½ Vᵀ G V` of the twist `V`.
    #[inline]
    pub fn kinetic_energy(&self, twist: &Vector<S, 6>) -> S {
        S::HALF * twist.dot(&self.momentum(twist))
    }

    /// The 6×6 matrix `G` acting on twists `[v; ω]`.
    pub fn matrix(&self) -> Matrix<S, 6, 6> {
        let h = self.first_moment.skew();
        let mut g = Matrix::zeros();
        g.set_block(0, 0, &(Mat3::identity() * self.mass));
        g.set_block(0, 3, &-h);
        g.set_block(3, 0, &h);
        g.set_block(3, 3, &self.rotational);
        g
    }

    /// The same inertia expressed in `{a}`, where `pose = T_ab` places this frame `{b}`.
    ///
    /// Equals `Ad_{T_ba}ᵀ G Ad_{T_ba}`, so kinetic energy is unchanged:
    /// `m' = m`, `h' = R h + m p`, `I_o' = R I_o Rᵀ − [p]×[R h]× − [R h]×[p]× − m [p]×²`.
    pub fn transported(&self, pose: &Se3<S>) -> Self {
        self.transported_by(&pose.rotation().to_matrix(), &pose.translation())
    }

    /// [`transported`](Self::transported) by `T_ab = (R, p)` given as a rotation matrix.
    #[inline]
    pub(crate) fn transported_by(&self, rotation: &Mat3<S>, translation: &Vec3<S>) -> Self {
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

fn is_symmetric<S: Scalar>(m: &Mat3<S>) -> bool {
    (*m - m.transpose()).max_abs() <= S::lit(64.0) * S::EPSILON * m.max_abs()
}

/// `[v; ω]` (or `[f; τ]`) into its linear and angular parts.
#[inline(always)]
pub(crate) fn split<S: Scalar>(x: &Vector<S, 6>) -> (Vec3<S>, Vec3<S>) {
    (x.segment(0), x.segment(3))
}

/// The six-vector `[a; b]`.
#[inline(always)]
pub(crate) const fn join<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> Vector<S, 6> {
    let ([a0, a1, a2], [b0, b1, b2]) = (a.0, b.0);
    Vector([a0, a1, a2, b0, b1, b2])
}
