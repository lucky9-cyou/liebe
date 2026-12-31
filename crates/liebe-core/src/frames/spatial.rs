//! A spatial velocity and the load dual to it.

use core::fmt;
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use super::{Frame, In, Transform};
use crate::{Matrix, Scalar, Se3, Vec3, Vector};

/// A spatial velocity `[v; ω]` expressed in frame `F`.
///
/// ```compile_fail
/// use liebe_core::frames::{Twist, Wrench, frames};
/// frames!(Tool);
/// let force = Wrench::<Tool>::ZERO;
/// let velocity: Twist<Tool> = force;
/// ```
#[must_use]
#[repr(transparent)]
pub struct Twist<F: Frame, S: Scalar = f64>(In<F, Vector<S, 6>>);

/// A spatial load `[f; τ]` expressed in frame `F`, dual to a [`Twist`].
#[must_use]
#[repr(transparent)]
pub struct Wrench<F: Frame, S: Scalar = f64>(In<F, Vector<S, 6>>);

// Both spaces are linear. Manual impls keep frame markers free of trait bounds.
macro_rules! spatial_vector {
    ($ty:ident) => {
        impl<F: Frame, S: Scalar> $ty<F, S> {
            /// The zero six-vector.
            pub const ZERO: Self = Self::new(Vector::zeros());

            /// Tags six coordinates in the order specified on the type.
            #[inline(always)]
            pub const fn new(coordinates: Vector<S, 6>) -> Self {
                Self(In::new(coordinates))
            }

            /// The six coordinates in frame `F`.
            #[inline(always)]
            pub const fn get(&self) -> &Vector<S, 6> {
                self.0.get()
            }

            /// Drops the frame and spatial type.
            #[inline(always)]
            pub const fn into_inner(self) -> Vector<S, 6> {
                *self.get()
            }
        }

        impl<F: Frame, S: Scalar> Clone for $ty<F, S> {
            #[inline(always)]
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<F: Frame, S: Scalar> Copy for $ty<F, S> {}

        impl<F: Frame, S: Scalar> PartialEq for $ty<F, S> {
            #[inline(always)]
            fn eq(&self, rhs: &Self) -> bool {
                self.0 == rhs.0
            }
        }

        impl<F: Frame, S: Scalar> fmt::Debug for $ty<F, S> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($ty)).field(&self.0).finish()
            }
        }

        impl<F: Frame, S: Scalar> Add for $ty<F, S> {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self(self.0 + rhs.0)
            }
        }

        impl<F: Frame, S: Scalar> Sub for $ty<F, S> {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 - rhs.0)
            }
        }

        impl<F: Frame, S: Scalar> AddAssign for $ty<F, S> {
            #[inline(always)]
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }

        impl<F: Frame, S: Scalar> SubAssign for $ty<F, S> {
            #[inline(always)]
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }

        impl<F: Frame, S: Scalar> Neg for $ty<F, S> {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }

        impl<F: Frame, S: Scalar> Mul<S> for $ty<F, S> {
            type Output = Self;
            #[inline(always)]
            fn mul(self, scale: S) -> Self {
                Self::new(self.into_inner() * scale)
            }
        }
    };
}

spatial_vector!(Twist);
spatial_vector!(Wrench);

impl<F: Frame, S: Scalar> Twist<F, S> {
    /// `[v; ω]` from linear and angular velocity.
    #[inline(always)]
    pub const fn from_velocity(linear: Vec3<S>, angular: Vec3<S>) -> Self {
        Self::new(Vector::concat(linear, angular))
    }

    /// Linear velocity `v`.
    #[inline(always)]
    pub const fn linear(&self) -> Vec3<S> {
        self.get().segment(0)
    }

    /// Angular velocity `ω`.
    #[inline(always)]
    pub const fn angular(&self) -> Vec3<S> {
        self.get().segment(3)
    }
}

impl<F: Frame, S: Scalar> Wrench<F, S> {
    /// `[f; τ]` from force and torque.
    #[inline(always)]
    pub const fn from_load(force: Vec3<S>, torque: Vec3<S>) -> Self {
        Self::new(Vector::concat(force, torque))
    }

    /// Force `f`.
    #[inline(always)]
    pub const fn force(&self) -> Vec3<S> {
        self.get().segment(0)
    }

    /// Torque `τ` about the frame origin.
    #[inline(always)]
    pub const fn torque(&self) -> Vec3<S> {
        self.get().segment(3)
    }
}

/// `P = v · f + ω · τ` is independent of the frame used for both arguments.
///
/// ```
/// use liebe_core::frames::{Twist, Wrench, Transform, frames, power};
/// use liebe_core::{LieGroup, Se3, Vec3, Vector};
/// frames!(Base, Tool);
/// let v = Twist::<Tool>::from_velocity(Vec3::unit(0), Vec3::unit(1));
/// let f = Wrench::<Tool>::from_load(Vec3::unit(0) * 2.0, Vec3::unit(1) * 3.0);
/// let base_from_tool = Transform::<Base, Tool>::new(Se3::exp(Vector([1., 2., 3., 0., 0., 0.])));
/// assert_eq!(power(v, f), 5.0);
/// assert_eq!(power(base_from_tool * v, base_from_tool * f), 5.0);
/// ```
///
/// ```compile_fail
/// use liebe_core::frames::{Twist, Wrench, frames, power};
/// frames!(Base, Tool);
/// let p = power(Twist::<Base>::ZERO, Wrench::<Tool>::ZERO);
/// ```
#[inline(always)]
pub fn power<F: Frame, S: Scalar>(twist: Twist<F, S>, wrench: Wrench<F, S>) -> S {
    twist.get().dot(wrench.get())
}

/// `Ad_T [v; ω] = [Rv + t × Rω; Rω]`.
impl<Dst: Frame, Src: Frame, S: Scalar> Mul<Twist<Src, S>> for Transform<Dst, Src, Se3<S>> {
    type Output = Twist<Dst, S>;

    #[inline]
    fn mul(self, twist: Twist<Src, S>) -> Self::Output {
        let pose = self.into_inner();
        let (r, t) = (pose.rotation().to_matrix(), pose.translation());
        let omega = r * twist.angular();
        Twist::new(Vector::concat(r * twist.linear() + t.cross(&omega), omega))
    }
}

/// `Ad_T⁻ᵀ [f; τ] = [Rf; Rτ + t × Rf]`.
impl<Dst: Frame, Src: Frame, S: Scalar> Mul<Wrench<Src, S>> for Transform<Dst, Src, Se3<S>> {
    type Output = Wrench<Dst, S>;

    #[inline]
    fn mul(self, wrench: Wrench<Src, S>) -> Self::Output {
        let pose = self.into_inner();
        let (r, t) = (pose.rotation().to_matrix(), pose.translation());
        let f = r * wrench.force();
        Wrench::from_load(f, r * wrench.torque() + t.cross(&f))
    }
}

impl<F: Frame, S: Scalar, const R: usize, const C: usize> In<F, Matrix<S, R, C>> {
    /// `Jᵀ` with the frame of the spatial coordinates preserved.
    #[inline]
    pub fn transpose(&self) -> In<F, Matrix<S, C, R>> {
        In::new(self.get().transpose())
    }
}

/// `V = J q̇` is the end-effector twist in the Jacobian's frame.
impl<F: Frame, S: Scalar, const N: usize> Mul<Vector<S, N>> for In<F, Matrix<S, 6, N>> {
    type Output = Twist<F, S>;

    #[inline]
    fn mul(self, rates: Vector<S, N>) -> Self::Output {
        Twist::new(self.into_inner() * rates)
    }
}

/// `τ = Jᵀ F` gives the joint torques due to an end-effector wrench.
///
/// ```compile_fail
/// use liebe_core::frames::{In, Twist, frames};
/// use liebe_core::Matrix;
/// frames!(Tool);
/// let j = In::<Tool, Matrix<f64, 6, 7>>::new(Matrix::zeros());
/// let torque = j.transpose() * Twist::<Tool>::ZERO;
/// ```
impl<F: Frame, S: Scalar, const N: usize> Mul<Wrench<F, S>> for In<F, Matrix<S, N, 6>> {
    type Output = Vector<S, N>;

    #[inline]
    fn mul(self, wrench: Wrench<F, S>) -> Self::Output {
        self.into_inner() * wrench.into_inner()
    }
}
