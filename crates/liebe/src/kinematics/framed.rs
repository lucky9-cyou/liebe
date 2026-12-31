//! Serial chains with a fixed base frame and a moving tip frame.

use core::marker::PhantomData;

use liebe_core::frames::{Frame, In, Transform};
use liebe_core::{Matrix, Scalar, Se3, Vector};

use super::{Chain, IkOptions, IkReport, Kinematics, Screw};

/// A [`Chain`] with screws in `Base` and an end effector in `Tip`.
///
/// The pose maps tip coordinates into the base. A body Jacobian takes joint
/// rates to a tip-frame twist, so it pairs with a tip-frame wrench.
///
/// ```
/// use liebe::frames::{In, Transform, Wrench, frames, power};
/// use liebe::kinematics::{FramedChain, IkOptions, Screw};
/// use liebe::{Se3, Vec3, Vector};
///
/// frames!(Base, Tool);
/// let z = Vec3::new(0.0, 0.0, 1.0);
/// let lift = FramedChain::new(
///     [In::<Base, _>::new(Screw::prismatic(z))],
///     Transform::<Base, Tool>::new(Se3::IDENTITY),
/// );
/// let target = lift.forward(&Vector([0.2]));
/// let mut q = Vector([0.0]);
/// assert!(lift.solve_ik(&target, &mut q, &IkOptions::default()).converged());
/// let j = lift.body_jacobian(&q);
/// let load = Wrench::<Tool>::new(Vector([0.0, 0.0, 10.0, 0.0, 0.0, 0.0]));
/// let rate = Vector([0.3]);
/// assert_eq!(power(j * rate, load), rate.dot(&(j.transpose() * load)));
/// ```
///
/// Swapping the base and tool is a type error.
///
/// ```compile_fail
/// use liebe::frames::{Transform, frames};
/// use liebe::kinematics::{Chain, IkOptions, Screw};
/// use liebe::{Se3, Vec3, Vector};
/// frames!(Base, Tool);
/// let lift = Chain::new([Screw::prismatic(Vec3::unit(2))], Se3::<f64>::IDENTITY)
///     .in_frames::<Base, Tool>();
/// let reversed = Transform::<Tool, Base>::new(Se3::IDENTITY);
/// let _ = lift.solve_ik(&reversed, &mut Vector([0.0]), &IkOptions::default());
/// ```
#[must_use]
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramedChain<Base: Frame, Tip: Frame, S: Scalar, const N: usize> {
    chain: Chain<S, N>,
    frames: PhantomData<fn() -> (Base, Tip)>,
}

/// A pose and both Jacobians of a [`FramedChain`] from a single sweep.
#[must_use]
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramedKinematics<Base: Frame, Tip: Frame, S: Scalar, const N: usize> {
    motion: Kinematics<S, N>,
    frames: PhantomData<fn() -> (Base, Tip)>,
}

impl<S: Scalar, const N: usize> Chain<S, N> {
    /// Tags the space frame as `Base` and the end-effector frame as `Tip`.
    #[inline]
    pub const fn in_frames<Base: Frame, Tip: Frame>(self) -> FramedChain<Base, Tip, S, N> {
        FramedChain { chain: self, frames: PhantomData }
    }
}

impl<Base: Frame, Tip: Frame, S: Scalar, const N: usize> FramedChain<Base, Tip, S, N> {
    /// A chain with space-frame joint screws and the pose of the tip at `q = 0`.
    #[inline]
    pub fn new(
        screws: [In<Base, Screw<S>>; N],
        base_from_tip: Transform<Base, Tip, Se3<S>>,
    ) -> Self {
        Chain::new(screws.map(In::into_inner), base_from_tip.into_inner()).in_frames()
    }

    /// The same chain with joint limits `lower ≤ q ≤ upper`.
    ///
    /// # Panics
    /// If any joint's bounds admit no finite coordinate (see [`Chain::with_limits`]).
    #[inline]
    pub fn with_limits(self, lower: Vector<S, N>, upper: Vector<S, N>) -> Self {
        self.chain.with_limits(lower, upper).in_frames()
    }

    /// The underlying joint model for algorithms independent of the frame tags.
    #[inline]
    pub const fn chain(&self) -> &Chain<S, N> {
        &self.chain
    }

    /// The pose `base_from_tip(q)`.
    #[inline]
    pub fn forward(&self, q: &Vector<S, N>) -> Transform<Base, Tip, Se3<S>> {
        Transform::new(self.chain.forward(q))
    }

    /// The pose and both Jacobians at `q` in their respective frames.
    #[inline]
    pub fn kinematics(&self, q: &Vector<S, N>) -> FramedKinematics<Base, Tip, S, N> {
        FramedKinematics { motion: self.chain.kinematics(q), frames: PhantomData }
    }

    /// The body Jacobian `J_b` in `Tip`.
    #[inline]
    pub fn body_jacobian(&self, q: &Vector<S, N>) -> In<Tip, Matrix<S, 6, N>> {
        self.kinematics(q).body_jacobian()
    }

    /// The space Jacobian `J_s` in `Base`.
    #[inline]
    pub fn space_jacobian(&self, q: &Vector<S, N>) -> In<Base, Matrix<S, 6, N>> {
        self.kinematics(q).space_jacobian()
    }

    /// Damped least squares for `base_from_tip(q) = target`.
    #[inline]
    pub fn solve_ik(
        &self,
        target: &Transform<Base, Tip, Se3<S>>,
        q: &mut Vector<S, N>,
        options: &IkOptions<S>,
    ) -> IkReport<S> {
        self.chain.solve_ik(target.get(), q, options)
    }

    /// [`Self::solve_ik`] with a secondary velocity in the task's null space.
    #[inline]
    pub fn solve_ik_with(
        &self,
        target: &Transform<Base, Tip, Se3<S>>,
        q: &mut Vector<S, N>,
        options: &IkOptions<S>,
        secondary: impl FnMut(&Vector<S, N>) -> Vector<S, N>,
    ) -> IkReport<S> {
        self.chain.solve_ik_with(target.get(), q, options, secondary)
    }
}

impl<Base: Frame, Tip: Frame, S: Scalar, const N: usize> FramedKinematics<Base, Tip, S, N> {
    /// The pose of `Tip` in `Base`.
    #[inline]
    pub const fn pose(&self) -> Transform<Base, Tip, Se3<S>> {
        Transform::new(self.motion.pose())
    }

    /// `T⁻¹ Ṫ = J_b q̇` in `Tip`.
    #[inline]
    pub const fn body_jacobian(&self) -> In<Tip, Matrix<S, 6, N>> {
        In::new(self.motion.body_jacobian())
    }

    /// `Ṫ T⁻¹ = J_s q̇` in `Base`.
    #[inline]
    pub const fn space_jacobian(&self) -> In<Base, Matrix<S, 6, N>> {
        In::new(self.motion.space_jacobian())
    }
}
