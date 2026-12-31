//! Coordinate frames on the control points of a cumulative spline.

use core::fmt::Debug;

use liebe_core::frames::{Frame, In, Transform};
use liebe_core::{LieGroup, Manifold, Scalar, Se3, So3, Tangent, Vec3, Vector};

/// A spline pose, either a group element `G` or a `Transform<Dst, Src, G>`.
///
/// Two poses with different source and destination frames cannot be multiplied
/// directly. The spline only composes a pose with increments on its right,
/// so both the increments and the time derivatives live in the source frame.
pub trait ControlPoint<G: LieGroup<DOF>, const DOF: usize>:
    Manifold<Scalar = G::Scalar, Tangent: Tangent<Coordinates = Vector<G::Scalar, DOF>> + Debug>
{
    /// The group element representing this pose.
    fn group(self) -> G;

    /// A pose with the same coordinate frames as the control points.
    fn from_group(group: G) -> Self;

    /// A tangent vector in the source frame.
    fn body(vector: Vector<G::Scalar, DOF>) -> Self::Tangent;
}

impl<G: LieGroup<DOF>, const DOF: usize> ControlPoint<G, DOF> for G {
    #[inline(always)]
    fn group(self) -> Self {
        self
    }

    #[inline(always)]
    fn from_group(group: Self) -> Self {
        group
    }

    #[inline(always)]
    fn body(vector: Vector<G::Scalar, DOF>) -> Self::Tangent {
        vector
    }
}

impl<Dst: Frame, Src: Frame, G: LieGroup<DOF>, const DOF: usize> ControlPoint<G, DOF>
    for Transform<Dst, Src, G>
{
    #[inline(always)]
    fn group(self) -> G {
        self.into_inner()
    }

    #[inline(always)]
    fn from_group(group: G) -> Self {
        Self::new(group)
    }

    #[inline(always)]
    fn body(vector: Vector<G::Scalar, DOF>) -> Self::Tangent {
        In::new(vector)
    }
}

/// The attitude, position and pose of a split spline share the same frames.
///
/// For `Transform<World, Body, So3<S>>`, the position belongs to `World`,
/// while angular velocity and acceleration belong to `Body`.
pub trait SplitAttitude<S: Scalar>: ControlPoint<So3<S>, 3> {
    /// Rigid motion with the same source and destination as the attitude.
    type Pose: SplitControlPoint<S, Attitude = Self> + Debug;

    /// Position, velocity or acceleration in the destination frame.
    type Position: Tangent<Scalar = S, Coordinates = Vec3<S>> + Debug;
}

/// A rigid pose measured by the split fitter and returned by a split spline.
pub trait SplitControlPoint<S: Scalar>: ControlPoint<Se3<S>, 6> {
    /// The rotation from the body to the world.
    type Attitude: SplitAttitude<S, Pose = Self>;
}

impl<S: Scalar> SplitAttitude<S> for So3<S> {
    type Pose = Se3<S>;
    type Position = Vec3<S>;
}

impl<S: Scalar> SplitControlPoint<S> for Se3<S> {
    type Attitude = So3<S>;
}

impl<Dst: Frame, Src: Frame, S: Scalar> SplitAttitude<S> for Transform<Dst, Src, So3<S>> {
    type Pose = Transform<Dst, Src, Se3<S>>;
    type Position = In<Dst, Vec3<S>>;
}

impl<Dst: Frame, Src: Frame, S: Scalar> SplitControlPoint<S> for Transform<Dst, Src, Se3<S>> {
    type Attitude = Transform<Dst, Src, So3<S>>;
}
