//! What a group must provide for its splines to be fitted.

use liebe::spline::{Linearization, MotionLinearization, Segment};
use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Matrix, Scalar, Se3, Sim3, So3, Vector};

use crate::manifold::Manifold;

/// A Lie group whose cumulative splines can be fitted: the pose and motion of a
/// [`Segment`] together with their control-point Jacobians, and `J_r⁻¹` for the
/// right-invariant pose residual.
///
/// Every group uses the analytic Jacobians of `liebe::spline` and its own
/// `LieJacobian`; there is no numeric-difference path, which would break wherever a
/// perturbation carries an increment across the `log` branch cut at `θ = π`.
pub trait SplineGroup<const DOF: usize>:
    LieAlgebra<DOF> + Manifold<Scalar = Real<Self, DOF>, Tangent = Vector<Real<Self, DOF>, DOF>>
{
    /// `J_r⁻¹(ξ)`.
    fn right_jacobian_inv(xi: Vector<Real<Self, DOF>, DOF>) -> Jacobian<Self, DOF>;

    /// `T(u)` of the segment through `points` and its control-point Jacobians.
    fn linearize(points: [Self; 4], u: Real<Self, DOF>) -> Linearization<Self, DOF>;

    /// Body velocity and acceleration with their control-point Jacobians.
    fn linearize_motion(
        points: [Self; 4],
        u: Real<Self, DOF>,
        step: Real<Self, DOF>,
    ) -> MotionLinearization<Self, DOF>;
}

/// The scalar of `G`. Spline groups are both Lie groups and manifolds, which
/// each name their scalar, so `G::Scalar` alone is ambiguous.
pub type Real<G, const DOF: usize> = <G as LieGroup<DOF>>::Scalar;

/// A `DOF × DOF` Jacobian block.
pub type Jacobian<G, const DOF: usize> = Matrix<Real<G, DOF>, DOF, DOF>;

macro_rules! spline_groups {
    ($($group:ident: $dof:literal),*) => {$(
        impl<S: Scalar> SplineGroup<$dof> for $group<S> {
            #[inline]
            fn right_jacobian_inv(xi: Vector<S, $dof>) -> Matrix<S, $dof, $dof> {
                <Self as LieJacobian<$dof>>::right_jacobian_inv(xi)
            }

            #[inline]
            fn linearize(points: [Self; 4], u: S) -> Linearization<Self, $dof> {
                Segment::from_points(points).linearize(u)
            }

            #[inline]
            fn linearize_motion(points: [Self; 4], u: S, step: S) -> MotionLinearization<Self, $dof> {
                Segment::from_points(points).linearize_motion(u, step)
            }
        }
    )*};
}

spline_groups!(So3: 3, Se3: 6, Sim3: 7);
