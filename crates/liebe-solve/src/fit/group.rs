//! What a group must provide for its splines to be fitted.

use liebe::spline::{Linearization, MotionLinearization, Segment};
use liebe::{LieAlgebra, LieJacobian, Matrix, Scalar, Se3, Sim3, So3, Vector};

/// A Lie group whose cumulative splines can be fitted: the pose and motion of a
/// [`Segment`] together with their control-point Jacobians, and `J_r⁻¹` for the
/// right ⊟ pose residual `log(T*⁻¹ T)`, the body-frame error.
///
/// Every group uses the analytic Jacobians of `liebe::spline` and its own
/// `LieJacobian`; there is no numeric-difference path, which would break wherever a
/// perturbation carries an increment across the `log` branch cut at `θ = π`.
pub trait SplineGroup<const DOF: usize>: LieAlgebra<DOF> {
    /// `J_r⁻¹(ξ)`.
    fn right_jacobian_inv(xi: Vector<Self::Scalar, DOF>) -> Matrix<Self::Scalar, DOF, DOF>;

    /// `T(u)` of the segment through `points` and its control-point Jacobians.
    fn linearize(points: [Self; 4], u: Self::Scalar) -> Linearization<Self, DOF>;

    /// Body velocity and acceleration with their control-point Jacobians.
    fn linearize_motion(
        points: [Self; 4],
        u: Self::Scalar,
        step: Self::Scalar,
    ) -> MotionLinearization<Self, DOF>;
}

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
