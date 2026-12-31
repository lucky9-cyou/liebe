//! What a group must provide for its splines to be fitted.

use liebe::spline::{Linearization, MotionLinearization, Segment};
use liebe_core::{LieAlgebra, LieGroup, LieJacobian, Matrix, Scalar, Se3, Sim3, So3, Vector};

use crate::manifold::Manifold;

/// A Lie group whose cumulative splines can be fitted: the pose and motion of a
/// [`Segment`] together with their control-point Jacobians, and `J_r⁻¹` for the
/// right-invariant pose residual.
///
/// `So3` and `Se3` use the closed forms of `liebe::spline`. `Sim3` has no
/// closed-form Jacobians yet (deferred in M1), so it differentiates by central
/// differences on the group; once `LieJacobian<7>` lands it moves to the
/// analytic list below.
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

macro_rules! analytic {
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

macro_rules! numeric {
    ($($group:ident: $dof:literal),*) => {$(
        impl<S: Scalar> SplineGroup<$dof> for $group<S> {
            fn right_jacobian_inv(xi: Vector<S, $dof>) -> Matrix<S, $dof, $dof> {
                let base = <Self as LieGroup<$dof>>::exp(xi);
                central_difference(|delta| LieGroup::boxplus(&base, delta).log())
            }

            fn linearize(points: [Self; 4], u: S) -> Linearization<Self, $dof> {
                let pose = Segment::from_points(points).evaluate(u);
                let jacobians = core::array::from_fn(|k| {
                    central_difference(|delta| {
                        LieGroup::boxminus(&Segment::from_points(moved(points, k, delta)).evaluate(u), &pose)
                    })
                });
                Linearization { pose, first: 0, jacobians }
            }

            fn linearize_motion(points: [Self; 4], u: S, step: S) -> MotionLinearization<Self, $dof> {
                let sample = Segment::from_points(points).sample(u, step);
                let at = |k, delta| Segment::from_points(moved(points, k, delta)).sample(u, step);
                MotionLinearization {
                    sample,
                    first: 0,
                    velocity: core::array::from_fn(|k| central_difference(|d| at(k, d).velocity)),
                    acceleration: core::array::from_fn(|k| {
                        central_difference(|d| at(k, d).acceleration)
                    }),
                }
            }
        }
    )*};
}

analytic!(So3: 3, Se3: 6);
numeric!(Sim3: 7);

/// `points` with point `k` moved to `Tₖ·exp(δ)`.
#[inline]
fn moved<G: LieGroup<DOF>, const DOF: usize>(
    mut points: [G; 4],
    k: usize,
    delta: Vector<G::Scalar, DOF>,
) -> [G; 4] {
    points[k] = LieGroup::boxplus(&points[k], delta);
    points
}

/// `∂f/∂δ` at `δ = 0` by central differences with the step `∛ε` that balances
/// truncation against rounding.
fn central_difference<S: Scalar, const R: usize, const C: usize>(
    f: impl Fn(Vector<S, C>) -> Vector<S, R>,
) -> Matrix<S, R, C> {
    let h = S::lit(S::EPSILON.to_f64().cbrt());
    let columns: [Vector<S, R>; C] = core::array::from_fn(|c| {
        let step = Vector::unit(c) * h;
        (f(step) - f(-step)) * (S::HALF / h)
    });
    Matrix::from_fn(|r, c| columns[c][r])
}
