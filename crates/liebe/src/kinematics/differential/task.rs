//! Differential tasks and their fixed-size linearizations.

use liebe_core::{LieGroup, LieJacobian, Matrix, Scalar, Se3, So3, Vector};

use super::DifferentialIk;
use crate::kinematics::Kinematics;

/// A residual `r(q) ∈ ℝᴰ` and its derivative `J(q)` with respect to the joint vector.
///
/// The correction is `e = −r`, so the commanded velocity should satisfy `J q̇ = −k r`.
/// The controller shares one forward sweep between all tasks. A custom task can also
/// use `q` directly, for example to couple joints on two arms.
pub trait Task<S: Scalar, const N: usize, const D: usize> {
    /// `(r, J)` such that `r(q + δ) ≈ r(q) + J δ`.
    fn linearize(
        &self,
        q: &Vector<S, N>,
        tip: &Kinematics<S, N>,
    ) -> (Vector<S, D>, Matrix<S, D, N>);
}

/// `r = log(T*⁻¹ T)`, `J = Jᵣ⁻¹(r) J_b`.
impl<S: Scalar, const N: usize> Task<S, N, 6> for Se3<S> {
    #[inline]
    fn linearize(
        &self,
        _: &Vector<S, N>,
        tip: &Kinematics<S, N>,
    ) -> (Vector<S, 6>, Matrix<S, 6, N>) {
        let r = (self.inverse() * tip.pose).log();
        (r, Se3::right_jacobian_inv(r) * tip.body_jacobian)
    }
}

/// `r = log(R*⁻¹ R)`, `J = Jᵣ⁻¹(r) J_b,ω`.
impl<S: Scalar, const N: usize> Task<S, N, 3> for So3<S> {
    #[inline]
    fn linearize(
        &self,
        _: &Vector<S, N>,
        tip: &Kinematics<S, N>,
    ) -> (Vector<S, 3>, Matrix<S, 3, N>) {
        let r = (self.inverse() * tip.pose.rotation()).log();
        (r, So3::right_jacobian_inv(r) * tip.body_jacobian.block::<3, N>(3, 0))
    }
}

/// A preferred joint posture `q*` with `r = q − q*`, `J = I`.
impl<S: Scalar, const N: usize> Task<S, N, N> for Vector<S, N> {
    #[inline]
    fn linearize(&self, q: &Vector<S, N>, _: &Kinematics<S, N>) -> (Vector<S, N>, Matrix<S, N, N>) {
        (*q - *self, Matrix::identity())
    }
}

/// A single task evaluated at the current configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Linearization<S, const N: usize, const D: usize> {
    residual: Vector<S, D>,
    jacobian: Matrix<S, D, N>,
}

impl<S: Scalar, const N: usize, const D: usize> Linearization<S, N, D> {
    /// A precomputed `r` and `J = ∂r/∂q`, for example from two independent chains.
    pub const fn new(residual: Vector<S, D>, jacobian: Matrix<S, D, N>) -> Self {
        Self { residual, jacobian }
    }

    /// The current task residual `r(q)`.
    pub const fn residual(&self) -> Vector<S, D> {
        self.residual
    }

    /// The task Jacobian `∂r/∂q`.
    pub const fn jacobian(&self) -> &Matrix<S, D, N> {
        &self.jacobian
    }

    /// `w ‖J q̇ + k r‖²`, initially with unit weight and unit gain.
    pub const fn objective(&self) -> Objective<'_, S, N> {
        Objective {
            residual: &self.residual.0,
            jacobian: &self.jacobian.0,
            weight: S::ONE,
            gain: S::ONE,
        }
    }
}

/// A borrowed cost term, allowing tasks of different dimensions in one slice.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Objective<'a, S, const N: usize> {
    pub(super) residual: &'a [S],
    pub(super) jacobian: &'a [[S; N]],
    pub(super) weight: S,
    pub(super) gain: S,
}

impl<S: Scalar, const N: usize> Objective<'_, S, N> {
    /// The nonnegative multiplier `w` of the squared norm. Zero disables the task.
    pub const fn weight(self, weight: S) -> Self {
        Self { weight, ..self }
    }

    /// The nonnegative feedback gain `k` in inverse seconds.
    pub const fn gain(self, gain: S) -> Self {
        Self { gain, ..self }
    }
}

impl<S: Scalar, const N: usize> DifferentialIk<'_, S, N> {
    /// Evaluate a pose (`Se3`), orientation (`So3`), posture (`Vector`) or user-defined task.
    #[inline]
    pub fn linearize<const D: usize>(&self, task: &impl Task<S, N, D>) -> Linearization<S, N, D> {
        let (r, j) = task.linearize(&self.q, &self.tip);
        Linearization::new(r, j)
    }

    /// Lift a body-frame [geometric residual](crate::kinematics::task) to joint coordinates
    /// with `J = (∂r/∂ξ) J_b`. All geometric tasks reuse the same pose and body Jacobian.
    #[inline]
    pub fn at_tip<const D: usize>(
        &self,
        task: impl FnOnce(&Se3<S>) -> (Vector<S, D>, Matrix<S, D, 6>),
    ) -> Linearization<S, N, D> {
        let (r, j) = task(&self.tip.pose);
        Linearization::new(r, j * self.tip.body_jacobian)
    }
}
