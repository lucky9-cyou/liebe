//! Serial chains in the space-frame product of exponentials (design §6.2).

use liebe_core::{LieGroup, Matrix, Scalar, Se3, Vector};

use crate::kinematics::dense::determinant;
use crate::kinematics::screw::{Screw, transport};
use crate::kinematics::tree::{JointId, Tree};

/// A serial chain `T(q) = exp(S₁q₁) ⋯ exp(S_N q_N) M` with space-frame screws and home pose `M`.
///
/// The joint count is a const generic, so every query lives on the stack.
///
/// ```
/// use liebe::{Se3, Vec3, Vector, kinematics::{Chain, Screw}};
/// let z = Vec3::new(0.0, 0.0, 1.0);
/// let lift = Chain::new([Screw::prismatic(z)], Se3::IDENTITY);
/// let k = lift.kinematics(&Vector([0.25]));
/// assert_eq!(k.pose().translation(), z * 0.25);
/// assert_eq!(k.body_jacobian().column(0), lift.screws()[0].twist());
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chain<S: Scalar, const N: usize> {
    screws: [Screw<S>; N],
    home: Se3<S>,
    lower: Vector<S, N>,
    upper: Vector<S, N>,
}

/// Pose and both geometric Jacobians at one configuration, from a single forward sweep.
///
/// A task cannot replace the pose independently of its Jacobians.
///
/// ```compile_fail,E0616
/// use liebe::{Se3, kinematics::Kinematics};
///
/// fn reset_pose(tip: &mut Kinematics<f64, 1>) {
///     tip.pose = Se3::IDENTITY;
/// }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kinematics<S: Scalar, const N: usize> {
    pose: Se3<S>,
    space_jacobian: Matrix<S, 6, N>,
    body_jacobian: Matrix<S, 6, N>,
}

impl<S: Scalar, const N: usize> Chain<S, N> {
    /// A chain with the given joint screws (base to tip) and home pose, without joint limits.
    ///
    /// A chain needs at least one joint; `N = 0` is rejected at compile time:
    ///
    /// ```compile_fail
    /// # use liebe::{Se3, kinematics::Chain};
    /// let chain = Chain::<f64, 0>::new([], Se3::IDENTITY);
    /// ```
    pub fn new(screws: [Screw<S>; N], home: Se3<S>) -> Self {
        const { assert!(N > 0, "a chain needs at least one joint") };
        Self { screws, home, lower: Vector([-S::INFINITY; N]), upper: Vector([S::INFINITY; N]) }
    }

    /// The same chain with joint limits `lower ≤ q ≤ upper`, enforced by IK. An infinite bound
    /// means no limit on that side.
    ///
    /// # Panics
    /// If some `lower[i] > upper[i]` or a bound is NaN: limits are validated where they enter
    /// the library, so every solver downstream can rely on them.
    pub fn with_limits(self, lower: Vector<S, N>, upper: Vector<S, N>) -> Self {
        assert!((0..N).all(|i| lower[i] <= upper[i]), "empty or NaN joint range");
        Self { lower, upper, ..self }
    }

    /// The joint screws, base to tip.
    pub const fn screws(&self) -> &[Screw<S>; N] {
        &self.screws
    }

    /// The home pose `M = T(0)`.
    pub const fn home(&self) -> Se3<S> {
        self.home
    }

    /// The joint limits `(lower, upper)`; infinite where a joint is unlimited.
    pub const fn limits(&self) -> (Vector<S, N>, Vector<S, N>) {
        (self.lower, self.upper)
    }

    /// The joint id at `index` in this chain and its [`Tree`], if the joint exists.
    pub const fn joint(&self, index: usize) -> Option<JointId> {
        if index < N { Some(JointId(index)) } else { None }
    }

    /// The link of the end effector when the chain is viewed as a [`Tree`].
    pub const fn end_effector(&self) -> JointId {
        JointId(N - 1)
    }

    /// The chain as a single-branch [`Tree`] with the same joint limits: link `i` sits at the
    /// prefix `exp(S₁q₁)⋯exp(Sᵢqᵢ)` and the last link at `T(q)`, so [`Chain::end_effector`]
    /// carries the home pose `M`.
    pub fn to_tree(&self) -> Tree<S> {
        let mut tree = Tree::new();
        let mut parent = None;
        for (i, &screw) in self.screws.iter().enumerate() {
            let home = if i + 1 == N { self.home } else { Se3::IDENTITY };
            parent = Some(tree.push(parent, screw, home, self.lower[i], self.upper[i]));
        }
        tree
    }

    /// `q` clamped into the joint limits. NaN joints stay NaN rather than snapping to a limit.
    #[inline]
    pub fn clamp(&self, q: Vector<S, N>) -> Vector<S, N> {
        // Comparisons rather than `max`/`min`, which ignore NaN and would snap it to a limit.
        Vector::from_fn(|i| {
            let (x, lower, upper) = (q[i], self.lower[i], self.upper[i]);
            if x < lower {
                lower
            } else if x > upper {
                upper
            } else {
                x
            }
        })
    }

    /// The end-effector pose `T(q)`.
    #[inline]
    pub fn forward(&self, q: &Vector<S, N>) -> Se3<S> {
        self.screws.iter().zip(q.iter()).rev().fold(self.home, |t, (s, &qi)| s.motion(qi) * t)
    }

    /// The space Jacobian `J_s(q)`.
    #[inline]
    pub fn space_jacobian(&self, q: &Vector<S, N>) -> Matrix<S, 6, N> {
        self.kinematics(q).space_jacobian()
    }

    /// The body Jacobian `J_b(q)`.
    #[inline]
    pub fn body_jacobian(&self, q: &Vector<S, N>) -> Matrix<S, 6, N> {
        self.kinematics(q).body_jacobian()
    }

    /// Pose and both Jacobians in one sweep: the prefix products `T_{i−1}` transport each
    /// screw into `J_s`, and the final pose pulls `J_s` back into the body frame.
    #[inline]
    pub fn kinematics(&self, q: &Vector<S, N>) -> Kinematics<S, N> {
        let mut space_jacobian = Matrix::zeros();
        let mut prefix = Se3::IDENTITY;
        for (i, (screw, &qi)) in self.screws.iter().zip(q.iter()).enumerate() {
            space_jacobian.set_column(i, &(prefix * *screw).twist());
            prefix = prefix * screw.motion(qi);
        }
        let pose = prefix * self.home;
        let to_body = pose.inverse();
        let mut body_jacobian = Matrix::zeros();
        for i in 0..N {
            body_jacobian.set_column(i, &transport(&to_body, space_jacobian.column(i)));
        }
        Kinematics { pose, space_jacobian, body_jacobian }
    }
}

impl<S: Scalar, const N: usize> Kinematics<S, N> {
    /// End-effector pose `T(q)`.
    #[inline]
    pub const fn pose(&self) -> Se3<S> {
        self.pose
    }

    /// Space Jacobian `Ṫ T⁻¹ = J_s q̇` with columns `J_s,i = Ad_{T_{i−1}} S_i`.
    #[inline]
    pub const fn space_jacobian(&self) -> Matrix<S, 6, N> {
        self.space_jacobian
    }

    /// Body Jacobian `J_b = Ad_{T⁻¹} J_s` with `T⁻¹ Ṫ = J_b q̇`, so `T(q + δ) ≈ T(q) exp(J_b δ)`.
    #[inline]
    pub const fn body_jacobian(&self) -> Matrix<S, 6, N> {
        self.body_jacobian
    }

    /// Yoshikawa manipulability, the product of the Jacobian's singular values:
    /// `√det(JᵀJ)` for `N ≤ 6` and `√det(J Jᵀ)` otherwise, so it is meaningful for every `N`.
    ///
    /// Compare configurations of one chain, since this mixes metres and radians.
    /// A NaN Jacobian entry propagates to the result. Round-off can make a singular Gram determinant
    /// slightly negative, which counts as zero.
    pub fn manipulability(&self) -> S {
        let j = &self.body_jacobian;
        let gram =
            if N <= 6 { determinant(j.transpose() * *j) } else { determinant(*j * j.transpose()) };
        if gram < S::ZERO { S::ZERO } else { gram.sqrt() }
    }
}

#[cfg(test)]
mod tests {
    use liebe_core::Vec3;

    use super::*;

    fn at_home() -> Kinematics<f64, 4> {
        let screws = [
            Screw::prismatic(Vec3::unit(0)),
            Screw::prismatic(Vec3::unit(1)),
            Screw::prismatic(Vec3::unit(2)),
            Screw::revolute(Vec3::unit(0), Vec3::zeros()),
        ];
        Chain::new(screws, Se3::IDENTITY).kinematics(&Vector::zeros())
    }

    #[test]
    fn non_finite_manipulability_is_not_a_singularity() {
        let mut k = at_home();
        k.body_jacobian[0][0] = f64::NAN;
        assert!(k.manipulability().is_nan());
    }

    #[test]
    fn a_zero_pivot_cannot_hide_a_non_finite_joint() {
        let mut k = at_home();
        k.body_jacobian = Matrix::zeros();
        k.body_jacobian[0][1] = f64::NAN;
        assert!(k.manipulability().is_nan());
    }
}
