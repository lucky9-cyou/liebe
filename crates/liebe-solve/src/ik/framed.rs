//! Typed pose targets for serial chains.

use liebe::frames::{Frame, Transform};
use liebe::kinematics::FramedChain;
use liebe::{Scalar, Se3};

use super::{Goal, IkProblem};

impl<S: Scalar> IkProblem<S> {
    /// A single end-effector goal `base_from_tip(q) = target` with the chain's joint limits.
    ///
    /// The target and the arm must agree on both frames. The result consists of
    /// joint coordinates, ready for [`FramedChain::forward`].
    ///
    /// ```
    /// use liebe::frames::frames;
    /// use liebe::kinematics::{Chain, Screw};
    /// use liebe::{Se3, Vec3, Vector};
    /// use liebe_solve::ik::IkProblem;
    ///
    /// frames!(Base, Tool);
    /// let lift = Chain::new([Screw::prismatic(Vec3::unit(2))], Se3::<f64>::IDENTITY)
    ///     .in_frames::<Base, Tool>();
    /// let target = lift.forward(&Vector([0.25]));
    /// let solution = IkProblem::for_pose(&lift, target, 1.0).solve(&[0.0], &Default::default());
    /// let reached = lift.forward(&solution.joints());
    /// assert!((reached.get().translation() - target.get().translation()).norm() < 1e-9);
    /// ```
    ///
    /// ```compile_fail
    /// use liebe::frames::{Transform, frames};
    /// use liebe::kinematics::{Chain, Screw};
    /// use liebe::{Se3, Vec3};
    /// use liebe_solve::ik::IkProblem;
    /// frames!(Base, Tool, Camera);
    /// let lift = Chain::new([Screw::prismatic(Vec3::unit(2))], Se3::<f64>::IDENTITY)
    ///     .in_frames::<Base, Tool>();
    /// let target = Transform::<Base, Camera>::new(Se3::IDENTITY);
    /// let problem = IkProblem::for_pose(&lift, target, 1.0);
    /// ```
    pub fn for_pose<Base: Frame, Tip: Frame, const N: usize>(
        arm: &FramedChain<Base, Tip, S, N>,
        target: Transform<Base, Tip, Se3<S>>,
        weight: S,
    ) -> Self {
        let chain = arm.chain();
        Self::from(chain).goal(Goal::pose(chain.end_effector(), target.into_inner()).weight(weight))
    }
}
