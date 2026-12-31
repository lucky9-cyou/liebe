//! Kinematic trees (hands, skeletons) in the space-frame product of exponentials.

use alloc::vec::Vec;

use liebe_core::{Scalar, Se3};

use crate::kinematics::screw::Screw;

/// Index of a joint in a [`Tree`]; also the index of the link it moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JointId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Joint<S: Scalar> {
    parent: Option<JointId>,
    screw: Screw<S>,
    home: Se3<S>,
    lower: S,
    upper: S,
}

/// A tree of one-DoF joints. Link `i` sits at `T_i(q) = P_i(q) M_i`, where the prefix
/// `P_i = P_parent · exp(S_i q_i)` runs over the joint's ancestors; screws and home poses
/// are all given in the space frame at `q = 0`.
///
/// Joints are stored parents-first, so one forward pass computes every link pose. Each joint
/// carries limits `lower ≤ q ≤ upper` (unlimited unless set with [`Tree::set_limits`]), which
/// IK built on the tree enforces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree<S: Scalar> {
    joints: Vec<Joint<S>>,
}

impl<S: Scalar> Tree<S> {
    /// An empty tree.
    pub const fn new() -> Self {
        Self { joints: Vec::new() }
    }

    /// Adds an unlimited joint under `parent` (`None` for a root) moving a link whose pose at
    /// `q = 0` is `home`. Panics if `parent` does not exist yet, which keeps joints parents-first.
    pub fn add(&mut self, parent: Option<JointId>, screw: Screw<S>, home: Se3<S>) -> JointId {
        assert!(parent.is_none_or(|p| p.0 < self.joints.len()), "unknown parent joint");
        let infinity = S::lit(f64::INFINITY);
        self.joints.push(Joint { parent, screw, home, lower: -infinity, upper: infinity });
        JointId(self.joints.len() - 1)
    }

    /// Limits `lower ≤ q ≤ upper` on `joint`; an infinite bound means none on that side.
    ///
    /// # Panics
    /// If `lower > upper` or a bound is NaN, like [`Chain::with_limits`](crate::kinematics::Chain::with_limits).
    pub fn set_limits(&mut self, joint: JointId, lower: S, upper: S) {
        assert!(lower <= upper, "empty or NaN joint range");
        let joint = &mut self.joints[joint.0];
        (joint.lower, joint.upper) = (lower, upper);
    }

    /// The limits `(lower, upper)` of `joint`; infinite where it is unlimited.
    pub fn limits(&self, joint: JointId) -> (S, S) {
        let joint = &self.joints[joint.0];
        (joint.lower, joint.upper)
    }

    /// Number of joints, which is also the length of `q`.
    pub const fn len(&self) -> usize {
        self.joints.len()
    }

    /// The tree has no joints.
    pub const fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// The parent of `joint`.
    pub fn parent(&self, joint: JointId) -> Option<JointId> {
        self.joints[joint.0].parent
    }

    /// The space-frame screw of `joint`.
    pub fn screw(&self, joint: JointId) -> Screw<S> {
        self.joints[joint.0].screw
    }

    /// The pose `M_i = T_i(0)` of the link `joint` moves.
    pub fn home(&self, joint: JointId) -> Se3<S> {
        self.joints[joint.0].home
    }

    /// The joints from the root down to `joint`, inclusive: exactly those that move its link.
    pub fn path(&self, joint: JointId) -> Vec<JointId> {
        let mut path: Vec<_> = core::iter::successors(Some(joint), |&j| self.parent(j)).collect();
        path.reverse();
        path
    }

    /// Writes every link pose `T_i(q)` into `poses` without allocating.
    ///
    /// `poses` doubles as the prefix store: `P_i` is kept there until all children are
    /// done, then the home pose is applied in a second sweep.
    pub fn forward_into(&self, q: &[S], poses: &mut [Se3<S>]) {
        assert_eq!(q.len(), self.len(), "one joint value per joint");
        assert_eq!(poses.len(), self.len(), "one pose per link");
        for (i, joint) in self.joints.iter().enumerate() {
            let parent = joint.parent.map_or(Se3::IDENTITY, |p| poses[p.0]);
            poses[i] = parent * joint.screw.motion(q[i]);
        }
        for (pose, joint) in poses.iter_mut().zip(&self.joints) {
            *pose = *pose * joint.home;
        }
    }

    /// Every link pose `T_i(q)`.
    pub fn forward(&self, q: &[S]) -> Vec<Se3<S>> {
        let mut poses = alloc::vec![Se3::IDENTITY; self.len()];
        self.forward_into(q, &mut poses);
        poses
    }
}
