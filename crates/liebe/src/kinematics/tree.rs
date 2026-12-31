//! Kinematic trees (hands, skeletons) in the space-frame product of exponentials.

use alloc::vec::Vec;
use core::fmt;

use liebe_core::{LieGroup, Scalar, Se3, Vector};

use super::screw::{Screw, transport};
use super::valid_joint_limits;

/// Index of a joint in a [`Tree`] and of the link it moves.
///
/// Obtain an id from [`Tree::add`], [`Tree::joint`] or [`Tree::joints`].
/// Ids are local indices. Use them with the tree that produced them.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JointId(pub(super) usize);

impl JointId {
    /// The index into the joint coordinate and link pose slices.
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// A failed change to a kinematic tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeError {
    /// The parent index is outside this tree.
    UnknownParent(JointId),
    /// The joint to update is outside this tree.
    UnknownJoint(JointId),
    /// No finite joint coordinate satisfies the bounds.
    InvalidLimits(JointId),
}

impl fmt::Display for TreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownParent(id) => write!(f, "unknown parent joint {}", id.index()),
            Self::UnknownJoint(id) => write!(f, "unknown joint {}", id.index()),
            Self::InvalidLimits(id) => write!(f, "invalid limits for joint {}", id.index()),
        }
    }
}

impl core::error::Error for TreeError {}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Joint<S: Scalar> {
    parent: Option<JointId>,
    screw: Screw<S>,
    home: Se3<S>,
    lower: S,
    upper: S,
}

/// Link pose and the nonzero columns of its geometric Jacobians, in root-to-link order.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct LinkKinematics<S: Scalar> {
    pose: Se3<S>,
    path: Vec<JointId>,
    body_jacobian: Vec<Vector<S, 6>>,
    space_jacobian: Vec<Vector<S, 6>>,
}

impl<S: Scalar> LinkKinematics<S> {
    /// The link pose `T(q)` in the space frame.
    pub const fn pose(&self) -> Se3<S> {
        self.pose
    }

    /// The joint of each Jacobian column. All other joints have zero columns.
    pub const fn path(&self) -> &[JointId] {
        self.path.as_slice()
    }

    /// Columns of `J_b` in `T⁻¹ Ṫ = J_b q̇`, indexed by [`Self::path`].
    pub const fn body_jacobian(&self) -> &[Vector<S, 6>] {
        self.body_jacobian.as_slice()
    }

    /// Columns of `J_s` in `Ṫ T⁻¹ = J_s q̇`, indexed by [`Self::path`].
    pub const fn space_jacobian(&self) -> &[Vector<S, 6>] {
        self.space_jacobian.as_slice()
    }
}

/// A tree of one-DoF joints. Link `i` sits at `T_i(q) = P_i(q) M_i`, where the prefix
/// `P_i = P_parent · exp(S_i q_i)` runs over the joint's ancestors. Screws and home poses
/// are all given in the space frame at `q = 0`. Imported trees also retain the local
/// axes and parent-relative home poses for kinematics and dynamics far from the origin.
///
/// Joints are stored parents-first, so one forward pass computes every link pose. Each joint
/// carries limits `lower ≤ q ≤ upper` (unlimited unless set with [`Tree::set_limits`]), which
/// IK built on the tree enforces.
///
/// ```
/// use liebe::{Se3, Vec3, kinematics::{Screw, Tree, TreeError}};
///
/// let mut tree = Tree::<f64>::new();
/// let z = Vec3::new(0.0, 0.0, 1.0);
/// let base = tree.add(None, Screw::revolute(z, Vec3::zeros()), Se3::IDENTITY)?;
/// let tip = tree.add(Some(base), Screw::prismatic(z), Se3::IDENTITY)?;
/// tree.set_limits(tip, 0.0, 0.5)?;
/// let link = tree.kinematics(tip, &[0.0, 0.25]);
/// assert_eq!(link.path(), &[base, tip]);
/// assert_eq!(link.pose().translation(), z * 0.25);
/// assert_eq!(link.body_jacobian()[1].segment::<3>(0), z);
/// # Ok::<(), TreeError>(())
/// ```
#[must_use]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree<S: Scalar> {
    joints: Vec<Joint<S>>,
    // Imported joints form a prefix. A caller can append space-frame
    // joints to a cloned tree without losing the original local geometry.
    local_joints: Vec<(Screw<S>, Se3<S>)>,
}

impl<S: Scalar> Tree<S> {
    /// An empty tree.
    pub const fn new() -> Self {
        Self { joints: Vec::new(), local_joints: Vec::new() }
    }

    /// Adds an unlimited joint under `parent` (`None` for a root) moving a link whose pose at
    /// `q = 0` is `home`.
    ///
    /// # Errors
    /// [`TreeError::UnknownParent`] if the parent index is out of bounds. The tree is unchanged.
    pub fn add(
        &mut self,
        parent: Option<JointId>,
        screw: Screw<S>,
        home: Se3<S>,
    ) -> Result<JointId, TreeError> {
        if let Some(id) = parent
            && id.index() >= self.len()
        {
            return Err(TreeError::UnknownParent(id));
        }
        Ok(self.push(parent, screw, home, -S::INFINITY, S::INFINITY))
    }

    /// The parent was checked by `add` or inserted earlier in the same traversal.
    pub(super) fn push(
        &mut self,
        parent: Option<JointId>,
        screw: Screw<S>,
        home: Se3<S>,
        lower: S,
        upper: S,
    ) -> JointId {
        let id = JointId(self.len());
        self.joints.push(Joint { parent, screw, home, lower, upper });
        id
    }

    /// Import `Mᵢ = M_λ M_{λ,i}` and `Sᵢ = Ad_{Mᵢ} Aᵢ` in parent-first order.
    #[cfg(any(feature = "urdf", feature = "mjcf"))]
    pub(crate) fn push_local(
        &mut self,
        parent: Option<JointId>,
        axis: Screw<S>,
        offset: Se3<S>,
        lower: S,
        upper: S,
    ) -> Option<JointId> {
        debug_assert_eq!(self.local_joints.len(), self.len());
        let home = parent.map_or(offset, |id| (self.home(id) * offset).normalized());
        let screw = home * axis;
        if !home.to_matrix().max_abs().is_finite() || !screw.twist().is_finite() {
            return None;
        }
        self.local_joints.push((axis, offset));
        Some(self.push(parent, screw, home, lower, upper))
    }

    /// `(Aᵢ, M_{λ,i})` in link and parent coordinates. Only space-frame
    /// inputs need the inverse adjoint and the difference of two home poses.
    pub(crate) fn local_joint(&self, id: JointId) -> (Screw<S>, Se3<S>) {
        if let Some(&local) = self.local_joints.get(id.index()) {
            return local;
        }
        let Joint { parent, home, screw, .. } = self.joints[id.index()];
        let parent_home = parent.map_or(Se3::IDENTITY, |p| self.home(p));
        (home.inverse() * screw, parent_home.inverse() * home)
    }

    /// The id of the joint at `index`, if it exists.
    pub const fn joint(&self, index: usize) -> Option<JointId> {
        if index < self.len() { Some(JointId(index)) } else { None }
    }

    /// Joint ids in insertion order, each parent before its children.
    pub fn joints(&self) -> impl DoubleEndedIterator<Item = JointId> + ExactSizeIterator + use<S> {
        (0..self.len()).map(JointId)
    }

    /// Limits `lower ≤ q ≤ upper` on `joint`. Use `−∞` for no lower limit and `+∞` for no upper limit.
    ///
    /// # Errors
    /// [`TreeError::UnknownJoint`] for an out-of-range index or [`TreeError::InvalidLimits`]
    /// if the bounds admit no finite coordinate (see [`valid_joint_limits`]).
    /// The tree is unchanged on error.
    pub fn set_limits(&mut self, joint: JointId, lower: S, upper: S) -> Result<(), TreeError> {
        let entry = self.joints.get_mut(joint.index()).ok_or(TreeError::UnknownJoint(joint))?;
        if valid_joint_limits(lower, upper) {
            (entry.lower, entry.upper) = (lower, upper);
            Ok(())
        } else {
            Err(TreeError::InvalidLimits(joint))
        }
    }

    /// The limits `(lower, upper)` of `joint`, infinite where it is unlimited.
    ///
    /// # Panics
    /// If the index is outside this tree.
    pub fn limits(&self, joint: JointId) -> (S, S) {
        let joint = &self.joints[joint.index()];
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
    ///
    /// # Panics
    /// If the index is outside this tree.
    pub fn parent(&self, joint: JointId) -> Option<JointId> {
        self.joints[joint.index()].parent
    }

    /// The space-frame screw of `joint`.
    ///
    /// # Panics
    /// If the index is outside this tree.
    pub fn screw(&self, joint: JointId) -> Screw<S> {
        self.joints[joint.index()].screw
    }

    /// The pose `M_i = T_i(0)` of the link `joint` moves.
    ///
    /// # Panics
    /// If the index is outside this tree.
    pub fn home(&self, joint: JointId) -> Se3<S> {
        self.joints[joint.index()].home
    }

    /// The joints from the root down to `joint`, inclusive, exactly those that move its link.
    ///
    /// # Panics
    /// If the index is outside this tree.
    pub fn path(&self, joint: JointId) -> Vec<JointId> {
        let mut path: Vec<_> = self.ancestors(joint).collect();
        path.reverse();
        path
    }

    fn ancestors(&self, link: JointId) -> impl Iterator<Item = JointId> {
        core::iter::successors(Some(link), |&id| self.parent(id))
    }

    /// Pose and geometric Jacobians of one link. Only its ancestors contribute.
    ///
    /// # Panics
    /// If the link index is outside this tree or `q.len() != self.len()`.
    pub fn kinematics(&self, link: JointId, q: &[S]) -> LinkKinematics<S> {
        assert_eq!(q.len(), self.len(), "one joint value per joint");
        let mut path = Vec::new();
        let mut body_jacobian = Vec::new();
        let pose = self.kinematics_with(link, |id, column| {
            path.push(id);
            body_jacobian.push(column);
            q[id.index()]
        });
        path.reverse();
        body_jacobian.reverse();
        let space_jacobian = body_jacobian.iter().map(|&column| transport(&pose, column)).collect();
        LinkKinematics { pose, path, body_jacobian, space_jacobian }
    }

    /// `T(q)` and body Jacobian columns, visiting the link first and the root last.
    ///
    /// For `T = P exp(Sᵢ qᵢ) U`, the body column `J_b,i = Ad_{U⁻¹} Sᵢ` depends only on
    /// the suffix `U`. Thus `visit(i, J_b,i)` can consume the column and return `qᵢ`
    /// in a single call per joint, without allocating. Use `|id, _| q[id.index()]`
    /// to compute just the pose.
    ///
    /// # Panics
    /// If the link index is outside this tree.
    #[inline]
    pub fn kinematics_with(
        &self,
        link: JointId,
        mut visit: impl FnMut(JointId, Vector<S, 6>) -> S,
    ) -> Se3<S> {
        // For T = P exp(Sᵢ qᵢ) U, T⁻¹ ∂ᵢT = Ad_{U⁻¹} Sᵢ. Walking up the tree
        // needs just the suffix U. For local axes T = P M_{λ,i} exp(Aᵢ qᵢ) U,
        // so U stays in the link frame until we reach the root.
        if !self.local_joints.is_empty() {
            let mut suffix = Se3::IDENTITY;
            for id in self.ancestors(link) {
                let (axis, offset) = self.local_joint(id);
                let q = visit(id, (suffix.inverse() * axis).twist());
                suffix = (offset * axis.motion(q) * suffix).normalized();
            }
            return suffix;
        }
        let mut suffix = self.home(link);
        for id in self.ancestors(link) {
            let screw = self.screw(id);
            let q = visit(id, (suffix.inverse() * screw).twist());
            suffix = screw.motion(q) * suffix;
        }
        suffix
    }

    /// Writes every link pose `T_i(q)` into `poses` without allocating.
    ///
    /// Space-frame trees store the prefixes `P_i` in `poses`, then apply the home poses.
    /// Imported trees accumulate the parent-relative transforms directly.
    ///
    /// # Panics
    /// If `q` or `poses` has a different length from the tree.
    pub fn forward_into(&self, q: &[S], poses: &mut [Se3<S>]) {
        assert_eq!(q.len(), self.len(), "one joint value per joint");
        assert_eq!(poses.len(), self.len(), "one pose per link");
        if !self.local_joints.is_empty() {
            for id in self.joints() {
                let i = id.index();
                let (axis, offset) = self.local_joint(id);
                let step = offset * axis.motion(q[i]);
                poses[i] = self.parent(id).map_or(step, |p| (poses[p.index()] * step).normalized());
            }
            return;
        }
        for (i, joint) in self.joints.iter().enumerate() {
            let parent = joint.parent.map_or(Se3::IDENTITY, |p| poses[p.index()]);
            poses[i] = parent * joint.screw.motion(q[i]);
        }
        for (pose, joint) in poses.iter_mut().zip(&self.joints) {
            *pose = *pose * joint.home;
        }
    }

    /// Every link pose `T_i(q)`.
    ///
    /// # Panics
    /// If `q.len() != self.len()`.
    pub fn forward(&self, q: &[S]) -> Vec<Se3<S>> {
        let mut poses = alloc::vec![Se3::IDENTITY; self.len()];
        self.forward_into(q, &mut poses);
        poses
    }
}
