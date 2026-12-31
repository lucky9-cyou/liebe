//! Fixed-base robot models for kinematics and dynamics.
//!
//! Each moving joint contributes one coordinate to a [`Tree`]. Fixed links
//! keep their names and frames, with their mass carried by the nearest moving
//! ancestor or the fixed base. Import operates on XML text and needs only `alloc`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::dynamics::multibody::{Multibody, SpatialInertia};
use crate::kinematics::{JointId, Screw, Tree};
use crate::{Scalar, Se3, Vec3};

#[cfg(feature = "mjcf")]
mod mjcf;
#[cfg(feature = "urdf")]
mod urdf;
mod xml;

/// A malformed or unsupported robot description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelError(String);

impl ModelError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for ModelError {}

/// A named link's rigid attachment to a moving link or the fixed base.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkFrame<S: Scalar> {
    joint: Option<JointId>,
    offset: Se3<S>,
}

impl<S: Scalar> LinkFrame<S> {
    /// The nearest joint that moves this link, or `None` for a stationary link.
    pub const fn joint(&self) -> Option<JointId> {
        self.joint
    }

    /// `moving_from_link`, or `world_from_link` for a stationary link.
    pub const fn offset(&self) -> Se3<S> {
        self.offset
    }

    /// `world_from_link` given the moving-link poses from [`Tree::forward`].
    ///
    /// # Panics
    ///
    /// If this link moves and its joint index is outside `poses`.
    pub fn pose(&self, poses: &[Se3<S>]) -> Se3<S> {
        self.joint.map_or(self.offset, |joint| poses[joint.index()] * self.offset)
    }
}

/// Nonnegative motion and effort bounds in SI units. `None` means unspecified.
///
/// These bounds are metadata for controllers. Position bounds reside in [`Tree::limits`].
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointLimits<S: Scalar> {
    velocity: Option<S>,
    effort: Option<S>,
    acceleration: Option<S>,
    deceleration: Option<S>,
    jerk: Option<S>,
}

impl<S: Scalar> JointLimits<S> {
    /// Speed bound in rad/s or m/s.
    pub const fn velocity(&self) -> Option<S> {
        self.velocity
    }

    /// Torque or force bound in N·m or N.
    pub const fn effort(&self) -> Option<S> {
        self.effort
    }

    /// Acceleration bound in rad/s² or m/s².
    pub const fn acceleration(&self) -> Option<S> {
        self.acceleration
    }

    /// Braking acceleration bound in rad/s² or m/s².
    pub const fn deceleration(&self) -> Option<S> {
        self.deceleration
    }

    /// Jerk bound in rad/s³ or m/s³.
    pub const fn jerk(&self) -> Option<S> {
        self.jerk
    }
}

struct Joint<S: Scalar> {
    name: String,
    screw: Screw<S>,
    lower: S,
    upper: S,
    limits: JointLimits<S>,
}

/// Keep the tensor at the center of mass until its destination frame is known.
struct LinkInertia<S: Scalar> {
    link_from_com: Se3<S>,
    at_com: SpatialInertia<S>,
}

/// An owned kinematic tree, named link frames and matching spatial inertias.
///
/// Coordinate, inertia and moving-link pose slices share the ordering of
/// [`Tree::joints`]. The fixed base has no joint coordinate.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct RobotModel<S: Scalar = f64> {
    name: String,
    tree: Tree<S>,
    joints: Vec<(String, JointLimits<S>)>,
    joints_by_name: Vec<JointId>,
    links: BTreeMap<String, LinkFrame<S>>,
    inertias: Vec<SpatialInertia<S>>,
    base_inertia: SpatialInertia<S>,
}

impl<S: Scalar> RobotModel<S> {
    const fn new(name: String) -> Self {
        Self {
            name,
            tree: Tree::new(),
            joints: Vec::new(),
            joints_by_name: Vec::new(),
            links: BTreeMap::new(),
            inertias: Vec::new(),
            base_inertia: SpatialInertia::ZERO,
        }
    }

    /// Sort only joint IDs, keeping a single copy of each name in coordinate order.
    fn finish(mut self) -> Result<Self, ModelError> {
        let mut by_name: Vec<_> = self.tree.joints().collect();
        by_name.sort_unstable_by_key(|&id| self.joint_name(id));
        for &[left, right] in by_name.array_windows() {
            let name = self.joint_name(left);
            if name == self.joint_name(right) {
                return Err(ModelError::new(format!("duplicate joint '{name}'")));
            }
        }
        self.joints_by_name = by_name;
        Ok(self)
    }

    /// The robot's model name.
    pub const fn name(&self) -> &str {
        self.name.as_str()
    }

    /// The product-of-exponentials tree, with position limits.
    pub const fn tree(&self) -> &Tree<S> {
        &self.tree
    }

    /// The coordinate of a named moving joint in `O(log n)` name comparisons.
    /// Fixed joints have no index.
    pub fn joint(&self, name: &str) -> Option<JointId> {
        let by_name = &self.joints_by_name;
        let index = by_name.binary_search_by_key(&name, |&id| self.joint_name(id)).ok()?;
        Some(by_name[index])
    }

    /// The name of a moving joint.
    ///
    /// # Panics
    ///
    /// If the joint index is outside this model.
    pub fn joint_name(&self, joint: JointId) -> &str {
        &self.joints[joint.index()].0
    }

    /// The motion and effort limits of a moving joint.
    ///
    /// # Panics
    ///
    /// If the joint index is outside this model.
    pub fn limits(&self, joint: JointId) -> JointLimits<S> {
        self.joints[joint.index()].1
    }

    /// The frame of a named link, including stationary links and fixed tools.
    pub fn link(&self, name: &str) -> Option<LinkFrame<S>> {
        self.links.get(name).copied()
    }

    /// Every link frame in lexicographic name order.
    pub fn links(&self) -> impl ExactSizeIterator<Item = (&str, LinkFrame<S>)> {
        self.links.iter().map(|(name, &frame)| (name.as_str(), frame))
    }

    /// Combined inertia of all links fixed to the base, expressed in the world frame.
    pub const fn base_inertia(&self) -> SpatialInertia<S> {
        self.base_inertia
    }

    /// Inertias in the moving links' own frames, including their fixed attachments.
    pub const fn inertias(&self) -> &[SpatialInertia<S>] {
        self.inertias.as_slice()
    }

    /// Dynamics of the moving links under world-frame gravity.
    ///
    /// The base inertia is separate. Missing inertial information can produce a
    /// singular mass matrix. Forward dynamics requires a positive-definite one.
    pub fn multibody(&self, gravity: Vec3<S>) -> Multibody<S> {
        Multibody::new(&self.tree, &self.inertias, gravity)
    }

    /// `Mᵢ = M_parent · parent_from_link`, `Sᵢ = Ad_{Mᵢ} Aᵢ` for link-frame screw `Aᵢ`.
    fn add_link(
        &mut self,
        parent: Option<LinkFrame<S>>,
        name: String,
        parent_from_link: Se3<S>,
        joint: Option<Joint<S>>,
        inertia: Option<LinkInertia<S>>,
    ) -> Result<LinkFrame<S>, ModelError> {
        let parent = parent.unwrap_or(LinkFrame { joint: None, offset: Se3::IDENTITY });
        // Reproject accumulated products to prevent quaternion norm drift
        // along long chains of fixed attachments, particularly in f32.
        let offset = (parent.offset * parent_from_link).normalized();
        // A compensating translation in the parent's home can hide local overflow.
        if !offset.to_matrix().max_abs().is_finite() {
            return Err(ModelError::new(format!("offset of link '{name}' overflows")));
        }
        let frame = if let Some(joint) = joint {
            if joint.lower > joint.upper || joint.lower.is_nan() || joint.upper.is_nan() {
                return Err(ModelError::new(format!("invalid limits for joint '{}'", joint.name)));
            }
            let id = self
                .tree
                .push_local(parent.joint, joint.screw, offset, joint.lower, joint.upper)
                .ok_or_else(|| {
                    ModelError::new(format!("joint '{}' overflows at home", joint.name))
                })?;
            self.joints.push((joint.name, joint.limits));
            self.inertias.push(SpatialInertia::ZERO);
            LinkFrame { joint: Some(id), offset: Se3::IDENTITY }
        } else {
            LinkFrame { joint: parent.joint, offset }
        };
        if let Some(inertia) = inertia {
            let aggregate = match frame.joint {
                Some(id) => &mut self.inertias[id.index()],
                None => &mut self.base_inertia,
            };
            // Compose offsets before the parallel-axis shift. Two large,
            // opposite shifts could otherwise erase the inertia at the COM.
            *aggregate += (frame.offset * inertia.link_from_com) * inertia.at_com;
            if !aggregate.to_matrix().max_abs().is_finite() {
                return Err(ModelError::new(format!("inertia of link '{name}' overflows")));
            }
        }
        if self.links.insert(name, frame).is_some() {
            return Err(ModelError::new("duplicate link name"));
        }
        Ok(frame)
    }
}
