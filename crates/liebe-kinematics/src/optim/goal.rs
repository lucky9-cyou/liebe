//! What a link should reach: a pose, a position or an orientation.

use liebe_core::{LieGroup, Scalar, Se3, So3, Vec3};
use liebe_optim::Loss;

use crate::tree::JointId;

/// A goal for one link, with weights and a robust loss.
///
/// Weights multiply the residual (they are square-root information), so the cost scales
/// with their square. Translation and rotation are weighted separately because they carry
/// different units: `weights(1.0, 0.1)` trades one metre against ten radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal<S: Scalar> {
    pub(crate) link: JointId,
    pub(crate) target: Target<S>,
    pub(crate) translation_weight: S,
    pub(crate) rotation_weight: S,
    pub(crate) loss: Loss<S>,
}

/// The quantity a goal constrains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Target<S: Scalar> {
    Pose(Se3<S>),
    Position(Vec3<S>),
    Orientation(So3<S>),
}

impl<S: Scalar> Goal<S> {
    /// Bring `link` to `pose`, with residual `log(T*⁻¹ T)`.
    pub const fn pose(link: JointId, pose: Se3<S>) -> Self {
        Self::new(link, Target::Pose(pose))
    }

    /// Bring the origin of `link` to `position`, with residual `p − p*`.
    pub const fn position(link: JointId, position: Vec3<S>) -> Self {
        Self::new(link, Target::Position(position))
    }

    /// Turn `link` to `orientation`, with residual `log(R*⁻¹ R)`.
    pub const fn orientation(link: JointId, orientation: So3<S>) -> Self {
        Self::new(link, Target::Orientation(orientation))
    }

    /// The same goal with one weight for translation and rotation.
    #[must_use]
    pub const fn weight(self, weight: S) -> Self {
        self.weights(weight, weight)
    }

    /// The same goal with separate translation and rotation weights.
    #[must_use]
    pub const fn weights(self, translation: S, rotation: S) -> Self {
        Self { translation_weight: translation, rotation_weight: rotation, ..self }
    }

    /// The same goal under a robust loss, e.g. `Loss::Huber(0.01)` for a target that may be
    /// unreachable or an outlier.
    #[must_use]
    pub const fn loss(self, loss: Loss<S>) -> Self {
        Self { loss, ..self }
    }

    const fn new(link: JointId, target: Target<S>) -> Self {
        Self {
            link,
            target,
            translation_weight: S::ONE,
            rotation_weight: S::ONE,
            loss: Loss::Squared,
        }
    }
}

/// How far a solution is from one goal; `None` where the goal does not constrain it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalError<S> {
    /// `‖p − p*‖` for pose and position goals.
    pub translation: Option<S>,
    /// The angle between `R` and `R*` for pose and orientation goals.
    pub rotation: Option<S>,
}

impl<S: Scalar> Target<S> {
    /// The error of a link at `pose`.
    pub(crate) fn error(&self, pose: &Se3<S>) -> GoalError<S> {
        let translation = |p: &Vec3<S>| Some((pose.translation() - *p).norm());
        let rotation = |r: &So3<S>| Some((r.inverse() * pose.rotation()).angle());
        match self {
            Self::Pose(t) => GoalError {
                translation: translation(&t.translation()),
                rotation: rotation(&t.rotation()),
            },
            Self::Position(p) => GoalError { translation: translation(p), rotation: None },
            Self::Orientation(r) => GoalError { translation: None, rotation: rotation(r) },
        }
    }
}
