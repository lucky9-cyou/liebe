//! What the solution should achieve: a link pose, position or orientation, or a clearance
//! between two bodies.

use std::fmt;
use std::rc::Rc;

use liebe::kinematics::JointId;
use liebe::kinematics::proximity::DistanceQuery;
use liebe::{LieGroup, Scalar, Se3, So3, Vec3};

use crate::Loss;

/// A goal, with weights and a robust loss.
///
/// Weights multiply the residual (they are square-root information), so the cost scales
/// with their square. Translation and rotation are weighted separately because they carry
/// different units: `weights(1.0, 0.1)` trades one metre against ten radians. A separation
/// goal's residual is a length and uses the translation weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Goal<S: Scalar> {
    pub(crate) target: Target<S>,
    pub(crate) translation_weight: S,
    pub(crate) rotation_weight: S,
    pub(crate) loss: Loss<S>,
}

/// A body a separation goal measures from: a link of the tree, or the fixed world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Anchor {
    /// The world frame, for fixed obstacles.
    World,
    /// The link a joint moves.
    Link(JointId),
}

impl From<JointId> for Anchor {
    fn from(link: JointId) -> Self {
        Self::Link(link)
    }
}

/// The quantity a goal constrains.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Target<S: Scalar> {
    Pose(JointId, Se3<S>),
    Position(JointId, Vec3<S>),
    Orientation(JointId, So3<S>),
    Separation { a: Anchor, b: Anchor, query: Query<S>, margin: S },
}

/// A shared distance query; compared by identity, since queries need not be comparable.
#[derive(Clone)]
pub(crate) struct Query<S: Scalar>(pub(crate) Rc<dyn DistanceQuery<S>>);

impl<S: Scalar> PartialEq for Query<S> {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl<S: Scalar> fmt::Debug for Query<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DistanceQuery")
    }
}

impl<S: Scalar> Goal<S> {
    /// Bring `link` to `pose`, with residual `log(T*⁻¹ T)`.
    pub const fn pose(link: JointId, pose: Se3<S>) -> Self {
        Self::new(Target::Pose(link, pose))
    }

    /// Bring the origin of `link` to `position`, with residual `p − p*`.
    pub const fn position(link: JointId, position: Vec3<S>) -> Self {
        Self::new(Target::Position(link, position))
    }

    /// Turn `link` to `orientation`, with residual `log(R*⁻¹ R)`.
    pub const fn orientation(link: JointId, orientation: So3<S>) -> Self {
        Self::new(Target::Orientation(link, orientation))
    }

    /// Keep the shapes of `query`, the first on `a` and the second on `b`, at least `margin`
    /// apart, with the hinge residual `max(0, margin − d)`.
    ///
    /// Either body may be [`Anchor::World`] for a fixed obstacle. The query only measures
    /// the distance; its gradient comes from
    /// [`Contact::gradient`](liebe::kinematics::proximity::Contact::gradient) and the
    /// links' body Jacobians, so any collision library can stand behind it. The residual is
    /// C⁰ where the closest features switch; Levenberg–Marquardt copes, but expect a few
    /// more iterations than for smooth goals.
    ///
    /// # Panics
    /// If both bodies are the world, or `margin` is not finite.
    pub fn separation(
        a: impl Into<Anchor>,
        b: impl Into<Anchor>,
        query: impl DistanceQuery<S> + 'static,
        margin: S,
    ) -> Self {
        let (a, b) = (a.into(), b.into());
        assert!(a != Anchor::World || b != Anchor::World, "a separation needs a link");
        assert!(margin.is_finite(), "separation margin must be finite");
        Self::new(Target::Separation { a, b, query: Query(Rc::new(query)), margin })
    }

    /// The same goal with one weight for translation and rotation.
    #[must_use]
    pub fn weight(self, weight: S) -> Self {
        self.weights(weight, weight)
    }

    /// The same goal with separate translation and rotation weights.
    #[must_use]
    pub fn weights(self, translation: S, rotation: S) -> Self {
        Self { translation_weight: translation, rotation_weight: rotation, ..self }
    }

    /// The same goal under a robust loss, e.g. `Loss::Huber(0.01)` for a target that may be
    /// unreachable or an outlier.
    #[must_use]
    pub fn loss(self, loss: Loss<S>) -> Self {
        Self { loss, ..self }
    }

    const fn new(target: Target<S>) -> Self {
        Self { target, translation_weight: S::ONE, rotation_weight: S::ONE, loss: Loss::Squared }
    }
}

/// How far a solution is from one goal; `None` where the goal does not constrain it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct GoalResidual<S> {
    /// `‖p − p*‖` for pose and position goals.
    pub translation: Option<S>,
    /// The angle between `R` and `R*` for pose and orientation goals.
    pub rotation: Option<S>,
    /// The signed distance between the two shapes for separation goals.
    pub distance: Option<S>,
}

impl<S: Scalar> Target<S> {
    /// The links whose joints this target depends on.
    pub(crate) fn links(&self) -> impl Iterator<Item = JointId> {
        let (first, second) = match self {
            Self::Pose(link, _) | Self::Position(link, _) | Self::Orientation(link, _) => {
                (Some(*link), None)
            }
            Self::Separation { a, b, .. } => (link(*a), link(*b)),
        };
        first.into_iter().chain(second)
    }

    /// The error at the link poses `poses`.
    pub(crate) fn error(&self, poses: &[Se3<S>]) -> GoalResidual<S> {
        let none = GoalResidual { translation: None, rotation: None, distance: None };
        let translation = |pose: &Se3<S>, p: &Vec3<S>| Some((pose.translation() - *p).norm());
        let rotation = |pose: &Se3<S>, r: &So3<S>| Some((r.inverse() * pose.rotation()).angle());
        match self {
            Self::Pose(link, t) => {
                let pose = &poses[link.index()];
                GoalResidual {
                    translation: translation(pose, &t.translation()),
                    rotation: rotation(pose, &t.rotation()),
                    ..none
                }
            }
            Self::Position(link, p) => {
                GoalResidual { translation: translation(&poses[link.index()], p), ..none }
            }
            Self::Orientation(link, r) => {
                GoalResidual { rotation: rotation(&poses[link.index()], r), ..none }
            }
            Self::Separation { a, b, query, .. } => {
                let at = |anchor: &Anchor| match anchor {
                    Anchor::World => Se3::IDENTITY,
                    Anchor::Link(link) => poses[link.index()],
                };
                let infinity = S::lit(f64::INFINITY);
                let distance = query.0.query(&at(a), &at(b), infinity).map(|c| c.distance);
                GoalResidual { distance, ..none }
            }
        }
    }
}

const fn link(anchor: Anchor) -> Option<JointId> {
    match anchor {
        Anchor::World => None,
        Anchor::Link(link) => Some(link),
    }
}
