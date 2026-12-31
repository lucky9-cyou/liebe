//! Weighted link poses, geometric tasks and clearances between bodies.

use std::fmt;
use std::sync::Arc;

use liebe::kinematics::proximity::DistanceQuery;
use liebe::kinematics::{JointId, task};
use liebe::{LieGroup, Line, Plane, Scalar, Se3, So3, Vec3, Vector};

use super::closed::Closure;
use crate::Loss;
use crate::problem::Term;

/// A goal, with weights and a robust loss.
///
/// Weights multiply the residual (they are square-root information), so the cost scales
/// with their square. Translation and rotation are weighted separately because they carry
/// different units: `weights(1.0, 0.1)` trades one metre against ten radians. A separation
/// goal's residual is a length and uses the translation weight.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct Goal<S: Scalar> {
    pub(crate) target: Target<S>,
    pub(crate) translation_weight: S,
    pub(crate) rotation_weight: S,
    pub(crate) term: Term<S>,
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
    Pose { link: JointId, pose: Se3<S> },
    Closure { a: JointId, b: JointId, closure: Closure<S> },
    Position { link: JointId, position: Vec3<S> },
    Orientation { link: JointId, orientation: So3<S> },
    Axis { link: JointId, local: Vec3<S>, point: Vec3<S>, axis: Vec3<S> },
    LookAt { link: JointId, local: Vec3<S>, target: Vec3<S> },
    OnLine { link: JointId, local: Vec3<S>, line: Line<S> },
    OnPlane { link: JointId, local: Vec3<S>, plane: Plane<S> },
    Separation { a: Anchor, b: Anchor, query: Query<S>, margin: S },
}

/// A shared distance query; compared by identity, since queries need not be comparable.
#[derive(Clone)]
pub(crate) struct Query<S: Scalar>(pub(crate) Arc<dyn DistanceQuery<S> + Send + Sync>);

impl<S: Scalar> PartialEq for Query<S> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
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
        Self::new(Target::Pose { link, pose })
    }

    /// Bring the origin of `link` to `position`, with residual `p − p*`.
    pub const fn position(link: JointId, position: Vec3<S>) -> Self {
        Self::new(Target::Position { link, position })
    }

    /// Turn `link` to `orientation`, with residual `log(R*⁻¹ R)`.
    pub const fn orientation(link: JointId, orientation: So3<S>) -> Self {
        Self::new(Target::Orientation { link, orientation })
    }

    /// Place the origin at `point` and align the link's `+z` direction with `axis`.
    ///
    /// Both inputs are in the world frame. The five residuals leave roll about
    /// `axis` free. Use [`Self::axis_with`] to choose a different local axis.
    pub const fn axis(link: JointId, point: Vec3<S>, axis: Vec3<S>) -> Self {
        Self::axis_with(link, Vec3::new(S::ZERO, S::ZERO, S::ONE), point, axis)
    }

    /// Place the origin at `point` and align `local_axis` to the world direction `axis`.
    ///
    /// The directions must be nonzero. [`task::axis_with`] measures the two projected
    /// cross-product components in radians, distinguishing alignment from reversal.
    pub const fn axis_with(
        link: JointId,
        local_axis: Vec3<S>,
        point: Vec3<S>,
        axis: Vec3<S>,
    ) -> Self {
        Self::new(Target::Axis { link, local: local_axis, point, axis })
    }

    /// Aim the nonzero local `axis` from the link origin at the world point `target`.
    ///
    /// The two angular residuals are undefined if the origin and target coincide.
    pub const fn look_at(link: JointId, axis: Vec3<S>, target: Vec3<S>) -> Self {
        Self::new(Target::LookAt { link, local: axis, target })
    }

    /// Put `local_point` on a finite world line, leaving motion along that line free.
    pub const fn on_line(link: JointId, local_point: Vec3<S>, line: Line<S>) -> Self {
        Self::new(Target::OnLine { link, local: local_point, line })
    }

    /// Put `local_point` on a finite world plane with one signed distance residual.
    pub const fn on_plane(link: JointId, local_point: Vec3<S>, plane: Plane<S>) -> Self {
        Self::new(Target::OnPlane { link, local: local_point, plane })
    }

    /// Keep the pose of `link_b` in `link_a` at `a_from_b`.
    ///
    /// With world poses `T_a` and `T_b`, the six residuals are
    /// `log((a_from_b)⁻¹ T_a⁻¹ T_b)`. A shared motion of both links leaves them
    /// unchanged. Pair this goal with a pose goal on one hand to carry a box.
    pub const fn relative(link_a: JointId, link_b: JointId, a_from_b: Se3<S>) -> Self {
        Self::new(Target::Closure { a: link_a, b: link_b, closure: Closure::Weld(a_from_b) })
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
    /// Each start may query the same pair concurrently. The distance and witnesses must
    /// depend only on the poses and distance bound to keep multistart reproducible.
    ///
    /// # Panics
    /// If both bodies are the world, or `margin` is not finite.
    pub fn separation(
        a: impl Into<Anchor>,
        b: impl Into<Anchor>,
        query: impl DistanceQuery<S> + Send + Sync + 'static,
        margin: S,
    ) -> Self {
        let (a, b) = (a.into(), b.into());
        assert!(a != Anchor::World || b != Anchor::World, "a separation needs a link");
        assert!(margin.is_finite(), "separation margin must be finite");
        Self::new(Target::Separation { a, b, query: Query(Arc::new(query)), margin })
    }

    /// The same goal with one weight for translation and rotation.
    pub fn weight(self, weight: S) -> Self {
        self.weights(weight, weight)
    }

    /// The same goal with separate translation and rotation weights.
    pub fn weights(self, translation: S, rotation: S) -> Self {
        Self { translation_weight: translation, rotation_weight: rotation, ..self }
    }

    /// The same goal under a robust loss, e.g. `Loss::Huber(0.01)` for a target that may be
    /// unreachable or an outlier.
    pub fn loss(self, loss: Loss<S>) -> Self {
        Self { term: Term::Objective(loss), ..self }
    }

    pub(super) const fn new(target: Target<S>) -> Self {
        Self {
            target,
            translation_weight: S::ONE,
            rotation_weight: S::ONE,
            term: Term::Objective(Loss::Squared),
        }
    }
}

/// Unweighted residuals for one goal, with `None` for each unconstrained component.
///
/// A separation goal reports only the signed distance. Other goals report
/// a length, an angle or both.
///
/// ```compile_fail,E0616
/// use liebe_solve::ik::GoalResidual;
///
/// fn negate_length(residual: &mut GoalResidual<f64>) {
///     residual.translation = Some(-1.0);
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_solve::ik::GoalResidual;
///
/// fn replace_angle(residual: &mut GoalResidual<f64>) {
///     residual.rotation = Some(-1.0);
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_solve::ik::GoalResidual;
///
/// fn add_clearance(residual: &mut GoalResidual<f64>) {
///     residual.distance = Some(1.0);
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct GoalResidual<S> {
    translation: Option<S>,
    rotation: Option<S>,
    distance: Option<S>,
}

impl<S: Copy> GoalResidual<S> {
    /// Euclidean position residual, including the distance to a target line or plane.
    pub const fn translation(&self) -> Option<S> {
        self.translation
    }

    /// Angular residual in radians, using only the direction for axis and look-at goals.
    pub const fn rotation(&self) -> Option<S> {
        self.rotation
    }

    /// Signed distance between shapes for a separation goal, negative on penetration.
    pub const fn distance(&self) -> Option<S> {
        self.distance
    }
}

impl<S: Scalar> Target<S> {
    /// The links whose joints this target depends on.
    pub(crate) fn links(&self) -> impl Iterator<Item = JointId> {
        let (first, second) = match self {
            Self::Pose { link, .. }
            | Self::Position { link, .. }
            | Self::Orientation { link, .. }
            | Self::Axis { link, .. }
            | Self::LookAt { link, .. }
            | Self::OnLine { link, .. }
            | Self::OnPlane { link, .. } => (Some(*link), None),
            Self::Closure { a, b, .. } => (Some(*a), Some(*b)),
            Self::Separation { a, b, .. } => (link(*a), link(*b)),
        };
        first.into_iter().chain(second)
    }

    /// The unweighted residual at the link poses `poses`.
    pub(crate) fn residual(&self, poses: &[Se3<S>]) -> GoalResidual<S> {
        let none = GoalResidual { translation: None, rotation: None, distance: None };
        let translation = |pose: &Se3<S>, p: &Vec3<S>| {
            let (r, _) = task::position(pose, *p);
            Some(r.scaled_norm())
        };
        let rotation = |pose: &Se3<S>, target: &So3<S>| {
            let (r, _) = task::orientation(pose, target);
            Some(r.scaled_norm())
        };
        let pose_residual = |pose: &Se3<S>, target: &Se3<S>| GoalResidual {
            translation: translation(pose, &target.translation()),
            rotation: rotation(pose, &target.rotation()),
            ..none
        };
        match self {
            Self::Pose { link, pose } => pose_residual(&poses[link.index()], pose),
            Self::Closure { a, b, closure } => {
                let (a, b) = (&poses[a.index()], &poses[b.index()]);
                // Report physical gaps, independent of the ALM row scaling.
                let gap = match closure {
                    Closure::Ball(points) => points.distance(a, b),
                    Closure::Rod(points, length) => (points.distance(a, b) - *length).abs(),
                    Closure::Weld(target) => return pose_residual(&(a.inverse() * *b), target),
                };
                GoalResidual { translation: Some(gap), ..none }
            }
            Self::Position { link, position } => {
                GoalResidual { translation: translation(&poses[link.index()], position), ..none }
            }
            Self::Orientation { link, orientation } => {
                GoalResidual { rotation: rotation(&poses[link.index()], orientation), ..none }
            }
            Self::Axis { link, local, point, axis } => {
                let (r, _) = task::axis_with(&poses[link.index()], *local, *point, *axis);
                GoalResidual {
                    translation: Some(r.segment::<3>(0).scaled_norm()),
                    rotation: Some(r.segment::<2>(3).scaled_norm()),
                    ..none
                }
            }
            Self::LookAt { link, local, target } => {
                let (r, _) = task::look_at(&poses[link.index()], *local, *target);
                GoalResidual { rotation: Some(r.scaled_norm()), ..none }
            }
            Self::OnLine { link, local, line } => {
                let (r, _) = task::on_line(&poses[link.index()], *local, *line);
                GoalResidual { translation: Some(r.scaled_norm()), ..none }
            }
            Self::OnPlane { link, local, plane } => {
                let (Vector([distance]), _) = task::on_plane(&poses[link.index()], *local, *plane);
                GoalResidual { translation: Some(distance.abs()), ..none }
            }
            Self::Separation { a, b, query, .. } => {
                let at = |anchor: &Anchor| match anchor {
                    Anchor::World => Se3::IDENTITY,
                    Anchor::Link(link) => poses[link.index()],
                };
                let distance = query.0.query(&at(a), &at(b), S::INFINITY).map(|c| c.distance());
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
