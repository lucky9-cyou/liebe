//! Least-squares factors on the joint chart coordinates.
//!
//! Every goal factor sees the joints on its link's [`Branch`], root to link. With
//! `T = T(q(φ))` and the body Jacobian column `J_b,j = Ad_{T⁻¹ P_{j−1}} S_j`, a step in one
//! coordinate moves the link by `T ⊞ (J_b,j q'(φ_j) δ)`, so each Jacobian block is the
//! residual's derivative along that twist times the chart slope:
//!
//! | Residual | Block |
//! | :--- | :--- |
//! | `W log(T*⁻¹ T)` | `W J_r⁻¹(e) J_b,j q'` |
//! | `w (p − p*)` | `w R v_j q'`, where `v_j` is the linear part of `J_b,j` |
//! | `w log(R*⁻¹ R)` | `w J_r⁻¹(e) ω_j q'`, where `ω_j` is the angular part |
//! | `W e(T)` for a geometric task | `W (∂e/∂δ) J_b,j q'` |
//! | `w (q − q̄)` | `w q'` |
//! | `w max(0, m − d)` | `−w (g_a · J_b,j^a q' + g_b · J_b,j^b q')`, with `g = ∂d/∂ξ` from the contact |
//!
//! Relative poses and clearances depend on two branches. Shared ancestors get the sum
//! of both contributions, which cancel for relative poses.

use std::boxed::Box;
use std::sync::Arc;

use liebe::kinematics::proximity::Contact;
use liebe::kinematics::{JointId, Tree, task};
use liebe::{LieGroup, LieJacobian, Matrix, Scalar, Se3, So3, Vec3, Vector};

use super::chart::Chart;
use super::goal::{Anchor, Query};
use crate::{Factor, Jacobians, Key, Keys, Values, VarId};

/// A joint variable: its chart coordinate `φ`.
pub(crate) type Coordinate<S> = Vector<S, 1>;

/// The tree, its joint charts and the variable of every joint, shared by all factors.
pub(crate) struct Model<S: Scalar> {
    pub(crate) tree: Tree<S>,
    pub(crate) charts: Box<[Chart<S>]>,
    pub(crate) variables: Box<[VarId<Coordinate<S>>]>,
}

impl<S: Scalar> Model<S> {
    /// The joint value `q_j` and slope `q'_j` at the current coordinates.
    #[inline]
    fn joint(&self, x: &Values<S>, j: JointId) -> (S, S) {
        let phi = x[self.variables[j.index()]][0];
        let chart = self.charts[j.index()];
        (chart.joint(phi), chart.slope(phi))
    }
}

/// The joints that move one link, root first; no joints for the world.
pub(crate) struct Branch<S: Scalar> {
    model: Arc<Model<S>>,
    link: Option<JointId>,
    path: Box<[JointId]>,
}

impl<S: Scalar> Branch<S> {
    pub(crate) fn new(model: Arc<Model<S>>, link: JointId) -> Self {
        let path = model.tree.path(link).into();
        Self { model, link: Some(link), path }
    }

    /// The branch of a link, or the empty branch of the world.
    pub(crate) fn of(model: Arc<Model<S>>, anchor: Anchor) -> Self {
        match anchor {
            Anchor::Link(link) => Self::new(model, link),
            Anchor::World => Self { model, link: None, path: Box::new([]) },
        }
    }

    /// The link pose `T = exp(S₁q₁) ⋯ exp(S_k q_k) M`; the identity for the world.
    pub(crate) fn pose(&self, x: &Values<S>) -> Se3<S> {
        let Some(link) = self.link else { return Se3::IDENTITY };
        self.model.tree.kinematics_with(link, |id| self.model.joint(x, id).0, |_, _| {})
    }

    /// Calls `f(variable, J_b,j q'_j)` for every joint on the branch.
    pub(super) fn for_each_column(
        &self,
        x: &Values<S>,
        mut f: impl FnMut(VarId<Coordinate<S>>, Vector<S, 6>),
    ) {
        let Some(link) = self.link else { return };
        let _ = self.model.tree.kinematics_with(
            link,
            |id| self.model.joint(x, id).0,
            |id, column| f(self.model.variables[id.index()], column * self.model.joint(x, id).1),
        );
    }
}

/// The variables of a branch, in path order.
pub(crate) struct BranchKeys<'a, S: Scalar>(&'a Branch<S>);

impl<S: Scalar> Keys for BranchKeys<'_, S> {
    fn for_each_key(self, mut f: impl FnMut(Key)) {
        self.0.path.iter().for_each(|j| f(self.0.model.variables[j.index()].key()));
    }
}

/// `W log(T*⁻¹ T)` with `W = diag(w_t I₃, w_r I₃)`.
pub(crate) struct PoseFactor<S: Scalar> {
    pub(crate) branch: Branch<S>,
    pub(crate) target_inverse: Se3<S>,
    pub(crate) weight: Vector<S, 6>,
}

impl<S: Scalar> PoseFactor<S> {
    fn error(&self, pose: &Se3<S>) -> Vector<S, 6> {
        (self.target_inverse * *pose).log()
    }
}

impl<S: Scalar> Factor<S, 6> for PoseFactor<S> {
    fn keys(&self) -> impl Keys {
        BranchKeys(&self.branch)
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 6> {
        weighted(&self.weight, self.error(&self.branch.pose(x)))
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 6>) {
        let pose = self.branch.pose(x);
        let dlog = Se3::right_jacobian_inv(self.error(&pose));
        self.branch.for_each_column(x, |variable, column| {
            j.set(variable, column_matrix(weighted(&self.weight, dlog * column)));
        });
    }
}

/// `w (p − p*)` for the origin of a link.
pub(crate) struct PositionFactor<S: Scalar> {
    pub(crate) branch: Branch<S>,
    pub(crate) target: Vec3<S>,
    pub(crate) weight: S,
}

impl<S: Scalar> Factor<S, 3> for PositionFactor<S> {
    fn keys(&self) -> impl Keys {
        BranchKeys(&self.branch)
    }

    fn residual(&self, x: &Values<S>) -> Vec3<S> {
        (self.branch.pose(x).translation() - self.target) * self.weight
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 3>) {
        let pose = self.branch.pose(x);
        let rotation = pose.rotation();
        self.branch.for_each_column(x, |variable, column| {
            j.set(variable, column_matrix(rotation * column.segment::<3>(0) * self.weight));
        });
    }
}

/// `w log(R*⁻¹ R)` for the orientation of a link.
pub(crate) struct OrientationFactor<S: Scalar> {
    pub(crate) branch: Branch<S>,
    pub(crate) target_inverse: So3<S>,
    pub(crate) weight: S,
}

impl<S: Scalar> OrientationFactor<S> {
    fn error(&self, pose: &Se3<S>) -> Vec3<S> {
        (self.target_inverse * pose.rotation()).log()
    }
}

impl<S: Scalar> Factor<S, 3> for OrientationFactor<S> {
    fn keys(&self) -> impl Keys {
        BranchKeys(&self.branch)
    }

    fn residual(&self, x: &Values<S>) -> Vec3<S> {
        self.error(&self.branch.pose(x)) * self.weight
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 3>) {
        let pose = self.branch.pose(x);
        let dlog = So3::right_jacobian_inv(self.error(&pose));
        self.branch.for_each_column(x, |variable, column| {
            j.set(variable, column_matrix(dlog * column.segment::<3>(3) * self.weight));
        });
    }
}

/// `W e(T)` for a task returning `(e, ∂e/∂δ)` under a right increment of the link pose.
pub(crate) struct TaskFactor<S: Scalar, const D: usize, F> {
    pub(crate) branch: Branch<S>,
    pub(crate) weight: Vector<S, D>,
    pub(crate) task: F,
}

impl<S: Scalar, const D: usize, F> Factor<S, D> for TaskFactor<S, D, F>
where
    F: Fn(&Se3<S>) -> (Vector<S, D>, Matrix<S, D, 6>) + 'static,
{
    fn keys(&self) -> impl Keys {
        BranchKeys(&self.branch)
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, D> {
        let (error, _) = (self.task)(&self.branch.pose(x));
        weighted(&self.weight, error)
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, D>) {
        let pose = self.branch.pose(x);
        let (_, derivative) = (self.task)(&pose);
        self.branch.for_each_column(x, |variable, column| {
            j.set(variable, column_matrix(weighted(&self.weight, derivative * column)));
        });
    }
}

/// `W log((a_from_b)⁻¹ T_a⁻¹ T_b)` with separate translation and rotation weights.
pub(crate) struct RelativeFactor<S: Scalar> {
    pub(crate) a: Branch<S>,
    pub(crate) b: Branch<S>,
    pub(crate) a_from_b: Se3<S>,
    pub(crate) weight: Vector<S, 6>,
}

impl<S: Scalar> Factor<S, 6> for RelativeFactor<S> {
    fn keys(&self) -> impl Keys {
        PairKeys(&self.a, &self.b)
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 6> {
        let (error, ..) = task::relative(&self.a.pose(x), &self.b.pose(x), &self.a_from_b);
        weighted(&self.weight, error)
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 6>) {
        let (a, b) = (self.a.pose(x), self.b.pose(x));
        let (_, j_a, j_b) = task::relative(&a, &b, &self.a_from_b);
        for (branch, derivative) in [(&self.a, j_a), (&self.b, j_b)] {
            branch.for_each_column(x, |variable, column| {
                j.add(variable, column_matrix(weighted(&self.weight, derivative * column)));
            });
        }
    }
}

/// `w max(0, m − d)`: keeps two bodies' shapes at least `m` apart.
pub(crate) struct SeparationFactor<S: Scalar> {
    pub(crate) a: Branch<S>,
    pub(crate) b: Branch<S>,
    pub(crate) query: Query<S>,
    pub(crate) margin: S,
    pub(crate) weight: S,
}

impl<S: Scalar> SeparationFactor<S> {
    /// The contact if it is within the margin, with the two poses.
    fn contact(&self, x: &Values<S>) -> (Se3<S>, Se3<S>, Option<Contact<S>>) {
        let (pa, pb) = (self.a.pose(x), self.b.pose(x));
        let contact = self.query.0.query(&pa, &pb, self.margin);
        (pa, pb, contact)
    }
}

/// The variables of both branches, each once: all of `a`'s, then `b`'s past their shared
/// ancestors.
pub(crate) struct PairKeys<'a, S: Scalar>(pub(super) &'a Branch<S>, pub(super) &'a Branch<S>);

impl<S: Scalar> Keys for PairKeys<'_, S> {
    fn for_each_key(self, mut f: impl FnMut(Key)) {
        let (a, b) = (self.0, self.1);
        let shared = a.path.iter().zip(&b.path).take_while(|(i, j)| i == j).count();
        a.path.iter().chain(&b.path[shared..]).for_each(|j| f(a.model.variables[j.index()].key()));
    }
}

impl<S: Scalar> Factor<S, 1> for SeparationFactor<S> {
    fn keys(&self) -> impl Keys {
        PairKeys(&self.a, &self.b)
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        let gap = self.contact(x).2.map_or(S::ZERO, |c| hinge(self.margin - c.distance));
        Vector([gap * self.weight])
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 1>) {
        let (pa, pb, Some(contact)) = self.contact(x) else { return };
        if hinge(self.margin - contact.distance) == S::ZERO {
            return;
        }
        let [ga, gb] = contact.gradient(&pa, &pb);
        for (branch, g) in [(&self.a, ga), (&self.b, gb)] {
            branch.for_each_column(x, |variable, column| {
                j.add(variable, Matrix([[-self.weight * g.dot(&column)]]));
            });
        }
    }
}

/// `max(0, x)`, but NaN stays NaN instead of passing for "satisfied".
#[inline(always)]
fn hinge<S: Scalar>(x: S) -> S {
    if x <= S::ZERO { S::ZERO } else { x }
}

/// `w (q_j − q̄_j)`, pulling one joint towards its rest value.
pub(crate) struct PriorFactor<S: Scalar> {
    pub(crate) model: Arc<Model<S>>,
    pub(crate) joint: JointId,
    pub(crate) rest: S,
    pub(crate) weight: S,
}

impl<S: Scalar> Factor<S, 1> for PriorFactor<S> {
    fn keys(&self) -> impl Keys {
        self.model.variables[self.joint.index()]
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        Vector([(self.model.joint(x, self.joint).0 - self.rest) * self.weight])
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 1>) {
        let slope = self.model.joint(x, self.joint).1;
        j.set(self.model.variables[self.joint.index()], Matrix([[slope * self.weight]]));
    }
}

#[inline(always)]
fn weighted<S: Scalar, const R: usize>(w: &Vector<S, R>, r: Vector<S, R>) -> Vector<S, R> {
    w.zip_map(r, |w, r| w * r)
}

#[inline(always)]
fn column_matrix<S: Scalar, const R: usize>(c: Vector<S, R>) -> Matrix<S, R, 1> {
    Matrix::from_fn(|i, _| c[i])
}
