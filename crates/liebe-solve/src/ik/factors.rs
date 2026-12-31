//! Least-squares factors on the joint chart coordinates.
//!
//! Every goal factor sees the joints on its link's [`Branch`], root to link. With
//! `T = T(q(φ))` and the body Jacobian column `J_b,j = Ad_{T⁻¹ P_{j−1}} S_j`, a step in one
//! coordinate moves the link by `T ⊞ (J_b,j q'(φ_j) δ)`, so each Jacobian block is the
//! residual's derivative along that twist times the chart slope:
//!
//! | Residual | Block |
//! | :--- | :--- |
//! | `W r(T)` for a [geometric task](task) | `W (∂r/∂δ) J_b,j q'` |
//! | `w (q − q̄)` | `w q'` |
//! | `w max(0, m − d)` | `−w (g_a · J_b,j^a q' + g_b · J_b,j^b q')`, with `g = ∂d/∂ξ` from the contact |
//!
//! Relative poses and clearances depend on two branches. Shared ancestors get the sum
//! of both contributions, which cancel for relative poses.

use core::cell::Cell;
use std::sync::Arc;

use liebe::kinematics::proximity::Contact;
use liebe::kinematics::{JointId, Tree, task};
use liebe::{Matrix, Scalar, Se3, Vector};

use super::chart::Coordinate;
use super::goal::{Anchor, Query};
use crate::{Factor, Jacobians, Key, Keys, Values, VarId};

/// The shared tree and the variable of every joint in this solve.
pub(crate) struct Model<S: Scalar> {
    pub(crate) tree: Arc<Tree<S>>,
    pub(crate) variables: Box<[VarId<Coordinate<S>>]>,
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
        self.model.tree.kinematics_with(
            link,
            |id| x[self.model.variables[id.index()]].q(),
            |_, _| {},
        )
    }

    /// `W r(T(q(φ)))` from a shared geometric task `(r, ∂r/∂δ)` and diagonal weights.
    pub(super) fn task<const D: usize>(
        self,
        weight: Vector<S, D>,
        task: impl Fn(&Se3<S>) -> (Vector<S, D>, Matrix<S, D, 6>) + 'static,
    ) -> impl Factor<S, D> {
        TaskFactor { branch: self, weight, task }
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
            |id| x[self.model.variables[id.index()]].q(),
            |id, column| {
                let variable = self.model.variables[id.index()];
                f(variable, column * x[variable].slope());
            },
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

/// `W r(T)` for a geometric task under a right increment of the link pose.
struct TaskFactor<S: Scalar, const D: usize, F> {
    branch: Branch<S>,
    weight: Vector<S, D>,
    task: F,
}

impl<S: Scalar, const D: usize, F> Factor<S, D> for TaskFactor<S, D, F>
where
    F: Fn(&Se3<S>) -> (Vector<S, D>, Matrix<S, D, 6>) + 'static,
{
    fn keys(&self) -> impl Keys {
        BranchKeys(&self.branch)
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, D> {
        let (r, _) = (self.task)(&self.branch.pose(x));
        weighted(&self.weight, r)
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, D>) {
        let pose = self.branch.pose(x);
        let (_, derivative) = (self.task)(&pose);
        self.branch.for_each_column(x, |variable, column| {
            j.set(variable, weighted(&self.weight, derivative * column).to_column());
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
        let (r, ..) = task::relative(&self.a.pose(x), &self.b.pose(x), &self.a_from_b);
        weighted(&self.weight, r)
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 6>) {
        let (a, b) = (self.a.pose(x), self.b.pose(x));
        let (_, j_a, j_b) = task::relative(&a, &b, &self.a_from_b);
        for (branch, derivative) in [(&self.a, j_a), (&self.b, j_b)] {
            branch.for_each_column(x, |variable, column| {
                j.add(variable, weighted(&self.weight, derivative * column).to_column());
            });
        }
    }
}

/// `w max(0, m − d)`: keeps two bodies' shapes at least `m` apart.
pub(crate) struct SeparationFactor<S: Scalar> {
    a: Branch<S>,
    b: Branch<S>,
    query: Query<S>,
    margin: S,
    weight: S,
    last: Cell<Option<Separation<S>>>,
}

/// `max(0, m − d)` and the witnesses at the two query poses.
#[derive(Clone, Copy)]
struct Separation<S: Scalar> {
    a: Se3<S>,
    b: Se3<S>,
    gap: S,
    contact: Option<Contact<S>>,
}

impl<S: Scalar> SeparationFactor<S> {
    pub(crate) const fn new(
        a: Branch<S>,
        b: Branch<S>,
        query: Query<S>,
        margin: S,
        weight: S,
    ) -> Self {
        Self { a, b, query, margin, weight, last: Cell::new(None) }
    }

    /// LM requests the residual and Jacobian separately. Key the witnesses by
    /// both poses because rejected trials reuse the same variable storage.
    fn separation(&self, x: &Values<S>) -> Separation<S> {
        let (a, b) = (self.a.pose(x), self.b.pose(x));
        if let Some(last) = self.last.get()
            && last.a == a
            && last.b == b
        {
            return last;
        }
        let contact = self.query.0.query(&a, &b, self.margin);
        let gap = contact.map_or(S::ZERO, |c| hinge(self.margin - c.distance()));
        let separation = Separation { a, b, gap, contact };
        self.last.set(Some(separation));
        separation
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
        Vector([self.separation(x).gap * self.weight])
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 1>) {
        let Separation { a, b, gap, contact: Some(contact) } = self.separation(x) else { return };
        if gap == S::ZERO {
            return;
        }
        let [ga, gb] = contact.gradient(&a, &b);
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
    pub(crate) variable: VarId<Coordinate<S>>,
    pub(crate) rest: S,
    pub(crate) weight: S,
}

impl<S: Scalar> Factor<S, 1> for PriorFactor<S> {
    fn keys(&self) -> impl Keys {
        self.variable
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        Vector([(x[self.variable].q() - self.rest) * self.weight])
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 1>) {
        let slope = x[self.variable].slope();
        j.set(self.variable, Matrix([[slope * self.weight]]));
    }
}

#[inline(always)]
fn weighted<S: Scalar, const R: usize>(w: &Vector<S, R>, r: Vector<S, R>) -> Vector<S, R> {
    w.zip_map(r, |w, r| w * r)
}
