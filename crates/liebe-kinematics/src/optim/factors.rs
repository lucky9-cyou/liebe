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
//! | `w (q − q̄)` | `w q'` |

use alloc::boxed::Box;
use alloc::rc::Rc;

use liebe_core::{LieGroup, LieJacobian, Matrix, Scalar, Se3, So3, Vec3, Vector};
use liebe_optim::{Factor, Jacobians, Key, Keys, Values, VarId};

use super::chart::Chart;
use crate::screw::transport;
use crate::tree::{JointId, Tree};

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
        let phi = x[self.variables[j.0]][0];
        let chart = self.charts[j.0];
        (chart.joint(phi), chart.slope(phi))
    }
}

/// The joints that move one link, root first.
pub(crate) struct Branch<S: Scalar> {
    model: Rc<Model<S>>,
    link: JointId,
    path: Box<[JointId]>,
}

impl<S: Scalar> Branch<S> {
    pub(crate) fn new(model: Rc<Model<S>>, link: JointId) -> Self {
        let path = model.tree.path(link).into();
        Self { model, link, path }
    }

    /// The link pose `T = exp(S₁q₁) ⋯ exp(S_k q_k) M`.
    pub(crate) fn pose(&self, x: &Values<S>) -> Se3<S> {
        let tree = &self.model.tree;
        let prefix = self.path.iter().fold(Se3::IDENTITY, |prefix, &j| {
            prefix * tree.screw(j).motion(self.model.joint(x, j).0)
        });
        prefix * tree.home(self.link)
    }

    /// Calls `f(variable, J_b,j q'_j)` for every joint on the branch.
    fn for_each_column(
        &self,
        x: &Values<S>,
        pose: &Se3<S>,
        mut f: impl FnMut(VarId<Coordinate<S>>, Vector<S, 6>),
    ) {
        let tree = &self.model.tree;
        let to_body = pose.inverse();
        let mut prefix = Se3::IDENTITY;
        for &j in &self.path {
            let (q, slope) = self.model.joint(x, j);
            let screw = tree.screw(j);
            f(self.model.variables[j.0], transport(&(to_body * prefix), screw.0) * slope);
            prefix = prefix * screw.motion(q);
        }
    }
}

/// The variables of a branch, in path order.
pub(crate) struct BranchKeys<'a, S: Scalar>(&'a Branch<S>);

impl<S: Scalar> Keys for BranchKeys<'_, S> {
    fn for_each_key(self, mut f: impl FnMut(Key)) {
        self.0.path.iter().for_each(|j| f(self.0.model.variables[j.0].key()));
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
        self.branch.for_each_column(x, &pose, |variable, column| {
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
        self.branch.for_each_column(x, &pose, |variable, column| {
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
        self.branch.for_each_column(x, &pose, |variable, column| {
            j.set(variable, column_matrix(dlog * column.segment::<3>(3) * self.weight));
        });
    }
}

/// `w (q_j − q̄_j)`, pulling one joint towards its rest value.
pub(crate) struct PriorFactor<S: Scalar> {
    pub(crate) model: Rc<Model<S>>,
    pub(crate) joint: JointId,
    pub(crate) rest: S,
    pub(crate) weight: S,
}

impl<S: Scalar> Factor<S, 1> for PriorFactor<S> {
    fn keys(&self) -> impl Keys {
        self.model.variables[self.joint.0]
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 1> {
        Vector([(self.model.joint(x, self.joint).0 - self.rest) * self.weight])
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 1>) {
        let slope = self.model.joint(x, self.joint).1;
        j.set(self.model.variables[self.joint.0], Matrix([[slope * self.weight]]));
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
