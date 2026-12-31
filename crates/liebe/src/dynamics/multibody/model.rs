//! Recursive Newton–Euler, composite-rigid-body and articulated-body algorithms on a PoE tree.

mod derivatives;
mod floating;

use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Mul;

pub use derivatives::InverseDynamicsDerivatives;
pub use floating::FloatingBase;

use super::{CenterOfMass, Link, SpatialInertia};
use crate::frames::{Frame, Twist, Wrench, frames, power};
use crate::kinematics::{JointId, Tree};
use crate::{LieGroup, Mat3, Matrix, Scalar, Se3, Vec3, Vector};

frames!(
    /// The inertial frame in which gravity and the base pose are specified.
    pub World,
    /// The rigid frame carrying all roots of a multibody tree.
    pub Base,
);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Body<S: Scalar> {
    parent: Option<usize>,
    /// The joint screw in the link frame, `A_i = Ad_{M_i⁻¹} S_i`.
    axis: Twist<Link, S>,
    /// The link frame in its parent's at `q = 0`, `M_{λ,i} = M_λ⁻¹ M_i`.
    offset: Se3<S>,
    inertia: SpatialInertia<S>,
}

/// The rigid-body dynamics of a kinematic [`Tree`]: one [`SpatialInertia`] per link, in the
/// link frame whose pose at `q = 0` is [`Tree::home`].
///
/// Link `i` sits in its parent's frame at `T_{λ,i}(q) = M_{λ,i} exp(A_i q_i)`, which is the
/// tree's space-frame product of exponentials rewritten link by link. Every algorithm runs
/// in these link frames:
///
/// | Method | Computes | Algorithm |
/// | :--- | :--- | :--- |
/// | [`inverse_dynamics`](Self::inverse_dynamics) | `τ = M(q) q̈ + h(q, q̇)` | RNEA |
/// | [`inverse_dynamics_derivatives`](Self::inverse_dynamics_derivatives) | `τ, ∂τ/∂q, ∂τ/∂q̇, ∂τ/∂q̈` | differentiated RNEA |
/// | [`bias_forces`](Self::bias_forces) | `h = C(q, q̇) q̇ + g(q)` | RNEA with `q̈ = 0` |
/// | [`mass_matrix`](Self::mass_matrix) | `M(q)` | CRBA |
/// | [`forward_dynamics`](Self::forward_dynamics) | `q̈ = M⁻¹(τ − h)` | ABA, `O(n)` |
/// | [`centroidal`](Self::centroidal) | `h_G = A_G(q) q̇`, CCRBI | composite inertias |
///
/// Twists are `[v; ω]` and wrenches `[f; τ]`, so `Vᵀ F` is power. Gravity enters as an
/// acceleration of the space frame, `[−g; 0]`.
///
/// The `_into` variants take a [`Workspace`] and write into caller buffers, so a control
/// loop allocates nothing.
///
/// ```
/// use liebe::dynamics::multibody::{Link, Multibody, SpatialInertia};
/// use liebe::frames::{Wrench, power};
/// use liebe::kinematics::{Screw, Tree, TreeError};
/// use liebe::{Se3, Vec3};
///
/// let mut tree = Tree::new();
/// let x = Vec3::new(1.0, 0.0, 0.0);
/// let slide = tree.add(None, Screw::prismatic(x), Se3::IDENTITY)?;
/// let cart = SpatialInertia::point(2.0, Vec3::zeros());
/// let model = Multibody::new(&tree, &[cart], Vec3::zeros());
/// let push = Wrench::<Link>::from_load(x * 6.0, Vec3::zeros());
/// let mut workspace = model.workspace();
/// let mut acceleration = [0.0];
/// model.forward_dynamics_into(
///     &mut workspace, &[0.0], &[0.5], &[0.0], Some(&[push]), &mut acceleration,
/// );
/// assert_eq!(acceleration, [3.0]);
/// assert_eq!(power(model.axis(slide) * 0.5, push), 3.0);
/// # Ok::<(), TreeError>(())
/// ```
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct Multibody<S: Scalar> {
    bodies: Vec<Body<S>>,
    gravity: Vec3<S>,
}

/// Scratch buffers for the `_into` methods of a [`Multibody`] or [`FloatingBase`].
#[must_use]
#[derive(Clone, Debug)]
pub struct Workspace<S: Scalar> {
    placements: Vec<Placement<Link, Link, S>>,
    base_from_link: Vec<Placement<Base, Link, S>>,
    velocity: Vec<Twist<Link, S>>,
    acceleration: Vec<Twist<Link, S>>,
    force: Vec<Wrench<Link, S>>,
    bias: Vec<Wrench<Link, S>>,
    /// ABA inertias, link compliances and RNEA velocity responses have disjoint lifetimes.
    operators: Vec<Matrix<S, 6, 6>>,
    projected: Vec<Wrench<Link, S>>,
    pivot: Vec<S>,
    residual: Vec<S>,
    composite: Vec<SpatialInertia<S>>,
}

/// The centroidal momentum of a [`Multibody`], about its centre of mass in a frame aligned
/// with the space frame.
///
/// Moving the origin would also change the angular momentum and inertia.
///
/// ```compile_fail,E0616
/// # use liebe::{Vec3, dynamics::multibody::Centroidal};
/// # fn move_origin(mut result: Centroidal<f64>) {
/// result.center_of_mass = Vec3::zeros();
/// # }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Centroidal<S: Scalar> {
    center_of_mass: Vec3<S>,
    momentum: Wrench<CenterOfMass, S>,
    inertia: SpatialInertia<S>,
}

impl<S: Scalar> Centroidal<S> {
    /// The centre of mass, space frame.
    pub const fn center_of_mass(&self) -> Vec3<S> {
        self.center_of_mass
    }

    /// The momentum `h_G = [linear; angular]` about the centre of mass.
    pub const fn momentum(&self) -> Wrench<CenterOfMass, S> {
        self.momentum
    }

    /// The composite rigid-body inertia about the centre of mass (CCRBI).
    pub const fn inertia(&self) -> SpatialInertia<S> {
        self.inertia
    }
}

impl<S: Scalar> Multibody<S> {
    /// The dynamics of `tree` with link inertias `inertias[i]` (link frames) under the
    /// space-frame gravity `gravity`, for example `[0, 0, −9.81]`.
    ///
    /// Imported trees supply the local joint axes and offsets directly. For space-frame
    /// inputs, precision in short lever arms depends on the distance to the origin.
    ///
    /// # Panics
    ///
    /// If there is not exactly one inertia per joint.
    pub fn new(tree: &Tree<S>, inertias: &[SpatialInertia<S>], gravity: Vec3<S>) -> Self {
        assert_eq!(inertias.len(), tree.len(), "one inertia per link");
        let bodies = tree
            .joints()
            .map(|joint| {
                let (axis, offset) = tree.local_joint(joint);
                Body {
                    parent: tree.parent(joint).map(JointId::index),
                    axis: Twist::new(axis.twist()),
                    offset,
                    inertia: inertias[joint.index()],
                }
            })
            .collect();
        Self { bodies, gravity }
    }

    /// Number of joints, which is also the length of `q`.
    pub const fn len(&self) -> usize {
        self.bodies.len()
    }

    /// The model has no joints.
    pub const fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// The space-frame gravity.
    pub const fn gravity(&self) -> Vec3<S> {
        self.gravity
    }

    /// The inertia of link `joint`, in its link frame.
    ///
    /// # Panics
    ///
    /// If `joint` is outside this model.
    pub fn inertia(&self, joint: JointId) -> SpatialInertia<S> {
        self.bodies[joint.index()].inertia
    }

    /// The joint screw `A_i` of `joint` in its link frame.
    ///
    /// # Panics
    ///
    /// If `joint` is outside this model.
    pub fn axis(&self, joint: JointId) -> Twist<Link, S> {
        self.bodies[joint.index()].axis
    }

    /// Fresh scratch buffers sized for this model.
    pub fn workspace(&self) -> Workspace<S> {
        let n = self.len();
        Workspace {
            placements: vec![Placement::IDENTITY; n],
            base_from_link: vec![Placement::IDENTITY; n],
            velocity: vec![Twist::ZERO; n],
            acceleration: vec![Twist::ZERO; n],
            force: vec![Wrench::ZERO; n],
            bias: vec![Wrench::ZERO; n],
            operators: vec![Matrix::zeros(); n],
            projected: vec![Wrench::ZERO; n],
            pivot: vec![S::ZERO; n],
            residual: vec![S::ZERO; n],
            composite: vec![SpatialInertia::ZERO; n],
        }
    }

    /// The joint torques `τ` producing `q̈` at `(q, q̇)` under gravity and the external
    /// wrenches `external[i]` acting on each link (link frame, at the link origin).
    ///
    /// Recursive Newton–Euler: velocities and accelerations go root to leaves,
    /// `V_i = X_i V_λ + A_i q̇_i` and `V̇_i = X_i V̇_λ + [V_i, A_i q̇_i] + A_i q̈_i` with
    /// `X_i = Ad_{T_{i,λ}}`; wrenches come back, `F_i = G_i V̇_i − ad_{V_i}ᵀ G_i V_i − F_i^ext
    /// + Σ_children X_cᵀ F_c`, and `τ_i = A_iᵀ F_i`.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len) or the workspace is too small.
    pub fn inverse_dynamics_into(
        &self,
        ws: &mut Workspace<S>,
        q: &[S],
        qd: &[S],
        qdd: &[S],
        external: Option<&[Wrench<Link, S>]>,
        tau: &mut [S],
    ) {
        let root = (Twist::ZERO, self.root_acceleration());
        self.rnea(ws, root, q, qd, Some(qdd), external, tau);
    }

    /// Propagate a prescribed root motion down the tree and return link wrenches up it.
    fn rnea(
        &self,
        ws: &mut Workspace<S>,
        root: (Twist<Link, S>, Twist<Link, S>),
        q: &[S],
        qd: &[S],
        qdd: Option<&[S]>,
        external: Option<&[Wrench<Link, S>]>,
        tau: &mut [S],
    ) {
        self.check(&[q.len(), qd.len(), tau.len()]);
        if let Some(qdd) = qdd {
            self.check(&[qdd.len()]);
        }
        if let Some(f) = external {
            self.check(&[f.len()]);
        }
        for (i, body) in self.bodies.iter().enumerate() {
            let placement = self.place(i, q[i]);
            let (v_parent, a_parent) =
                body.parent.map_or(root, |p| (ws.velocity[p], ws.acceleration[p]));
            let joint_velocity = body.axis * qd[i];
            let v = placement.twist_to_child(&v_parent) + joint_velocity;
            let a = placement.twist_to_child(&a_parent)
                + bracket(&v, &joint_velocity)
                + body.axis * qdd.map_or(S::ZERO, |a| a[i]);
            let mut f = body.inertia.momentum(&a) + bracket_dual(&v, &body.inertia.momentum(&v));
            if let Some(external) = external {
                f -= external[i];
            }
            (ws.placements[i], ws.velocity[i], ws.acceleration[i], ws.force[i]) =
                (placement, v, a, f);
        }
        for (i, body) in self.bodies.iter().enumerate().rev() {
            tau[i] = power(body.axis, ws.force[i]);
            if let Some(p) = body.parent {
                let transmitted = ws.placements[i].wrench_to_parent(&ws.force[i]);
                ws.force[p] += transmitted;
            }
        }
    }

    /// [`inverse_dynamics_into`](Self::inverse_dynamics_into) without external wrenches.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn inverse_dynamics(&self, q: &[S], qd: &[S], qdd: &[S]) -> Vec<S> {
        let mut tau = vec![S::ZERO; self.len()];
        self.inverse_dynamics_into(&mut self.workspace(), q, qd, qdd, None, &mut tau);
        tau
    }

    /// The bias torques `h(q, q̇) = C(q, q̇) q̇ + g(q)`: inverse dynamics at `q̈ = 0`.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn bias_forces(&self, q: &[S], qd: &[S]) -> Vec<S> {
        let mut tau = vec![S::ZERO; self.len()];
        let root = (Twist::ZERO, self.root_acceleration());
        self.rnea(&mut self.workspace(), root, q, qd, None, None, &mut tau);
        tau
    }

    /// The gravity torques `g(q)`: inverse dynamics at rest.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn gravity_torques(&self, q: &[S]) -> Vec<S> {
        let zero = vec![S::ZERO; self.len()];
        self.inverse_dynamics(q, &zero, &zero)
    }

    /// Writes the joint-space mass matrix `M(q)` into `mass` (row-major `n × n`).
    ///
    /// Composite rigid-body algorithm: subtree inertias `I_i^c = G_i + Σ_children X_cᵀ I_c^c
    /// X_c` are accumulated leaves to root, then `M_{ij} = A_jᵀ X_{j←i}ᵀ I_i^c A_i` for each
    /// ancestor `j` of `i`.
    ///
    /// # Panics
    ///
    /// If `q.len() != n`, `mass.len() != n²` or the workspace is too small.
    pub fn mass_matrix_into(&self, ws: &mut Workspace<S>, q: &[S], mass: &mut [S]) {
        self.composite_inertias(ws, q);
        self.joint_mass(ws, mass, false);
    }

    /// Subtree inertias in their link frames at `q`.
    fn composite_inertias(&self, ws: &mut Workspace<S>, q: &[S]) {
        self.check(&[q.len()]);
        for (i, &position) in q.iter().enumerate() {
            ws.placements[i] = self.place(i, position);
        }
        self.accumulate_inertias(ws);
    }

    /// `Iᶜ_i = G_i + Σ X_cᵀ Iᶜ_c X_c` for the placements already in the workspace.
    fn accumulate_inertias(&self, ws: &mut Workspace<S>) {
        self.accumulate_inertias_with(ws, core::convert::identity);
    }

    /// The CRBA needs the full inertia, the rank test only its diagonal at each link.
    fn accumulate_inertias_with(
        &self,
        ws: &mut Workspace<S>,
        project: impl Fn(SpatialInertia<S>) -> SpatialInertia<S>,
    ) {
        for (i, body) in self.bodies.iter().enumerate() {
            ws.composite[i] = body.inertia;
        }
        for (i, body) in self.bodies.iter().enumerate().rev() {
            ws.composite[i] = project(ws.composite[i]);
            if let Some(p) = body.parent {
                let moved = ws.placements[i].inertia_to_parent(&ws.composite[i]);
                ws.composite[p] += moved;
            }
        }
    }

    /// Each column carries `Iᶜ_i A_i` up the ancestor chain, including the free base if present.
    fn joint_mass(&self, ws: &Workspace<S>, mass: &mut [S], floating: bool) {
        let offset = if floating { 6 } else { 0 };
        let n = offset + self.len();
        assert_eq!(mass.len(), n * n, "mass matrix needs n² entries");
        // CRBA visits ancestor pairs only. Separate branches have zero coupling.
        mass.fill(S::ZERO);
        for (i, body) in self.bodies.iter().enumerate() {
            let col = i + offset;
            let mut f = ws.composite[i].momentum(&body.axis);
            mass[col * n + col] = power(body.axis, f);
            let mut j = i;
            while let Some(p) = self.bodies[j].parent {
                f = ws.placements[j].wrench_to_parent(&f);
                let entry = power(self.bodies[p].axis, f);
                let row = p + offset;
                (mass[col * n + row], mass[row * n + col]) = (entry, entry);
                j = p;
            }
            if floating {
                let base = ws.placements[j].wrench_to_parent(&f);
                for (row, &entry) in base.get().iter().enumerate() {
                    (mass[col * n + row], mass[row * n + col]) = (entry, entry);
                }
            }
        }
    }

    /// The joint-space mass matrix `M(q)`, row-major `n × n`.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn mass_matrix(&self, q: &[S]) -> Vec<S> {
        let n = self.len();
        let mut mass = vec![S::ZERO; n * n];
        self.mass_matrix_into(&mut self.workspace(), q, &mut mass);
        mass
    }

    /// The joint accelerations `q̈` produced by the torques `τ` at `(q, q̇)` under gravity and
    /// `external` link wrenches.
    ///
    /// Articulated-body algorithm, `O(n)`: velocities and bias wrenches go root to leaves;
    /// articulated inertias `I^A` are condensed leaves to root with `U = I^A A`,
    /// `D = Aᵀ U`, `u = τ − Aᵀ p^A`; accelerations come back down,
    /// `q̈ = (u − Uᵀ(X a_λ + c)) / D`.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len) or the workspace is too small.
    pub fn forward_dynamics_into(
        &self,
        ws: &mut Workspace<S>,
        q: &[S],
        qd: &[S],
        tau: &[S],
        external: Option<&[Wrench<Link, S>]>,
        qdd: &mut [S],
    ) {
        self.check(&[qdd.len()]);
        self.articulated_bodies(ws, Twist::ZERO, q, qd, tau, external);
        self.joint_accelerations(ws, self.root_acceleration(), qdd);
    }

    /// The first two ABA passes leave the root bodies ready for a fixed or free base.
    fn articulated_bodies(
        &self,
        ws: &mut Workspace<S>,
        root_velocity: Twist<Link, S>,
        q: &[S],
        qd: &[S],
        tau: &[S],
        external: Option<&[Wrench<Link, S>]>,
    ) {
        self.check(&[q.len(), qd.len(), tau.len()]);
        if let Some(f) = external {
            self.check(&[f.len()]);
        }
        for (i, body) in self.bodies.iter().enumerate() {
            let placement = self.place(i, q[i]);
            let v_parent = body.parent.map_or(root_velocity, |p| ws.velocity[p]);
            let joint_velocity = body.axis * qd[i];
            let v = placement.twist_to_child(&v_parent) + joint_velocity;
            let mut bias = bracket_dual(&v, &body.inertia.momentum(&v));
            if let Some(external) = external {
                bias -= external[i];
            }
            ws.placements[i] = placement;
            ws.velocity[i] = v;
            // `acceleration` holds the velocity-product term `c_i = [V_i, A_i q̇_i]` until the
            // last pass overwrites it.
            ws.acceleration[i] = bracket(&v, &joint_velocity);
            ws.bias[i] = bias;
            ws.operators[i] = body.inertia.to_matrix();
        }
        for (i, body) in self.bodies.iter().enumerate().rev() {
            let projected = ws.articulated(i) * body.axis;
            let pivot = power(body.axis, projected);
            let residual = tau[i] - power(body.axis, ws.bias[i]);
            (ws.projected[i], ws.pivot[i], ws.residual[i]) = (projected, pivot, residual);
            if let Some(p) = body.parent {
                let (inertia, bias) = ws.transmitted(i);
                ws.operators[p] += inertia;
                ws.bias[p] += bias;
            }
        }
    }

    /// Check each Schur pivot `1 / (M⁻¹)_ii` with that coordinate eliminated last.
    ///
    /// The outward pass reuses the articulated inertias for link compliances,
    /// so the root wrench and inertia must already have been transmitted.
    pub(crate) fn has_resolved_pivots(
        &self,
        ws: &mut Workspace<S>,
        base_compliance: Matrix<S, 6, 6>,
    ) -> bool {
        // d_i,k = G_i,kk + Σ_c Σ_l X_c,lk² d_c,l, without parallel-axis cancellation.
        self.accumulate_inertias_with(ws, SpatialInertia::diagonal);
        for (i, body) in self.bodies.iter().enumerate() {
            let d = ws.pivot[i];
            if !d.is_finite() || d <= S::ZERO {
                return false;
            }
            let axis = body.axis.into_inner();
            let diagonal = ws.composite[i].to_matrix();
            let scale = (0..6).fold(S::ZERO, |sum, k| sum + axis[k].squared() * diagonal[k][k]);

            let parent = body.parent.map_or(base_compliance, |p| ws.operators[p]);
            let x = ws.placements[i].twist_to_child_matrix();
            let p = x * parent * x.transpose();
            let u = ws.projected[i].get().map(|entry| entry / d);
            let compliance = S::ONE / d + u.dot(&(p * u));
            if !resolved_pivot(compliance, scale) {
                return false;
            }
            // A link inherits its parent's compliance through I − A uᵀ and adds its own.
            let projection = Matrix::identity() - axis.outer(&u);
            ws.operators[i] =
                projection * p * projection.transpose() + axis.outer(&axis) * (S::ONE / d);
        }
        true
    }

    /// ABA back substitution from the known root acceleration, including gravity.
    fn joint_accelerations(&self, ws: &mut Workspace<S>, root: Twist<Link, S>, qdd: &mut [S]) {
        for (i, body) in self.bodies.iter().enumerate() {
            let a_parent = body.parent.map_or(root, |p| ws.acceleration[p]);
            let a = ws.placements[i].twist_to_child(&a_parent) + ws.acceleration[i];
            qdd[i] = (ws.residual[i] - power(a, ws.projected[i])) / ws.pivot[i];
            ws.acceleration[i] = a + body.axis * qdd[i];
        }
    }

    /// [`forward_dynamics_into`](Self::forward_dynamics_into) without external wrenches.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn forward_dynamics(&self, q: &[S], qd: &[S], tau: &[S]) -> Vec<S> {
        let mut qdd = vec![S::ZERO; self.len()];
        self.forward_dynamics_into(&mut self.workspace(), q, qd, tau, None, &mut qdd);
        qdd
    }

    /// The centroidal momentum at `(q, q̇)`, writing the columns of the centroidal momentum
    /// matrix `A_G(q)` into `matrix`, so that `h_G = A_G q̇`.
    ///
    /// Column `k` is the momentum of joint `k`'s subtree moving with joint `k`'s space-frame
    /// screw: `I_k^c J_k`, shifted from the space origin to the centre of mass.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len) or the workspace is too small.
    pub fn centroidal_into(
        &self,
        ws: &mut Workspace<S>,
        q: &[S],
        qd: &[S],
        matrix: &mut [Wrench<CenterOfMass, S>],
    ) -> Centroidal<S> {
        self.check(&[q.len(), qd.len(), matrix.len()]);
        let total = self.base_composites(ws, q, SpatialInertia::ZERO);
        let com = total.center_of_mass();
        let com_from_base = Placement::new(Mat3::identity(), -com);
        let momentum = self.joint_momentum(ws, &com_from_base, qd, matrix);
        Centroidal {
            center_of_mass: com,
            momentum,
            inertia: com_from_base.inertia_to_parent(&total),
        }
    }

    /// Composite inertias in the common base frame, before shifting the origin to the COM.
    fn base_composites(
        &self,
        ws: &mut Workspace<S>,
        q: &[S],
        mut total: SpatialInertia<S>,
    ) -> SpatialInertia<S> {
        for (i, body) in self.bodies.iter().enumerate() {
            let base_from_link = self.base_from_link(i, q[i], &ws.base_from_link);
            ws.base_from_link[i] = base_from_link;
            ws.composite[i] = base_from_link.inertia_to_parent(&body.inertia);
        }
        for (i, body) in self.bodies.iter().enumerate().rev() {
            if let Some(p) = body.parent {
                let subtree = ws.composite[i];
                ws.composite[p] += subtree;
            }
        }
        for i in self.roots() {
            total += ws.composite[i];
        }
        total
    }

    /// Joint columns of `A_G` and their contribution to `h_G`.
    fn joint_momentum(
        &self,
        ws: &Workspace<S>,
        com_from_base: &Placement<CenterOfMass, Base, S>,
        qd: &[S],
        matrix: &mut [Wrench<CenterOfMass, S>],
    ) -> Wrench<CenterOfMass, S> {
        let mut momentum = Wrench::ZERO;
        for (i, body) in self.bodies.iter().enumerate() {
            let screw = ws.base_from_link[i].twist_to_parent(&body.axis);
            matrix[i] = com_from_base.wrench_to_parent(&ws.composite[i].momentum(&screw));
            momentum += matrix[i] * qd[i];
        }
        momentum
    }

    /// The centroidal momentum and the columns of `A_G(q)`.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn centroidal(&self, q: &[S], qd: &[S]) -> (Centroidal<S>, Vec<Wrench<CenterOfMass, S>>) {
        let mut matrix = vec![Wrench::ZERO; self.len()];
        let centroidal = self.centroidal_into(&mut self.workspace(), q, qd, &mut matrix);
        (centroidal, matrix)
    }

    /// The kinetic energy `½ q̇ᵀ M(q) q̇ = Σ ½ V_iᵀ G_i V_i`.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn kinetic_energy(&self, q: &[S], qd: &[S]) -> S {
        self.check(&[q.len(), qd.len()]);
        let mut velocity = vec![Twist::ZERO; self.len()];
        self.link_energy(q, qd, Twist::ZERO, &mut velocity)
    }

    /// The sum of the kinetic energies of all moving links.
    fn link_energy(
        &self,
        q: &[S],
        qd: &[S],
        root: Twist<Link, S>,
        velocity: &mut [Twist<Link, S>],
    ) -> S {
        let mut energy = S::ZERO;
        for (i, body) in self.bodies.iter().enumerate() {
            let v_parent = body.parent.map_or(root, |p| velocity[p]);
            velocity[i] = self.place(i, q[i]).twist_to_child(&v_parent) + body.axis * qd[i];
            energy += body.inertia.kinetic_energy(&velocity[i]);
        }
        energy
    }

    /// The gravitational potential energy `−Σ m_i g · c_i`, zero at the space origin.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    pub fn potential_energy(&self, q: &[S]) -> S {
        self.potential_energy_with_base(q, Se3::IDENTITY, SpatialInertia::ZERO)
    }

    /// `Uᵢ = −mᵢ g·p − mᵢ g_B·pᵢ − g_B·(Rᵢ hᵢ)` for each link and the base.
    fn potential_energy_with_base(
        &self,
        q: &[S],
        world_from_base: Se3<S>,
        base: SpatialInertia<S>,
    ) -> S {
        self.check(&[q.len()]);
        let rotation = world_from_base.rotation().to_matrix();
        let offset = world_from_base.translation();
        let gravity = rotation.transpose() * self.gravity;
        let potential = |position: Vec3<S>, mass: S, moment: Vec3<S>| {
            // Project separately so large lateral offsets cannot erase a local displacement.
            let energy = -projected_moment(self.gravity, offset, mass)
                - projected_moment(gravity, position, mass)
                - gravity.dot(&moment);
            if energy.is_finite() {
                return energy;
            }
            // Opposing projections may overflow individually but cancel within this body.
            let world_moment = rotation * (moment + position * mass) + offset * mass;
            -self.gravity.dot(&world_moment)
        };
        let mut energy = potential(Vec3::zeros(), base.mass(), base.first_moment());
        let mut base_from_link = vec![Placement::IDENTITY; self.len()];
        for (i, body) in self.bodies.iter().enumerate() {
            let pose = self.base_from_link(i, q[i], &base_from_link);
            base_from_link[i] = pose;
            energy += potential(
                pose.translation,
                body.inertia.mass(),
                pose.rotation * body.inertia.first_moment(),
            );
        }
        energy
    }

    /// `T_{λ,i}(q_i) = M_{λ,i} exp(A_i q_i)`.
    #[inline]
    fn parent_from_link(&self, i: usize, q: S) -> Se3<S> {
        let body = &self.bodies[i];
        body.offset * Se3::exp(body.axis.into_inner() * q)
    }

    #[inline]
    fn place(&self, i: usize, q: S) -> Placement<Link, Link, S> {
        Placement::from(self.parent_from_link(i, q))
    }

    /// `T_{B,i} = T_{B,λ} T_{λ,i}`. A root joint already has the base as its parent.
    #[inline]
    fn base_from_link(
        &self,
        i: usize,
        q: S,
        poses: &[Placement<Base, Link, S>],
    ) -> Placement<Base, Link, S> {
        let relative = self.parent_from_link(i, q);
        match self.bodies[i].parent {
            Some(p) => poses[p] * Placement::from(relative),
            None => Placement::from(relative),
        }
    }

    fn roots(&self) -> impl Iterator<Item = usize> {
        self.bodies.iter().enumerate().filter_map(|(i, body)| body.parent.is_none().then_some(i))
    }

    /// Gravity as an upward acceleration of the space frame, `[−g; 0]`.
    #[inline]
    fn root_acceleration(&self) -> Twist<Link, S> {
        Twist::from_velocity(-self.gravity, Vec3::zeros())
    }

    #[inline]
    fn check(&self, lengths: &[usize]) {
        let n = self.len();
        assert!(lengths.iter().all(|&l| l == n), "every slice needs one entry per joint");
    }
}

impl<S: Scalar> Workspace<S> {
    /// The articulated inertia `Iᴬ_i` during the inward pass of ABA.
    #[inline]
    fn articulated(&self, i: usize) -> ArticulatedInertia<S> {
        ArticulatedInertia { matrix: self.operators[i] }
    }

    /// `Iᵃ = Iᴬ − U Uᵀ/D` and `pᵃ = pᴬ + Iᵃ c + U u/D`, both moved to the parent.
    fn transmitted(&self, i: usize) -> (Matrix<S, 6, 6>, Wrench<Link, S>) {
        let (projected, pivot) = (self.projected[i], self.pivot[i]);
        let condensed = self.articulated(i).condensed(projected, pivot);
        let bias = self.bias[i]
            + condensed * self.acceleration[i]
            + projected * (self.residual[i] / pivot);
        let placement = &self.placements[i];
        (placement.operator_to_parent(condensed.matrix), placement.wrench_to_parent(&bias))
    }
}

/// A subtree's inertia at its root link after eliminating the descendant joints.
#[must_use]
#[derive(Clone, Copy)]
struct ArticulatedInertia<S: Scalar> {
    matrix: Matrix<S, 6, 6>,
}

impl<S: Scalar> ArticulatedInertia<S> {
    /// `Iᵃ = Iᴬ − U Uᵀ/D` without squaring the inertia scale or rounding `D/D` away from one.
    fn condensed(self, projected: Wrench<Link, S>, mut d: S) -> Self {
        let mut u = projected.into_inner();
        if d < S::MIN_POSITIVE {
            // A subnormal pivot can overflow U/D. Both rescalings are exact powers of two.
            u *= S::ONE / S::MIN_POSITIVE.sqrt();
            d /= S::MIN_POSITIVE;
        }
        let ratio = u.map(|entry| entry / d);
        // Divide the larger entry to keep symmetry and avoid underflow in the smaller ratio.
        let update = Matrix::from_fn(|i, j| {
            if u[i].abs() >= u[j].abs() { ratio[i] * u[j] } else { ratio[j] * u[i] }
        });
        Self { matrix: self.matrix - update }
    }
}

/// `F = Iᴬ a` is the inertial part of the subtree wrench.
impl<S: Scalar> Mul<Twist<Link, S>> for ArticulatedInertia<S> {
    type Output = Wrench<Link, S>;

    #[inline]
    fn mul(self, a: Twist<Link, S>) -> Self::Output {
        Wrench::new(self.matrix * a.into_inner())
    }
}

/// `m (g·p)` avoids forming moments perpendicular to gravity.
fn projected_moment<S: Scalar>(gravity: Vec3<S>, position: Vec3<S>, mass: S) -> S {
    // Only rescale tiny products. A zero from cancellation should stay zero.
    if mass > S::ONE && gravity.map(S::abs).dot(&position.map(S::abs)) < S::MIN_POSITIVE {
        // Scaling the smaller factor avoids overflow on unrelated axes.
        let Vector([x, y, z]) = gravity.zip_map(position, |g, p| {
            if g.abs() < p.abs() { (mass * g) * p } else { (mass * p) * g }
        });
        return x + y + z;
    }
    mass * gravity.dot(&position)
}

/// Two six-term products set the roundoff scale for an articulated inertia projection.
fn resolved_pivot<S: Scalar>(compliance: S, scale: S) -> bool {
    compliance.is_finite()
        && compliance > S::ZERO
        && scale > S::ZERO
        && S::ONE / compliance > S::lit(12.0) * S::EPSILON * scale
}

/// The Lie bracket of twists, `[V, W] = ad_V W = [ω × w + v × ω_w; ω × ω_w]`.
#[inline(always)]
pub fn bracket<F: Frame, S: Scalar>(v: &Twist<F, S>, w: &Twist<F, S>) -> Twist<F, S> {
    let (lin, ang) = (v.linear(), v.angular());
    Twist::from_velocity(ang.cross(&w.linear()) + lin.cross(&w.angular()), ang.cross(&w.angular()))
}

/// The dual bracket on a wrench, `−ad_Vᵀ F = [ω × f; v × f + ω × τ]` (Featherstone's `V ×* F`).
#[inline(always)]
pub fn bracket_dual<F: Frame, S: Scalar>(v: &Twist<F, S>, f: &Wrench<F, S>) -> Wrench<F, S> {
    let (lin, ang) = (v.linear(), v.angular());
    Wrench::from_load(ang.cross(&f.force()), lin.cross(&f.force()) + ang.cross(&f.torque()))
}

/// A rigid placement `T_{p,c} = (R, p)` of a child frame in its parent, with the rotation as a
/// matrix so the spatial transforms below cost a few matrix–vector products.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Placement<Dst: Frame, Src: Frame, S: Scalar> {
    rotation: Mat3<S>,
    translation: Vec3<S>,
    frames: PhantomData<fn(Src) -> Dst>,
}

impl<Dst: Frame, Src: Frame, S: Scalar> From<Se3<S>> for Placement<Dst, Src, S> {
    #[inline]
    fn from(pose: Se3<S>) -> Self {
        Self::new(pose.rotation().to_matrix(), pose.translation())
    }
}

/// `(R₂, t₂) (R₁, t₁) = (R₂ R₁, R₂ t₁ + t₂)`.
impl<A: Frame, B: Frame, C: Frame, S: Scalar> Mul<Placement<B, A, S>> for Placement<C, B, S> {
    type Output = Placement<C, A, S>;

    #[inline]
    fn mul(self, rhs: Placement<B, A, S>) -> Self::Output {
        Placement::new(
            self.rotation * rhs.rotation,
            self.rotation * rhs.translation + self.translation,
        )
    }
}

impl<Dst: Frame, Src: Frame, S: Scalar> Placement<Dst, Src, S> {
    const IDENTITY: Self = Self {
        rotation: Matrix([
            [S::ONE, S::ZERO, S::ZERO],
            [S::ZERO, S::ONE, S::ZERO],
            [S::ZERO, S::ZERO, S::ONE],
        ]),
        translation: Vec3::zeros(),
        frames: PhantomData,
    };

    #[inline]
    const fn new(rotation: Mat3<S>, translation: Vec3<S>) -> Self {
        Self { rotation, translation, frames: PhantomData }
    }

    /// `Ad_{T_{c,p}} V = [Rᵀ(v − p × ω); Rᵀ ω]`: a parent-frame twist seen in the child.
    #[inline]
    fn twist_to_child(&self, twist: &Twist<Dst, S>) -> Twist<Src, S> {
        let (v, omega) = (twist.linear(), twist.angular());
        let rt = self.rotation.transpose();
        Twist::from_velocity(rt * (v - self.translation.cross(&omega)), rt * omega)
    }

    /// `Ad_{T_{p,c}} V = [R v + p × R ω; R ω]`: a child-frame twist seen in the parent.
    #[inline]
    fn twist_to_parent(&self, twist: &Twist<Src, S>) -> Twist<Dst, S> {
        let (v, omega) = (twist.linear(), twist.angular());
        let r_omega = self.rotation * omega;
        Twist::from_velocity(self.rotation * v + self.translation.cross(&r_omega), r_omega)
    }

    /// `Ad_{T_{c,p}}ᵀ F = [R f; R τ + p × R f]`: a child-frame wrench seen in the parent.
    #[inline]
    fn wrench_to_parent(&self, wrench: &Wrench<Src, S>) -> Wrench<Dst, S> {
        let (f, tau) = (wrench.force(), wrench.torque());
        let r_f = self.rotation * f;
        Wrench::from_load(r_f, self.rotation * tau + self.translation.cross(&r_f))
    }

    /// The child-frame inertia seen in the parent.
    #[inline]
    fn inertia_to_parent(&self, inertia: &SpatialInertia<S>) -> SpatialInertia<S> {
        inertia.transported_by(&self.rotation, &self.translation)
    }

    /// `Xᵀ B X` for a linear map from child twists to child wrenches.
    #[inline]
    fn operator_to_parent(&self, operator: Matrix<S, 6, 6>) -> Matrix<S, 6, 6> {
        let x = self.twist_to_child_matrix();
        x.transpose() * operator * x
    }

    /// `X = Ad_{T_{c,p}} = [[Rᵀ, −Rᵀ[p]×], [0, Rᵀ]]` as a matrix, for articulated inertias.
    #[inline]
    fn twist_to_child_matrix(&self) -> Matrix<S, 6, 6> {
        let rt = self.rotation.transpose();
        let mut x = Matrix::zeros();
        x.set_block(0, 0, &rt);
        x.set_block(0, 3, &-(rt * self.translation.skew()));
        x.set_block(3, 3, &rt);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::So3;

    #[test]
    fn placement_product_matches_motor_composition() {
        // Signed axis permutations and dyadic offsets keep both products exact.
        let outer = Se3::new(So3::from_quaternion([0.5; 4]), Vector([2.0, 3.0, -1.0]));
        let inner = Se3::new(So3::from_quaternion([0.0, 0.0, 1.0, 0.0]), Vector([1.0, -0.5, 4.0]));
        let world_from_base = Placement::<World, Base, _>::from(outer);
        let base_from_link = Placement::<Base, Link, _>::from(inner);
        let world_from_link: Placement<World, Link, f64> = world_from_base * base_from_link;
        assert_eq!(world_from_link, Placement::from(outer * inner));
    }

    #[test]
    fn eliminating_an_offset_slider_removes_its_axial_force_and_moment() {
        // At y, a spin about z moves the mass along the free x axis.
        // The uncancelled transverse response is exact although m² would overflow.
        let mass = 2.0_f32.powi(100);
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        let inertia = ArticulatedInertia { matrix: SpatialInertia::point(mass, y).to_matrix() };
        let axis = Twist::from_velocity(x, Vec3::zeros());
        let projected = inertia * axis;
        let condensed = inertia.condensed(projected, power(axis, projected));
        assert_eq!(condensed * axis, Wrench::ZERO);
        assert_eq!(condensed * Twist::from_velocity(Vec3::zeros(), z), Wrench::ZERO);
        let transverse = condensed * Twist::from_velocity(y, Vec3::zeros());
        assert_eq!(transverse, Wrench::from_load(y * mass, Vec3::zeros()));
    }
}
