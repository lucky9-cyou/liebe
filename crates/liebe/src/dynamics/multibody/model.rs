//! Recursive Newton–Euler, composite-rigid-body and articulated-body algorithms on a PoE tree.

mod derivatives;

use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;

pub use derivatives::InverseDynamicsDerivatives;

use super::{CenterOfMass, Link, SpatialInertia};
use crate::frames::{Frame, Twist, Wrench, frames, power};
use crate::kinematics::{JointId, Tree};
use crate::{LieGroup, Mat3, Matrix, Scalar, Se3, Vec3};

frames!(World);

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

/// Scratch buffers for the `_into` methods of one [`Multibody`].
#[must_use]
#[derive(Clone, Debug)]
pub struct Workspace<S: Scalar> {
    placements: Vec<Placement<S>>,
    world: Vec<Placement<S, World, Link>>,
    velocity: Vec<Twist<Link, S>>,
    acceleration: Vec<Twist<Link, S>>,
    force: Vec<Wrench<Link, S>>,
    bias: Vec<Wrench<Link, S>>,
    articulated: Vec<Matrix<S, 6, 6>>,
    projected: Vec<Wrench<Link, S>>,
    pivot: Vec<S>,
    residual: Vec<S>,
    composite: Vec<SpatialInertia<S>>,
}

/// The centroidal momentum of a [`Multibody`], about its centre of mass in a frame aligned
/// with the space frame.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Centroidal<S: Scalar> {
    /// The centre of mass, space frame.
    pub center_of_mass: Vec3<S>,
    /// The momentum `h_G = [linear; angular]` about the centre of mass.
    pub momentum: Wrench<CenterOfMass, S>,
    /// The composite rigid-body inertia about the centre of mass (CCRBI).
    pub inertia: SpatialInertia<S>,
}

impl<S: Scalar> Multibody<S> {
    /// The dynamics of `tree` with link inertias `inertias[i]` (link frames) under the
    /// space-frame gravity `gravity`, for example `[0, 0, −9.81]`.
    ///
    /// # Panics
    ///
    /// If there is not exactly one inertia per joint.
    pub fn new(tree: &Tree<S>, inertias: &[SpatialInertia<S>], gravity: Vec3<S>) -> Self {
        assert_eq!(inertias.len(), tree.len(), "one inertia per link");
        let bodies = tree
            .joints()
            .map(|joint| {
                let home = tree.home(joint);
                let parent = tree.parent(joint);
                let parent_home = parent.map_or(Se3::IDENTITY, |p| tree.home(p));
                Body {
                    parent: parent.map(JointId::index),
                    axis: Twist::new((home.inverse() * tree.screw(joint)).twist()),
                    offset: parent_home.inverse() * home,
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
            world: vec![Placement::IDENTITY; n],
            velocity: vec![Twist::ZERO; n],
            acceleration: vec![Twist::ZERO; n],
            force: vec![Wrench::ZERO; n],
            bias: vec![Wrench::ZERO; n],
            articulated: vec![Matrix::zeros(); n],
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
        self.check(&[q.len(), qd.len(), qdd.len(), tau.len()]);
        if let Some(f) = external {
            self.check(&[f.len()]);
        }
        let root = self.root_acceleration();
        for (i, body) in self.bodies.iter().enumerate() {
            let placement = self.place(i, q[i]);
            let (v_parent, a_parent) =
                body.parent.map_or((Twist::ZERO, root), |p| (ws.velocity[p], ws.acceleration[p]));
            let joint_velocity = body.axis * qd[i];
            let v = placement.twist_to_child(&v_parent) + joint_velocity;
            let a = placement.twist_to_child(&a_parent)
                + bracket(&v, &joint_velocity)
                + body.axis * qdd[i];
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
        self.inverse_dynamics(q, qd, &vec![S::ZERO; self.len()])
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
        let n = self.len();
        self.check(&[q.len()]);
        assert_eq!(mass.len(), n * n, "mass matrix needs n² entries");
        // CRBA visits ancestor pairs only. Separate branches have zero coupling.
        mass.fill(S::ZERO);
        for (i, &position) in q.iter().enumerate() {
            ws.placements[i] = self.place(i, position);
        }
        self.accumulate_inertias(ws);
        for (i, body) in self.bodies.iter().enumerate() {
            let mut f = ws.composite[i].momentum(&body.axis);
            mass[i * n + i] = power(body.axis, f);
            let mut j = i;
            while let Some(p) = self.bodies[j].parent {
                f = ws.placements[j].wrench_to_parent(&f);
                let entry = power(self.bodies[p].axis, f);
                (mass[i * n + p], mass[p * n + i]) = (entry, entry);
                j = p;
            }
        }
    }

    /// `Iᶜ_i = G_i + Σ X_cᵀ Iᶜ_c X_c` for the placements already in the workspace.
    fn accumulate_inertias(&self, ws: &mut Workspace<S>) {
        for (i, body) in self.bodies.iter().enumerate() {
            ws.composite[i] = body.inertia;
        }
        for (i, body) in self.bodies.iter().enumerate().rev() {
            if let Some(p) = body.parent {
                let moved = ws.placements[i].inertia_to_parent(&ws.composite[i]);
                ws.composite[p] += moved;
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
        self.check(&[q.len(), qd.len(), tau.len(), qdd.len()]);
        if let Some(f) = external {
            self.check(&[f.len()]);
        }
        for (i, body) in self.bodies.iter().enumerate() {
            let placement = self.place(i, q[i]);
            let v_parent = body.parent.map_or(Twist::ZERO, |p| ws.velocity[p]);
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
            ws.articulated[i] = body.inertia.to_matrix();
        }
        for (i, body) in self.bodies.iter().enumerate().rev() {
            let projected = Wrench::new(ws.articulated[i] * body.axis.into_inner());
            let pivot = power(body.axis, projected);
            let residual = tau[i] - power(body.axis, ws.bias[i]);
            (ws.projected[i], ws.pivot[i], ws.residual[i]) = (projected, pivot, residual);
            if let Some(p) = body.parent {
                let condensed =
                    ws.articulated[i] - projected.get().outer(projected.get()) * (S::ONE / pivot);
                let bias = ws.bias[i]
                    + Wrench::new(condensed * ws.acceleration[i].into_inner())
                    + projected * (residual / pivot);
                let x = ws.placements[i].twist_to_child_matrix();
                let moved = x.transpose() * condensed * x;
                ws.articulated[p] += moved;
                let transmitted = ws.placements[i].wrench_to_parent(&bias);
                ws.bias[p] += transmitted;
            }
        }
        let root = self.root_acceleration();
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
        for (i, body) in self.bodies.iter().enumerate() {
            let placement = self.place(i, q[i]);
            let world = Placement::world_from_link(body.parent.map(|p| &ws.world[p]), &placement);
            ws.world[i] = world;
            ws.composite[i] = world.inertia_to_parent(&body.inertia);
        }
        for (i, body) in self.bodies.iter().enumerate().rev() {
            if let Some(p) = body.parent {
                let subtree = ws.composite[i];
                ws.composite[p] += subtree;
            }
        }
        let total = self
            .bodies
            .iter()
            .zip(&ws.composite)
            .filter(|(body, _)| body.parent.is_none())
            .fold(SpatialInertia::ZERO, |sum, (_, &c)| sum + c);
        let com = total.center_of_mass();
        let com_from_world = Placement::<S, CenterOfMass, World>::new(Mat3::identity(), -com);
        let mut momentum = Wrench::ZERO;
        for (i, body) in self.bodies.iter().enumerate() {
            let screw = ws.world[i].twist_to_parent(&body.axis);
            matrix[i] = com_from_world.wrench_to_parent(&ws.composite[i].momentum(&screw));
            momentum += matrix[i] * qd[i];
        }
        Centroidal {
            center_of_mass: com,
            momentum,
            inertia: com_from_world.inertia_to_parent(&total),
        }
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
        let mut energy = S::ZERO;
        for (i, body) in self.bodies.iter().enumerate() {
            let v_parent = body.parent.map_or(Twist::ZERO, |p| velocity[p]);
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
        self.check(&[q.len()]);
        let mut world = vec![Placement::IDENTITY; self.len()];
        let mut energy = S::ZERO;
        for (i, body) in self.bodies.iter().enumerate() {
            let placement = self.place(i, q[i]);
            world[i] = Placement::world_from_link(body.parent.map(|p| &world[p]), &placement);
            let moment = world[i].inertia_to_parent(&body.inertia).first_moment();
            energy -= self.gravity.dot(&moment);
        }
        energy
    }

    /// `T_{λ,i}(q_i) = M_{λ,i} exp(A_i q_i)`.
    #[inline]
    fn place(&self, i: usize, q: S) -> Placement<S> {
        let body = &self.bodies[i];
        Placement::from(body.offset * Se3::exp(body.axis.into_inner() * q))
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
#[derive(Clone, Copy, Debug, PartialEq)]
struct Placement<S: Scalar, Dst: Frame = Link, Src: Frame = Link> {
    rotation: Mat3<S>,
    translation: Vec3<S>,
    frames: PhantomData<fn(Src) -> Dst>,
}

impl<S: Scalar> From<Se3<S>> for Placement<S> {
    #[inline]
    fn from(pose: Se3<S>) -> Self {
        Self::new(pose.rotation().to_matrix(), pose.translation())
    }
}

impl<S: Scalar> Placement<S, World, Link> {
    /// The parent of each root link is fixed in world coordinates.
    #[inline]
    fn world_from_link(world_from_parent: Option<&Self>, parent_from_link: &Placement<S>) -> Self {
        let r = parent_from_link.rotation;
        let t = parent_from_link.translation;
        match world_from_parent {
            Some(parent) => {
                Self::new(parent.rotation * r, parent.rotation * t + parent.translation)
            }
            None => Self::new(r, t),
        }
    }
}

impl<S: Scalar, Dst: Frame, Src: Frame> Placement<S, Dst, Src> {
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
