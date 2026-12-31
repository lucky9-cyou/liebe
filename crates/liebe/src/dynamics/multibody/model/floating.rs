//! A free rigid base carrying every root of a product-of-exponentials tree.

use alloc::vec;
use alloc::vec::Vec;

use super::{
    Base, CenterOfMass, Centroidal, Link, Multibody, Placement, SpatialInertia, Workspace, World,
    bracket_dual, resolved_pivot,
};
use crate::frames::{Transform, Twist, Wrench};
use crate::kinematics::JointId;
use crate::kinematics::dense::Cholesky;
use crate::{LieGroup, Matrix, Scalar, Se3, Vec3, Vector};

/// A [`Multibody`] with a common, freely moving rigid base on SE(3).
///
/// Every parentless joint attaches to [`Base`]. The tree's screws and home poses
/// are given in that frame, while gravity remains in [`World`]. The base has its
/// own inertia and may carry an empty tree.
///
/// Each argument pairs the base quantity with a slice in tree order. For
/// `T = world_from_base = (R, p)`, the velocity is the body twist
/// `V = T⁻¹ Ṫ = [v; ω]` with `v = Rᵀ ṗ`. Acceleration means the component derivative
/// `V̇ = [Rᵀ p̈ − ω × v; ω̇]`. Base forces and torques act at the base origin
/// and use base axes. All matrices put the six base columns first.
///
/// ```
/// use liebe::dynamics::multibody::{FloatingBase, Multibody, SpatialInertia};
/// use liebe::frames::{Transform, Twist, Wrench};
/// use liebe::kinematics::{Screw, Tree, TreeError};
/// use liebe::{Mat3, Se3, Vec3};
///
/// // A 1 kg slider pushes against a 2 kg platform in free space.
/// let mut tree = Tree::<f64>::new();
/// let x = Vec3::unit(0);
/// let _slide = tree.add(None, Screw::prismatic(x), Se3::IDENTITY)?;
/// let slider = SpatialInertia::point(1.0, Vec3::zeros());
/// let base = SpatialInertia::new(2.0, Vec3::zeros(), Mat3::identity());
/// let robot = FloatingBase::new(Multibody::new(&tree, &[slider], Vec3::zeros()), base);
/// let pose = Transform::new(Se3::IDENTITY);
/// let (a, qdd) = robot.forward_dynamics(
///     (pose, &[0.0]), (Twist::ZERO, &[0.0]), (Wrench::ZERO, &[2.0]),
/// ).expect("both bodies have positive mass");
/// assert!((a.linear() + x).norm() < 1e-14);
/// assert!((qdd[0] - 3.0).abs() < 1e-14);
/// # Ok::<(), TreeError>(())
/// ```
///
/// ```compile_fail
/// use liebe::dynamics::multibody::{FloatingBase, World};
/// use liebe::frames::{Transform, Twist};
/// use liebe::Se3;
///
/// fn moving(robot: &FloatingBase<f64>) {
///     // A world twist cannot stand in for the base's body twist.
///     robot.bias_forces((Transform::new(Se3::IDENTITY), &[]), (Twist::<World>::ZERO, &[]));
/// }
/// ```
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct FloatingBase<S: Scalar> {
    model: Multibody<S>,
    inertia: SpatialInertia<S>,
}

impl<S: Scalar> FloatingBase<S> {
    /// Attaches the roots of `model` to a base with inertia expressed in [`Base`].
    pub const fn new(model: Multibody<S>, inertia: SpatialInertia<S>) -> Self {
        Self { model, inertia }
    }

    /// The number `n` of scalar joints, excluding the six base coordinates.
    pub const fn joint_count(&self) -> usize {
        self.model.len()
    }

    /// The number of velocity coordinates, `6 + n`.
    pub const fn dof(&self) -> usize {
        6 + self.joint_count()
    }

    /// Scratch buffers shared by all `_into` methods that need a workspace.
    pub fn workspace(&self) -> Workspace<S> {
        self.model.workspace()
    }

    /// Writes every link pose `world_from_base · base_from_link(q)` in tree order.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`joint_count`](Self::joint_count).
    pub fn forward_into(
        &self,
        (world_from_base, q): (Transform<World, Base, Se3<S>>, &[S]),
        poses: &mut [Transform<World, Link, Se3<S>>],
    ) {
        self.model.check(&[q.len(), poses.len()]);
        for (i, body) in self.model.bodies.iter().enumerate() {
            let relative = self.model.parent_from_link(i, q[i]);
            poses[i] = match body.parent {
                Some(p) => poses[p] * Transform::new(relative),
                None => world_from_base * Transform::new(relative),
            };
        }
    }

    /// The world poses of the tree links in joint order.
    ///
    /// # Panics
    ///
    /// If `q` has a different length from [`joint_count`](Self::joint_count).
    pub fn forward(
        &self,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
    ) -> Vec<Transform<World, Link, Se3<S>>> {
        let mut poses = vec![Transform::new(Se3::IDENTITY); self.joint_count()];
        self.forward_into(configuration, &mut poses);
        poses
    }

    /// Writes the body Jacobian `J_i [V; q̇] = T_i⁻¹ Ṫ_i` of one link.
    ///
    /// The base block is `Ad_{link_from_base}`. Each ancestor contributes its
    /// screw expressed in the link. All other columns are zero.
    ///
    /// # Panics
    ///
    /// If `link` is outside the tree, `q` has length other than `n`, or
    /// `columns` has length other than `6 + n`.
    pub fn body_jacobian_into(&self, link: JointId, q: &[S], columns: &mut [Twist<Link, S>]) {
        self.model.check(&[q.len()]);
        assert_eq!(columns.len(), self.dof(), "one column per degree of freedom");
        columns.fill(Twist::ZERO);
        let mut link_from_joint = Transform::<Link, Link, Se3<S>>::IDENTITY;
        let mut joint = Some(link.index());
        while let Some(i) = joint {
            let body = &self.model.bodies[i];
            columns[6 + i] = link_from_joint * body.axis;
            let joint_from_parent = self.model.parent_from_link(i, q[i]).inverse();
            link_from_joint = link_from_joint * Transform::new(joint_from_parent);
            joint = body.parent;
        }
        let base_block = link_from_joint.get().adjoint();
        for (i, column) in columns[..6].iter_mut().enumerate() {
            *column = Twist::new(base_block.column(i));
        }
    }

    /// Columns of the link's body Jacobian, in `[v; ω; q̇]` order.
    ///
    /// # Panics
    ///
    /// If `link` is outside the tree or `q` has length other than `n`.
    pub fn body_jacobian(&self, link: JointId, q: &[S]) -> Vec<Twist<Link, S>> {
        let mut columns = vec![Twist::ZERO; self.dof()];
        self.body_jacobian_into(link, q, &mut columns);
        columns
    }

    /// Writes `M(q)` in row-major order, with rows and columns ordered as `[v; ω; q̇]`.
    ///
    /// CRBA accumulates the locked inertia of the entire tree in the leading
    /// `6 × 6` block. Each coupling column is the corresponding subtree's
    /// momentum about the base origin per unit joint rate.
    ///
    /// # Panics
    ///
    /// If `q` has length other than `n`, `mass` has length other than `(6 + n)²`,
    /// or the workspace is too small.
    pub fn mass_matrix_into(&self, ws: &mut Workspace<S>, q: &[S], mass: &mut [S]) {
        self.model.composite_inertias(ws, q);
        self.model.joint_mass(ws, mass, true);
        let block = self.locked_inertia(ws).to_matrix();
        let n = self.dof();
        for i in 0..6 {
            for j in 0..=i {
                (mass[i * n + j], mass[j * n + i]) = (block[i][j], block[i][j]);
            }
        }
    }

    /// Inertia about the base with every joint locked, given link-frame subtree inertias.
    fn locked_inertia(&self, ws: &Workspace<S>) -> SpatialInertia<S> {
        let mut locked = self.inertia;
        for i in self.model.roots() {
            locked += ws.placements[i].inertia_to_parent(&ws.composite[i]);
        }
        locked
    }

    /// The row-major mass matrix of size `(6 + n) × (6 + n)`.
    ///
    /// # Panics
    ///
    /// If `q` has length other than `n`.
    pub fn mass_matrix(&self, q: &[S]) -> Vec<S> {
        let mut mass = vec![S::ZERO; self.dof() * self.dof()];
        self.mass_matrix_into(&mut self.workspace(), q, &mut mass);
        mass
    }

    /// RNEA returns the required base wrench and writes the required joint torques.
    ///
    /// The base contributes `G_B (V̇ − [Rᵀg; 0]) − ad_Vᵀ G_B V` in addition to
    /// the transmitted root wrenches. The optional link loads act at the link
    /// origins in link axes.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n` or the workspace is too small.
    pub fn inverse_dynamics_into(
        &self,
        ws: &mut Workspace<S>,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
        velocity: (Twist<Base, S>, &[S]),
        (a, qdd): (Twist<Base, S>, &[S]),
        external: Option<&[Wrench<Link, S>]>,
        tau: &mut [S],
    ) -> Wrench<Base, S> {
        self.rnea(ws, configuration, velocity, (a, Some(qdd)), external, tau)
    }

    /// Base force from the prescribed rigid motion and the reaction of each branch.
    fn rnea(
        &self,
        ws: &mut Workspace<S>,
        (world_from_base, q): (Transform<World, Base, Se3<S>>, &[S]),
        (velocity, qd): (Twist<Base, S>, &[S]),
        (acceleration, qdd): (Twist<Base, S>, Option<&[S]>),
        external: Option<&[Wrench<Link, S>]>,
        tau: &mut [S],
    ) -> Wrench<Base, S> {
        let a = acceleration - self.gravity_in_base(world_from_base);
        let root = (as_link(velocity), as_link(a));
        self.model.rnea(ws, root, q, qd, qdd, external, tau);

        let mut force =
            self.inertia.momentum(&a) + bracket_dual(&velocity, &self.inertia.momentum(&velocity));
        for i in self.model.roots() {
            let transmitted = ws.placements[i].wrench_to_parent(&ws.force[i]);
            force += Wrench::new(transmitted.into_inner());
        }
        force
    }

    /// `[F; τ] = M(q) [V̇; q̈] + h(T,q,V,q̇)` without external link loads.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n`.
    pub fn inverse_dynamics(
        &self,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
        velocity: (Twist<Base, S>, &[S]),
        acceleration: (Twist<Base, S>, &[S]),
    ) -> (Wrench<Base, S>, Vec<S>) {
        let mut tau = vec![S::ZERO; self.joint_count()];
        let force = self.inverse_dynamics_into(
            &mut self.workspace(),
            configuration,
            velocity,
            acceleration,
            None,
            &mut tau,
        );
        (force, tau)
    }

    /// Returns the bias wrench and writes the bias joint forces, without allocating.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n` or the workspace is too small.
    pub fn bias_forces_into(
        &self,
        ws: &mut Workspace<S>,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
        velocity: (Twist<Base, S>, &[S]),
        tau: &mut [S],
    ) -> Wrench<Base, S> {
        self.rnea(ws, configuration, velocity, (Twist::ZERO, None), None, tau)
    }

    /// Bias wrench and joint forces `h(T,q,V,q̇)` at zero generalized acceleration.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n`.
    pub fn bias_forces(
        &self,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
        velocity: (Twist<Base, S>, &[S]),
    ) -> (Wrench<Base, S>, Vec<S>) {
        let mut tau = vec![S::ZERO; self.joint_count()];
        let force = self.bias_forces_into(&mut self.workspace(), configuration, velocity, &mut tau);
        (force, tau)
    }

    /// ABA returns `V̇` and writes `q̈` for a base wrench, joint torques and optional link loads.
    ///
    /// Condense all root branches into the base, solve its six-dimensional
    /// articulated inertia system, then back substitute down the tree in `O(n)`.
    /// Use `Wrench::ZERO` for an unactuated base. External link loads use the
    /// same convention as [`inverse_dynamics_into`](Self::inverse_dynamics_into).
    ///
    /// Returns `None` for a nonfinite result or a pivot unresolved at the
    /// scale of the locked inertia. Eliminating each coordinate last must
    /// give a pivot above `12 ε` times its scale. Propagating only diagonal
    /// terms before elimination keeps that scale free of cancellation.
    /// Discard `qdd` on failure.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n` or the workspace is too small.
    pub fn forward_dynamics_into(
        &self,
        ws: &mut Workspace<S>,
        (world_from_base, q): (Transform<World, Base, Se3<S>>, &[S]),
        (velocity, qd): (Twist<Base, S>, &[S]),
        (force, tau): (Wrench<Base, S>, &[S]),
        external: Option<&[Wrench<Link, S>]>,
        qdd: &mut [S],
    ) -> Option<Twist<Base, S>> {
        self.model.check(&[qdd.len()]);
        self.model.articulated_bodies(ws, as_link(velocity), q, qd, tau, external);

        let mut inertia = self.inertia.to_matrix();
        let mut bias = bracket_dual(&velocity, &self.inertia.momentum(&velocity));
        for i in self.model.roots() {
            let (transmitted, load) = ws.transmitted(i);
            inertia += transmitted;
            bias += Wrench::new(load.into_inner());
        }
        let factor = self.base_factor(ws, inertia)?;
        let a = Twist::new(factor.solve((force - bias).into_inner()));
        self.model.joint_accelerations(ws, as_link(a), qdd);
        let acceleration = a + self.gravity_in_base(world_from_base);
        acceleration.get().iter().chain(qdd.iter()).all(|x| x.is_finite()).then_some(acceleration)
    }

    /// Factor `Iᴬ_B` and use `(Iᴬ_B)⁻¹` to check the effective inertia of each coordinate.
    fn base_factor(
        &self,
        ws: &mut Workspace<S>,
        inertia: Matrix<S, 6, 6>,
    ) -> Option<Cholesky<S, 6>> {
        if !inertia.max_abs().is_finite() {
            return None;
        }
        let factor = Cholesky::new(inertia);
        let mut compliance = Matrix::zeros();
        for j in 0..6 {
            let column = factor.solve(Vector::unit(j));
            for i in 0..6 {
                compliance[i][j] = column[i];
            }
        }
        if !compliance.max_abs().is_finite() || !self.model.has_resolved_pivots(ws, compliance) {
            return None;
        }
        // The rank pass left the propagated diagonal scales in the subtree buffers.
        let scales = self.locked_inertia(ws).to_matrix();
        (0..6).all(|i| resolved_pivot(compliance[i][i], scales[i][i])).then_some(factor)
    }

    /// `[V̇; q̈] = M(q)⁻¹ ([F; τ] − h)` without external link loads.
    ///
    /// Returns `None` if [`forward_dynamics_into`](Self::forward_dynamics_into) fails.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n`.
    pub fn forward_dynamics(
        &self,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
        velocity: (Twist<Base, S>, &[S]),
        effort: (Wrench<Base, S>, &[S]),
    ) -> Option<(Twist<Base, S>, Vec<S>)> {
        let mut qdd = vec![S::ZERO; self.joint_count()];
        let a = self.forward_dynamics_into(
            &mut self.workspace(),
            configuration,
            velocity,
            effort,
            None,
            &mut qdd,
        )?;
        Some((a, qdd))
    }

    /// Returns the centroidal quantities and writes the columns of
    /// `h_G = A_G(T,q) [V; q̇]` in world axes about the centre of mass.
    ///
    /// The first six columns are the locked base inertia shifted and rotated
    /// as a wrench. A meaningful centre of mass requires positive total mass.
    ///
    /// # Panics
    ///
    /// If `q` or `qd` has length other than `n`, `matrix` has length other
    /// than `6 + n`, or the workspace is too small.
    pub fn centroidal_into(
        &self,
        ws: &mut Workspace<S>,
        (world_from_base, q): (Transform<World, Base, Se3<S>>, &[S]),
        (velocity, qd): (Twist<Base, S>, &[S]),
        matrix: &mut [Wrench<CenterOfMass, S>],
    ) -> Centroidal<S> {
        self.model.check(&[q.len(), qd.len()]);
        assert_eq!(matrix.len(), self.dof(), "one column per degree of freedom");
        let total = self.model.base_composites(ws, q, self.inertia);
        let com = total.center_of_mass();
        let rotation = world_from_base.get().rotation().to_matrix();
        // Shift from the base directly to avoid cancellation far from the world origin.
        let com_from_base = Placement::new(rotation, -(rotation * com));
        let (base, joints) = matrix.split_at_mut(6);
        for (i, column) in base.iter_mut().enumerate() {
            let momentum = total.momentum(&Twist::<Base, S>::new(Vector::unit(i)));
            *column = com_from_base.wrench_to_parent(&momentum);
        }
        let momentum = com_from_base.wrench_to_parent(&total.momentum(&velocity))
            + self.model.joint_momentum(ws, &com_from_base, qd, joints);
        Centroidal {
            center_of_mass: *world_from_base.get() * com,
            momentum,
            inertia: com_from_base.inertia_to_parent(&total),
        }
    }

    /// Centroidal momentum, centre of mass, composite inertia and the columns of `A_G`.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n`.
    pub fn centroidal(
        &self,
        configuration: (Transform<World, Base, Se3<S>>, &[S]),
        velocity: (Twist<Base, S>, &[S]),
    ) -> (Centroidal<S>, Vec<Wrench<CenterOfMass, S>>) {
        let mut matrix = vec![Wrench::ZERO; self.dof()];
        let centroidal =
            self.centroidal_into(&mut self.workspace(), configuration, velocity, &mut matrix);
        (centroidal, matrix)
    }

    /// The kinetic energy `½ [V; q̇]ᵀ M(q) [V; q̇]` of the base and links.
    ///
    /// # Panics
    ///
    /// If any slice has length other than `n`.
    pub fn kinetic_energy(&self, q: &[S], (velocity, qd): (Twist<Base, S>, &[S])) -> S {
        self.model.check(&[q.len(), qd.len()]);
        let mut twists = vec![Twist::ZERO; self.joint_count()];
        self.inertia.kinetic_energy(&velocity)
            + self.model.link_energy(q, qd, as_link(velocity), &mut twists)
    }

    /// Gravitational potential energy `−g · Σ m_i c_i` relative to the world origin.
    ///
    /// # Panics
    ///
    /// If `q` has length other than `n`.
    pub fn potential_energy(
        &self,
        (world_from_base, q): (Transform<World, Base, Se3<S>>, &[S]),
    ) -> S {
        let (mass, moment) = self.model.mass_moment(q, self.inertia);
        let pose = world_from_base.get();
        let world_moment = pose.rotation() * moment + pose.translation() * mass;
        -self.model.gravity().dot(&world_moment)
    }

    /// `[Rᵀ g; 0]` for the world gravity `g`.
    fn gravity_in_base(&self, world_from_base: Transform<World, Base, Se3<S>>) -> Twist<Base, S> {
        let gravity = world_from_base.get().rotation().inverse() * self.model.gravity();
        Twist::from_velocity(gravity, Vec3::zeros())
    }
}

/// Within the dynamic tree the parent of a root joint is the base link.
const fn as_link<S: Scalar>(motion: Twist<Base, S>) -> Twist<Link, S> {
    Twist::new(motion.into_inner())
}
