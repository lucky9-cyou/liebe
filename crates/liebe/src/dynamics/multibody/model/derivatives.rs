//! Analytic torque Jacobians in the link coordinates used by RNEA.

use alloc::vec;
use alloc::vec::Vec;

use super::{Link, Multibody, SpatialInertia, Workspace, bracket, bracket_dual};
use crate::frames::{Twist, Wrench, power};
use crate::{LieAlgebra, Matrix, Scalar, Se3};

/// Torques and their three Jacobian blocks for a fixed-base [`Multibody`].
///
/// Each block is row-major `n × n`. Entry `i * n + j` differentiates torque `i`
/// with respect to the coordinate, rate or acceleration of joint `j`.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct InverseDynamicsDerivatives<S: Scalar> {
    tau: Vec<S>,
    dq: Vec<S>,
    dqd: Vec<S>,
    dqdd: Vec<S>,
}

impl<S: Scalar> InverseDynamicsDerivatives<S> {
    /// Joint torques `τ = M(q) q̈ + h(q, q̇)`.
    pub const fn tau(&self) -> &[S] {
        self.tau.as_slice()
    }

    /// Position derivative `∂τ/∂q`, including the derivative of gravity torques.
    pub const fn dq(&self) -> &[S] {
        self.dq.as_slice()
    }

    /// Velocity derivative `∂τ/∂q̇`.
    pub const fn dqd(&self) -> &[S] {
        self.dqd.as_slice()
    }

    /// Acceleration derivative `∂τ/∂q̈ = M(q)`.
    pub const fn dqdd(&self) -> &[S] {
        self.dqdd.as_slice()
    }
}

impl<S: Scalar> Multibody<S> {
    /// `τ, ∂τ/∂q, ∂τ/∂q̇, ∂τ/∂q̈` under gravity without external wrenches.
    ///
    /// Use [`inverse_dynamics_derivatives_into`](Self::inverse_dynamics_derivatives_into)
    /// to include link wrenches or reuse storage.
    ///
    /// # Panics
    ///
    /// If a slice length differs from [`len`](Self::len).
    ///
    /// ```
    /// use liebe::dynamics::multibody::{Multibody, SpatialInertia};
    /// use liebe::kinematics::{Screw, Tree, TreeError};
    /// use liebe::{Se3, Vec3, assert_close};
    ///
    /// let mut tree = Tree::new();
    /// let hinge = Screw::revolute(Vec3::unit(2), Vec3::zeros());
    /// let _pivot = tree.add(None, hinge, Se3::IDENTITY)?;
    /// let mass = SpatialInertia::point(2.0_f64, Vec3::unit(0) * 0.5);
    /// let model = Multibody::new(&tree, &[mass], Vec3::unit(1) * -9.81);
    /// let q = [core::f64::consts::FRAC_PI_2];
    /// let jac = model.inverse_dynamics_derivatives(&q, &[0.0], &[2.0]);
    /// // One rotation and a moment arm at the scale of the gravitational torque.
    /// assert_close!(jac.dq()[0], -9.81, 16.0 * f64::EPSILON * 9.81);
    /// assert_eq!(jac.dqd(), &[0.0]);
    /// assert_eq!(jac.dqdd(), model.mass_matrix(&q));
    /// # Ok::<(), TreeError>(())
    /// ```
    pub fn inverse_dynamics_derivatives(
        &self,
        q: &[S],
        qd: &[S],
        qdd: &[S],
    ) -> InverseDynamicsDerivatives<S> {
        let n = self.len();
        let mut result = InverseDynamicsDerivatives {
            tau: vec![S::ZERO; n],
            dq: vec![S::ZERO; n * n],
            dqd: vec![S::ZERO; n * n],
            dqdd: vec![S::ZERO; n * n],
        };
        self.inverse_dynamics_derivatives_into(
            &mut self.workspace(),
            q,
            qd,
            qdd,
            None,
            &mut result.tau,
            &mut result.dq,
            &mut result.dqd,
            &mut result.dqdd,
        );
        result
    }

    /// Writes `τ, ∂τ/∂q, ∂τ/∂q̇, ∂τ/∂q̈` into `tau, dq, dqd, dqdd` without allocating.
    ///
    /// Each Jacobian is row-major, with one row per torque and one column per input
    /// joint. For fixed-size matrices, pass `matrix.as_flattened_mut()` for each
    /// [`Matrix`] buffer. Gravity is fixed in world coordinates. As in
    /// [`inverse_dynamics_into`](Self::inverse_dynamics_into), external wrenches are
    /// expressed at the link origins and held fixed in their respective link frames.
    ///
    /// A subtree responds to motion of its root by
    /// `δF = Iᶜ δb + Bᶜ δV`, where `δb = δV̇ + [V, δV]`. Both variations transform by
    /// `X` across an unchanged joint. One pass up each ancestor path fills both
    /// triangles of all three blocks. Unrelated joints have zero entries.
    /// Arithmetic costs `O(n × depth)` plus clearing the dense outputs.
    ///
    /// # Panics
    ///
    /// If any joint or load slice has length other than `n = self.len()`, a Jacobian
    /// has length other than `n²`, or the workspace is too small.
    pub fn inverse_dynamics_derivatives_into(
        &self,
        ws: &mut Workspace<S>,
        q: &[S],
        qd: &[S],
        qdd: &[S],
        external: Option<&[Wrench<Link, S>]>,
        tau: &mut [S],
        dq: &mut [S],
        dqd: &mut [S],
        dqdd: &mut [S],
    ) {
        let n = self.len();
        for length in [dq.len(), dqd.len(), dqdd.len()] {
            assert_eq!(length, n * n, "each torque Jacobian needs n² entries");
        }
        self.inverse_dynamics_into(ws, q, qd, qdd, external, tau);
        self.accumulate_inertias(ws);
        self.subtree_derivatives(ws);
        dq.fill(S::ZERO);
        dqd.fill(S::ZERO);
        dqdd.fill(S::ZERO);
        for (i, body) in self.bodies.iter().enumerate() {
            let axis = body.axis;
            let (dv, db) = (ws.velocity[i], ws.acceleration[i]);
            let inertia = &ws.composite[i];
            let response = &ws.operators[i];
            let mut force_q = inertia.momentum(&db) + Wrench::new(*response * dv.into_inner());
            let mut force_qd =
                inertia.momentum(&dv) * S::TWO + Wrench::new(*response * axis.into_inner());
            let mut force_qdd = inertia.momentum(&axis);
            dq[i * n + i] = power(axis, force_q);
            dqd[i * n + i] = power(axis, force_qd);
            dqdd[i * n + i] = power(axis, force_qdd);

            // Only the parent sees the change of coordinates in Xᵀ F.
            force_q += bracket_dual(&axis, &ws.force[i]);
            let mut velocity_gradient = Wrench::new(response.transpose() * axis.into_inner());
            let mut j = i;
            while let Some(p) = self.bodies[j].parent {
                let placement = &ws.placements[j];
                force_q = placement.wrench_to_parent(&force_q);
                force_qd = placement.wrench_to_parent(&force_qd);
                force_qdd = placement.wrench_to_parent(&force_qdd);
                velocity_gradient = placement.wrench_to_parent(&velocity_gradient);

                let axis = self.bodies[p].axis;
                dq[p * n + i] = power(axis, force_q);
                dqd[p * n + i] = power(axis, force_qd);
                let mass = power(axis, force_qdd);
                (dqdd[p * n + i], dqdd[i * n + p]) = (mass, mass);

                // Pull back δτᵢ = ⟨Iᶜ Aᵢ, δb⟩ + ⟨Bᶜᵀ Aᵢ, δV⟩ to the ancestor.
                let (dv, db) = (ws.velocity[p], ws.acceleration[p]);
                dq[i * n + p] = power(db, force_qdd) + power(dv, velocity_gradient);
                dqd[i * n + p] = S::TWO * power(dv, force_qdd) + power(axis, velocity_gradient);
                j = p;
            }
        }
    }

    /// `Bᶜ = B + Σ Xᵀ Bᶜ_child X` and the local variations `(δV, δb)` for unit `δq`.
    fn subtree_derivatives(&self, ws: &mut Workspace<S>) {
        // ABA's 6×6 storage is free after RNEA. The two motion buffers can be
        // overwritten once every child has read its parent's unperturbed state.
        let response = &mut ws.operators;
        for (i, body) in self.bodies.iter().enumerate() {
            response[i] = velocity_response(&body.inertia, ws.velocity[i]);
        }
        let root = self.root_acceleration();
        for (i, body) in self.bodies.iter().enumerate().rev() {
            let placement = &ws.placements[i];
            if let Some(p) = body.parent {
                let moved = placement.operator_to_parent(response[i]);
                response[p] += moved;
            }
            // Express the parent motion in this link to cancel the joint's own
            // q̇ and q̈ terms analytically. Unit δq̇ gives (A, 2 δV), unit δq̈ gives (0, A).
            let (v_parent, a_parent) =
                body.parent.map_or((Twist::ZERO, root), |p| (ws.velocity[p], ws.acceleration[p]));
            let v = placement.twist_to_child(&v_parent);
            let a = placement.twist_to_child(&a_parent);
            let dv = bracket(&v, &body.axis);
            ws.velocity[i] = dv;
            ws.acceleration[i] = bracket(&a, &body.axis) + bracket(&v, &dv);
        }
    }
}

/// `B δV = −ad_Vᵀ G δV − G ad_V δV − ad_δVᵀ G V` in `δF = G δb + B δV`.
fn velocity_response<S: Scalar>(inertia: &SpatialInertia<S>, v: Twist<Link, S>) -> Matrix<S, 6, 6> {
    let momentum = inertia.momentum(&v);
    let force = momentum.force().skew();
    let mut dual = Matrix::zeros();
    dual.set_block(0, 3, &force);
    dual.set_block(3, 0, &force);
    dual.set_block(3, 3, &momentum.torque().skew());
    let ad = Se3::ad(v.into_inner());
    let g = inertia.to_matrix();
    -ad.transpose() * g - g * ad - dual
}
