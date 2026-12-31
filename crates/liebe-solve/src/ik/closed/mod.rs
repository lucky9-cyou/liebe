//! Closed mechanisms represented by a spanning tree and exact loop constraints.
//!
//! Cut each loop at a ball joint, a fixed-length rod, or a rigid attachment. All
//! joint vectors retain the order of the cut-open [`Tree`]. The same residual and
//! derivative drive assembly, constrained IK, velocity projection and dynamics.
//!
//! A ball contributes three scalar differences in world coordinates. A rod
//! contributes `(‖d‖² − ℓ²)/(2ℓ)`, where `d` joins its ends. A weld contributes
//! the six components of the right pose residual of [`Goal::relative`].
//! Numerical rank uses a `√ε` cutoff relative to the largest entry of the
//! constraint Jacobian. Position and velocity must satisfy closure to `√ε`
//! before evaluating dynamics. In a time loop, reassemble after integration
//! and project the new velocity to avoid accumulating drift.
//!
//! ```
//! use liebe::{Se3, Vec3, Vector};
//! use liebe::kinematics::{Screw, Tree};
//! use liebe_solve::ik::closed::ClosedChain;
//!
//! // Two parallel slides coupled by a rigid crossbar.
//! let mut tree = Tree::<f64>::new();
//! let slide = Screw::prismatic(Vec3::new(0.0, 0.0, 1.0));
//! let left = tree.add(None, slide, Se3::IDENTITY).unwrap();
//! let right = tree.add(None, slide, Se3::IDENTITY).unwrap();
//! let mut mechanism = ClosedChain::<_, 2>::new(&tree);
//! mechanism.add_weld(left, right, Se3::IDENTITY).unwrap();
//! let q = mechanism.forward(&Vector([0.4, 0.0]), &[left]).unwrap();
//! assert!((q[1] - q[0]).abs() < 1e-10);
//! let rates = mechanism.actuation(&q, [left]).unwrap() * Vector([0.1]);
//! assert!((rates[1] - 0.1).abs() < 1e-14);
//! ```

mod dynamics;
mod geometry;
mod projection;

use core::fmt;

pub use dynamics::{ClosedDynamics, Response};
pub(crate) use geometry::Connection;
use geometry::{Link, Points, append_weld};
use liebe::kinematics::{JointId, Tree};
use liebe::{Matrix, Scalar, Se3, Vec3, Vector};
use projection::Basis;

use super::goal::Target;
use super::{Goal, IkProblem};
use crate::AugmentedLagrangian;

/// A cut-open tree with `N` joints and zero or more bilateral closures.
#[must_use]
#[derive(Clone, Debug)]
pub struct ClosedChain<S: Scalar, const N: usize> {
    tree: Tree<S>,
    loops: Vec<Closure<S>>,
}

#[derive(Clone, Copy, Debug)]
enum Closure<S: Scalar> {
    Weld(JointId, JointId, Se3<S>),
    Join(JointId, JointId, Connection<S>),
}

/// An invalid mechanism, failed assembly or ill-posed constrained motion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClosureError {
    /// An endpoint, actuator or requested link is outside this tree.
    UnknownLink,
    /// A loop joins a link to itself or has an invalid length.
    InvalidClosure,
    /// A commanded joint value lies outside its limits.
    JointLimit,
    /// A configuration, constraint or computed motion is not finite.
    NonFinite,
    /// The local assembly solve failed or the supplied configuration is open.
    OpenLoop,
    /// The actuator coordinates do not uniquely parameterize the allowed motion.
    SingularActuation,
    /// A velocity violates closure or its curvature is incompatible at a singularity.
    InconsistentMotion,
    /// Mass restricted to admissible velocities is not positive definite.
    SingularInertia,
}

impl fmt::Display for ClosureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::UnknownLink => "unknown link in closed mechanism",
            Self::InvalidClosure => "a closure needs distinct links and a positive rod length",
            Self::JointLimit => "commanded position outside joint limits",
            Self::NonFinite => "non-finite quantity in closed mechanism",
            Self::OpenLoop => "loop closure is not satisfied",
            Self::SingularActuation => "actuators do not determine a unique velocity",
            Self::InconsistentMotion => "motion incompatible with loop closure",
            Self::SingularInertia => "inertia is singular on the tangent space",
        })
    }
}

impl core::error::Error for ClosureError {}

/// One scalar closure equation `c(q) = 0` and its joint derivative `C = ∂c/∂q`.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct Equation<S, const N: usize> {
    /// Signed residual, in closure insertion order.
    pub residual: S,
    /// Row of the constraint Jacobian in tree order.
    pub jacobian: Vector<S, N>,
    // Only needed for dynamics and only valid at closed, tangent states.
    curvature: S,
}

impl<S: Scalar, const N: usize> ClosedChain<S, N> {
    /// The mechanism with its loops still cut open.
    ///
    /// # Panics
    /// If the tree does not have `N` joints.
    pub fn new(tree: &Tree<S>) -> Self {
        assert_eq!(tree.len(), N, "one coordinate per joint");
        Self { tree: tree.clone(), loops: Vec::new() }
    }

    /// The spanning tree, including the limits used by assembly and IK.
    pub const fn tree(&self) -> &Tree<S> {
        &self.tree
    }

    /// Adds `T_a p_a = T_b p_b` for points expressed in their respective links.
    ///
    /// # Errors
    /// Unknown or identical links, or non-finite points.
    pub fn add_ball(
        &mut self,
        a: JointId,
        point_a: Vec3<S>,
        b: JointId,
        point_b: Vec3<S>,
    ) -> Result<(), ClosureError> {
        self.add_connection(a, point_a, b, point_b, None)
    }

    /// Adds a massless rigid rod `‖T_b p_b − T_a p_a‖ = length` with ball ends.
    ///
    /// # Errors
    /// Unknown or identical links, non-finite points or a non-positive or non-finite length.
    pub fn add_rod(
        &mut self,
        a: JointId,
        point_a: Vec3<S>,
        b: JointId,
        point_b: Vec3<S>,
        length: S,
    ) -> Result<(), ClosureError> {
        if length <= S::ZERO || !length.is_finite() {
            return Err(ClosureError::InvalidClosure);
        }
        self.add_connection(a, point_a, b, point_b, Some(length))
    }

    fn add_connection(
        &mut self,
        a: JointId,
        point_a: Vec3<S>,
        b: JointId,
        point_b: Vec3<S>,
        length: Option<S>,
    ) -> Result<(), ClosureError> {
        Self::check_pair(a, b)?;
        if !point_a.iter().chain(point_b.iter()).all(|x| x.is_finite()) {
            return Err(ClosureError::NonFinite);
        }
        let points = Points { a: point_a, b: point_b };
        self.loops.push(Closure::Join(a, b, Connection { points, length }));
        Ok(())
    }

    /// Adds a fixed relative pose `T_a⁻¹ T_b = a_from_b`.
    ///
    /// # Errors
    /// Unknown or identical links or a non-finite transform.
    pub fn add_weld(
        &mut self,
        a: JointId,
        b: JointId,
        a_from_b: Se3<S>,
    ) -> Result<(), ClosureError> {
        Self::check_pair(a, b)?;
        if !a_from_b.to_matrix().max_abs().is_finite() {
            return Err(ClosureError::NonFinite);
        }
        self.loops.push(Closure::Weld(a, b, a_from_b));
        Ok(())
    }

    fn check_pair(a: JointId, b: JointId) -> Result<(), ClosureError> {
        if a.index() >= N || b.index() >= N {
            Err(ClosureError::UnknownLink)
        } else if a == b {
            Err(ClosureError::InvalidClosure)
        } else {
            Ok(())
        }
    }

    /// A constrained inverse-kinematics problem ready for additional goals.
    ///
    /// Use [`IkProblem::solve_constrained`] to solve with the closures as equalities.
    pub fn ik(&self) -> IkProblem<S> {
        self.loops.iter().fold(IkProblem::new(&self.tree), |problem, &closure| {
            let goal = match closure {
                Closure::Weld(a, b, pose) => Goal::relative(a, b, pose),
                Closure::Join(a, b, connection) => Goal::new(Target::Join(a, b, connection)),
            };
            problem.constraint(goal)
        })
    }

    /// Forward assembly with `q₀[driven]` fixed, solving for all passive joint positions.
    ///
    /// The other entries of `q₀` select the local assembly branch. Apply
    /// [`Tree::forward`] to the returned coordinates for the link poses.
    ///
    /// # Errors
    /// Invalid commands or failure to close the mechanism to the solver tolerance.
    pub fn forward(
        &self,
        q0: &Vector<S, N>,
        driven: &[JointId],
    ) -> Result<Vector<S, N>, ClosureError> {
        if !q0.iter().all(|x| x.is_finite()) {
            return Err(ClosureError::NonFinite);
        }
        let mut problem = self.ik();
        for &joint in driven {
            if joint.index() >= N {
                return Err(ClosureError::UnknownLink);
            }
            let value = q0[joint.index()];
            let (lower, upper) = self.tree.limits(joint);
            if value < lower || value > upper {
                return Err(ClosureError::JointLimit);
            }
            problem = problem.limit(joint, value, value);
        }
        let solution = problem.solve_constrained(&q0.0, &mut AugmentedLagrangian::default());
        if !solution.summary.converged() {
            return Err(ClosureError::OpenLoop);
        }
        Ok(solution.joints())
    }

    /// The scalar residuals and rows of `C(q)`, defined also away from closure.
    ///
    /// # Errors
    /// A non-finite input, residual or derivative.
    pub fn linearize(&self, q: &Vector<S, N>) -> Result<Vec<Equation<S, N>>, ClosureError> {
        self.equations(q, &Vector::zeros())
    }

    /// `P = I − C⁺C`, the orthogonal projector onto velocities that preserve closure.
    ///
    /// # Errors
    /// A non-finite or open configuration.
    pub fn projector(&self, q: &Vector<S, N>) -> Result<Matrix<S, N, N>, ClosureError> {
        Ok(Basis::new(&self.linearize(q)?)?.projector())
    }

    /// `J_body P`, mapping an arbitrary joint rate to the link twist after projection.
    ///
    /// # Errors
    /// Unknown link, non-finite inputs or open configuration.
    pub fn projected_jacobian(
        &self,
        link: JointId,
        q: &Vector<S, N>,
    ) -> Result<Matrix<S, 6, N>, ClosureError> {
        if link.index() >= N {
            return Err(ClosureError::UnknownLink);
        }
        let projector = self.projector(q)?;
        let body = Link::new(&self.tree, link, q, &Vector::zeros());
        let projected = body.jacobian * projector;
        if !projected.max_abs().is_finite() {
            return Err(ClosureError::NonFinite);
        }
        Ok(projected)
    }

    /// `T = ∂q/∂q_driven` from `C T = 0` and `T[driven, :] = I`.
    ///
    /// Use `J_body T` to map actuator rates to an end-effector twist.
    ///
    /// # Errors
    /// Unknown drives, open configuration or an actuator set that is not a local chart.
    pub fn actuation<const A: usize>(
        &self,
        q: &Vector<S, N>,
        driven: [JointId; A],
    ) -> Result<Matrix<S, N, A>, ClosureError> {
        Basis::new(&self.linearize(q)?)?.actuation(driven)
    }

    fn equations(
        &self,
        q: &Vector<S, N>,
        velocity: &Vector<S, N>,
    ) -> Result<Vec<Equation<S, N>>, ClosureError> {
        if !q.iter().chain(velocity.iter()).all(|x| x.is_finite()) {
            return Err(ClosureError::NonFinite);
        }
        let link = |id| Link::new(&self.tree, id, q, velocity);
        let mut rows = Vec::new();
        for closure in &self.loops {
            match *closure {
                Closure::Weld(a, b, pose) => append_weld(&link(a), &link(b), &pose, &mut rows),
                Closure::Join(a, b, connection) => connection.append(&link(a), &link(b), &mut rows),
            }
        }
        for row in &rows {
            if !row.residual.is_finite()
                || !row.curvature.is_finite()
                || !row.jacobian.iter().all(|x| x.is_finite())
            {
                return Err(ClosureError::NonFinite);
            }
        }
        Ok(rows)
    }
}
