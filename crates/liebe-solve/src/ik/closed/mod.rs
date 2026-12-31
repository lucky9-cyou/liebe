//! Closed mechanisms represented by a spanning tree and exact loop constraints.
//!
//! Cut each loop at a ball joint, a fixed-length rod, or a rigid attachment. All
//! joint vectors retain the order of the cut-open [`Tree`]. The same residual and
//! derivative drive assembly, constrained IK, velocity projection and dynamics.
//!
//! A ball contributes three scalar differences in world coordinates. A rod
//! contributes `(‖d‖² − ℓ²)/(2ℓ)`, where `d` joins its ends. A weld contributes
//! the six components of the right pose residual of [`Goal::relative`].
//!
//! For assembly and projection each length residual is divided by a local
//! length `L`. Rods use their length. Ball joints and welds use the largest
//! absolute component of the attachment offsets or prescribed translation
//! and the difference of the two home origins. If all vanish, `L = 1`.
//! Angular rows stay in radians. Numerical rank uses a `√ε` cutoff relative
//! to the largest entry of this scaled Jacobian. Dynamics requires closure
//! to `√ε` in these same units. After integration, reassemble and project
//! the new velocity to avoid accumulating drift.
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
use crate::{AugmentedLagrangian, LinearSolver};

/// A cut-open tree with `N` joints and zero or more bilateral closures.
#[must_use]
#[derive(Clone, Debug)]
pub struct ClosedChain<S: Scalar, const N: usize> {
    tree: Tree<S>,
    loops: Vec<Loop<S>>,
}

#[derive(Clone, Copy, Debug)]
struct Loop<S: Scalar> {
    a: JointId,
    b: JointId,
    closure: Closure<S>,
    length: S,
}

#[derive(Clone, Copy, Debug)]
enum Closure<S: Scalar> {
    Weld(Se3<S>),
    Join(Connection<S>),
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
    // Local length for translation rows, one radian for rotation rows.
    scale: S,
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
        if !point_a.is_finite() || !point_b.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        let points = Points { a: point_a, b: point_b };
        self.add_loop(a, b, Closure::Join(Connection { points, length }))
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
        if !a_from_b.to_matrix().max_abs().is_finite() {
            return Err(ClosureError::NonFinite);
        }
        self.add_loop(a, b, Closure::Weld(a_from_b))
    }

    fn add_loop(
        &mut self,
        a: JointId,
        b: JointId,
        closure: Closure<S>,
    ) -> Result<(), ClosureError> {
        if a.index() >= N || b.index() >= N {
            return Err(ClosureError::UnknownLink);
        }
        if a == b {
            return Err(ClosureError::InvalidClosure);
        }
        // Fixed local dimensions keep the constraint scaling independent of
        // the iterate, the choice of world origin and unrelated loops.
        let span = self.tree.home(b).translation() - self.tree.home(a).translation();
        let length = match closure {
            Closure::Weld(pose) => Matrix([span.0, pose.translation().0]).max_abs(),
            Closure::Join(Connection { length: Some(length), .. }) => length,
            Closure::Join(Connection { points, .. }) => {
                Matrix([span.0, points.a.0, points.b.0]).max_abs()
            }
        };
        if !length.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        // Coincident slides have no intrinsic length. For subnormal
        // geometry keep the reciprocal used by the IK weight finite.
        let length = if length == S::ZERO {
            S::ONE
        } else if length < S::MIN_POSITIVE {
            S::MIN_POSITIVE
        } else {
            length
        };
        self.loops.push(Loop { a, b, closure, length });
        Ok(())
    }

    /// A constrained inverse-kinematics problem ready for additional goals.
    ///
    /// Use [`IkProblem::solve_constrained`] to solve with the closures as equalities.
    /// Constraint tolerances apply to the scaled rows. Individual goal
    /// residuals and [`Self::linearize`] retain their physical units.
    pub fn ik(&self) -> IkProblem<S> {
        let mut problem = IkProblem::new(&self.tree);
        for &Loop { a, b, closure, length } in &self.loops {
            let goal = match closure {
                Closure::Weld(pose) => Goal::relative(a, b, pose),
                Closure::Join(connection) => Goal::new(Target::Join(a, b, connection)),
            };
            problem = problem.constraint(goal.weights(S::ONE / length, S::ONE));
        }
        problem
    }

    /// Forward assembly with `q₀[driven]` fixed, solving for all passive joint positions.
    ///
    /// The other entries of `q₀` select the local assembly branch. Apply
    /// [`Tree::forward`] to the returned coordinates for the link poses.
    /// The default scaled closure tolerance is `64ε`. At a dead centre
    /// passive angle errors can grow like the square root of the gap.
    /// To customize the tolerance or iteration budget, use [`Self::forward_with`].
    ///
    /// # Errors
    /// Invalid commands or failure to close the mechanism to the solver tolerance.
    pub fn forward(
        &self,
        q0: &Vector<S, N>,
        driven: &[JointId],
    ) -> Result<Vector<S, N>, ClosureError> {
        // At a toggle, even a few ulps of closure error cost √ε in angle.
        let mut solver = AugmentedLagrangian::default();
        solver.options.constraint_tolerance = S::lit(64.0) * S::EPSILON;
        self.forward_with(q0, driven, &mut solver)
    }

    /// [`Self::forward`] with a caller-supplied solver and its reusable workspace.
    ///
    /// The solver checks translation residuals in units of each loop's
    /// characteristic length and rotation residuals in radians. Projection
    /// independently requires both to be within `√ε`.
    ///
    /// # Errors
    /// Invalid commands or failure to close the mechanism to the solver tolerance.
    ///
    /// # Panics
    /// If the outer options violate [`AugmentedLagrangian::solve`]'s preconditions.
    pub fn forward_with<L: LinearSolver<S>>(
        &self,
        q0: &Vector<S, N>,
        driven: &[JointId],
        solver: &mut AugmentedLagrangian<S, L>,
    ) -> Result<Vector<S, N>, ClosureError> {
        if !q0.is_finite() {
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
        let solution = problem.solve_constrained(&q0.0, solver);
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
        if !q.is_finite() || !velocity.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        let link = |id| Link::new(&self.tree, id, q, velocity);
        let mut rows = Vec::new();
        for &Loop { a, b, closure, length } in &self.loops {
            match closure {
                Closure::Weld(pose) => append_weld(&link(a), &link(b), &pose, length, &mut rows),
                Closure::Join(connection) => {
                    connection.append(&link(a), &link(b), length, &mut rows)
                }
            }
        }
        for row in &rows {
            if !row.residual.is_finite() || !row.curvature.is_finite() || !row.jacobian.is_finite()
            {
                return Err(ClosureError::NonFinite);
            }
        }
        Ok(rows)
    }
}
