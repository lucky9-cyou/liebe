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
//! Angular rows stay in radians. Dynamics requires closure to `√ε` in these
//! units. After integration, reassemble and project the new velocity to
//! avoid accumulating drift.
//!
//! For the rank test, measure prismatic joint displacements in units of each
//! loop's own `L`. Each loop uses a `√ε` cutoff relative to the largest entry
//! of its scaled Jacobian. Rows indistinguishable from rounding in the
//! chain rule contribute no rank. Orthogonal projection and the dynamics
//! solve use the original joint coordinates.
//!
//! ```
//! use liebe::{Se3, Vec3, Vector, assert_close};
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
//! let q = mechanism.assemble(&Vector([0.4, 0.0]), [left]).unwrap();
//! // The coincident slides have unit length scale and a default gap tolerance of 64ε.
//! assert_close!(q[1], q[0], 64.0 * f64::EPSILON);
//! let rates = mechanism.actuation(&q, [left]).unwrap() * Vector([0.1]);
//! // Orthogonalizing the single weld row costs a few ulps of the commanded rate.
//! assert_close!(rates[1], 0.1, 32.0 * f64::EPSILON * 0.1);
//! ```

mod dynamics;
mod geometry;
mod projection;

use core::fmt;
use std::sync::Arc;

pub use dynamics::{ClosedDynamics, ConstrainedAcceleration};
use geometry::{Link, Points};
use liebe::kinematics::{JointId, Tree};
use liebe::linalg::max_abs;
use liebe::{Matrix, Scalar, Se3, Vec3, Vector};
use projection::Basis;

use super::goal::Target;
use super::{Goal, IkProblem};
use crate::{AugmentedLagrangian, LinearSolver};

/// A cut-open tree with `N` joints and zero or more bilateral closures.
#[must_use]
#[derive(Clone, Debug)]
pub struct ClosedChain<S: Scalar, const N: usize> {
    tree: Arc<Tree<S>>,
    loops: Vec<Loop<S>>,
}

#[derive(Clone, Copy, Debug)]
struct Loop<S: Scalar> {
    a: JointId,
    b: JointId,
    closure: Closure<S>,
    length: S,
}

/// The geometric equality between two links, shared by assembly, IK and dynamics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Closure<S: Scalar> {
    Ball(Points<S>),
    Rod(Points<S>, S),
    Weld(Se3<S>),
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
    residual: S,
    jacobian: Vector<S, N>,
    // Local length for translation rows, one radian for rotation rows.
    scale: S,
    // Only needed for dynamics and only valid at closed, tangent states.
    curvature: S,
    // Keep the local rank test separate from the physical equation.
    ends_loop: bool,
    resolved: bool,
}

impl<S: Scalar, const N: usize> Equation<S, N> {
    /// Signed residual `c(q)` in physical units, before length scaling.
    pub const fn residual(&self) -> S {
        self.residual
    }

    /// Row `∂c/∂q` of the constraint Jacobian in tree order.
    pub const fn jacobian(&self) -> Vector<S, N> {
        self.jacobian
    }
}

impl<S: Scalar, const N: usize> ClosedChain<S, N> {
    /// The mechanism with its loops still cut open.
    ///
    /// # Panics
    /// If the tree does not have `N` joints.
    pub fn new(tree: &Tree<S>) -> Self {
        assert_eq!(tree.len(), N, "one coordinate per joint");
        Self { tree: Arc::new(tree.clone()), loops: Vec::new() }
    }

    /// The spanning tree, including the limits used by assembly and IK.
    pub fn tree(&self) -> &Tree<S> {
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
        self.add_loop(a, b, Closure::Ball(Points::try_new(point_a, point_b)?))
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
        self.add_loop(a, b, Closure::Rod(Points::try_new(point_a, point_b)?, length))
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
        if !Vector(a_from_b.rotation().quaternion()).is_finite()
            || !a_from_b.translation().is_finite()
        {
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
            Closure::Ball(points) => {
                max_abs([span.max_abs(), points.a.max_abs(), points.b.max_abs()])
            }
            Closure::Rod(_, length) => length,
            Closure::Weld(pose) => max_abs([span.max_abs(), pose.translation().max_abs()]),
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
        let mut problem = IkProblem::from(Arc::clone(&self.tree));
        for &Loop { a, b, closure, length } in &self.loops {
            let goal = Goal::new(Target::Closure { a, b, closure });
            problem = problem.constraint(goal.weights(S::ONE / length, S::ONE));
        }
        problem
    }

    /// Solves for all passive joint positions with `q₀[driven]` fixed.
    ///
    /// The other entries of `q₀` select the local assembly branch. Apply
    /// [`Tree::forward`] to the returned coordinates for the link poses.
    /// The default scaled closure tolerance is `64ε`. At a dead centre
    /// passive angle errors can grow like the square root of the gap.
    /// To customize the tolerance or iteration budget, use [`Self::assemble_with`].
    ///
    /// # Errors
    /// Invalid commands or failure to close the mechanism to the solver tolerance.
    pub fn assemble<const A: usize>(
        &self,
        q0: &Vector<S, N>,
        driven: [JointId; A],
    ) -> Result<Vector<S, N>, ClosureError> {
        // At a toggle, even a few ulps of closure error cost √ε in angle.
        let mut solver = AugmentedLagrangian::default();
        solver.options.constraint_tolerance = S::lit(64.0) * S::EPSILON;
        self.assemble_with(q0, driven, &mut solver)
    }

    /// [`Self::assemble`] with a caller-supplied solver and its reusable workspace.
    ///
    /// The solver checks translation residuals in units of each loop's
    /// characteristic length `L` and rotation residuals in radians. A large
    /// common world offset `D` can introduce errors of order `ε D / L` in the
    /// scaled translation residuals. Prefer an origin near the mechanism.
    /// If that error is acceptable, account for it in
    /// `solver.options.constraint_tolerance`. Projection and dynamics still
    /// require both kinds of residual to be within `√ε`.
    ///
    /// # Errors
    /// Invalid commands or failure to close the mechanism to the solver tolerance.
    ///
    /// # Panics
    /// If the outer options violate [`AugmentedLagrangian::solve`]'s preconditions.
    pub fn assemble_with<const A: usize, L: LinearSolver<S>>(
        &self,
        q0: &Vector<S, N>,
        driven: [JointId; A],
        solver: &mut AugmentedLagrangian<S, L>,
    ) -> Result<Vector<S, N>, ClosureError> {
        if !q0.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        let mut problem = self.ik();
        for joint in driven {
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
        if !solution.summary().converged() {
            return Err(ClosureError::OpenLoop);
        }
        Ok(solution.joints())
    }

    /// The scalar equations in closure insertion order, defined also away from closure.
    ///
    /// # Errors
    /// A non-finite input, residual or derivative.
    pub fn linearize(&self, q: &Vector<S, N>) -> Result<Vec<Equation<S, N>>, ClosureError> {
        let mut rows = Vec::new();
        self.equations_into(q, &Vector::zeros(), &mut rows)?;
        Ok(rows)
    }

    /// `P = I − C⁺C`, the orthogonal projector onto velocities that preserve closure.
    ///
    /// # Errors
    /// A non-finite or open configuration.
    pub fn projector(&self, q: &Vector<S, N>) -> Result<Matrix<S, N, N>, ClosureError> {
        Ok(Basis::new(&self.tree, &self.linearize(q)?)?.projector())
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
    /// Unknown drives, an open configuration or an actuator set that is not a local chart.
    /// Returns [`ClosureError::NonFinite`] for a non-finite input or computed map.
    pub fn actuation<const A: usize>(
        &self,
        q: &Vector<S, N>,
        driven: [JointId; A],
    ) -> Result<Matrix<S, N, A>, ClosureError> {
        Basis::new(&self.tree, &self.linearize(q)?)?.actuation(driven)
    }

    fn equations_into(
        &self,
        q: &Vector<S, N>,
        velocity: &Vector<S, N>,
        rows: &mut Vec<Equation<S, N>>,
    ) -> Result<(), ClosureError> {
        if !q.is_finite() || !velocity.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        let link = |id| Link::new(&self.tree, id, q, velocity);
        rows.clear();
        for &Loop { a, b, closure, length } in &self.loops {
            closure.append(&link(a), &link(b), length, rows);
        }
        for row in rows {
            if !row.residual.is_finite() || !row.curvature.is_finite() || !row.jacobian.is_finite()
            {
                return Err(ClosureError::NonFinite);
            }
        }
        Ok(())
    }
}
