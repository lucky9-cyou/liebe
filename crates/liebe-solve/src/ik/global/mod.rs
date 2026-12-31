//! Global IK on a serial chain with finite joint limits.
//!
//! Minimize `f(q) = ‖[w(R(q) − R*) | t(q) − t*]‖_F`. The weight `w` has units
//! of length. With `w = 0` only the tip position matters. The rotation term is
//! chordal, so even opposite orientations have a single, continuous cost.
//!
//! # Certificate
//!
//! Write a joint box as `q = c + h ⊙ x`, `‖x‖∞ ≤ 1`. The residual lies in
//! `a + Bx + ρ Ball`, where `a = r(c)` and `Bᵢ = hᵢ ∂r/∂qᵢ(c)`. In the reverse
//! sweep of the product of exponentials, each rotation preserves the downstream
//! remainder. It rotates the downstream linear part by at most `hᵢ ‖ωᵢ‖` times
//! its length. The acceleration along joint i alone has norm at most
//! `‖ωᵢ‖ ‖∂r/∂qᵢ(c)‖`. Integrating gives
//!
//! ```text
//! ρ = Σᵢ hᵢ ‖ωᵢ‖ (½ ‖Bᵢ‖ + Σⱼ>ᵢ ‖Bⱼ‖).
//! ```
//!
//! A specialization of the [Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs)
//! 0.11.1 primal-dual method minimizes `‖a + Bx‖` over the unit box using
//! coefficient midpoints. For any nonzero direction `y`, Cauchy–Schwarz
//! gives the independently checked lower bound
//! `(⟨a,y⟩ − ‖Bᵀy‖₁)/‖y‖ − ρ`. Two directions compete on this bound, the dual
//! iterate and the affine residual after one coordinate descent sweep. Evaluating
//! feasible joint values by forward kinematics supplies the upper bound. A local
//! pose solve can improve only the upper bound.
//!
//! Bounds refer to real matrix exponentials with the exact floating-point
//! entries returned by [`Screw::twist`](liebe::kinematics::Screw::twist) and
//! [`Se3::to_matrix`] for the home and target. Interval arithmetic rounds
//! outwards, including the centre pose and Jacobian. A separate floating-point
//! evaluation with [`Chain::forward`] can differ by roundoff.
//!
//! # Example
//!
//! A unit slide cannot reach a target two units away. One SOCP suffices to
//! bound its best achievable error.
//!
//! ```
//! use liebe::{Se3, Vec3, Vector, kinematics::{Chain, Screw}};
//! use liebe_solve::ik::global::GlobalIk;
//!
//! let x = Vec3::unit(0);
//! let slide = Chain::new([Screw::prismatic(x)], Se3::IDENTITY)
//!     .with_limits(Vector([0.0]), Vector([1.0]));
//! let target = Se3::from_translation(x * 2.0);
//! let problem = GlobalIk::try_new(&slide, &target, 0.0)?;
//! let solution = problem.solve(1e-7, 0)?;
//! assert!(solution.converged() && problem.verify(&solution));
//! assert!(solution.lower_bound() > 0.0);
//! assert!(solution.lower_bound() <= 1.0 && 1.0 <= solution.upper_bound());
//! # Ok::<(), liebe_solve::ik::global::GlobalIkError>(())
//! ```

mod cone;
mod envelope;
mod interval;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fmt;

use liebe::kinematics::{Chain, IkOptions};
use liebe::{Matrix, Se3, Vector};

use self::envelope::Block;

type Direction = Matrix<f64, 3, 4>;

/// Input or numerical failure in [`GlobalIk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalIkError {
    /// At least one joint has an infinite limit.
    UnboundedJoint,
    /// The rotation weight or requested absolute gap is negative.
    NegativeParameter,
    /// A coefficient, option, iterate or interval endpoint is non-finite.
    NonFinite,
    /// The Newton system of the cone relaxation could not be factored.
    ConicSolver,
}

impl fmt::Display for GlobalIkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::UnboundedJoint => "global IK requires finite limits for every joint",
            Self::NegativeParameter => "the rotation weight and gap tolerance must be nonnegative",
            Self::NonFinite => "non-finite global IK input or calculation",
            Self::ConicSolver => "could not factor the Newton system of the IK relaxation",
        })
    }
}

impl std::error::Error for GlobalIkError {}

/// A pose target on the closed joint box of a serial chain.
#[must_use]
#[derive(Debug)]
pub struct GlobalIk<'a, const N: usize> {
    chain: &'a Chain<f64, N>,
    home: Block,
    goal: Block,
    pose_target: Option<Se3<f64>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Witness {
    direction: Direction,
    first_child: Option<usize>,
}

/// A feasible configuration and a replayable bracket on the global optimum.
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalIkSolution<const N: usize> {
    joints: Vector<f64, N>,
    lower: f64,
    upper: f64,
    gap_tolerance: f64,
    witnesses: Vec<Witness>,
}

impl<const N: usize> GlobalIkSolution<N> {
    /// Feasible joint values giving the upper bound.
    pub const fn joints(&self) -> Vector<f64, N> {
        self.joints
    }

    /// Lower bound on the minimum distance. A positive value proves unreachability.
    pub const fn lower_bound(&self) -> f64 {
        self.lower
    }

    /// Upper bound on the distance at [`Self::joints`].
    pub const fn upper_bound(&self) -> f64 {
        self.upper
    }

    /// Absolute optimality gap rounded upwards, in units of length.
    pub const fn gap(&self) -> f64 {
        if self.upper == self.lower { 0.0 } else { (self.upper - self.lower).next_up() }
    }

    /// Whether the global gap meets the requested tolerance, even for an unreachable target.
    pub const fn converged(&self) -> bool {
        self.gap() <= self.gap_tolerance
    }

    /// Number of bisections performed. Each adds two box relaxations to the initial one.
    pub const fn splits(&self) -> usize {
        self.witnesses.len() / 2
    }
}

#[derive(Clone, Copy)]
struct JointBox<const N: usize> {
    lower: Vector<f64, N>,
    upper: Vector<f64, N>,
}

impl<const N: usize> JointBox<N> {
    fn centre(self) -> Vector<f64, N> {
        self.lower.zip_map(self.upper, f64::midpoint)
    }

    fn radii(self) -> Vector<f64, N> {
        let centre = self.centre();
        Vector::from_fn(|i| {
            let left = centre[i] - self.lower[i];
            let right = self.upper[i] - centre[i];
            if self.lower[i] == self.upper[i] {
                0.0
            } else if left > right {
                left.next_up()
            } else {
                right.next_up()
            }
        })
    }

    fn feasible(self, x: Vector<f64, N>) -> Vector<f64, N> {
        let centre = self.centre();
        let h = self.radii();
        Vector::from_fn(|i| {
            let q = centre[i] + h[i] * x[i];
            q.clamp(self.lower[i], self.upper[i])
        })
    }

    fn bisect(self) -> Option<[Self; 2]> {
        let centre = self.centre();
        let h = self.radii();
        let i = (0..N)
            .filter(|&i| self.lower[i] < centre[i] && centre[i] < self.upper[i])
            .max_by(|&i, &j| h[i].total_cmp(&h[j]))?;
        let (mut left, mut right) = (self, self);
        left.upper[i] = centre[i];
        right.lower[i] = centre[i];
        Some([left, right])
    }
}

impl<'a, const N: usize> GlobalIk<'a, N> {
    /// Sets the target and rotation weight `w` in `‖[w(R − R*) | t − t*]‖_F`.
    ///
    /// # Errors
    /// Returns [`GlobalIkError`] on infinite joint limits, non-finite input or negative weight.
    pub fn try_new(
        chain: &'a Chain<f64, N>,
        target: &Se3<f64>,
        rotation_weight: f64,
    ) -> Result<Self, GlobalIkError> {
        let (lower, upper) = chain.limits();
        if !lower.is_finite() || !upper.is_finite() {
            return Err(GlobalIkError::UnboundedJoint);
        }
        if !rotation_weight.is_finite()
            || !target.to_matrix().max_abs().is_finite()
            || !chain.home().to_matrix().max_abs().is_finite()
            || chain.screws().iter().any(|s| !s.twist().is_finite())
        {
            return Err(GlobalIkError::NonFinite);
        }
        if rotation_weight < 0.0 {
            return Err(GlobalIkError::NegativeParameter);
        }
        Ok(Self {
            chain,
            home: Block::pose(chain.home(), rotation_weight),
            goal: Block::pose(*target, rotation_weight),
            pose_target: (rotation_weight > 0.0).then_some(*target),
        })
    }

    const fn domain(&self) -> JointBox<N> {
        let (lower, upper) = self.chain.limits();
        JointBox { lower, upper }
    }

    /// Bisects the widest joint range in the box with the smallest lower bound.
    ///
    /// `max_splits = 0` solves just the root relaxation. If the budget runs out
    /// or the limiting box cannot be split in `f64`, the bracket remains valid.
    /// Check [`GlobalIkSolution::converged`] for the absolute gap criterion.
    /// Search can grow exponentially with the number of joints.
    ///
    /// # Errors
    /// Returns [`GlobalIkError`] for negative or non-finite tolerance, overflow
    /// in an enclosure, or a failed factorization in the conic solver.
    pub fn solve(
        &self,
        gap_tolerance: f64,
        max_splits: usize,
    ) -> Result<GlobalIkSolution<N>, GlobalIkError> {
        if !gap_tolerance.is_finite() {
            return Err(GlobalIkError::NonFinite);
        }
        if gap_tolerance < 0.0 {
            return Err(GlobalIkError::NegativeParameter);
        }
        let domain = self.domain();
        let mut joints = domain.centre();
        if let Some(target) = self.pose_target {
            let _ = self.chain.solve_ik(&target, &mut joints, &IkOptions::default());
        }
        let mut solution = GlobalIkSolution {
            joints,
            lower: 0.0,
            upper: self.upper_bound(joints)?,
            gap_tolerance,
            witnesses: Vec::new(),
        };
        let mut pending = BTreeMap::new();
        let root = self.evaluate(domain, 0.0, &mut solution)?;
        pending.insert(root, domain);
        while let Some(((bits, index), domain)) = pending.pop_first() {
            solution.lower = f64::from_bits(bits);
            if solution.converged() || solution.splits() == max_splits {
                break;
            }
            let Some(children) = domain.bisect() else { break };
            solution.witnesses[index].first_child = Some(solution.witnesses.len());
            for child in children {
                let key = self.evaluate(child, solution.lower, &mut solution)?;
                pending.insert(key, child);
            }
        }
        Ok(solution)
    }

    fn evaluate(
        &self,
        domain: JointBox<N>,
        inherited: f64,
        solution: &mut GlobalIkSolution<N>,
    ) -> Result<(u64, usize), GlobalIkError> {
        let model = self.envelope(domain)?;
        let (x, direction, lower) = model.propose()?;
        let bound = if lower > inherited { lower } else { inherited };
        let candidate = domain.feasible(x);
        for (joints, upper) in
            [(domain.centre(), model.a.norm()), (candidate, self.upper_bound(candidate)?)]
        {
            if upper < solution.upper {
                solution.upper = upper;
                solution.joints = joints;
            }
        }
        let index = solution.witnesses.len();
        solution.witnesses.push(Witness { direction, first_child: None });
        // For nonnegative finite bounds the bit order is numeric. The index breaks ties.
        Ok((bound.to_bits(), index))
    }

    /// Recomputes the feasible upper bound and verifies a covering by certified boxes.
    ///
    /// Replay uses the saved directions and exact bisections. It calls neither
    /// the conic optimizer nor local IK. A valid bracket can still have a large gap.
    pub fn verify(&self, solution: &GlobalIkSolution<N>) -> bool {
        let domain = self.domain();
        if !(0..N)
            .all(|i| domain.lower[i] <= solution.joints[i] && solution.joints[i] <= domain.upper[i])
            || self.upper_bound(solution.joints) != Ok(solution.upper)
        {
            return false;
        }
        let mut pending = vec![(0, domain, 0.0)];
        let mut visited = vec![false; solution.witnesses.len()];
        let mut lower = f64::INFINITY;
        while let Some((i, region, inherited)) = pending.pop() {
            let Some(witness) = solution.witnesses.get(i) else { return false };
            if visited[i] {
                return false;
            }
            visited[i] = true;
            let Ok(bound) =
                self.envelope(region).and_then(|model| model.lower_bound(&witness.direction))
            else {
                return false;
            };
            let bound = if bound > inherited { bound } else { inherited };
            if let Some(first) = witness.first_child {
                let Some([left, right]) = region.bisect() else { return false };
                if first <= i || first >= solution.witnesses.len() {
                    return false;
                }
                pending.push((first, left, bound));
                pending.push((first + 1, right, bound));
            } else if bound < lower {
                lower = bound;
            }
        }
        visited.into_iter().all(|v| v) && lower == solution.lower && lower <= solution.upper
    }
}
