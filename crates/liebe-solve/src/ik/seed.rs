//! Closed-form starts for arms whose structure has an analytic solver.

use liebe::kinematics::Chain;
use liebe::kinematics::analytic::{SphericalWrist, ThreeParallel};
use liebe::{Scalar, Se3, Vector};

/// Starts for [`IkProblem::solve_multistart`](super::IkProblem::solve_multistart) taken from
/// closed-form IK: every analytic solution of a target, one per basin it lands in.
///
/// Analytic solutions ignore joint limits, so each joint is first moved by whole turns into
/// its limits where that is possible; a solution still outside is clamped by the solve and
/// pulled inside by it, which from there is a short local step rather than a search.
///
/// ```
/// use liebe::{Se3, So3, Vec3, Vector};
/// use liebe::kinematics::{Chain, Screw};
/// use liebe_solve::ik::{AnalyticSeeds, IkProblem};
/// use liebe_solve::LmOptions;
///
/// # let (x, y, z) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
/// # let wrist = Vec3::new(0.9, 0.0, 1.2);
/// # let arm = Chain::new(
/// #     [
/// #         Screw::revolute(z, Vec3::zeros()),
/// #         Screw::revolute(y, Vec3::new(0.1, 0.0, 0.5)),
/// #         Screw::revolute(y, Vec3::new(0.1, 0.0, 1.2)),
/// #         Screw::revolute(x, wrist),
/// #         Screw::revolute(y, wrist),
/// #         Screw::revolute(x, wrist),
/// #     ],
/// #     Se3::new(So3::IDENTITY, wrist + x * 0.1),
/// # )
/// # .with_limits(Vector([-2.0; 6]), Vector([2.0; 6]));
/// let seeds = AnalyticSeeds::new(&arm).expect("a spherical-wrist arm");
/// let target = arm.forward(&Vector([0.4, -0.3, 0.8, 0.2, 0.6, -1.1]));
///
/// let solution = IkProblem::from(&arm)
///     .pose(arm.end_effector(), target, 1.0)
///     .solve_multistart(seeds.starts(&target), &LmOptions::default());
/// assert!(solution.worst_residual().0 < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticSeeds<S: Scalar> {
    solver: Solver<S>,
    lower: Vector<S, 6>,
    upper: Vector<S, 6>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Solver<S: Scalar> {
    SphericalWrist(SphericalWrist<S>),
    ThreeParallel(ThreeParallel<S>),
}

impl<S: Scalar> AnalyticSeeds<S> {
    /// Seeds for `chain`, or `None` if it is neither a [`SphericalWrist`] nor a
    /// [`ThreeParallel`] arm.
    pub fn new(chain: &Chain<S, 6>) -> Option<Self> {
        let solver = SphericalWrist::new(chain)
            .map(Solver::SphericalWrist)
            .or_else(|_| ThreeParallel::new(chain).map(Solver::ThreeParallel))
            .ok()?;
        let (lower, upper) = chain.limits();
        Some(Self { solver, lower, upper })
    }

    /// The closed-form solutions for `target`, moved by whole turns into the limits: exact
    /// ones if the target is reachable, else the least-squares ones.
    pub fn starts(&self, target: &Se3<S>) -> impl Iterator<Item = [S; 6]> + '_ {
        let solutions = match &self.solver {
            Solver::SphericalWrist(solver) => solver.solve(target),
            Solver::ThreeParallel(solver) => solver.solve(target),
        };
        solutions
            .into_iter()
            .map(|q| core::array::from_fn(|i| into_limits(q[i], self.lower[i], self.upper[i])))
    }
}

/// `q + 2πn` for the turn count `n` that lands in `[lower, upper]`, or comes closest to it.
fn into_limits<S: Scalar>(q: S, lower: S, upper: S) -> S {
    let turn = S::TWO * S::PI;
    let outside = |x: S| {
        if x < lower {
            lower - x
        } else if x > upper {
            x - upper
        } else {
            S::ZERO
        }
    };
    [q, q - turn, q + turn, q - S::TWO * turn, q + S::TWO * turn]
        .into_iter()
        .fold(q, |best, x| if outside(x) < outside(best) { x } else { best })
}

#[cfg(test)]
mod tests {
    use super::into_limits;

    #[test]
    fn whole_turns_bring_angles_inside_when_possible() {
        let tau = core::f64::consts::TAU;
        assert_eq!(into_limits(0.5, -1.0, 1.0), 0.5);
        assert!((into_limits(0.5 + tau, -1.0, 1.0) - 0.5).abs() < 1e-12);
        assert!((into_limits(-3.0, 0.0, 4.0) - (tau - 3.0)).abs() < 1e-12);
        // No turn fits: keep the closest representative.
        assert!((into_limits(3.1_f64, -3.0, 3.0) - 3.1).abs() < 1e-12);
        assert_eq!(into_limits(2.0, f64::NEG_INFINITY, f64::INFINITY), 2.0);
    }
}
