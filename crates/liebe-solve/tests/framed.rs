//! A typed transform as the variable and measurement of an SE(3) prior.

use liebe::frames::{Transform, frames};
use liebe::{LieGroup, LieJacobian, Manifold, Se3, Vector};
use liebe_solve::{Factor, Jacobians, Keys, LevenbergMarquardt, Problem, Values, VarId, check};

frames!(World, Camera);
type Pose = Transform<World, Camera>;

struct PosePrior {
    pose: VarId<Pose>,
    measured: Pose,
}

impl Factor<f64, 6> for PosePrior {
    fn keys(&self) -> impl Keys {
        self.pose
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 6> {
        x[self.pose].boxminus(&self.measured).into_inner()
    }

    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 6>) {
        j.set(self.pose, Se3::right_jacobian_inv(self.residual(x)));
    }
}

#[test]
fn framed_pose_prior_uses_body_frame_coordinates() {
    let mut problem = Problem::new();
    let pose = problem.add_variable(Pose::new(Se3::IDENTITY));
    let measured = Pose::new(Se3::exp(Vector([1.5, -0.2, 0.6, 0.3, 0.5, -0.7])));
    let prior = PosePrior { pose, measured };
    // Central differences balance h² truncation and ε/h roundoff near h = ε^(1/3).
    let h = f64::EPSILON.cbrt();
    assert!(check::max_jacobian_error(&prior, problem.values(), h) < 16.0 * h * h);
    problem.add_factor(prior);
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged());
    assert!(problem[pose].boxminus(&measured).get().norm() < 1e-9);
}
