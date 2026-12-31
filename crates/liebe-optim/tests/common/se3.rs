//! An SE(3) relative-pose factor and a synthetic grid pose graph.

use liebe_core::{LieGroup, LieJacobian, Se3, So3, Vector};
use liebe_optim::{Factor, Jacobians, Keys, Problem, Values, VarId};

use super::Rng;

/// `r = log(Z⁻¹ Xᵢ⁻¹ Xⱼ)` for a relative SE(3) measurement `Z`.
pub struct Relative {
    pub from: VarId<Se3<f64>>,
    pub to: VarId<Se3<f64>>,
    pub measured: Se3<f64>,
}

impl Factor<f64, 6> for Relative {
    fn keys(&self) -> impl Keys {
        (self.from, self.to)
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 6> {
        (self.measured.inverse() * x[self.from].inverse() * x[self.to]).log()
    }

    /// `∂r/∂δⱼ = J_r⁻¹(r)` and `∂r/∂δᵢ = −J_r⁻¹(r) Ad(Xⱼ⁻¹ Xᵢ)`.
    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 6>) {
        let jr_inv = Se3::right_jacobian_inv(self.residual(x));
        let relative = (x[self.to].inverse() * x[self.from]).adjoint();
        j.set(self.from, -(jr_inv * relative));
        j.set(self.to, jr_inv);
    }
}

/// A pose graph together with its variables and ground truth.
pub struct PoseGraph {
    pub problem: Problem<f64>,
    pub ids: Vec<VarId<Se3<f64>>>,
    pub truth: Vec<Se3<f64>>,
}

/// A `rows × cols` grid of poses in a gently curved sheet, with odometry along
/// rows and loop closures between neighbouring rows. The initial guess
/// composes noisy odometry, so it drifts away from the truth.
pub fn grid_pose_graph(rows: usize, cols: usize, seed: u64) -> PoseGraph {
    let mut rng = Rng::new(seed);
    let truth: Vec<Se3<f64>> = (0..rows * cols)
        .map(|k| {
            let (r, c) = ((k / cols) as f64, (k % cols) as f64);
            let rotation = So3::exp(Vector([0.05 * r, 0.03 * c, 0.2 * (0.1 * c).sin()]));
            Se3::from_rotation_translation(rotation, Vector([c, r, 0.3 * (0.2 * c).sin()]))
        })
        .collect();
    let noisy = |rng: &mut Rng, z: Se3<f64>| {
        let mut xi: Vector<f64, 6> = rng.gaussian(0.002);
        for k in 3..6 {
            xi[k] *= 0.5;
        }
        z * Se3::exp(xi)
    };

    let mut problem = Problem::new();
    let mut guess = truth[0];
    let mut ids = Vec::with_capacity(truth.len());
    for k in 0..truth.len() {
        if k > 0 {
            let anchor = if k % cols == 0 { k - cols } else { k - 1 };
            let step = noisy(&mut rng, truth[anchor].inverse() * truth[k]);
            guess = problem[ids[anchor]] * step * Se3::exp(rng.gaussian(0.01));
        }
        ids.push(problem.add_variable(guess));
    }
    problem.fix(ids[0]);
    for k in 0..truth.len() {
        let neighbours =
            [(k % cols + 1 < cols).then(|| k + 1), (k + cols < truth.len()).then(|| k + cols)];
        for j in neighbours.into_iter().flatten() {
            let measured = noisy(&mut rng, truth[k].inverse() * truth[j]);
            problem.add_factor(Relative { from: ids[k], to: ids[j], measured });
        }
    }
    PoseGraph { problem, ids, truth }
}
