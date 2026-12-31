//! Levenberg–Marquardt end to end: closed-form agreement, robust kernels,
//! positivity and sphere constraints, a rotation pose graph, and the Jacobian checker.

mod common;

use common::{Between, Prior, Rng, angle_between};
use liebe::numeric::central_difference;
use liebe::{LieGroup, Mat3, Matrix, So3, Vec3, Vector};
use liebe_solve::check::max_jacobian_error;
use liebe_solve::{
    DenseLdlt, Factor, InverseDepth, Jacobians, Keys, LevenbergMarquardt, LinearSolver,
    LmTermination, Loss, NotPositiveDefinite, PositiveScalar, Problem, S2, SymmetricMatrix, Values,
    VarId,
};

/// `r = aᵀx − b`.
struct Row {
    x: VarId<Vector<f64, 3>>,
    a: Vector<f64, 3>,
    b: f64,
}

impl Factor<f64, 1> for Row {
    fn keys(&self) -> impl Keys {
        self.x
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 1> {
        Vector([self.a.dot(&x[self.x]) - self.b])
    }

    fn jacobians(&self, _: &Values<f64>, j: &mut Jacobians<f64, 1>) {
        j.set(self.x, Matrix([self.a.0]));
    }
}

/// `r = u − m` for a unit bearing `u` and a noisy unit measurement `m`.
struct Bearing {
    u: VarId<S2<f64>>,
    measured: Vec3<f64>,
}

impl Factor<f64, 3> for Bearing {
    fn keys(&self) -> impl Keys {
        self.u
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 3> {
        x[self.u].direction() - self.measured
    }

    /// `∂ exp_u(B δ)/∂δ = B(u)` at `δ = 0`.
    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 3>) {
        j.set(self.u, x[self.u].basis());
    }
}

/// `r = ρ − ρ̄`.
struct Pull {
    rho: VarId<PositiveScalar<f64>>,
    target: f64,
}

impl Factor<f64, 1> for Pull {
    fn keys(&self) -> impl Keys {
        self.rho
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 1> {
        Vector([x[self.rho].value() - self.target])
    }

    /// `∂(ρ eᵟ)/∂δ = ρ`.
    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 1>) {
        j.set(self.rho, Matrix([[x[self.rho].value()]]));
    }
}

/// `r = p(x) − p̄` for an inverse-depth landmark.
struct Landmark {
    x: VarId<InverseDepth<f64>>,
    measured: Vec3<f64>,
}

impl Factor<f64, 3> for Landmark {
    fn keys(&self) -> impl Keys {
        self.x
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 3> {
        x[self.x].point() - self.measured
    }

    /// `∂p/∂δ = [B(b)/ρ, −b/ρ]` for `p = b/ρ`.
    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 3>) {
        let landmark = x[self.x];
        let inv_rho = 1.0 / landmark.rho().value();
        let (basis, b) = (landmark.bearing().basis(), landmark.bearing().direction());
        j.set(self.x, Matrix::from_fn(|i, k| if k < 2 { basis[i][k] } else { -b[i] } * inv_rho));
    }
}

/// `∂r/∂δ = I`: right only at `r = 0`.
struct WrongPrior(Prior);

impl Factor<f64, 3> for WrongPrior {
    fn keys(&self) -> impl Keys {
        self.0.rotation
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 3> {
        self.0.residual(x)
    }

    fn jacobians(&self, _: &Values<f64>, j: &mut Jacobians<f64, 3>) {
        j.set(self.0.rotation, Mat3::identity());
    }
}

/// `(MᵀM)⁻¹ Mᵀ b` with the 3 × 3 inverse by cofactors.
fn normal_equations_solution(rows: &[(Vector<f64, 3>, f64)]) -> Vector<f64, 3> {
    let mut ata = Mat3::zeros();
    let mut atb = Vector::zeros();
    for &(a, b) in rows {
        ata += a.outer(&a);
        atb += a * b;
    }
    let [m0, m1, m2] = ata.0.map(Vector);
    let inverse = Mat3::from_columns(&m1.cross(&m2), &m2.cross(&m0), &m0.cross(&m1))
        * (1.0 / ata.determinant());
    inverse * atb
}

#[test]
fn linear_least_squares_matches_the_closed_form() {
    let mut rng = Rng::new(7);
    let rows: Vec<_> = (0..40).map(|_| (rng.gaussian::<3>(1.0), rng.normal())).collect();

    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([10.0, -5.0, 3.0]));
    for &(a, b) in &rows {
        problem.add_factor(Row { x, a, b });
    }
    let summary = LevenbergMarquardt::default().solve(&mut problem);

    assert!(summary.converged(), "{summary:?}");
    let expected = normal_equations_solution(&rows);
    assert!((problem[x] - expected).norm() < 1e-10, "{:?} vs {expected:?}", problem[x]);
}

/// Inliers `R* exp(n)` with `n ~ N(0, σ²I)`, plus uniformly random outliers.
fn rotation_samples(
    rng: &mut Rng,
    truth: So3<f64>,
    inliers: usize,
    outliers: usize,
) -> Vec<So3<f64>> {
    let noisy = (0..inliers).map(|_| truth * So3::exp(rng.gaussian::<3>(0.01))).collect::<Vec<_>>();
    noisy.into_iter().chain((0..outliers).map(|_| rng.rotation())).collect()
}

fn average(samples: &[So3<f64>], initial: So3<f64>, loss: Loss<f64>) -> So3<f64> {
    let mut problem = Problem::new();
    let rotation = problem.add_variable(initial);
    for &measured in samples {
        problem.add_robust_factor(Prior { rotation, measured }, loss);
    }
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    problem[rotation]
}

#[test]
fn rotation_average_recovers_the_truth_from_noisy_samples() {
    let mut rng = Rng::new(11);
    let truth = So3::exp(Vector([0.4, -1.1, 0.7]));
    let samples = rotation_samples(&mut rng, truth, 60, 0);
    let estimate = average(&samples, So3::IDENTITY, Loss::Squared);
    // σ/√n ≈ 1.3e-3 per axis.
    assert!(angle_between(estimate, truth) < 5e-3);
}

#[test]
fn irls_weight_differentiates_the_loss_in_the_squared_norm() {
    let h = f64::EPSILON.cbrt();
    for loss in [Loss::Squared, Loss::Huber(1.5), Loss::Cauchy(1.5)] {
        for s in [0.25, 2.0, 2.5, 6.0] {
            let derivative = central_difference(|Vector([ds])| Vector([loss.rho(s + ds)]), h);
            // Smooth samples on both sides of the Huber join. Central differences
            // incur O(h²) truncation and O(ε/h) roundoff at this scale.
            assert!((loss.weight(s) - derivative[0][0]).abs() <= 8.0 * h * h, "{loss:?}, s={s}");
        }
    }
}

#[test]
fn robust_kernels_reject_outliers_that_bias_least_squares() {
    let mut rng = Rng::new(13);
    let truth = So3::exp(Vector([0.4, -1.1, 0.7]));
    let samples = rotation_samples(&mut rng, truth, 60, 20);

    let squared = average(&samples, So3::IDENTITY, Loss::Squared);
    let huber = average(&samples, So3::IDENTITY, Loss::Huber(0.05));
    // Cauchy is redescending, so it starts from the convex Huber solution.
    let cauchy = average(&samples, huber, Loss::Cauchy(0.05));

    let (squared, huber, cauchy) =
        (angle_between(squared, truth), angle_between(huber, truth), angle_between(cauchy, truth));
    assert!(squared > 0.05, "squared error {squared}");
    assert!(huber < 0.02, "huber error {huber}");
    assert!(cauchy < 5e-3, "cauchy error {cauchy}");
}

#[test]
fn rotation_pose_graph_converges_from_far_initial_guesses() {
    let mut rng = Rng::new(17);
    let truth: Vec<_> = (0..6).map(|_| rng.rotation()).collect();
    let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)];

    let mut problem = Problem::new();
    let ids: Vec<_> = truth
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let guess = if i == 0 { r } else { r * So3::exp(rng.rotation_vector(1.5)) };
            problem.add_variable(guess)
        })
        .collect();
    problem.fix(ids[0]);
    for (i, j) in edges {
        let measured = truth[i].inverse() * truth[j];
        problem.add_factor(Between { from: ids[i], to: ids[j], measured });
    }

    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    for (&id, &r) in ids.iter().zip(&truth) {
        assert!(angle_between(problem[id], r) < 1e-9);
    }
}

#[test]
fn bearing_fit_converges_next_to_the_south_pole() {
    let mut rng = Rng::new(19);
    for truth in [Vec3::new(0.0, 0.0, -1.0), Vec3::new(1e-4, -2e-4, -1.0)] {
        let measurements: Vec<_> =
            (0..30).map(|_| (truth + rng.gaussian::<3>(0.01)).normalized()).collect();

        let mut problem = Problem::new();
        let u = problem.add_variable(S2::new(Vec3::new(1.0, 0.3, 0.2)));
        for &measured in &measurements {
            problem.add_factor(Bearing { u, measured });
        }
        let summary = LevenbergMarquardt::default().solve(&mut problem);

        assert!(summary.converged(), "{summary:?}");
        // The chordal mean on S² is the normalized Euclidean mean.
        let mean = measurements.iter().fold(Vec3::zeros(), |acc, &m| acc + m).normalized();
        assert!((problem[u].direction() - mean).norm() < 1e-9);
    }
}

#[test]
fn positive_scalar_stays_positive_when_pulled_below_zero() {
    let mut problem = Problem::new();
    let rho = problem.add_variable(PositiveScalar::new(10.0));
    problem.add_factor(Pull { rho, target: -1.0 });
    let _ = LevenbergMarquardt::default().solve(&mut problem);
    let rho = problem[rho].value();
    assert!(rho > 0.0 && rho < 1e-3, "ρ = {rho}");
}

#[test]
fn positive_scalar_reaches_a_tiny_target() {
    let mut problem = Problem::new();
    let rho = problem.add_variable(PositiveScalar::new(10.0));
    problem.add_factor(Pull { rho, target: 2e-3 });
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    // The gradient tolerance is absolute and ∂r/∂δ = ρ is small here, so the
    // solver stops at a relative error of ~1e-7 rather than at machine precision.
    assert!((problem[rho].value() / 2e-3 - 1.0).abs() < 1e-6);
}

#[test]
fn inverse_depth_recovers_a_far_landmark() {
    let truth = Vec3::new(3.0, -2.0, 1e4);
    let mut problem = Problem::new();
    let x = problem.add_variable(InverseDepth::from_point(Vec3::new(1.0, 1.0, 5.0)));
    problem.add_factor(Landmark { x, measured: truth });
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!((problem[x].point() - truth).norm() < 1e-6 * truth.norm());
}

#[test]
fn fixed_variables_do_not_move() {
    let mut problem = Problem::new();
    let start = So3::exp(Vector([1.0, 0.0, 0.0]));
    let rotation = problem.add_variable(start);
    problem.fix(rotation);
    problem.add_factor(Prior { rotation, measured: So3::IDENTITY });
    let summary = LevenbergMarquardt::default().solve(&mut problem);
    assert_eq!(summary.termination(), LmTermination::GradientTolerance);
    assert_eq!(problem[rotation], start);
}

#[test]
fn analytic_jacobians_match_central_differences() {
    let mut rng = Rng::new(23);
    let mut problem = Problem::new();
    let (a, b) = (problem.add_variable(rng.rotation()), problem.add_variable(rng.rotation()));
    let u = problem.add_variable(S2::new(Vec3::new(1e-7, 0.0, -1.0)));
    let rho = problem.add_variable(PositiveScalar::new(0.3));
    let x = problem.add_variable(InverseDepth::from_point(Vec3::new(0.5, -0.2, 40.0)));
    let values = problem.values();

    let measured = rng.rotation();
    assert!(max_jacobian_error(&Prior { rotation: a, measured }, values, 1e-6) < 1e-8);
    assert!(max_jacobian_error(&Between { from: a, to: b, measured }, values, 1e-6) < 1e-8);
    let bearing = Bearing { u, measured: Vec3::new(0.0, 0.1, -1.0) };
    assert!(max_jacobian_error(&bearing, values, 1e-6) < 1e-8);
    assert!(max_jacobian_error(&Pull { rho, target: 1.0 }, values, 1e-6) < 1e-8);
    let landmark = Landmark { x, measured: Vec3::zeros() };
    assert!(max_jacobian_error(&landmark, values, 1e-6) < 1e-6);
}

#[test]
fn jacobian_checker_catches_a_wrong_jacobian() {
    let mut problem = Problem::new();
    let rotation = problem.add_variable(So3::exp(Vector([0.0, 2.0, 0.5])));
    let wrong = WrongPrior(Prior { rotation, measured: So3::IDENTITY });
    assert!(max_jacobian_error(&wrong, problem.values(), 1e-6) > 0.1);
}

#[test]
fn dense_ldlt_solves_a_damped_system_and_rejects_indefinite_ones() {
    let mut rng = Rng::new(29);
    let n = 6;
    let a: Vec<Vector<f64, 6>> = (0..8).map(|_| rng.gaussian(1.0)).collect();
    let mut h = SymmetricMatrix::zeros(n);
    for row in &a {
        for i in 0..n {
            for j in 0..n {
                h[(i, j)] += row[i] * row[j];
            }
        }
    }
    let d = vec![0.1; n];
    let b: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let mut x = vec![0.0; n];
    DenseLdlt::new().solve(&h, &d, &b, &mut x).unwrap();
    for i in 0..n {
        let ax = (0..n).map(|j| (h[(i, j)] + if i == j { d[i] } else { 0.0 }) * x[j]).sum::<f64>();
        assert!((ax - b[i]).abs() < 1e-12);
    }

    let mut indefinite = SymmetricMatrix::zeros(2);
    (indefinite[(0, 0)], indefinite[(1, 1)]) = (1.0, -1.0);
    let result = DenseLdlt::new().solve(&indefinite, &[0.0; 2], &[1.0; 2], &mut [0.0; 2]);
    assert_eq!(result, Err(NotPositiveDefinite));
}
