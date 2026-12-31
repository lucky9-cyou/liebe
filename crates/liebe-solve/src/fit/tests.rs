//! Every spline factor's analytic Jacobian against central differences on the manifold.

use liebe::{LieGroup, LieJacobian, Manifold, Matrix, Se3, Sim3, So3, Vec3, Vector};

use super::factors::{
    Accelerometer, Derivative, Gyroscope, Motion, Pose, SplitPose, SplitSmoothness, SplitWindow,
    Window,
};
use super::group::SplineGroup;
use crate::check::max_jacobian_error;
use crate::factor::Factor;
use crate::problem::Problem;

/// A deterministic tangent vector with entries in `(−scale, scale)`.
fn tangent<const N: usize>(seed: usize, scale: f64) -> Vector<f64, N> {
    Vector::from_fn(|i| scale * (1.7 * (seed * N + i) as f64 + 0.3).sin())
}

/// A problem holding a random walk of four control points.
fn window<G: SplineGroup<DOF, Scalar = f64>, const DOF: usize>(
    problem: &mut Problem<f64>,
    seed: usize,
) -> Window<G> {
    let mut point = G::exp(tangent(seed, 1.5));
    core::array::from_fn(|k| {
        if k > 0 {
            point = point * G::exp(tangent(seed + k, 0.6));
        }
        problem.add_variable(point)
    })
}

fn split_window(problem: &mut Problem<f64>, u: f64) -> SplitWindow<f64> {
    SplitWindow {
        rotations: window::<So3<f64>, 3>(problem, 4),
        positions: core::array::from_fn(|k| problem.add_variable(tangent::<3>(9 + k, 3.0))),
        u,
        step: 0.4,
    }
}

const H: f64 = 1e-6;

fn check_pose<G: SplineGroup<DOF, Scalar = f64>, const DOF: usize>(tolerance: f64) {
    for (seed, u) in [(1, 0.0), (2, 0.37), (3, 1.0)] {
        let mut problem = Problem::new();
        let window = window::<G, DOF>(&mut problem, seed);
        let factor = Pose {
            window,
            u,
            measured_inverse: G::exp(tangent(seed + 7, 0.8)).inverse(),
            sqrt_information: Matrix::from_fn(|r, c| if r == c { 2.0 } else { 0.1 }),
        };
        let error = max_jacobian_error(&factor, problem.values(), H);
        assert!(error < tolerance, "u = {u}: {error:e}");
    }
}

fn check_motion<G: SplineGroup<DOF, Scalar = f64>, const DOF: usize>(derivative: Derivative) {
    for (seed, u) in [(1, 0.0), (2, 0.61), (3, 1.0)] {
        let mut problem = Problem::new();
        let window = window::<G, DOF>(&mut problem, seed);
        let h = Matrix::<f64, 2, DOF>::from_fn(|r, c| ((r + 2 * c) as f64).cos());
        let factor = Motion { window, u, step: 0.3, derivative, h, z: Vector([0.4, -0.1]) };
        let error = max_jacobian_error(&factor, problem.values(), H);
        assert!(error < 1e-4, "{derivative:?} at u = {u}: {error:e}");
    }
}

#[test]
fn pose_factor_jacobians() {
    check_pose::<So3<f64>, 3>(1e-6);
    check_pose::<Se3<f64>, 6>(1e-6);
    check_pose::<Sim3<f64>, 7>(1e-5);
}

#[test]
fn motion_factor_jacobians() {
    for derivative in [Derivative::Velocity, Derivative::Acceleration] {
        check_motion::<So3<f64>, 3>(derivative);
        check_motion::<Se3<f64>, 6>(derivative);
        check_motion::<Sim3<f64>, 7>(derivative);
    }
}

#[test]
fn stationary_split_factors_have_zero_inertial_residuals_at_a_large_offset() {
    let mut problem = Problem::<f32>::new();
    let window = SplitWindow {
        rotations: core::array::from_fn(|_| problem.add_variable(So3::IDENTITY)),
        positions: core::array::from_fn(|_| problem.add_variable(Vec3::new(1e4, 0.0, 0.0))),
        u: 0.001 / 0.01,
        step: 0.01,
    };
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let accel =
        Accelerometer { window, measured: -gravity, gravity, sqrt_information: Matrix::identity() };
    let smooth = SplitSmoothness { window, scale: 1.0 };
    assert_eq!(accel.residual(problem.values()), Vec3::zeros());
    assert_eq!(smooth.residual(problem.values()), Vector::zeros());
}

#[test]
fn split_factor_jacobians() {
    for u in [0.0, 0.45, 1.0] {
        let mut problem = Problem::new();
        let window = split_window(&mut problem, u);
        let values = problem.values();
        let sqrt_information = Matrix::<f64, 3, 3>::from_fn(|r, c| if r == c { 3.0 } else { 0.2 });

        let pose = SplitPose {
            window,
            rotation_inverse: So3::exp(tangent(2, 0.5)).inverse(),
            translation: Vec3::new(0.3, -1.0, 2.0),
            sqrt_information: Matrix::from_fn(|r, c| if r == c { 2.0 } else { 0.05 }),
        };
        let gyro = Gyroscope { window, measured: tangent(3, 1.0), sqrt_information };
        let accel = Accelerometer {
            window,
            measured: tangent(5, 9.0),
            gravity: Vec3::new(0.0, 0.0, -9.81),
            sqrt_information,
        };
        let smooth = SplitSmoothness { window, scale: 0.7 };

        assert!(max_jacobian_error(&pose, values, H) < 1e-6, "pose at u = {u}");
        assert!(max_jacobian_error(&gyro, values, H) < 1e-5, "gyro at u = {u}");
        assert!(max_jacobian_error(&accel, values, H) < 1e-5, "accel at u = {u}");
        assert!(max_jacobian_error(&smooth, values, H) < 1e-5, "smoothness at u = {u}");
    }
}

/// Regression: the former central-difference Sim3 path stepped by `∛ε` across the `log` branch
/// cut, so with an increment at `θ = π − 10⁻⁷` its `J_r⁻¹` was off by `~5·10⁵`. The analytic
/// Jacobians must hold there, checked with steps far smaller than the distance to `π`.
#[test]
fn sim3_jacobians_hold_next_to_a_half_turn_increment() {
    let theta = core::f64::consts::PI - 1e-7;
    let axis = Vec3::new(0.48, -0.6, 0.64);
    let half_turn = |v: Vec3<f64>, sigma: f64| {
        Vector::concat(Vector::<_, 6>::concat(v, axis * theta), Vector([sigma]))
    };

    let zeta = half_turn(Vec3::new(0.3, -0.2, 0.5), 0.4);
    let product = <Sim3<f64> as SplineGroup<7>>::right_jacobian_inv(zeta)
        * <Sim3<f64> as LieJacobian<7>>::right_jacobian(zeta);
    let defect = (product - Matrix::identity()).max_abs();
    assert!(defect < 1e-12, "J_r⁻¹ J_r − I = {defect:e}");

    let base = Sim3::exp(tangent(1, 0.5));
    let second = base * Sim3::exp(tangent(2, 0.3));
    let third = second * Sim3::exp(half_turn(Vec3::new(-0.4, 0.1, 0.2), -0.3));
    let points = [base, second, third, third * Sim3::exp(tangent(3, 0.4))];
    let u = 0.55;
    let at = |points| <Sim3<f64> as SplineGroup<7>>::linearize(points, u);
    let linearization = at(points);
    let h = 1e-9;
    for k in 0..4 {
        let direction = tangent::<7>(10 + k, 1.0);
        let mut moved = points;
        moved[k] = moved[k].boxplus(direction * h);
        let actual = at(moved).pose().boxminus(&linearization.pose()) * (1.0 / h);
        let predicted = linearization.pose_jacobians()[k] * direction;
        let error = (actual - predicted).norm() / liebe::linalg::max_abs([1.0, predicted.norm()]);
        assert!(error < 1e-5, "control point {k}: relative error {error:e}");
    }
}
