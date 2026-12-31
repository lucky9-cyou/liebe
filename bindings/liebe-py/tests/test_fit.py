"""Independent analytic trajectories and checks of the Python fitting boundary."""

from __future__ import annotations

import numpy as np
import pytest
from _stubs import assert_native_stub
from conftest import EPS, assert_close, control_tolerance

from liebe import _liebe, fit, se3, spline


def yaw(angle):
    """Hamilton quaternion for rotation by angle about +z."""
    zeros = np.zeros_like(angle)
    return np.stack([np.cos(angle / 2), zeros, zeros, np.sin(angle / 2)], axis=-1)


def trajectory(group, t):
    """A one-parameter subgroup, exactly reproduced by a uniform cubic spline."""
    rotation = yaw(0.4 * t)
    if group == "so3":
        return rotation
    translation = np.zeros((len(t), 3), dtype=t.dtype)
    if group == "se3":
        translation[:, 2] = 0.75 * t
        return np.column_stack((rotation, translation))
    return np.column_stack((rotation, translation, np.exp(0.2 * t)))


@pytest.mark.parametrize("group", ["so3", "se3", "sim3"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_body_velocity_controls_are_at_knot_centers(group, dtype):
    """The mean of the four control times with cubic basis weights is t."""
    start, step, count = 2.0, 0.25, 7
    t = np.linspace(0, 1, 33, dtype=dtype)
    poses = trajectory(group, t)
    fitter = fit.SplineFitter(group, count, start=start, step=step)
    fitter.add_pose((start + t)[::-1], np.asfortranarray(poses[::-1]))
    fitter.add_smoothness(0.001, samples=3)
    result = fitter.solve()
    assert result.start == start and result.step == step
    assert result.points.dtype == dtype
    assert result.summary.converged()
    assert result.summary.final_cost < result.summary.initial_cost
    assert 0 < result.summary.successful_steps <= result.summary.iterations
    centers = step * (np.arange(count) - 1)
    assert_close(result.points, trajectory(group, centers), control_tolerance(dtype))


def test_projected_velocity_recovers_yaw_from_one_pose():
    """A single angular velocity row fixes the observed component of a twist."""
    t = np.linspace(0, 1, 21)
    fitter = fit.SplineFitter("se3", 5, step=0.5)
    fitter.add_pose(0, [3, 0, 0, 0, 0, 0, 0])
    h = np.zeros((len(t), 1, 6))
    h[:, 0, 5] = 2 + t
    fitter.add_velocity(t, h, (0.4 * (2 + t))[:, None])
    options = fit.LmOptions(gradient_tolerance=1e-13)
    result = fitter.solve(options)
    assert result.summary.converged()
    centers = 0.5 * (np.arange(5) - 1)
    # Recover the endpoint controls through a cubic basis with weight 1/6.
    assert_close(result.points[:, :4], yaw(0.4 * centers), 8 * options.gradient_tolerance)
    np.testing.assert_array_equal(result.points[:, 4:], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_split_position_observations_ignore_conflicting_orientations(dtype):
    times = np.linspace(0, 1, 17, dtype=dtype)
    positions = times[:, None] * np.array([1, -0.5, 0.25], dtype=dtype)
    weights = np.diag([1, 1, 1, 0, 0, 0]).astype(dtype)
    fitter = fit.SplitSe3Fitter(point_count=5, step=0.5)
    # The two pose streams disagree by π/2 at every timestamp.
    for q in ([1, 0, 0, 0], [1, 0, 0, 1]):
        poses = se3.new(np.array(q, dtype=dtype), positions)
        fitter.add_pose(times, poses, sqrt_information=weights)
    result = fitter.solve()
    assert result.summary.converged()
    assert result.points.dtype == dtype
    path = spline.SplitSe3Spline(result.points, step=result.step)
    tolerance = control_tolerance(dtype)
    assert_close(path.evaluate(times)[:, 4:], positions, tolerance)
    # Half the squared norm for two identical three-coordinate residual streams.
    assert result.summary.final_cost <= positions.size * tolerance**2


def test_asynchronous_imu_recovers_rotating_parabola():
    """Two pose anchors plus body-frame IMU readings determine a quadratic path."""
    acceleration = np.array([0.5, -1.0, 0.25])
    velocity = np.array([0.25, 0.5, 0.0])
    gravity = np.array([0.0, -1.0, -9.75])
    rate = 0.6

    def position(t):
        return t[:, None] * velocity + 0.5 * t[:, None] ** 2 * acceleration

    anchors = np.array([0.0, 1.0])
    poses = np.column_stack((yaw(rate * anchors), position(anchors)))
    gyro_times = np.linspace(0, 1, 17)
    gyro = np.tile([0.0, 0.0, rate], (len(gyro_times), 1))
    t = np.arange(1, 32, 2) / 32
    # Dyadic times and coefficients make the second difference exact.
    h = 0.125
    world_force = (position(t + h) - 2 * position(t) + position(t - h)) / h**2 - gravity
    x, y, z = world_force.T
    c, s = np.cos(rate * t), np.sin(rate * t)
    force = np.column_stack((c * x + s * y, -s * x + c * y, z))

    step, count = 0.25, 7
    fitter = fit.SplitSe3Fitter(count, step=step)
    fitter.add_gyroscope(gyro_times, gyro, np.eye(3))
    fitter.add_accelerometer(t, force, gravity)
    fitter.add_pose(anchors, poses, 10 * np.eye(6))
    options = fit.LmOptions(gradient_tolerance=1e-12, step_tolerance=1e-12)
    result = fitter.solve(options)
    assert result.summary.converged()
    # A 1/6 endpoint basis weight amplifies the absolute LM step tolerance.
    tolerance = 8 * options.step_tolerance
    dimensions = 6 * len(anchors) + gyro.size + force.size
    assert result.summary.final_cost < 0.5 * dimensions * tolerance**2
    centers = step * (np.arange(count) - 1)
    # A uniform cubic basis has second central moment step² / 3.
    controls = position(centers) - acceleration * step**2 / 6
    assert_close(result.points[:, :4], yaw(rate * centers), tolerance)
    assert_close(result.points[:, 4:], controls, tolerance)


@pytest.mark.parametrize("split", [False, True])
def test_smoothness_uses_midpoints_and_time_scale(split):
    """Initial x controls [0, 0, 1, 1] give x'' = (1 − 2u) / step²."""
    step = 2.0
    fitter = fit.SplitSe3Fitter(4, step=step) if split else fit.SplineFitter("se3", 4, step=step)
    fitter.add_pose([0, step], [[1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0]])
    initial = fit.LmOptions(max_iterations=0)
    before = fitter.solve(initial).summary
    fitter.add_smoothness(4.0, samples=2)
    after = fitter.solve(initial).summary
    expected = 0.5 * 4.0 * step * (0.5 / step**2) ** 2
    assert abs(after.initial_cost - before.initial_cost - expected) <= 4 * EPS


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(("dtype", "start"), [(np.float32, 2**24), (np.float64, 2**53)])
def test_smoothness_midpoints_survive_large_time_origins(split, dtype, start):
    # At this origin only the endpoints of the segment are representable.
    times = np.array([start, start + 2], dtype=dtype)
    poses = np.array([[1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0]], dtype=dtype)
    fitter = (fit.SplitSe3Fitter(4, start=start, step=2) if split
              else fit.SplineFitter("se3", 4, start=start, step=2))
    # Initialize x = [0, 0, 1, 1] with zero pose cost, so only x'' = ±1/8 contributes.
    fitter.add_pose(times, poses, np.zeros((6, 6), dtype=dtype))
    fitter.add_smoothness(4, samples=2)
    result = fitter.solve(fit.LmOptions(max_iterations=0))
    assert result.summary.initial_cost == 1 / 16


@pytest.mark.parametrize(
    ("loss", "expected"),
    [
        ("squared", 25.0),
        (("huber", 2.0), 16.0),
        (("cauchy", 2.0), 4.0 * np.log1p(25.0 / 4)),
    ],
)
def test_robust_cost_uses_whitened_norm_and_preserves_iteration_limit(loss, expected):
    """Both readings have norm 5 after whitening with distinct matrices."""
    fitter = fit.SplitSe3Fitter(4)
    w = np.stack([np.eye(3), np.diag([3.0, 4.0, 1.0])])
    fitter.add_gyroscope([0.0, 1.0], [[3, 4, 0], [1, 1, 0]], w, loss)
    summary = fitter.solve(fit.LmOptions(max_iterations=0)).summary
    assert summary.termination == "max_iterations" and not summary.converged()
    assert summary.iterations == summary.successful_steps == 0
    assert summary.initial_cost == summary.final_cost
    assert abs(summary.initial_cost - expected) <= 4 * np.spacing(expected)


@pytest.mark.parametrize(
    ("dtype", "scale", "cost"),
    [
        (np.float32, 1e20, 0.5),
        (np.float32, 1e-20, np.float32(4.60517e-39)),
        (np.float64, 1e156, 0.5),
        (np.float64, 1e-156, 3.59203274507073e-310),
    ],
)
def test_cauchy_preserves_unit_gyro_cost_and_nonzero_gradient(dtype, scale, cost):
    """Costs rounded from ½ k² ln(1 + 1/k²) at 800 decimal digits."""
    fitter = fit.SplitSe3Fitter(4)
    fitter.add_gyroscope(dtype(0), np.array([1, 0, 0], dtype=dtype), loss=("cauchy", scale))
    options = fit.LmOptions(max_iterations=0, gradient_tolerance=0)
    result = fitter.solve(options)
    assert result.points.dtype == dtype
    assert result.summary.initial_cost == cost
    assert result.summary.termination == "max_iterations"


@pytest.mark.parametrize(("dtype", "scale"), [(np.float32, 4e-24), (np.float64, 9e-164)])
def test_cauchy_cost_reaches_the_least_positive_subnormal(dtype, scale):
    """At unit residual both ρ and ½ ρ round to one subnormal unit."""
    fitter = fit.SplitSe3Fitter(4)
    fitter.add_gyroscope(dtype(0), np.array([1, 0, 0], dtype=dtype), loss=("cauchy", scale))
    summary = fitter.solve().summary
    assert summary.initial_cost == np.finfo(dtype).smallest_subnormal


def test_add_copies_unaligned_inputs_and_promotes_across_streams():
    t = np.linspace(0, 1, 5, dtype=np.float32)
    x = np.ndarray((5, 4), dtype=np.float32, buffer=bytearray(81), offset=1)
    x[:] = [-2, 0, 0, 0]
    fitter = fit.SplineFitter("so3", 4)
    fitter.add_pose(t, x)
    x[:] = np.nan
    assert fitter.solve().points.dtype == np.float32
    fitter.add_velocity(0.5, np.eye(3), [0, 0, 0])
    result = fitter.solve()
    assert result.points.dtype == np.float64
    assert result.summary.converged() and result.summary.final_cost == 0


@pytest.mark.parametrize(
    "arguments",
    [
        {"point_count": 3}, {"point_count": 4, "start": np.nan},
        {"point_count": 4, "step": 0}, {"point_count": 4, "step": np.inf},
    ],
)
def test_fitter_rejects_invalid_knots(arguments):
    with pytest.raises(ValueError):
        fit.SplitSe3Fitter(**arguments)


@pytest.mark.parametrize(
    "insert",
    [
        lambda f: f.add_pose([], np.empty((0, 7))),
        lambda f: f.add_pose([0, 1], np.ones((1, 7))),
        lambda f: f.add_pose([[0]], np.ones(7)),
        lambda f: f.add_pose(0, np.ones(8)),
        lambda f: f.add_pose(0, np.zeros(7)),
        lambda f: f.add_pose(0, [1, 0, 0, 0, np.nan, 0, 0]),
        lambda f: f.add_pose(0, np.ones(7), np.eye(7)),
        lambda f: f.add_gyroscope(np.nan, np.ones(3)),
        lambda f: f.add_gyroscope(0, np.ones(3), loss=("cauchy", 0)),
        lambda f: f.add_gyroscope(0, np.ones(3), loss=("huber", np.nan)),
        lambda f: f.add_gyroscope(0, np.ones(3), loss="unknown"),
        lambda f: f.add_accelerometer(0, [0, 0, np.inf], [0, 0, -9.81]),
        lambda f: f.add_accelerometer(0, np.ones(3), np.ones((1, 3))),
        lambda f: f.add_accelerometer(0, np.ones(3), np.ones(3), np.full((3, 3), np.nan)),
        lambda f: f.add_smoothness(-1),
        lambda f: f.add_smoothness(1, samples=0),
    ],
)
def test_invalid_measurement_does_not_modify_fitter(insert):
    fitter = fit.SplitSe3Fitter(4)
    with pytest.raises(ValueError):
        insert(fitter)
    with pytest.raises(ValueError, match="observation"):
        fitter.solve()


def test_coupled_group_and_velocity_dimensions_are_checked():
    with pytest.raises(ValueError, match="group"):
        fit.SplineFitter("unknown", 4)
    fitter = fit.SplineFitter("sim3", 4)
    with pytest.raises(ValueError, match="scale"):
        fitter.add_pose(0, [1, 0, 0, 0, 0, 0, 0, -1])
    with pytest.raises(ValueError, match="velocity"):
        fitter.add_velocity(0, np.eye(8), np.ones(8))
    with pytest.raises(ValueError, match="matrix"):
        fitter.add_velocity(0, np.eye(3), np.ones(3))


@pytest.mark.parametrize("t", [-EPS, np.nextafter(1.0, 2.0)])
def test_out_of_domain_raises_value_error_before_creating_a_factor(t):
    fitter = fit.SplitSe3Fitter(4)
    fitter.add_gyroscope(t, [0, 0, 0])
    with pytest.raises(ValueError, match="domain"):
        fitter.solve()


@pytest.mark.parametrize(
    "options",
    [
        fit.LmOptions(max_iterations=-1),
        fit.LmOptions(gradient_tolerance=-1),
        fit.LmOptions(cost_tolerance=np.nan),
        fit.LmOptions(step_tolerance=np.inf),
        fit.LmOptions(initial_lambda=-1),
    ],
)
def test_solver_rejects_invalid_options(options):
    fitter = fit.SplineFitter("so3", 4)
    fitter.add_pose(0, [1, 0, 0, 0])
    with pytest.raises(ValueError):
        fitter.solve(options)


def test_fit_stub_matches_private_native_module():
    assert_native_stub(_liebe._fit)


def test_shared_projection_and_per_reading_matrices_give_identical_results():
    t = np.linspace(0, 1, 11)
    h = np.hstack([np.zeros((3, 3)), np.eye(3)])
    z = np.tile([0.0, 0.0, 0.4], (len(t), 1))

    def solve(projection):
        fitter = fit.SplineFitter("se3", point_count=5, step=0.5)
        fitter.add_pose(0, [1, 0, 0, 0, 0, 0, 0])
        fitter.add_velocity(t, projection, z)
        return fitter.solve()

    shared = solve(h)
    explicit = solve(np.broadcast_to(h, (len(t), 3, 6)))
    assert shared.summary.converged()
    assert shared.summary == explicit.summary
    np.testing.assert_array_equal(shared.points, explicit.points)


def test_native_solver_rejects_complex_lm_tolerance():
    rows = [("pose", np.zeros(1), np.ones((1, 4)), np.eye(3), None, ("squared", 1.0))]
    options = fit.LmOptions(step_tolerance=np.complex128(complex(1, np.nan)))
    with pytest.raises(TypeError, match="real"):
        _liebe._fit.solve("so3", 0.0, 1.0, 4, rows, [], options)


def test_native_solver_checks_shapes_and_dtype_before_reading_buffers():
    times = np.array([0.0, 0.5, 1.0])
    rotations = np.tile([1.0, 0, 0, 0], (3, 1))

    def solve(poses, weights):
        rows = [("pose", times, poses, weights, None, ("squared", 1.0))]
        return _liebe._fit.solve("so3", 0.0, 1.0, 4, rows, [], fit.LmOptions())

    with pytest.raises(TypeError, match="C-contiguous"):
        solve(np.asfortranarray(rotations), np.eye(3))
    with pytest.raises(TypeError):
        solve(rotations.astype(np.float32), np.eye(3))
    with pytest.raises(ValueError, match="time"):
        solve(rotations[:1], np.eye(3))
    with pytest.raises(ValueError, match="matrix"):
        solve(rotations, np.ones((3, 2, 3)))
    with pytest.raises(ValueError, match="width"):
        solve(rotations, np.eye(4))
    with pytest.raises(ValueError, match="quaternion"):
        solve(np.zeros_like(rotations), np.eye(3))


def test_invalid_scale_after_conversion_to_working_precision_is_rejected():
    fitter = fit.SplineFitter("so3", 4)
    fitter.add_pose(np.float32(0), np.ones(4, dtype=np.float32), loss=("huber", 1e-100))
    with pytest.raises(ValueError, match="scale"):
        fitter.solve()


def test_single_precision_checks_tolerance_sign_before_narrowing():
    fitter = fit.SplineFitter("so3", 4)
    fitter.add_pose(np.float32(0), np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError, match="nonnegative"):
        fitter.solve(fit.LmOptions(step_tolerance=-1e-100))


@pytest.mark.parametrize(
    "value", [np.complex128(1 + 2j), np.array([1.0]), np.array(np.complex128(1 + 2j), dtype=object)]
)
def test_real_solver_parameters_reject_complex_and_nonscalar_inputs(value):
    with pytest.raises(ValueError, match="real scalar"):
        fit.SplitSe3Fitter(4, start=value)
    fitter = fit.SplitSe3Fitter(4)
    with pytest.raises(ValueError, match="real scalar"):
        fitter.add_smoothness(value)
    with pytest.raises(ValueError, match="real scalar"):
        fitter.add_gyroscope(0, [0, 0, 0], loss=("huber", value))
    fitter.add_gyroscope(0, [0, 0, 0])
    with pytest.raises(ValueError, match="real scalar"):
        fitter.solve(fit.LmOptions(gradient_tolerance=value))


@pytest.mark.parametrize(
    ("start", "step"),
    [(2**53, 1.5), (0.0, 1e-160)],
)
def test_unrepresentable_knot_spacing_is_rejected(start, step):
    fitter = fit.SplineFitter("so3", 7, start=start, step=step)
    fitter.add_pose(start, [1, 0, 0, 0])
    with pytest.raises(ValueError):
        fitter.solve()


@pytest.mark.parametrize(("dtype", "step"), [(np.float32, 6e-20), (np.float64, 1e-154)])
def test_split_fit_rejects_overflowing_acceleration_weights(dtype, step):
    fitter = fit.SplitSe3Fitter(4, step=step)
    fitter.add_gyroscope(dtype(0), np.zeros(3, dtype=dtype))
    with pytest.raises(ValueError, match="step"):
        fitter.solve()


def test_unrepresentable_problem_sizes_fail_before_allocation():
    limit = np.iinfo(np.intp).max
    fitter = fit.SplitSe3Fitter(limit)
    fitter.add_pose(0, [1, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="count"):
        fitter.solve()
    smoother = fit.SplitSe3Fitter(5)
    smoother.add_gyroscope(0, [0, 0, 0])
    smoother.add_smoothness(1, samples=limit)
    with pytest.raises(ValueError, match="count"):
        smoother.solve()


def test_nonfinite_objective_returns_unsuccessful_report():
    fitter = fit.SplitSe3Fitter(4)
    fitter.add_gyroscope(0, [1e300, 0, 0])
    summary = fitter.solve().summary
    assert summary.termination == "non_finite" and not summary.converged()
    assert np.isinf(summary.final_cost)


def test_solver_requires_named_options_and_a_single_loss_description():
    fitter = fit.SplineFitter("so3", 4)
    with pytest.raises(ValueError, match="squared"):
        fitter.add_pose(0, [1, 0, 0, 0], loss=np.array(["squared"]))
    fitter.add_pose(0, [1, 0, 0, 0])
    with pytest.raises(TypeError, match="LmOptions"):
        fitter.solve({"max_iterations": 0})


def test_single_precision_requires_distinct_integer_and_midpoint_indices():
    gyro = np.zeros(3, dtype=np.float32)
    times = np.float32(0)
    fitter = fit.SplitSe3Fitter(2**24 + 4)
    fitter.add_gyroscope(times, gyro)
    with pytest.raises(ValueError, match="count"):
        fitter.solve()
    smoother = fit.SplitSe3Fitter(4)
    smoother.add_gyroscope(times, gyro)
    smoother.add_smoothness(1, samples=2**23 + 1)
    with pytest.raises(ValueError, match="count"):
        smoother.solve()
