"""Spline geometry, right perturbations, derivative frames and NumPy boundaries."""

from __future__ import annotations

import ast
import doctest
import inspect
from importlib.resources import files

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.linalg import fractional_matrix_power

from liebe import _liebe, se3, sim3, so3, spline

CUMULATIVE = [
    (spline.So3Spline, so3, 3),
    (spline.Se3Spline, se3, 6),
    (spline.Sim3Spline, sim3, 7),
]
TRAJECTORIES = [*CUMULATIVE, (spline.SplitSe3Spline, se3, 6)]
EPS = np.finfo(float).eps
# A centered difference has error O(h² + ε/h). The largest blocks include
# four products and the acceleration factor 1 / step² = 4.
H = np.cbrt(EPS)
DIFFERENCE_TOL = 32 * H**2


def _basis(n):
    """Independent ordinary cubic basis on [0, n - 3]."""
    return BSpline(np.arange(-3, n + 1), np.eye(n), 3)


def _difference(group, plus, minus, pose):
    inverse = group.inverse(pose)
    return (
        group.log(group.compose(inverse, plus)) - group.log(group.compose(inverse, minus))
    ) / (2 * H)


@pytest.mark.parametrize(("curve", "group", "d"), CUMULATIVE)
def test_cumulative_pose_matches_principal_matrix_powers(rng, curve, group, d):
    points = group.exp(rng.normal(size=(6, d)) * 0.2)
    path = curve(points, start=-2.0, step=0.5)
    matrices = group.to_matrix(points)
    for s in [0.0, 1.375, 3.0]:
        weights = _basis(len(points))(s)
        expected = matrices[0]
        for j in range(1, len(points)):
            relative = np.linalg.solve(matrices[j - 1], matrices[j])
            expected = expected @ fractional_matrix_power(relative, weights[j:].sum())
        pose = path.evaluate(path.start + path.step * s)
        # Five fractional matrix powers and products near the identity.
        np.testing.assert_allclose(group.to_matrix(pose), expected, rtol=0, atol=256 * EPS)


@pytest.mark.parametrize(("curve", "group", "d"), CUMULATIVE)
def test_sample_is_body_velocity_and_its_time_derivative(rng, curve, group, d):
    path = curve(group.exp(rng.normal(size=(6, d)) * 0.2), start=0.25, step=0.5)
    t = 0.925
    sample = path.sample(t)
    plus = path.sample(t + H)
    minus = path.sample(t - H)
    velocity = _difference(group, plus.pose, minus.pose, sample.pose)
    acceleration = (plus.velocity - minus.velocity) / (2 * H)
    np.testing.assert_allclose(sample.velocity, velocity, rtol=0, atol=DIFFERENCE_TOL)
    np.testing.assert_allclose(sample.acceleration, acceleration, rtol=0, atol=DIFFERENCE_TOL)


@pytest.mark.parametrize(("curve", "group", "d"), CUMULATIVE)
def test_all_four_right_control_jacobians_match_centered_differences(rng, curve, group, d):
    points = group.exp(rng.normal(size=(6, d)) * 0.2)
    path = curve(points, step=0.5)
    t = 0.675
    pose = path.linearize(t)
    motion = path.linearize_motion(t)
    assert pose.first == motion.first == 1
    np.testing.assert_array_equal(pose.pose, path.evaluate(t))
    for actual, expected in zip(motion.sample, path.sample(t)):
        np.testing.assert_array_equal(actual, expected)

    def shifted(k, delta):
        perturbed = points.copy()
        perturbed[k] = group.compose(points[k], group.exp(delta))
        return curve(perturbed, step=path.step).sample(t)

    for block in range(4):
        k = pose.first + block
        for column, delta in enumerate(H * np.eye(d)):
            plus, minus = shifted(k, delta), shifted(k, -delta)
            for jacobians, derivative in [
                (pose.pose_jacobians, _difference(group, plus.pose, minus.pose, pose.pose)),
                (motion.velocity_jacobians, (plus.velocity - minus.velocity) / (2 * H)),
                (motion.acceleration_jacobians, (plus.acceleration - minus.acceleration) / (2 * H)),
            ]:
                np.testing.assert_allclose(
                    jacobians[block, :, column], derivative, atol=DIFFERENCE_TOL, rtol=0
                )


def test_split_world_derivatives_and_position_weights_match_scipy(rng):
    points = se3.exp(rng.normal(size=(6, 6)) * 0.3)
    path = spline.SplitSe3Spline(points, start=-0.5, step=0.25)
    times = np.array([path.start, -0.125, path.end])
    result = path.linearize(times)
    np.testing.assert_array_equal(result.first, [0, 1, 2])
    sample = result.sample
    derivatives = [se3.translation(sample.pose), sample.linear_velocity, sample.linear_acceleration]
    for order, (actual, weights) in enumerate(zip(derivatives, result.weights)):
        basis = _basis(6)((times - path.start) / path.step, nu=order) / path.step**order
        active = np.stack([row[i:i + 4] for row, i in zip(basis, result.first)])
        # Four weighted positions and the pose's quaternion-to-motor round trip.
        np.testing.assert_allclose(weights, active, rtol=0, atol=16 * EPS / path.step**order)
        np.testing.assert_allclose(
            actual, basis @ points[:, 4:], rtol=0, atol=32 * EPS / path.step**order
        )


def test_split_angular_jacobians_are_independent_of_position(rng):
    points = se3.exp(rng.normal(size=(6, 6)) * 0.25)
    path = spline.SplitSe3Spline(points)
    spin = spline.So3Spline(se3.rotation(points))
    t = np.array([[0, 0.3], [1.7, path.end]])
    result = path.linearize(t)
    attitude = spin.linearize(t)
    angular = spin.linearize_motion(t)
    np.testing.assert_array_equal(result.first, angular.first)
    np.testing.assert_array_equal(result.angular.first, result.first)
    np.testing.assert_array_equal(result.rotation_jacobians, attitude.pose_jacobians)
    np.testing.assert_array_equal(result.angular.velocity_jacobians, angular.velocity_jacobians)
    np.testing.assert_array_equal(result.angular.acceleration_jacobians, angular.acceleration_jacobians)
    for actual, expected in zip(result.angular.sample, angular.sample):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(result.sample, path.sample(t)):
        np.testing.assert_array_equal(actual, expected)


def test_split_specific_force_rotates_world_acceleration_minus_gravity(rng):
    points = se3.exp(rng.normal(size=(6, 6)))
    sample = spline.SplitSe3Spline(points).sample([0.1, 1.4, 2.6])
    gravity = [0.0, 0.0, -9.81]
    attitude = so3.to_matrix(se3.rotation(sample.pose))
    expected = np.einsum("nji,nj->ni", attitude, sample.linear_acceleration - gravity)
    # Rotating a vector of magnitude about 10 costs a few dozen ulp.
    np.testing.assert_allclose(sample.specific_force(gravity), expected, rtol=0, atol=256 * EPS)
    with pytest.raises(ValueError, match="3"):
        sample.specific_force([9.81])


@pytest.mark.parametrize(("curve", "group", "d"), TRAJECTORIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_query_shape_precision_endpoints_and_snapshot(rng, curve, group, d, dtype):
    points = np.asfortranarray(group.exp(rng.normal(size=(6, d)) * 0.2), dtype=dtype)
    path = curve(points, start=-1, step=0.5)
    assert (path.start, path.step, path.end) == (-1, 0.5, 0.5)
    assert (path.point_count, path.segment_count) == (6, 3)
    t = np.array([[-1, -0.75, -0.5], [0.25, 0.0, 0.5]])[:, ::-1]
    poses = path.evaluate(t)
    points.fill(np.nan)
    sample = path.sample(t)
    np.testing.assert_array_equal(sample.pose, poses)
    first = path.linearize(t).first
    np.testing.assert_array_equal(first, [[1, 0, 0], [2, 2, 2]])
    assert isinstance(path.linearize(path.end).first, int)
    for field in sample:
        assert field.dtype == dtype and field.flags.c_contiguous
        assert field.shape[:2] == t.shape
    assert poses.shape == (*t.shape, d + 1)
    assert path.evaluate(0).shape == (d + 1,)
    assert path.evaluate(np.empty((2, 0))).shape == (2, 0, d + 1)
    empty = path.linearize(np.empty((2, 0)))
    if curve is spline.SplitSe3Spline:
        assert empty.rotation_jacobians.shape == (2, 0, 4, 3, 3)
        assert empty.weights.velocity.shape == (2, 0, 4)
    else:
        assert empty.pose_jacobians.shape == (2, 0, 4, d, d)
        motion = path.linearize_motion(t)
        assert motion.acceleration_jacobians.shape == (*t.shape, 4, d, d)
        assert motion.velocity_jacobians.dtype == dtype
        np.testing.assert_array_equal(motion.first, first)


@pytest.mark.parametrize(("curve", "group", "d"), TRAJECTORIES)
def test_rejects_bad_control_shape_count_and_quaternion(curve, group, d):
    points = group.exp(np.zeros((5, d)))
    for wrong in (points[0], points[:, :-1], points[:, None, :]):
        with pytest.raises(ValueError, match="shape"):
            curve(wrong)
    with pytest.raises(ValueError, match="four"):
        curve(points[:3])
    for invalid in (0, np.nan, np.inf):
        points[-1, :4] = invalid
        with pytest.raises(ValueError, match="quaternion"):
            curve(points)


@pytest.mark.parametrize(
    ("curve", "width"),
    [(spline.Se3Spline, 7), (spline.SplitSe3Spline, 7), (spline.Sim3Spline, 8)],
)
def test_nonfinite_translation_rejects_all_controls(curve, width):
    points = np.ones((4, width))
    points[2, 4] = np.inf
    with pytest.raises(ValueError, match="translation"):
        curve(points)


@pytest.mark.parametrize("scale", [-1, 0, np.nan, np.inf])
def test_similarity_scale_must_be_positive_and_finite(scale):
    points = np.ones((4, 8))
    points[2, -1] = scale
    with pytest.raises(ValueError, match="scale"):
        spline.Sim3Spline(points)


@pytest.mark.parametrize(
    ("start", "step", "reason"),
    [
        (np.nan, 1, "start"), (np.inf, 1, "start"), (0, 0, "step"),
        (0, -1, "step"), (0, np.inf, "step"), (0, np.nan, "step"),
        (1e20, 1, "interval"), (1e308, 1e308, "interval"),
    ],
)
def test_invalid_knots_raise_before_construction(start, step, reason):
    with pytest.raises(ValueError, match=reason):
        spline.So3Spline(np.eye(4), start=start, step=step)


@pytest.mark.parametrize(("curve", "group", "d"), TRAJECTORIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_any_invalid_time_rejects_the_full_batch(curve, group, d, dtype):
    path = curve(group.exp(np.zeros((5, d), dtype=dtype)), start=0.5, step=0.25)
    methods = [path.evaluate, path.sample, path.linearize]
    if curve is not spline.SplitSe3Spline:
        methods.append(path.linearize_motion)
    before = np.nextafter(dtype(path.start), dtype(-np.inf))
    after = np.nextafter(dtype(path.end), dtype(np.inf))
    for bad_time in (before, after, np.nan, np.inf, -np.inf):
        for query in methods:
            with pytest.raises(ValueError, match="time"):
                query([path.start, path.end, bad_time])


def test_native_trajectory_rejects_complex_step():
    points = np.tile([1.0, 0, 0, 0], (4, 1))
    with pytest.raises(TypeError, match="real"):
        _liebe._spline.So3Spline(points, 0, np.complex128(complex(1, np.nan)))


def test_native_queries_require_matching_aligned_c_arrays():
    points = np.tile([1.0, 0, 0, 0], (4, 1))
    native = _liebe._spline.So3Spline(points=points, step=1, start=0)
    with pytest.raises(TypeError, match="C-contiguous"):
        _liebe._spline.So3Spline(points.T, 0, 1)
    with pytest.raises(TypeError, match="dtype"):
        native.sample(t=np.zeros(3, dtype=np.float32))
    t = np.ndarray((3,), dtype=np.float64, buffer=bytearray(25), offset=1)
    t[:] = [0.0, 0.5, 1.0]
    with pytest.raises(TypeError, match="aligned"):
        native.evaluate(t)
    np.testing.assert_array_equal(spline.So3Spline(points).evaluate(t), points[:3])


def test_parallel_samples_preserve_order_and_bits(rng):
    path = spline.Se3Spline(se3.exp(rng.normal(size=(6, 6)) * 0.1))
    t = rng.uniform(path.start, path.end, size=4099)
    serial = [path.sample(chunk) for chunk in np.array_split(t, 2)]
    for actual, *pieces in zip(path.sample(t), *serial):
        np.testing.assert_array_equal(actual, np.concatenate(pieces))


def test_native_stubs_match_trajectory_class_signatures():
    stub = ast.parse(files("liebe").joinpath("_spline_native.pyi").read_text(encoding="utf-8"))
    classes = {node.name: node for node in stub.body if isinstance(node, ast.ClassDef)}
    native = _liebe._spline
    assert {name for name in classes if not name.startswith("_")} == {
        name for name in dir(native) if not name.startswith("_")
    }
    for curve, _, _ in TRAJECTORIES:
        cls = getattr(native, curve.__name__)
        declaration = classes[curve.__name__]
        while declaration:
            for method in declaration.body:
                if isinstance(method, ast.FunctionDef) and not method.decorator_list:
                    constructor = method.name == "__init__"
                    target = cls if constructor else getattr(cls, method.name)
                    parameters = list(inspect.signature(target).parameters)
                    assert parameters == [arg.arg for arg in method.args.args[int(constructor):]]
            declaration = classes[declaration.bases[0].id] if declaration.bases else None


def test_spline_doc_example():
    assert doctest.testmod(spline).failed == 0


@pytest.mark.parametrize(("dtype", "start"), [(np.float32, 2**24), (np.float64, 2**53)])
def test_rejects_repeated_interior_times_even_when_endpoints_are_distinct(dtype, start):
    # With step 1.5, offsets 3 and 4.5 both round to 4 after adding the origin.
    points = np.tile([1, 0, 0, 0], (7, 1)).astype(dtype)
    with pytest.raises(ValueError, match="interval"):
        spline.So3Spline(points, start=start, step=1.5)
    path = spline.So3Spline(points, start=start, step=2)
    assert path.end == start + 8


@pytest.mark.parametrize(("dtype", "start"), [(np.float32, 2**24), (np.float64, 2**53)])
@pytest.mark.parametrize("count", [4, 8])
def test_rounded_knots_and_end_match_the_same_spline_at_zero_origin(dtype, start, count):
    points = np.zeros((count, 7), dtype=dtype)
    points[:, 0] = 1
    points[:, 4] = np.arange(count)
    path = spline.SplitSe3Spline(points, start=start, step=2.5)
    local = spline.SplitSe3Spline(points, step=2.5)
    offsets = np.arange(count - 2, dtype=dtype) * dtype(path.step)
    times = dtype(start) + offsets
    np.testing.assert_array_equal(path.evaluate(path.end), local.evaluate(local.end))
    shifted = path.linearize(times)
    reference = local.linearize(offsets)
    np.testing.assert_array_equal(shifted.first, reference.first)
    np.testing.assert_array_equal(shifted.sample.pose, reference.sample.pose)
    for actual, expected in zip(shifted.weights, reference.weights):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("dtype", "step"), [(np.float32, 1e-20), (np.float64, 1e-160)])
def test_rejects_knot_spacing_that_overflows_acceleration_basis(dtype, step):
    points = np.tile([1, 0, 0, 0], (4, 1)).astype(dtype)
    with pytest.raises(ValueError, match="step"):
        spline.So3Spline(points, step=step)


@pytest.mark.parametrize(
    ("dtype", "step", "safe"), [(np.float32, 6e-20, 8e-20), (np.float64, 1e-154, 1.1e-154)],
)
def test_split_acceleration_requires_twice_the_inverse_squared_spacing(dtype, step, safe):
    points = np.tile([1, 0, 0, 0, 0, 0, 0], (4, 1)).astype(dtype)
    with pytest.raises(ValueError, match="step"):
        spline.SplitSe3Spline(points, step=step)
    path = spline.SplitSe3Spline(points, step=safe)
    linear = path.linearize([path.start, path.end])
    assert np.isfinite(linear.weights.acceleration).all()
    np.testing.assert_array_equal(linear.sample.linear_acceleration, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_alternating_quaternion_signs_follow_short_arcs_through_pi(dtype):
    angles = np.deg2rad([170, 175, 180, 185])
    controls = so3.exp(angles[:, None] * [0, 0, 1]).astype(dtype)
    controls *= np.array([-2, 3, -4, 5], dtype=dtype)[:, None]
    spin = spline.So3Spline(controls, step=0.5)
    velocity = spin.sample([0, 0.25, 0.5]).velocity
    expected = np.broadcast_to([0, 0, np.deg2rad(10)], velocity.shape)
    # Three relative logs, normalized quaternions and a factor two in the rate.
    np.testing.assert_allclose(velocity, expected, atol=16 * np.finfo(dtype).eps, rtol=0)


def test_control_and_time_arrays_require_real_values():
    with pytest.raises(ValueError, match="real"):
        spline.So3Spline(np.eye(4, dtype=complex))
    spin = spline.So3Spline(np.tile([1, 0, 0, 0], (4, 1)))
    assert spin.evaluate(0).dtype == np.float64
    with pytest.raises(ValueError, match="real"):
        spin.sample(np.array([0.3 + 1j]))


def test_specific_force_rejects_complex_gravity():
    points = np.tile([1, 0, 0, 0, 0, 0, 0], (4, 1))
    sample = spline.SplitSe3Spline(points).sample(0)
    with pytest.raises(ValueError, match="real"):
        sample.specific_force([1 + 1j, 2, 3])


@pytest.mark.parametrize("name", ["start", "step"])
@pytest.mark.parametrize(
    "invalid",
    [
        np.array([1.0]), np.complex128(1 + 2j),
        np.array(np.complex128(complex(1, np.nan)), dtype=object),
    ],
)
def test_knot_parameters_require_real_scalars(name, invalid):
    with pytest.raises(ValueError, match=name):
        spline.So3Spline(np.eye(4), **{name: invalid})
