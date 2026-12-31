"""Shapes, broadcasting, dtypes, memory layout and the parallel path."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from _stubs import assert_native_stub
from conftest import assert_close, rotation_vectors, same_rotation, unit_quaternions

from liebe import _liebe, pga, rot, se3, sim3, so3


def test_batch_dims_broadcast(rng):
    a, b = unit_quaternions(rng, 5)[:, None], unit_quaternions(rng, 3)
    out = so3.compose(a, b)
    assert out.shape == (5, 3, 4)
    assert np.array_equal(out[2, 1], so3.compose(a[2, 0], b[1]))


def test_single_elements_have_no_batch_dims():
    assert so3.exp([0.0, 0.0, 0.0]).shape == (4,)
    assert rot.rot6d_to_matrix(np.arange(6.0)).shape == (3, 3)


def test_empty_batches(rng):
    assert so3.exp(np.zeros((0, 3))).shape == (0, 4)
    assert so3.to_matrix(np.zeros((2, 0, 4))).shape == (2, 0, 3, 3)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((np.float32, np.float32), np.float32),
        ((np.float32, np.float64), np.float64),
        ((np.int64, np.float32), np.float64),
        ((np.uint64, np.float32), np.float64),
        ((np.float16, np.float16), np.float64),
    ],
)
def test_dtype_promotion(rng, args, expected):
    q = np.eye(4, dtype=args[0])
    v = rng.normal(size=(4, 3)).astype(args[1])
    assert so3.act(q, v).dtype == expected


@pytest.mark.parametrize("dtype", [np.complex128, object])
@pytest.mark.parametrize("convert", [so3.exp, pga.point, lambda p: se3.new([1, 0, 0, 0], p)])
def test_geometry_rejects_nonfinite_imaginary_parts_before_promotion(convert, dtype):
    xyz = np.array([np.complex128(complex(1, np.nan)), 0, 0], dtype=dtype)
    with pytest.raises(ValueError, match="real"):
        convert(xyz)


@pytest.mark.parametrize("dtype", [bool, str, object, "timedelta64[s]"])
def test_geometry_requires_an_integer_or_real_floating_dtype(dtype):
    with pytest.raises(ValueError, match="real"):
        so3.exp(np.array([1, 0, 0], dtype=dtype))


def test_float32_agrees_with_float64(rng):
    omega = rotation_vectors(rng, 64)
    single = so3.log(so3.exp(omega.astype(np.float32)))
    assert single.dtype == np.float32
    # The angle is bounded by π. Account for casting, normalization and both maps.
    assert_close(single, omega, 16 * np.finfo(np.float32).eps * np.pi)


def test_same_rotation_rejects_a_zero_quaternion():
    identity = np.eye(4)[0]
    assert same_rotation(-identity, identity)
    assert not same_rotation(np.zeros(4), identity)


@pytest.mark.parametrize(
    ("layout", "strides"),
    [
        (lambda a: a[::2], (8, 1)),
        (lambda a: a[:, ::-1], (4, -1)),
        (np.asfortranarray, (1, 16)),
        (lambda a: a.reshape(2, 8, 4).swapaxes(0, 1), (4, 32, 1)),
    ],
    ids=["strided", "reversed", "fortran", "transposed"],
)
def test_non_contiguous_inputs(rng, layout, strides):
    q = unit_quaternions(rng, 16)
    view = layout(q)
    assert view.strides == tuple(step * q.itemsize for step in strides)
    assert np.array_equal(so3.to_matrix(view), so3.to_matrix(np.ascontiguousarray(view)))


def test_wrong_element_shape_is_a_value_error():
    with pytest.raises(ValueError, match=r"\(\.\.\., 4\)"):
        so3.log(np.zeros((5, 3)))
    with pytest.raises(ValueError, match="at least 2 dims"):
        so3.from_matrix(np.zeros(9))


def test_native_kernels_are_strict():
    with pytest.raises(TypeError, match="C-contiguous"):
        _liebe.so3_log(np.zeros((4, 8))[:, ::2])
    with pytest.raises(TypeError, match="share one dtype"):
        _liebe.so3_compose(np.zeros((1, 4)), np.zeros((1, 4), np.float32))
    with pytest.raises(ValueError, match="batch shapes differ"):
        _liebe.so3_compose(np.zeros((2, 4)), np.zeros((3, 4)))


def test_wheel_stubs_match_native_kernels():
    assert_native_stub(_liebe)


def test_array_wrappers_accept_the_same_keywords_as_native_kernels():
    groups = {"so3": so3, "se3": se3, "sim3": sim3, "pga": pga}
    for name in dir(_liebe):
        if name.startswith("_"):
            continue
        group, _, operation = name.partition("_")
        wrapper = (
            getattr(rot, name) if name.startswith("rot") else getattr(groups[group], operation)
        )
        native = getattr(_liebe, name)
        keywords = inspect.signature(native).parameters
        assert list(inspect.signature(wrapper).parameters) == list(keywords), name


@pytest.mark.parametrize("name", ["_fit", "_frames", "_ik", "_kinematics", "_spline"])
def test_native_classes_and_functions_identify_their_defining_module(name):
    module = getattr(_liebe, name)
    assert module.__name__ == f"liebe._liebe.{name}"
    for symbol in dir(module):
        if not symbol.startswith("_"):
            obj = getattr(module, symbol)
            assert obj.__module__ == module.__name__, symbol
            assert inspect.getmodule(obj) is module


def test_native_keyword_arguments():
    omega = np.array([0.0, 0.0, 0.3])
    q = _liebe.so3_exp(omega=omega)
    assert np.array_equal(q, _liebe.so3_exp(omega))
    r = _liebe.so3_exp(omega=np.array([0.1, 0.0, 0.0]))
    assert np.array_equal(_liebe.so3_compose(b=r, a=q), _liebe.so3_compose(q, r))


def test_parallel_exp_preserves_multiple_batch_dimensions(rng):
    """The flattened batch crosses the threshold, each 500-row slice stays serial."""
    omega = rotation_vectors(rng, 50_000).reshape(100, 500, 3)
    assert omega.shape[1] < _liebe._PARALLEL_THRESHOLD <= np.prod(omega.shape[:-1])
    whole = so3.exp(omega)
    pieces = np.stack([so3.exp(chunk) for chunk in omega])
    assert np.array_equal(whole, pieces)
    assert np.array_equal(so3.exp(omega.reshape(-1, 3)), pieces.reshape(-1, 4))


@pytest.mark.parametrize("kernel", [_liebe.so3_log, _liebe.so3_to_matrix])
def test_native_kernels_reject_fortran_storage(kernel):
    """A column-major buffer is contiguous but its adjacent entries are different quaternions."""
    q = np.asfortranarray(np.arange(20.0).reshape(5, 4))
    with pytest.raises(TypeError, match="C-contiguous"):
        kernel(q)


def test_unaligned_arrays_are_copied():
    q = np.ndarray((3, 4), dtype=np.float64, buffer=bytearray(97), offset=1)
    q[:] = np.arange(12.0).reshape(3, 4)
    assert not q.flags.aligned
    assert np.array_equal(so3.log(q), so3.log(q.copy()))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_parallel_kernels_preserve_row_order_and_bits(rng, dtype):
    """Strided arrays and a short tail exercise both branches of the batch dispatch."""
    # Two full column chunks at the Rayon threshold, then a three-row tail.
    n = _liebe._PARALLEL_THRESHOLD + 3
    omega = rotation_vectors(rng, n).astype(dtype)[::-1]
    q = unit_quaternions(rng, n).astype(dtype)
    q[:3] = [[1, 0, 0, 0], [0, -3, 0, 0], [0, 0, 0, 7]]
    v = rng.normal(size=(n, 6)).astype(dtype)[:, ::2]
    g = se3.new(q, v)
    for kernel, args in (
        (so3.exp, (omega,)),
        (so3.log, (q,)),
        (so3.inverse, (q,)),
        (so3.compose, (q, q[::-1])),
        (so3.act, (q, v)),
        (se3.act, (g, v)),
        # The scalar unary and binary kernels split rows directly.
        (so3.to_matrix, (q,)),
        (pga.act_point, (se3.to_motor(g), pga.point(v))),
    ):
        whole = kernel(*args)
        assert whole.dtype == dtype
        pieces = [kernel(*(x[rows] for x in args)) for rows in (slice(0, 17), slice(17, None))]
        assert whole.tobytes() == np.concatenate(pieces).tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rigid_batch_matches_motor_sandwich(rng, dtype):
    n = _liebe._PARALLEL_THRESHOLD + 5
    g = rng.normal(size=(n, 7)).astype(dtype)
    p = rng.normal(size=(n, 3)).astype(dtype)
    moved = pga.act_point(se3.to_motor(g), pga.point(p))
    assert se3.act(g, p).tobytes() == moved[..., :3].tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constructors_broadcast_and_preserve_precision(dtype):
    q = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=dtype)[:, None]
    t = np.arange(9, dtype=dtype).reshape(3, 3)
    s = np.array([1, 2, 4], dtype=dtype)
    rigid = se3.new(q, t)
    similarity = sim3.new(q, t, s)
    motors = pga.motor_new(q, t)
    assert rigid.dtype == similarity.dtype == motors.dtype == dtype
    assert rigid.shape == (2, 3, 7)
    assert similarity.shape == motors.shape == (2, 3, 8)
    np.testing.assert_array_equal(similarity[..., :7], rigid)
    np.testing.assert_array_equal(se3.to_motor(rigid), motors)


def test_constructors_check_the_individual_field_sizes():
    with pytest.raises(ValueError, match=r"\.\.\., 4"):
        se3.new([1, 0, 0], [0, 0, 0, 0])
    with pytest.raises(ValueError, match=r"\.\.\., 3"):
        sim3.new([1, 0, 0, 0], [0, 0], 1)
    with pytest.raises(ValueError, match="scale"):
        sim3.new([1, 0, 0, 0], [0, 0, 0], [1, np.nan])
    assert se3.new([1, 0, 0, 0], [0, 0, 0]).dtype == np.float64


def test_empty_batch_with_broadcast():
    q = np.empty((2, 0, 4))
    v = np.ones((1, 3))
    assert so3.act(q, v).shape == (2, 0, 3)
    assert se3.act(se3.new(q, v), v).shape == (2, 0, 3)


@pytest.mark.parametrize(
    ("accessor", "width"),
    [
        (se3.rotation, 7),
        (se3.translation, 7),
        (sim3.rotation, 8),
        (sim3.translation, 8),
        (sim3.scale, 8),
    ],
)
def test_pose_accessors_check_width_before_slicing(accessor, width):
    with pytest.raises(ValueError, match=rf"\.\.\., {width}"):
        accessor(np.ones((3, width + 1)))
    values = np.ones((2, width), dtype=np.float32)
    assert np.shares_memory(accessor(values), values)


@pytest.mark.parametrize("accessor", [sim3.rotation, sim3.translation, sim3.scale])
def test_similarity_accessors_reject_invalid_scales(accessor):
    with pytest.raises(ValueError, match="scale"):
        accessor(np.zeros(8))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_quaternions_normalize_in_all_representations(dtype):
    q = np.array([[0, 1, 0, 0], [0, 0, -1, 0]], dtype=dtype)
    scales = np.array([np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal], dtype=dtype)
    scaled = q * scales[:, None]
    p = np.array([1, 2, 4], dtype=dtype)
    for act in [
        so3.to_matrix,
        so3.log,
        so3.inverse,
        lambda r: so3.compose(r, q),
        lambda r: so3.act(r, p),
        lambda r: se3.act(se3.new(r, p), p),
        lambda r: sim3.to_matrix(sim3.new(r, p, dtype(2))),
        lambda r: pga.motor_new(r, p),
    ]:
        np.testing.assert_array_equal(act(scaled), act(q))


@pytest.mark.parametrize("n", [
    1, _liebe._PARALLEL_THRESHOLD - 1, _liebe._PARALLEL_THRESHOLD, _liebe._PARALLEL_THRESHOLD + 3,
])
@pytest.mark.parametrize("q", [[0, 0, 0, 0], [1, np.inf, 0, 0], [np.nan, 0, 0, 0]])
def test_invalid_quaternions_reject_the_batch(n, q):
    rotations = np.tile([1.0, 0, 0, 0], (n, 1))
    rotations[-1] = q
    p = [1, 2, 3]
    for kernel in (
        so3.log,
        so3.to_matrix,
        lambda r: so3.compose(rotations[:1], r),
        lambda r: se3.act(se3.new(r, p), p),
        lambda r: sim3.to_matrix(sim3.new(r, p, 1)),
        lambda r: pga.motor_new(r, p),
    ):
        with pytest.raises(ValueError, match="quaternion"):
            kernel(rotations)


def test_native_constructors_return_python_errors():
    q = [1, 0, 0, 0]
    translation = [0, np.inf, 0]
    with pytest.raises(ValueError, match="translation"):
        _liebe.se3_inverse(np.array(q + translation))
    with pytest.raises(ValueError, match="translation"):
        _liebe.sim3_inverse(np.array(q + translation + [1]))
    with pytest.raises(ValueError, match="scale"):
        _liebe.sim3_inverse(np.eye(8)[0])
    with pytest.raises(ValueError, match="Plücker"):
        _liebe.pga_act_line(np.eye(8)[0], np.ones(6))
