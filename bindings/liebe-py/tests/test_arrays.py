"""Shapes, broadcasting, dtypes, memory layout and the parallel path."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import rotation_vectors, unit_quaternions

from liebe import _liebe, rot, so3


def test_batch_dims_broadcast(rng):
    a, b = unit_quaternions(rng, 5)[:, None], unit_quaternions(rng, 3)
    out = so3.compose(a, b)
    assert out.shape == (5, 3, 4)
    assert np.allclose(out[2, 1], so3.compose(a[2, 0], b[1]))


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
        ((np.float16, np.float16), np.float64),
    ],
)
def test_dtype_promotion(rng, args, expected):
    q = unit_quaternions(rng, 4).astype(args[0])
    v = rng.normal(size=(4, 3)).astype(args[1])
    assert so3.act(q, v).dtype == expected


def test_float32_agrees_with_float64(rng):
    omega = rotation_vectors(rng, 64)
    single = so3.log(so3.exp(omega.astype(np.float32)))
    assert single.dtype == np.float32
    assert np.allclose(single, omega, atol=1e-5)


@pytest.mark.parametrize(
    "layout",
    [
        lambda a: a[::2],
        lambda a: a[:, ::-1][:, ::-1],
        lambda a: np.asfortranarray(a),
        lambda a: a.T.copy().T,
    ],
    ids=["strided", "reversed", "fortran", "transposed"],
)
def test_non_contiguous_inputs(rng, layout):
    q = unit_quaternions(rng, 16)
    view = layout(q)
    assert np.allclose(so3.to_matrix(view), so3.to_matrix(np.ascontiguousarray(view)))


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


def test_parallel_path_matches_serial(rng):
    """Batches above the threading threshold give the same answers element by element."""
    omega = rotation_vectors(rng, 50_000)
    whole = so3.exp(omega)
    pieces = np.concatenate([so3.exp(chunk) for chunk in np.array_split(omega, 100)])
    assert np.array_equal(whole, pieces)
