"""6D/9D representations and their VJPs against NumPy references and finite differences."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import EPS, ROTATION_TOL, assert_close, unit_quaternions

from liebe import rot, so3


# Centered VJP differences at h³ = ε have error O(h²), accumulated over
# nine matrix entries after the two normalizations or the SVD.
H = np.cbrt(EPS)
VJP_TOL = 64 * H**2


def is_rotation(r: np.ndarray, atol: float = ROTATION_TOL) -> bool:
    eye = np.broadcast_to(np.eye(3), r.shape)
    return np.allclose(r.swapaxes(-1, -2) @ r, eye, atol=atol, rtol=0) and np.allclose(
        np.linalg.det(r), 1.0, atol=atol, rtol=0
    )


def numeric_vjp(f, x: np.ndarray, grad: np.ndarray, h: float = H) -> np.ndarray:
    """``∂⟨grad, f(x)⟩/∂x`` by central differences, one entry at a time."""
    out = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = h
        out[index] = np.sum(grad * (f(x + step) - f(x - step))) / (2 * h)
    return out


def test_rot6d_gives_rotations(rng):
    assert is_rotation(rot.rot6d_to_matrix(rng.normal(size=(256, 6))))


def test_rot6d_round_trips_through_matrices(rng):
    r = so3.to_matrix(unit_quaternions(rng, 64))
    assert_close(rot.rot6d_to_matrix(rot.rot6d_from_matrix(r)), r, ROTATION_TOL)


def test_rot6d_uses_the_first_two_columns(rng):
    r = so3.to_matrix(unit_quaternions(rng, 8))
    a = rot.rot6d_from_matrix(r)
    assert np.array_equal(a[..., :3], r[..., :, 0])
    assert np.array_equal(a[..., 3:], r[..., :, 1])


def test_rot9d_matches_numpy_svd(rng):
    m = rng.normal(size=(256, 3, 3))
    u, singular, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    expected = u @ (np.eye(3) * np.stack([np.ones_like(d), np.ones_like(d), d], -1)[:, None]) @ vt
    # The polar projection is sensitive to a small signed singular-value sum.
    # A reflection replaces the sum of the two smaller singular values by their gap.
    gap = singular[:, 1] + d * singular[:, 2]
    conditioning = np.max(singular[:, 0] / gap)
    assert_close(rot.rot9d_to_matrix(m), expected, ROTATION_TOL * conditioning)


def test_rot9d_keeps_rotations(rng):
    r = so3.to_matrix(unit_quaternions(rng, 64))
    assert_close(rot.rot9d_to_matrix(r), r, ROTATION_TOL)


@pytest.mark.parametrize("seed", range(4))
def test_rot6d_vjp_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    a, grad = rng.normal(size=6), rng.normal(size=(3, 3))
    assert_close(rot.rot6d_vjp(a, grad), numeric_vjp(rot.rot6d_to_matrix, a, grad), VJP_TOL)


@pytest.mark.parametrize("seed", range(4))
def test_rot9d_vjp_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    m, grad = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    assert_close(rot.rot9d_vjp(m, grad), numeric_vjp(rot.rot9d_to_matrix, m, grad), VJP_TOL)
