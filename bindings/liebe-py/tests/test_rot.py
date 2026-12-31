"""6D/9D representations and their VJPs against NumPy references and finite differences."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import unit_quaternions

from liebe import rot, so3


def is_rotation(r: np.ndarray, atol: float = 1e-12) -> bool:
    eye = np.broadcast_to(np.eye(3), r.shape)
    return np.allclose(r.swapaxes(-1, -2) @ r, eye, atol=atol) and np.allclose(
        np.linalg.det(r), 1.0, atol=atol
    )


def numeric_vjp(f, x: np.ndarray, grad: np.ndarray, h: float = 1e-6) -> np.ndarray:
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
    assert np.allclose(rot.rot6d_to_matrix(rot.rot6d_from_matrix(r)), r, atol=1e-12)


def test_rot6d_uses_the_first_two_columns(rng):
    r = so3.to_matrix(unit_quaternions(rng, 8))
    a = rot.rot6d_from_matrix(r)
    assert np.allclose(a[..., :3], r[..., :, 0]) and np.allclose(a[..., 3:], r[..., :, 1])


def test_rot9d_matches_numpy_svd(rng):
    m = rng.normal(size=(256, 3, 3))
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    expected = u @ (np.eye(3) * np.stack([np.ones_like(d), np.ones_like(d), d], -1)[:, None]) @ vt
    assert np.allclose(rot.rot9d_to_matrix(m), expected, atol=1e-10)


def test_rot9d_keeps_rotations(rng):
    r = so3.to_matrix(unit_quaternions(rng, 64))
    assert np.allclose(rot.rot9d_to_matrix(r), r, atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_rot6d_vjp_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    a, grad = rng.normal(size=6), rng.normal(size=(3, 3))
    assert np.allclose(rot.rot6d_vjp(a, grad), numeric_vjp(rot.rot6d_to_matrix, a, grad), atol=1e-7)


@pytest.mark.parametrize("seed", range(4))
def test_rot9d_vjp_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    m, grad = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    assert np.allclose(rot.rot9d_vjp(m, grad), numeric_vjp(rot.rot9d_to_matrix, m, grad), atol=1e-6)
