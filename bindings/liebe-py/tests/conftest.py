"""Shared numerical checks and reproducible random inputs."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import ArrayLike

EPS = np.finfo(float).eps
# Unit quaternions and rotation matrices. Allow for normalization, Hamilton
# products and three-term dot products, including a second implementation.
ROTATION_TOL = 32 * EPS
# The rigid-motion fixtures also rotate vectors and translate by a few units.
MOTION_TOL = 4 * ROTATION_TOL
# Regular IK branches accumulate up to seven rotations in each direction.
IK_BRANCH_TOL = 16 * ROTATION_TOL


def assert_close(actual: ArrayLike, expected: ArrayLike, atol: float) -> None:
    """Use only the stated absolute error budget, including for entries near zero."""
    assert np.isfinite(atol)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)


def control_tolerance(dtype: type[np.float32] | type[np.float64]) -> float:
    """Edge controls have weight 1/6. Allow eight times the default LM step tolerance."""
    # LmOptions::default in liebe-solve selects the stopping rule by precision.
    return 8 * (1e-5 if dtype is np.float32 else 1e-10)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20261231)


def rotation_vectors(rng: np.random.Generator, n: int, max_angle: float = np.pi) -> np.ndarray:
    """``n`` rotation vectors with uniform axes and angles in ``[0, max_angle)``."""
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    return axes * rng.uniform(0.0, max_angle, size=(n, 1))


def unit_quaternions(rng: np.random.Generator, n: int) -> np.ndarray:
    """``n`` quaternions uniform on ``S³``."""
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def same_rotation(a: np.ndarray, b: np.ndarray, atol: float = ROTATION_TOL) -> bool:
    """``a`` and ``b`` are equal up to the quaternion sign."""
    dot = np.sum(a * b, axis=-1, keepdims=True)
    sign = np.where(dot < 0, -1, 1)
    return np.allclose(a, sign * b, atol=atol, rtol=0)


def xyzw(q: np.ndarray) -> np.ndarray:
    """``[w, x, y, z]`` → SciPy's scalar-last ``[x, y, z, w]``."""
    return np.roll(q, -1, axis=-1)
