"""Shared random inputs. Every test seeds its own generator, so failures replay."""

from __future__ import annotations

import numpy as np
import pytest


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


def same_rotation(a: np.ndarray, b: np.ndarray, atol: float = 1e-12) -> bool:
    """``a`` and ``b`` are equal up to the quaternion sign."""
    sign = np.sign(np.sum(a * b, axis=-1, keepdims=True))
    return np.allclose(a, sign * b, atol=atol)


def xyzw(q: np.ndarray) -> np.ndarray:
    """``[w, x, y, z]`` → SciPy's scalar-last ``[x, y, z, w]``."""
    return np.roll(q, -1, axis=-1)
