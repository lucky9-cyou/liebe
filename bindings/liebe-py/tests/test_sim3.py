"""Sim(3) kernels against the explicit action ``p ↦ s R p + t``."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import rotation_vectors, unit_quaternions

from liebe import sim3, so3


def random_sim3(rng: np.random.Generator, n: int) -> np.ndarray:
    return sim3.new(unit_quaternions(rng, n), rng.normal(size=(n, 3)), rng.uniform(0.1, 10, n))


def test_parts_round_trip(rng):
    q, t, s = unit_quaternions(rng, 8), rng.normal(size=(8, 3)), rng.uniform(0.1, 10, 8)
    g = sim3.new(q, t, s)
    assert g.shape == (8, 8)
    assert np.array_equal(sim3.rotation(g), q)
    assert np.array_equal(sim3.translation(g), t)
    assert np.array_equal(sim3.scale(g), s)


def test_act_is_scaled_rotation_plus_translation(rng):
    g, p = random_sim3(rng, 128), rng.normal(size=(128, 3))
    s, t = sim3.scale(g)[:, None], sim3.translation(g)
    assert np.allclose(sim3.act(g, p), s * so3.act(sim3.rotation(g), p) + t, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalization_only_changes_the_quaternion(dtype):
    g = np.array([[0, -3, 0, 0, 1, 2, 3, 2], [-2, 2, -2, 2, -3, 4, 5, 6]], dtype=dtype)
    unit = sim3.normalize(g=g[::-1])
    expected = g[::-1].copy()
    expected[:, :4] = [[-0.5, 0.5, -0.5, 0.5], [0, -1, 0, 0]]
    np.testing.assert_array_equal(unit, expected, strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_matrix_scales_only_the_rotation(rng, dtype):
    g = random_sim3(rng, 24).astype(dtype).reshape(4, 6, 8)[:, ::2]
    m = sim3.to_matrix(g)
    assert m.dtype == dtype
    assert m.shape == (4, 3, 4, 4)
    expected = sim3.scale(g)[..., None, None] * so3.to_matrix(sim3.rotation(g))
    np.testing.assert_array_equal(m[..., :3, :3], expected)
    np.testing.assert_array_equal(m[..., :3, 3], sim3.translation(g))
    np.testing.assert_array_equal(m[..., 3, :], np.broadcast_to([0, 0, 0, 1], (4, 3, 4)))


def test_compose_is_the_action_homomorphism(rng):
    a, b, p = random_sim3(rng, 64), random_sim3(rng, 64), rng.normal(size=(64, 3))
    assert np.allclose(sim3.act(sim3.compose(a, b), p), sim3.act(a, sim3.act(b, p)), atol=1e-10)


def test_inverse_undoes_the_action(rng):
    g, p = random_sim3(rng, 64), rng.normal(size=(64, 3))
    assert np.allclose(sim3.act(sim3.inverse(g), sim3.act(g, p)), p, atol=1e-10)


@pytest.mark.parametrize("log_scale", [np.log(1e-6), -1e-9, 0.0, 1e-9, np.log(1e6)])
def test_log_inverts_exp(rng, log_scale):
    omega = rotation_vectors(rng, 64)
    zeta = np.concatenate([rng.normal(size=(64, 3)), omega, np.full((64, 1), log_scale)], axis=-1)
    assert np.allclose(sim3.log(sim3.exp(zeta)), zeta, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.inf, np.nan])
def test_nonpositive_scale_is_rejected(scale):
    g = np.array([1.0, 0, 0, 0, 0, 0, 0, scale])
    with pytest.raises(ValueError, match="scale"):
        sim3.log(g)
    with pytest.raises(ValueError, match="scale"):
        sim3.to_matrix(g)
    with pytest.raises(ValueError, match="scale"):
        sim3.normalize(g)
