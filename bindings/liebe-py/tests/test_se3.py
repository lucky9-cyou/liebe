"""SE(3) kernels against the matrix exponential and the explicit action ``p ↦ R p + t``."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import rotation_vectors, same_rotation, unit_quaternions

from liebe import pga, se3, so3

scipy_linalg = pytest.importorskip("scipy.linalg")


def random_se3(rng: np.random.Generator, n: int) -> np.ndarray:
    return se3.from_parts(unit_quaternions(rng, n), rng.normal(size=(n, 3)))


def twists(rng: np.random.Generator, n: int, max_angle: float = 3.0) -> np.ndarray:
    """``n`` twists ``[v; ω]`` with rotation angles below ``max_angle``."""
    return np.concatenate([rng.normal(size=(n, 3)), rotation_vectors(rng, n, max_angle)], axis=-1)


def hat(xi: np.ndarray) -> np.ndarray:
    """The ``4 × 4`` matrix ``[[ω]×, v], [0, 0]]`` of a twist ``[v; ω]``."""
    v, (x, y, z) = xi[:3], xi[3:]
    return np.array([[0, -z, y, v[0]], [z, 0, -x, v[1]], [-y, x, 0, v[2]], [0, 0, 0, 0]])


def same_motion(a: np.ndarray, b: np.ndarray, atol: float = 1e-12) -> bool:
    """``a`` and ``b`` are equal up to the quaternion sign."""
    return same_rotation(se3.rotation(a), se3.rotation(b), atol) and np.allclose(
        se3.translation(a), se3.translation(b), atol=atol
    )


def test_parts_round_trip(rng):
    q, t = unit_quaternions(rng, 8), rng.normal(size=(8, 3))
    g = se3.from_parts(q, t)
    assert g.shape == (8, 7)
    assert np.array_equal(se3.rotation(g), q)
    assert np.array_equal(se3.translation(g), t)


def test_act_is_rotation_plus_translation(rng):
    g, p = random_se3(rng, 128), rng.normal(size=(128, 3))
    assert np.allclose(se3.act(g, p), so3.act(se3.rotation(g), p) + se3.translation(g), atol=1e-12)


def test_compose_is_the_action_homomorphism(rng):
    a, b, p = random_se3(rng, 64), random_se3(rng, 64), rng.normal(size=(64, 3))
    assert np.allclose(se3.act(se3.compose(a, b), p), se3.act(a, se3.act(b, p)), atol=1e-12)


def test_inverse_undoes_the_action(rng):
    g, p = random_se3(rng, 64), rng.normal(size=(64, 3))
    assert np.allclose(se3.act(se3.inverse(g), se3.act(g, p)), p, atol=1e-12)


def test_exp_matches_the_matrix_exponential(rng):
    xi = twists(rng, 32)
    expected = np.stack([scipy_linalg.expm(hat(x)) for x in xi])
    assert np.allclose(se3.to_matrix(se3.exp(xi)), expected, atol=1e-12)


def test_log_inverts_exp_inside_the_principal_branch(rng):
    xi = twists(rng, 128)
    assert np.allclose(se3.log(se3.exp(xi)), xi, atol=1e-10)


def test_exp_inverts_log(rng):
    g = random_se3(rng, 128)
    assert same_motion(se3.exp(se3.log(g)), g, atol=1e-12)


def test_matrix_round_trip(rng):
    g = random_se3(rng, 64)
    m = se3.to_matrix(g)
    assert m.shape == (64, 4, 4)
    assert np.array_equal(m[:, 3], np.broadcast_to([0.0, 0.0, 0.0, 1.0], (64, 4)))
    assert same_motion(se3.from_matrix(m), g)


def test_motor_bridge_agrees_with_pga(rng):
    g, p = random_se3(rng, 64), rng.normal(size=(64, 3))
    m = se3.to_motor(g)
    assert np.allclose(pga.xyz(pga.transform_point(m, pga.point(p))), se3.act(g, p), atol=1e-12)
    assert same_motion(se3.from_motor(m), g)


def test_adjoint_conjugates_exp(rng):
    g, xi = random_se3(rng, 32), twists(rng, 32, max_angle=1.0)
    conjugated = se3.compose(se3.compose(g, se3.exp(xi)), se3.inverse(g))
    ad_xi = np.einsum("nij,nj->ni", se3.adjoint(g), xi)
    assert same_motion(se3.exp(ad_xi), conjugated, atol=1e-10)


@pytest.mark.parametrize("side", ["right", "left"])
def test_jacobians_match_central_differences(rng, side):
    """``exp(ξ + δ) ≈ exp(ξ) exp(J_r δ)`` and ``≈ exp(J_l δ) exp(ξ)``."""
    xi, h = twists(rng, 1, max_angle=2.5)[0], 1e-6
    jacobian = se3.right_jacobian(xi) if side == "right" else se3.left_jacobian(xi)
    g = se3.exp(xi)

    def chart(delta: np.ndarray) -> np.ndarray:
        moved = se3.exp(xi + delta)
        relative = se3.compose(se3.inverse(g), moved) if side == "right" else se3.compose(moved, se3.inverse(g))
        return se3.log(relative)

    numeric = np.stack([(chart(h * e) - chart(-h * e)) / (2 * h) for e in np.eye(6)], axis=-1)
    assert np.allclose(jacobian, numeric, atol=1e-7)


def test_jacobian_inverses(rng):
    xi = twists(rng, 32)
    eye = np.broadcast_to(np.eye(6), (32, 6, 6))
    assert np.allclose(se3.left_jacobian(xi) @ se3.left_jacobian_inv(xi), eye, atol=1e-10)
    assert np.allclose(se3.right_jacobian(xi) @ se3.right_jacobian_inv(xi), eye, atol=1e-10)


def test_batch_dims_broadcast(rng):
    g, p = random_se3(rng, 5), rng.normal(size=(7, 3))
    assert se3.act(g[:, None], p).shape == (5, 7, 3)


def test_float32_stays_float32(rng):
    g = random_se3(rng, 4).astype(np.float32)
    out = se3.act(g, np.ones((4, 3), dtype=np.float32))
    assert out.dtype == np.float32
    assert se3.log(g).dtype == np.float32
