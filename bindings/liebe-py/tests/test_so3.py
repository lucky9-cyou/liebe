"""SO(3) kernels against SciPy and against the group axioms."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import rotation_vectors, same_rotation, unit_quaternions, xyzw

from liebe import so3

Rotation = pytest.importorskip("scipy.spatial.transform").Rotation


def test_exp_matches_scipy(rng):
    omega = rotation_vectors(rng, 256)
    expected = Rotation.from_rotvec(omega).as_matrix()
    assert np.allclose(so3.to_matrix(so3.exp(omega)), expected, atol=1e-12)


def test_log_inverts_exp_up_to_pi(rng):
    omega = rotation_vectors(rng, 256)
    assert np.allclose(so3.log(so3.exp(omega)), omega, atol=1e-12)


def test_log_at_exactly_pi_is_a_rotation_by_pi():
    q = np.array([0.0, 0.0, 0.6, 0.8])
    omega = so3.log(q)
    assert np.isclose(np.linalg.norm(omega), np.pi)
    assert same_rotation(so3.exp(omega), q)


def test_compose_matches_scipy(rng):
    a, b = unit_quaternions(rng, 128), unit_quaternions(rng, 128)
    expected = (Rotation.from_quat(xyzw(a)) * Rotation.from_quat(xyzw(b))).as_matrix()
    assert np.allclose(so3.to_matrix(so3.compose(a, b)), expected, atol=1e-12)


def test_act_equals_matrix_product(rng):
    q, v = unit_quaternions(rng, 128), rng.normal(size=(128, 3))
    expected = np.einsum("nij,nj->ni", so3.to_matrix(q), v)
    assert np.allclose(so3.act(q, v), expected, atol=1e-12)


def test_inverse_composes_to_identity(rng):
    q = unit_quaternions(rng, 64)
    identity = np.broadcast_to([1.0, 0.0, 0.0, 0.0], q.shape)
    assert same_rotation(so3.compose(q, so3.inverse(q)), identity)


def test_unnormalized_quaternions_are_normalized(rng):
    q = unit_quaternions(rng, 32)
    assert np.allclose(so3.to_matrix(3.7 * q), so3.to_matrix(q), atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalization_preserves_signs_at_extreme_magnitudes(dtype):
    signs = np.array([[-1, 1, -1, 1], [1, -1, 1, -1]], dtype=dtype)
    limits = np.finfo(dtype)
    q = signs * np.array([limits.max, limits.smallest_subnormal], dtype=dtype)[:, None]
    np.testing.assert_array_equal(so3.normalize(q=q), signs / 2, strict=True)


@pytest.mark.parametrize("w", [0.0, np.inf, np.nan])
def test_normalization_rejects_an_invalid_row(w):
    with pytest.raises(ValueError, match="quaternion"):
        so3.normalize([[1, 0, 0, 0], [w, 0, 0, 0]])


def test_from_matrix_inverts_to_matrix(rng):
    q = unit_quaternions(rng, 128)
    assert same_rotation(so3.from_matrix(so3.to_matrix(q)), q)


def test_jacobians_invert_each_other(rng):
    omega = rotation_vectors(rng, 64, max_angle=2 * np.pi - 0.1)
    eye = np.eye(3)
    assert np.allclose(so3.left_jacobian(omega) @ so3.left_jacobian_inv(omega), eye, atol=1e-9)
    assert np.allclose(so3.right_jacobian(omega) @ so3.right_jacobian_inv(omega), eye, atol=1e-9)
    assert np.allclose(so3.right_jacobian(omega), so3.left_jacobian(-omega), atol=1e-14)


def test_right_jacobian_matches_finite_differences(rng):
    omega, h = rotation_vectors(rng, 1)[0], 1e-6
    jr = so3.right_jacobian(omega)
    for k in range(3):
        delta = h * np.eye(3)[k]
        step = so3.compose(so3.inverse(so3.exp(omega)), so3.exp(omega + delta))
        assert np.allclose(so3.log(step) / h, jr[:, k], atol=1e-6)
