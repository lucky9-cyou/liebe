"""Rotations as unit quaternions ``[w, x, y, z]`` (Hamilton convention, active).

All functions take arrays with arbitrary leading batch dims, which broadcast
against each other. Quaternions are normalized on input, and ``q`` and ``-q``
denote the same rotation.
"""

from __future__ import annotations

from numpy.typing import ArrayLike

from . import _liebe
from ._array import Floats, call


def exp(omega: ArrayLike) -> Floats:
    """``[..., 3]`` rotation vectors ``ω`` → ``[..., 4]`` quaternions."""
    return call(_liebe.so3_exp, (omega, 1))


def log(q: ArrayLike) -> Floats:
    """``[..., 4]`` quaternions → ``[..., 3]`` rotation vectors, angle in ``[0, π]``."""
    return call(_liebe.so3_log, (q, 1))


def normalize(q: ArrayLike) -> Floats:
    """Return ``q / ‖q‖`` for each ``[..., 4]`` quaternion, keeping its sign.

    A zero or nonfinite quaternion raises ``ValueError`` for the batch.
    """
    return call(_liebe.so3_normalize, (q, 1))


def compose(a: ArrayLike, b: ArrayLike) -> Floats:
    """The rotation ``a · b`` (apply ``b`` first)."""
    return call(_liebe.so3_compose, (a, 1), (b, 1))


def inverse(q: ArrayLike) -> Floats:
    """The inverse rotation."""
    return call(_liebe.so3_inverse, (q, 1))


def act(q: ArrayLike, v: ArrayLike) -> Floats:
    """Rotates ``[..., 3]`` vectors ``v`` by ``q``."""
    return call(_liebe.so3_act, (q, 1), (v, 1))


def from_matrix(r: ArrayLike) -> Floats:
    """``[..., 3, 3]`` rotation matrices → ``[..., 4]`` quaternions.

    ``r`` must already be a rotation; project arbitrary matrices with
    :func:`liebe.rot.rot9d_to_matrix` first.
    """
    return call(_liebe.so3_from_matrix, (r, 2))


def to_matrix(q: ArrayLike) -> Floats:
    """``[..., 4]`` quaternions → ``[..., 3, 3]`` rotation matrices."""
    return call(_liebe.so3_to_matrix, (q, 1))


def left_jacobian(omega: ArrayLike) -> Floats:
    """``J_l(ω)``, with ``exp(ω + δ) ≈ exp(J_l δ) · exp(ω)``."""
    return call(_liebe.so3_left_jacobian, (omega, 1))


def left_jacobian_inv(omega: ArrayLike) -> Floats:
    """``J_l(ω)⁻¹``, defined for rotation angles below ``2π``."""
    return call(_liebe.so3_left_jacobian_inv, (omega, 1))


def right_jacobian(omega: ArrayLike) -> Floats:
    """``J_r(ω) = J_l(-ω)``, with ``exp(ω + δ) ≈ exp(ω) · exp(J_r δ)``."""
    return call(_liebe.so3_right_jacobian, (omega, 1))


def right_jacobian_inv(omega: ArrayLike) -> Floats:
    """``J_r(ω)⁻¹``, defined for rotation angles below ``2π``."""
    return call(_liebe.so3_right_jacobian_inv, (omega, 1))
