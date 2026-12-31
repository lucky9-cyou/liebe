"""Rigid motions ``p ↦ R p + t`` stored as ``[w, x, y, z, tx, ty, tz]``.

The layout is :mod:`liebe.sim3` without the scale. Tangent vectors are twists
``[v; ω]`` (translation first) under the right perturbation
``exp(ξ + δ) ≈ exp(ξ) · exp(J_r δ)``. Quaternions are normalized on input.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import _liebe
from ._array import Floats, call


def exp(xi: ArrayLike) -> Floats:
    """``[..., 6]`` twists ``[v; ω]`` → ``[..., 7]`` rigid motions."""
    return call(_liebe.se3_exp, (xi, 1))


def log(g: ArrayLike) -> Floats:
    """``[..., 7]`` rigid motions → ``[..., 6]`` twists, rotation angle in ``[0, π]``."""
    return call(_liebe.se3_log, (g, 1))


def compose(a: ArrayLike, b: ArrayLike) -> Floats:
    """The motion ``a · b`` (apply ``b`` first)."""
    return call(_liebe.se3_compose, (a, 1), (b, 1))


def inverse(g: ArrayLike) -> Floats:
    """The inverse motion ``p ↦ Rᵀ (p − t)``."""
    return call(_liebe.se3_inverse, (g, 1))


def act(g: ArrayLike, p: ArrayLike) -> Floats:
    """Applies ``g`` to ``[..., 3]`` points: ``p ↦ R p + t``."""
    return call(_liebe.se3_act, (g, 1), (p, 1))


def to_matrix(g: ArrayLike) -> Floats:
    """``[..., 7]`` rigid motions → ``[..., 4, 4]`` matrices ``[[R, t], [0, 1]]``."""
    return call(_liebe.se3_to_matrix, (g, 1))


def from_matrix(m: ArrayLike) -> Floats:
    """``[..., 4, 4]`` homogeneous matrices → ``[..., 7]`` rigid motions.

    The ``3 × 3`` block must already be a rotation and the bottom row is
    ignored; project arbitrary blocks with :func:`liebe.rot.rot9d_to_matrix`
    first.
    """
    return call(_liebe.se3_from_matrix, (m, 2))


def to_motor(g: ArrayLike) -> Floats:
    """``[..., 7]`` rigid motions → ``[..., 8]`` unit motors for :mod:`liebe.pga`."""
    return call(_liebe.se3_to_motor, (g, 1))


def from_motor(m: ArrayLike) -> Floats:
    """``[..., 8]`` motors → ``[..., 7]`` rigid motions, after the Study projection."""
    return call(_liebe.se3_from_motor, (m, 1))


def adjoint(g: ArrayLike) -> Floats:
    """``Ad_g = [[R, [t]× R], [0, R]]`` on ``[v; ω]``, with ``g exp(ξ) g⁻¹ = exp(Ad_g ξ)``."""
    return call(_liebe.se3_adjoint, (g, 1))


def left_jacobian(xi: ArrayLike) -> Floats:
    """``J_l(ξ)``, with ``exp(ξ + δ) ≈ exp(J_l δ) · exp(ξ)``."""
    return call(_liebe.se3_left_jacobian, (xi, 1))


def left_jacobian_inv(xi: ArrayLike) -> Floats:
    """``J_l(ξ)⁻¹``, defined for rotation angles below ``2π``."""
    return call(_liebe.se3_left_jacobian_inv, (xi, 1))


def right_jacobian(xi: ArrayLike) -> Floats:
    """``J_r(ξ) = J_l(-ξ)``, with ``exp(ξ + δ) ≈ exp(ξ) · exp(J_r δ)``."""
    return call(_liebe.se3_right_jacobian, (xi, 1))


def right_jacobian_inv(xi: ArrayLike) -> Floats:
    """``J_r(ξ)⁻¹``, defined for rotation angles below ``2π``."""
    return call(_liebe.se3_right_jacobian_inv, (xi, 1))


def from_parts(q: ArrayLike, t: ArrayLike) -> Floats:
    """Packs quaternions ``[..., 4]`` and translations ``[..., 3]``."""
    q, t = np.asarray(q), np.asarray(t)
    batch = np.broadcast_shapes(q.shape[:-1], t.shape[:-1])
    return np.concatenate([np.broadcast_to(x, batch + x.shape[-1:]) for x in (q, t)], axis=-1)


def rotation(g: ArrayLike) -> Floats:
    """The quaternions ``[..., 4]`` of ``g`` (a view)."""
    return np.asarray(g)[..., :4]


def translation(g: ArrayLike) -> Floats:
    """The translations ``[..., 3]`` of ``g`` (a view)."""
    return np.asarray(g)[..., 4:]
