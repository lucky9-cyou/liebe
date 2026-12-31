"""Similarity transforms ``p ↦ s R p + t`` stored as ``[w, x, y, z, tx, ty, tz, s]``.

Tangent vectors are ``[v; ω; σ]`` with ``σ = ln s``. The scale ``s`` must be
positive.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import _liebe
from ._array import Floats, call, pack, vector


def exp(zeta: ArrayLike) -> Floats:
    """``[..., 7]`` tangents ``[v; ω; σ]`` → ``[..., 8]`` similarities."""
    return call(_liebe.sim3_exp, (zeta, 1))


def log(g: ArrayLike) -> Floats:
    """``[..., 8]`` similarities → ``[..., 7]`` tangents ``[v; ω; σ]``."""
    return call(_liebe.sim3_log, (_checked(g), 1))


def normalize(g: ArrayLike) -> Floats:
    """Return ``(q / ‖q‖, t, s)`` for each ``[..., 8]`` similarity, keeping the sign of ``q``.

    A zero quaternion, nonpositive scale or nonfinite input raises ``ValueError``.
    """
    return call(_liebe.sim3_normalize, (_checked(g), 1))


def compose(a: ArrayLike, b: ArrayLike) -> Floats:
    """The similarity ``a · b`` (apply ``b`` first)."""
    return call(_liebe.sim3_compose, (_checked(a), 1), (_checked(b), 1))


def inverse(g: ArrayLike) -> Floats:
    """The inverse similarity."""
    return call(_liebe.sim3_inverse, (_checked(g), 1))


def act(g: ArrayLike, p: ArrayLike) -> Floats:
    """Applies ``g`` to ``[..., 3]`` points: ``p ↦ s R p + t``."""
    return call(_liebe.sim3_act, (_checked(g), 1), (p, 1))


def to_matrix(g: ArrayLike) -> Floats:
    """``[..., 8]`` similarities → ``[..., 4, 4]`` matrices ``[[sR, t], [0, 1]]``."""
    return call(_liebe.sim3_to_matrix, (_checked(g), 1))


def new(q: ArrayLike, t: ArrayLike, s: ArrayLike) -> Floats:
    """Packs quaternions ``[..., 4]``, translations ``[..., 3]`` and scales ``[...]``."""
    return _checked(pack((q, 4), (t, 3), (np.asarray(s)[..., None], 1)))


def rotation(g: ArrayLike) -> Floats:
    """The quaternions ``[..., 4]`` of ``g`` (a view)."""
    return _checked(g)[..., :4]


def translation(g: ArrayLike) -> Floats:
    """The translations ``[..., 3]`` of ``g`` (a view)."""
    return _checked(g)[..., 4:7]


def scale(g: ArrayLike) -> Floats:
    """The scales ``[...]`` of ``g`` (a view)."""
    return _checked(g)[..., 7]


def _checked(g: ArrayLike) -> Floats:
    """Check the scale in the precision used by the native kernels."""
    g = vector(g, 8)
    s = g[..., 7]
    if not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("Sim(3) scale must be positive and finite")
    return g
