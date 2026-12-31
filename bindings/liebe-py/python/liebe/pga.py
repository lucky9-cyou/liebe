"""Plane-based projective geometric algebra ``R(3,0,1)``: planes, points, lines and motors.

Layouts (trailing dims):

- **plane** ``[d, a, b, c]``: the plane ``ax + by + cz + d = 0``;
- **point** ``[x, y, z, w]``: homogeneous, ``w = 0`` for directions (ideal points);
- **line** ``[d; m]``: direction ``[e23, e31, e12]`` and moment ``[e01, e02, e03]``,
  with ``d · m = 0``; the line through ``p`` along ``u`` is ``[u; p × u]``;
- **motor** ``[s, e23, e31, e12, e0123, e01, e02, e03]``: a rigid motion when unit;
- **twist** ``[v; ω]``: ``exp`` gives the motor of the ``SE(3)`` element ``exp([ξ]^)``.

Motors are used as given; :func:`normalize` projects back onto unit motors.
Functions broadcast over leading batch dims.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import _liebe
from ._array import Floats, call

# ---- Building and reading elements -----------------------------------------------------


def point(xyz: ArrayLike) -> Floats:
    """Euclidean points ``[..., 3]`` → homogeneous ``[..., 4]`` with ``w = 1``."""
    xyz = np.asarray(xyz, dtype=_float(xyz))
    return np.concatenate([xyz, np.ones_like(xyz[..., :1])], axis=-1)


def xyz(x: ArrayLike) -> Floats:
    """Homogeneous points ``[..., 4]`` → Euclidean ``[..., 3]``; ideal points give ``inf``."""
    x = np.asarray(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x[..., :3] / x[..., 3:]


def plane(normal: ArrayLike, offset: ArrayLike) -> Floats:
    """The plane ``normal · p + offset = 0`` as ``[..., 4]``."""
    normal, offset = np.asarray(normal), np.asarray(offset)[..., None]
    batch = np.broadcast_shapes(normal.shape[:-1], offset.shape[:-1])
    parts = [np.broadcast_to(offset, batch + (1,)), np.broadcast_to(normal, batch + (3,))]
    return np.concatenate(parts, axis=-1)


def line(through: ArrayLike, direction: ArrayLike) -> Floats:
    """The line through points ``[..., 3]`` along directions ``[..., 3]``, as ``[..., 6]``."""
    p, u = np.broadcast_arrays(np.asarray(through), np.asarray(direction))
    return np.concatenate([u, np.cross(p, u)], axis=-1)


# ---- Motors ----------------------------------------------------------------------------


def compose(a: ArrayLike, b: ArrayLike) -> Floats:
    """The motor ``a b`` (apply ``b`` first)."""
    return call(_liebe.pga_compose, (a, 1), (b, 1))


def reverse(m: ArrayLike) -> Floats:
    """The reverse ``M̃``: the inverse of a unit motor."""
    return call(_liebe.pga_reverse, (m, 1))


def inverse(m: ArrayLike) -> Floats:
    """The inverse ``M⁻¹ = M̃ (M M̃)⁻¹`` of an invertible, not necessarily unit, motor."""
    return call(_liebe.pga_inverse, (m, 1))


def normalize(m: ArrayLike) -> Floats:
    """The closest unit motor (closed-form Study normalization)."""
    return call(_liebe.pga_normalize, (m, 1))


def exp(twist: ArrayLike) -> Floats:
    """``[..., 6]`` twists ``[v; ω]`` → ``[..., 8]`` unit motors."""
    return call(_liebe.pga_exp, (twist, 1))


def log(m: ArrayLike) -> Floats:
    """``[..., 8]`` unit motors → ``[..., 6]`` twists ``[v; ω]``, rotation angle in ``[0, π]``."""
    return call(_liebe.pga_log, (m, 1))


def from_rotation_translation(q: ArrayLike, t: ArrayLike) -> Floats:
    """The motor of ``p ↦ R(q) p + t`` from quaternions ``[w, x, y, z]`` and translations."""
    return call(_liebe.pga_from_rotation_translation, (q, 1), (t, 1))


def rotation(m: ArrayLike) -> Floats:
    """The rotation quaternions ``[..., 4]`` (``[w, x, y, z]``) of motors."""
    return call(_liebe.pga_rotation, (m, 1))


def translation(m: ArrayLike) -> Floats:
    """The translations ``[..., 3]`` of unit motors."""
    return call(_liebe.pga_translation, (m, 1))


def transform_point(m: ArrayLike, x: ArrayLike) -> Floats:
    """Moves points by motors: ``M X M̃``."""
    return call(_liebe.pga_transform_point, (m, 1), (x, 1))


def transform_plane(m: ArrayLike, p: ArrayLike) -> Floats:
    """Moves planes by motors: ``M P M̃``."""
    return call(_liebe.pga_transform_plane, (m, 1), (p, 1))


def transform_line(m: ArrayLike, line: ArrayLike) -> Floats:
    """Moves lines by motors: ``M L M̃``."""
    return call(_liebe.pga_transform_line, (m, 1), (_simple(line), 1))


# ---- Incidence -------------------------------------------------------------------------


def meet_planes(p: ArrayLike, q: ArrayLike) -> Floats:
    """``P ∧ Q``: the line where two planes intersect (ideal if they are parallel)."""
    return call(_liebe.pga_meet_planes, (p, 1), (q, 1))


def meet_plane_line(p: ArrayLike, line: ArrayLike) -> Floats:
    """``P ∧ L``: the point where a line pierces a plane (ideal if they are parallel)."""
    return call(_liebe.pga_meet_plane_line, (p, 1), (_simple(line), 1))


def join_points(x: ArrayLike, y: ArrayLike) -> Floats:
    """``X ∨ Y``: the line through two points, directed from ``X`` to ``Y``."""
    return call(_liebe.pga_join_points, (x, 1), (y, 1))


def join_point_line(x: ArrayLike, line: ArrayLike) -> Floats:
    """``X ∨ L``: the plane through a point and a line (zero if the point is on the line)."""
    return call(_liebe.pga_join_point_line, (x, 1), (_simple(line), 1))


# ---- Reflections -----------------------------------------------------------------------


def reflect_point(p: ArrayLike, x: ArrayLike) -> Floats:
    """Mirrors points in planes. The weight comes out as ``-w``; :func:`xyz` is unaffected."""
    return call(_liebe.pga_reflect_point, (p, 1), (x, 1))


def reflect_plane(p: ArrayLike, q: ArrayLike) -> Floats:
    """Mirrors planes in planes."""
    return call(_liebe.pga_reflect_plane, (p, 1), (q, 1))


def reflect_line(p: ArrayLike, line: ArrayLike) -> Floats:
    """Mirrors lines in planes. Meets are preserved, joins come out negated."""
    return call(_liebe.pga_reflect_line, (p, 1), (_simple(line), 1))


def _simple(line: ArrayLike) -> np.ndarray:
    """``line`` as an array, after checking ``|d · m| ≤ √ε ‖d‖ ‖m‖`` (a line, not a screw)."""
    line = np.asarray(line)
    if line.shape[-1:] == (6,):
        d, m = line[..., :3], line[..., 3:]
        tol = np.sqrt(np.finfo(_float(line)).eps)
        bound = tol * np.linalg.norm(d, axis=-1) * np.linalg.norm(m, axis=-1)
        if not np.all(np.abs(np.sum(d * m, axis=-1)) <= bound):
            raise ValueError("not a line: need direction · moment = 0 (Plücker condition)")
    return line


def _float(a: ArrayLike) -> type[np.floating]:
    """``float32`` for ``float32`` input, ``float64`` otherwise (matching the kernels)."""
    return np.float32 if np.asarray(a).dtype == np.float32 else np.float64
