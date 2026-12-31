"""Continuous rotation representations for regression, with analytic VJPs.

``SO(3)`` has no continuous embedding in four or fewer dimensions, so networks
should predict one of:

- **6D** ``[a₁; a₂]``: the first two *columns* of ``R``, orthonormalized by
  Gram–Schmidt. (PyTorch3D's ``rotation_6d`` uses the first two rows; transpose
  to convert.)
- **9D**: an arbitrary ``3 × 3`` matrix, projected onto ``SO(3)`` through the SVD.

The ``*_vjp`` functions map ``∂L/∂R`` back to the input; :mod:`liebe.torch`
wraps them as autograd functions.
"""

from __future__ import annotations

from numpy.typing import ArrayLike

from . import _liebe
from ._array import Floats, call


def rot6d_to_matrix(a: ArrayLike) -> Floats:
    """``[..., 6]`` → ``[..., 3, 3]`` rotation matrices."""
    return call(_liebe.rot6d_to_matrix, (a, 1))


def rot6d_vjp(a: ArrayLike, grad: ArrayLike) -> Floats:
    """``∂L/∂a`` from ``∂L/∂R`` for ``R = rot6d_to_matrix(a)``."""
    return call(_liebe.rot6d_vjp, (a, 1), (grad, 2))


def rot6d_from_matrix(r: ArrayLike) -> Floats:
    """The first two columns of ``[..., 3, 3]`` rotation matrices, as ``[..., 6]``."""
    return call(_liebe.rot6d_from_matrix, (r, 2))


def rot9d_to_matrix(m: ArrayLike) -> Floats:
    """The rotation closest to each ``[..., 3, 3]`` matrix in the Frobenius norm."""
    return call(_liebe.rot9d_to_matrix, (m, 2))


def rot9d_vjp(m: ArrayLike, grad: ArrayLike) -> Floats:
    """``∂L/∂M`` from ``∂L/∂R`` for ``R = rot9d_to_matrix(M)``."""
    return call(_liebe.rot9d_vjp, (m, 2), (grad, 2))
