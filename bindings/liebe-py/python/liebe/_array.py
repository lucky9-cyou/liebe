"""Brings user arrays into the strict form the native kernels accept."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float32] | NDArray[np.float64]


def call(kernel: Callable[..., Floats], *args: tuple[ArrayLike, int]) -> Floats:
    """Runs ``kernel`` on ``(array, element_ndim)`` pairs.

    The arrays are promoted to one float dtype (``float32`` only when every
    input already is), their batch dims are broadcast against each other, and
    each is made C-contiguous and scalar-aligned, copying only when needed.
    """
    arrays = [np.asarray(a) for a, _ in args]
    dtype = _dtype(arrays)
    batch = np.broadcast_shapes(*(_split(a, k)[0] for a, (_, k) in zip(arrays, args)))
    ready = [
        np.require(np.broadcast_to(a, batch + _split(a, k)[1]), dtype=dtype, requirements=["C", "A"])
        for a, (_, k) in zip(arrays, args)
    ]
    return kernel(*ready)


def vector(value: ArrayLike, width: int) -> Floats:
    """Check the trailing width before broadcasting leading dimensions."""
    a = np.asarray(value)
    if a.shape[-1:] != (width,):
        raise ValueError(f"expected an array of shape (..., {width}), got {a.shape}")
    return np.asarray(a, dtype=_dtype([a]))


def pack(*fields: tuple[ArrayLike, int]) -> Floats:
    """Broadcast vector fields and concatenate them after checking each width."""
    arrays = [vector(value, width) for value, width in fields]
    batch = np.broadcast_shapes(*(a.shape[:-1] for a in arrays))
    parts = [np.broadcast_to(a, batch + a.shape[-1:]) for a in arrays]
    return np.concatenate(parts, axis=-1)


def _dtype(arrays: list[np.ndarray]) -> type[np.float32] | type[np.float64]:
    return np.float32 if all(a.dtype == np.float32 for a in arrays) else np.float64


def _split(a: np.ndarray, k: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``a.shape`` as ``(batch dims, element dims)``, with ``k`` element dims."""
    if a.ndim < k:
        raise ValueError(f"expected at least {k} dims, got shape {a.shape}")
    return a.shape[: a.ndim - k], a.shape[a.ndim - k :]


def scalar(value: float, name: str) -> float:
    """Check scalar shape and reject complex inputs before conversion to float."""
    if np.ndim(value) or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a real scalar")
    return float(value)
