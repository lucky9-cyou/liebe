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
    each is made C-contiguous, copying only when needed.
    """
    arrays = [np.asarray(a) for a, _ in args]
    dtype = np.float32 if all(a.dtype == np.float32 for a in arrays) else np.float64
    batch = np.broadcast_shapes(*(_split(a, k)[0] for a, (_, k) in zip(arrays, args)))
    ready = [
        np.ascontiguousarray(np.broadcast_to(a, batch + _split(a, k)[1]), dtype=dtype)
        for a, (_, k) in zip(arrays, args)
    ]
    return kernel(*ready)


def _split(a: np.ndarray, k: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``a.shape`` as ``(batch dims, element dims)``, with ``k`` element dims."""
    if a.ndim < k:
        raise ValueError(f"expected at least {k} dims, got shape {a.shape}")
    return a.shape[: a.ndim - k], a.shape[a.ndim - k :]
