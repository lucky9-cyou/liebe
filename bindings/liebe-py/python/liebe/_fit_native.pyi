"""The native fitting entry point takes homogeneous, C-contiguous sensor batches."""

from ._array import Floats
from ._lm import LmOptions, Termination
from .fit import _Batch

def solve(
    model: str,
    start: float,
    step: float,
    point_count: int,
    batches: list[_Batch],
    smoothness: list[tuple[float, int]],
    options: LmOptions,
) -> tuple[Floats, tuple[float, float, int, int, Termination]]: ...
