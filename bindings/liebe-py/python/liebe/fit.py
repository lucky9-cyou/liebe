"""Continuous-time trajectory fitting with asynchronous measurements.

Each ``add_*`` call accepts a scalar time and one reading, or a time vector
``(n,)`` and a matrix of readings ``(n, width)``. Streams can have different
rates and timestamps. Observations are copied on insertion. All supplied
arrays participate in dtype promotion, including timestamps.

A square root information matrix ``W`` multiplies a residual before applying
the loss. Supply one matrix per stream or a stack of ``n`` matrices. The
default is the identity. Losses are ``"squared"``, ``("huber", k)`` and
``("cauchy", k)``, with a positive scale ``k`` in whitened units.
"""

from __future__ import annotations

import math
import operator
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from . import _liebe
from ._array import Floats, _dtype, real_array, scalar
from ._lm import LmOptions, LmSummary, Loss, _loss, _options

__all__ = ["FitResult", "LmOptions", "LmSummary", "Loss", "SplineFitter", "SplitSe3Fitter"]


class FitResult(NamedTuple):
    """Control points, knot origin and spacing, and the LM report.

    Pass ``points, start=start, step=step`` to the corresponding class in
    ``liebe.spline``. Check ``summary.converged()`` before using the trajectory.
    """

    points: Floats
    start: float
    step: float
    summary: LmSummary


class _Batch(NamedTuple):
    kind: str
    times: Floats
    measured: Floats
    matrices: Floats
    gravity: Floats | None
    loss: tuple[str, float]

    def native(self, dtype: type[np.float32] | type[np.float64]) -> _Batch:
        """Promote each stream at solve time."""

        def prepare(a: Floats) -> Floats:
            return np.require(a, dtype=dtype, requirements=["C", "A"])

        return _Batch(
            self.kind, prepare(self.times), prepare(self.measured), prepare(self.matrices),
            None if self.gravity is None else prepare(self.gravity), self.loss,
        )


def _array(value: ArrayLike, name: str) -> Floats:
    a = real_array(value, name)
    snapshot = np.array(a, dtype=_dtype([a]), order="C", copy=True)
    if not np.isfinite(snapshot).all():
        raise ValueError(f"{name} must be finite")
    return snapshot


def _observations(
    times: ArrayLike, measured: ArrayLike, width: int | None,
) -> tuple[Floats, Floats]:
    t = np.atleast_1d(_array(times, "times"))
    x = np.atleast_2d(_array(measured, "observations"))
    if t.ndim != 1 or t.size == 0:
        raise ValueError("expected a time or a nonempty vector of times")
    if x.ndim != 2 or x.shape[0] != t.size or (width is not None and x.shape[1] != width):
        raise ValueError(f"expected {t.size} readings of width {width or 'r'}, got {x.shape}")
    return t, x


def _matrices(
    matrix: ArrayLike | None, count: int, rows: int, cols: int,
) -> Floats:
    if matrix is None:
        # A default identity imposes no precision requirement on the readings.
        matrix = np.eye(rows, dtype=np.float32)
    w = _array(matrix, "matrix")
    shape = (count, rows, cols)
    if w.shape not in {(rows, cols), shape}:
        raise ValueError(f"expected matrix shape {(rows, cols)} or {shape}, got {w.shape}")
    return w


class _Fitter:
    def __init__(self, model: str, point_count: int, start: float, step: float) -> None:
        self._model = model
        self._width, self._dof = {
            "so3": (4, 3), "se3": (7, 6), "sim3": (8, 7), "split_se3": (7, 6),
        }[model]
        self._point_count = operator.index(point_count)
        self._start = scalar(start, "start")
        self._step = scalar(step, "step")
        if self._point_count < 4:
            raise ValueError("a cubic spline needs at least four control points")
        if not math.isfinite(self._start) or not math.isfinite(self._step) or self._step <= 0:
            raise ValueError("start must be finite and step must be finite and positive")
        self._batches: list[_Batch] = []
        self._smoothness: list[tuple[float, int]] = []

    def add_pose(
        self, times: ArrayLike, poses: ArrayLike, sqrt_information: ArrayLike | None = None,
        loss: Loss = "squared",
    ) -> None:
        """Observe poses in ``so3``, ``se3`` or ``sim3`` layout with tangent-space weights.

        Coupled residuals use ``W log(T_measured⁻¹ T)``. Split residuals use
        ``W [p − p_measured; log(R_measured⁻¹ R)]`` with world positions.
        """
        t, x = _observations(times, poses, self._width)
        if np.any(np.all(x[:, :4] == 0, axis=1)):
            raise ValueError("quaternion must be nonzero")
        if self._model == "sim3" and np.any(x[:, 7] <= 0):
            raise ValueError("scale must be positive")
        w = _matrices(sqrt_information, t.size, self._dof, self._dof)
        self._batches.append(_Batch("pose", t, x, w, None, _loss(loss)))

    def add_smoothness(self, weight: float, samples: int = 4) -> None:
        """Penalize integrated squared acceleration using ``samples`` midpoints per segment.

        Acceleration is the body velocity derivative for coupled splines.
        Split splines use world linear and body angular acceleration.
        Midpoints use local segment time, so a large ``start`` does not
        round the quadrature points to the knots.
        """
        weight = scalar(weight, "weight")
        samples = operator.index(samples)
        if not math.isfinite(weight) or weight < 0 or samples < 1:
            raise ValueError("smoothness needs a finite nonnegative weight and positive samples")
        self._smoothness.append((weight, samples))

    def solve(self, options: LmOptions = LmOptions()) -> FitResult:
        """Initialize from interpolated poses, then fit with sparse Levenberg–Marquardt.

        Without poses, controls start at identity and the absolute pose can
        be unobservable. Convergence alone does not certify observability.
        Raises ``ValueError`` on empty input, invalid options, or timestamps
        outside the closed knot domain. In the working precision, knot times
        must be finite and strictly increasing and ``2 / step²`` must be finite.
        """
        if not self._batches:
            raise ValueError("at least one observation is required")
        dtype = _dtype([
            a for b in self._batches for a in (b.times, b.measured, b.matrices, b.gravity)
            if a is not None
        ])
        points, summary = _liebe._fit.solve(
            self._model, self._start, self._step, self._point_count,
            [b.native(dtype) for b in self._batches], self._smoothness, _options(options),
        )
        return FitResult(
            points, float(dtype(self._start)), float(dtype(self._step)), LmSummary(*summary),
        )


class SplineFitter(_Fitter):
    """Fit a cumulative cubic spline to poses and body velocities.

    ``point_count`` controls cover ``[start, start + (point_count − 3) * step]``.
    For groups ``"so3"``, ``"se3"``, ``"sim3"``, pose widths are 4, 7, 8 and
    tangent dimensions are 3, 6, 7 respectively. The rotation block is a
    Hamilton quaternion in ``[w, x, y, z]`` order.
    """

    def __init__(
        self, group: Literal["so3", "se3", "sim3"], point_count: int, *,
        start: float = 0.0, step: float = 1.0,
    ) -> None:
        if group not in {"so3", "se3", "sim3"}:
            raise ValueError("group must be 'so3', 'se3' or 'sim3'")
        super().__init__(group, point_count, start, step)

    def add_velocity(
        self, times: ArrayLike, h: ArrayLike, z: ArrayLike, loss: Loss = "squared",
    ) -> None:
        """Observe body velocity with the prewhitened residual ``H ξ_b(t) − z``.

        For tangent dimension ``d``, supply ``H`` of shape ``(r, d)`` or
        ``(n, r, d)`` and ``z`` of shape ``(n, r)``, where ``1 ≤ r ≤ d``.
        A gyroscope on SE(3) uses ``H = [0 I] / σ`` and ``z = ω / σ``.
        """
        t, x = _observations(times, z, None)
        rows = x.shape[1]
        if not 1 <= rows <= self._dof:
            raise ValueError(f"expected 1 to {self._dof} velocity components")
        matrix = _matrices(h, t.size, rows, self._dof)
        # Zero residual rows preserve both the norm and its robust loss while
        # allowing a single Rust instantiation for each tangent dimension.
        if rows < self._dof:
            pad = (0, self._dof - rows)
            leading = [(0, 0)] * (matrix.ndim - 2)
            matrix = np.pad(matrix, [*leading, pad, (0, 0)])
            x = np.pad(x, ((0, 0), pad))
        self._batches.append(_Batch("velocity", t, x, matrix, None, _loss(loss)))


class SplitSe3Fitter(_Fitter):
    """Fit body-to-world poses, gyroscope readings and accelerometer readings.

    The time domain is ``[start, start + (point_count − 3) * step]``. Pose
    rows have order ``[w, x, y, z, tx, ty, tz]``. Inertial readings have
    three body-frame components and use 3 × 3 weighting matrices.

    For world positions alone, call ``add_pose`` with
    ``sqrt_information=np.diag([1, 1, 1, 0, 0, 0])``. Supply valid quaternions
    for initialization. With zero rotation weights, positions leave attitude
    unobserved.
    """

    def __init__(self, point_count: int, *, start: float = 0.0, step: float = 1.0) -> None:
        super().__init__("split_se3", point_count, start, step)

    def add_gyroscope(
        self, times: ArrayLike, measured: ArrayLike, sqrt_information: ArrayLike | None = None,
        loss: Loss = "squared",
    ) -> None:
        """Observe body angular velocity in radians per unit time."""
        t, omega = _observations(times, measured, 3)
        w = _matrices(sqrt_information, t.size, 3, 3)
        self._batches.append(_Batch("gyroscope", t, omega, w, None, _loss(loss)))

    def add_accelerometer(
        self, times: ArrayLike, measured: ArrayLike, gravity: ArrayLike,
        sqrt_information: ArrayLike | None = None, loss: Loss = "squared",
    ) -> None:
        """Observe specific force ``Rᵀ(p̈ − g)`` with world gravity ``g`` of shape ``(3,)``."""
        t, force = _observations(times, measured, 3)
        g = _array(gravity, "gravity")
        if g.shape != (3,):
            raise ValueError("expected gravity of shape (3,)")
        w = _matrices(sqrt_information, t.size, 3, 3)
        self._batches.append(_Batch("accelerometer", t, force, w, g, _loss(loss)))
