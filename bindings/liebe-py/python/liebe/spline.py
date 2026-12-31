"""Uniform cubic B-splines with analytic time and control-point derivatives.

Construct a trajectory from a matrix of ``n >= 4`` control points. Consecutive
rotations should be less than a half turn apart. Rust caches their relative
logarithms, so later edits of the input array leave the trajectory unchanged.

Queries accept scalar times or arrays of any shape. Every output field starts
with the time shape. A single invalid time raises ``ValueError`` for the batch.
The controls determine the precision of knots, queries and outputs, ``float32``
for ``float32`` controls and ``float64`` otherwise. Knot times must be finite and
strictly increasing. The largest absolute acceleration weight, ``2 / step²``,
must be finite. An interior knot selects the segment on its right, and
``end`` selects the final segment at normalized time one.

>>> import numpy as np
>>> from liebe import so3, spline
>>> spin = spline.So3Spline(so3.exp(np.arange(6)[:, None] * [0, 0, 0.2]), step=0.1)
>>> np.allclose(spin.sample([0.0, 0.15, spin.end]).velocity, [0, 0, 2])
True
>>> spin.linearize(0.15).pose_jacobians.shape
(4, 3, 3)
"""

from __future__ import annotations

from typing import Generic, NamedTuple, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import so3
from ._array import Floats, scalar, vector
from ._liebe import _spline as _native

__all__ = [
    "So3Spline", "Se3Spline", "Sim3Spline", "SplitSe3Spline",
    "Sample", "Linearization", "MotionLinearization",
    "SplitSample", "SplitLinearization", "Weights",
]

_First = int | NDArray[np.uintp]


class Sample(NamedTuple):
    """Pose ``T``, body velocity ``ξ = (T⁻¹Ṫ)^∨`` and body acceleration ``dξ/dt``."""

    pose: Floats
    velocity: Floats
    acceleration: Floats


class Linearization(NamedTuple):
    """Pose and its four ``(D, D)`` Jacobians under right perturbations.

    Block ``k`` maps a tangent at control ``first + k`` to a tangent at the pose.
    Both perturbations multiply on the right, ``T ↦ T exp(δ)``.
    """

    pose: Floats
    first: _First
    pose_jacobians: Floats


class MotionLinearization(NamedTuple):
    """Body motion with four ``(D, D)`` Jacobians per time derivative."""

    sample: Sample
    first: _First
    velocity_jacobians: Floats
    acceleration_jacobians: Floats


class SplitSample(NamedTuple):
    """Rigid pose, body angular derivatives and world linear derivatives."""

    pose: Floats
    angular_velocity: Floats
    angular_acceleration: Floats
    linear_velocity: Floats
    linear_acceleration: Floats

    def specific_force(self, gravity: ArrayLike) -> Floats:
        """Body accelerometer reading ``Rᵀ(p̈ − g)`` for world gravity ``[..., 3]``."""
        return so3.act(so3.inverse(self.pose[..., :4]), self.linear_acceleration - vector(gravity, 3))


class Weights(NamedTuple):
    """Four scalar weights per field, so each world position Jacobian is ``wₖ I₃``."""

    position: Floats
    velocity: Floats
    acceleration: Floats


class SplitLinearization(NamedTuple):
    """Split sample with right rotation Jacobians and world position weights.

    ``angular`` holds the angular velocity and acceleration Jacobians.
    All fields use the same four controls starting at ``first``.
    """

    sample: SplitSample
    first: _First
    rotation_jacobians: Floats
    angular: MotionLinearization
    weights: Weights


def _first(indices: NDArray[np.uintp]) -> _First:
    return int(indices) if indices.ndim == 0 else indices


_Path = TypeVar("_Path", bound="_native._Trajectory")


class _Trajectory(Generic[_Path]):
    _constructor: type[_Path]

    def __init__(self, points: ArrayLike, *, start: float = 0.0, step: float = 1.0) -> None:
        controls = np.asarray(points)
        self._dtype = np.float32 if controls.dtype == np.float32 else np.float64
        self._path = self._constructor(
            self._array(controls), scalar(start, "start"), scalar(step, "step")
        )
        self._start, self._step, self._end, self._point_count = self._path.knots

    def _array(self, values: ArrayLike) -> Floats:
        array = np.asarray(values)
        if array.dtype.kind not in "iuf":
            raise ValueError("expected real-valued arrays")
        return np.require(array, dtype=self._dtype, requirements=["C", "A"])

    @property
    def start(self) -> float:
        """First valid query time."""
        return self._start

    @property
    def end(self) -> float:
        """Last valid query time, ``start + (n - 3) * step``."""
        return self._end

    @property
    def step(self) -> float:
        """Knot spacing in time units."""
        return self._step

    @property
    def point_count(self) -> int:
        """Number of control points."""
        return self._point_count

    @property
    def segment_count(self) -> int:
        """Number of cubic segments, ``n - 3``."""
        return self._point_count - 3

    def evaluate(self, t: ArrayLike) -> Floats:
        """Pose at times ``t`` in the closed interval ``[start, end]``."""
        return self._path.evaluate(self._array(t))


class _CubicSpline(_Trajectory["_native._Cubic"]):
    def sample(self, t: ArrayLike) -> Sample:
        """Pose and its first two body derivatives at times ``t``."""
        return Sample(*self._path.sample(self._array(t)))

    def linearize(self, t: ArrayLike) -> Linearization:
        """Pose and right control-point Jacobians ``[..., 4, D, D]``."""
        pose, first, jacobians = self._path.linearize(self._array(t))
        return Linearization(pose, _first(first), jacobians)

    def linearize_motion(self, t: ArrayLike) -> MotionLinearization:
        """Sample and right Jacobians of both body derivatives ``[..., 4, D, D]``."""
        sample, first, velocity, acceleration = self._path.linearize_motion(self._array(t))
        return MotionLinearization(Sample(*sample), _first(first), velocity, acceleration)


class So3Spline(_CubicSpline):
    """SO(3) spline from ``(n, 4)`` quaternions ``[w, x, y, z]``, tangent ``ω``."""

    _constructor = _native.So3Spline


class Se3Spline(_CubicSpline):
    """SE(3) spline from ``(n, 7)`` rigid poses in :mod:`liebe.se3` order, tangent ``[v, ω]``."""

    _constructor = _native.Se3Spline


class Sim3Spline(_CubicSpline):
    """Sim(3) spline from ``(n, 8)`` similarities in :mod:`liebe.sim3` order, tangent ``[v, ω, σ]``."""

    _constructor = _native.Sim3Spline


class SplitSe3Spline(_Trajectory[_native.SplitSe3Spline]):
    """SO(3) × ℝ³ spline from ``(n, 7)`` rigid poses with independent world positions."""

    _constructor = _native.SplitSe3Spline

    def sample(self, t: ArrayLike) -> SplitSample:
        """Pose, body angular derivatives and world linear derivatives at times ``t``."""
        return SplitSample(*self._path.sample(self._array(t)))

    def linearize(self, t: ArrayLike) -> SplitLinearization:
        """Sample, rotation and angular motion Jacobians, and world position weights."""
        result = self._path.linearize(self._array(t))
        fields, indices, rotation, velocity, acceleration, weights = result
        sample = SplitSample(*fields)
        first = _first(indices)
        spin = Sample(sample.pose[..., :4], sample.angular_velocity, sample.angular_acceleration)
        angular = MotionLinearization(spin, first, velocity, acceleration)
        return SplitLinearization(sample, first, rotation, angular, Weights(*weights))
