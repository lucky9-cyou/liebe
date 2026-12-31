"""Optimization-based inverse kinematics for a kinematic chain or tree.

All coordinates use float64. Poses use ``[w, x, y, z, tx, ty, tz]`` and
orientations use ``[w, x, y, z]``. Link indices start at zero. Combine
weighted targets, joint limits and hard constraints with :class:`IkProblem`.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field, replace
from typing import Generic, Literal, NamedTuple, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import pga
from ._array import float64_array, scalar as _scalar
from ._liebe import _ik
from ._lm import LmOptions, LmSummary, Loss, _loss, _options
from .kinematics import Chain, Tree, _index, _vector

__all__ = [
    "AlmOptions", "AlmSummary", "AnalyticSeeds", "General6R", "Goal", "GoalResidual",
    "IkProblem", "IkSolution", "LmOptions", "LmSummary", "Loss", "Shape",
]

_Array = NDArray[np.float64]


class AlmOptions(NamedTuple):
    """Augmented Lagrangian controls for hard equalities.

    The starting penalty is at least ``initial_penalty``. It scales with the
    ratio of objective to equality curvature on the free coordinates.
    If the equality curvature is zero or the penalty would overflow, the
    solver uses ``initial_penalty`` directly.
    Multiply the penalty by ``penalty_growth`` when the largest absolute
    constraint component exceeds ``reduction_ratio`` times its previous
    value. The growth factor must be finite and greater than one.
    """

    max_iterations: int = 30
    constraint_tolerance: float = 1e-11
    initial_penalty: float = 10.0
    reduction_ratio: float = 0.25
    penalty_growth: float = 10.0


class AlmSummary(NamedTuple):
    """Original objective costs, maximum violation and last inner LM report.

    The iteration count is the number of LM solves. Only the costs in
    ``inner`` include the shifted quadratic penalty.
    """

    initial_cost: float
    final_cost: float
    violation: float
    iterations: int
    inner: LmSummary
    termination: Literal["converged", "max_iterations", "inner_failure", "non_finite"]

    def converged(self) -> bool:
        """Whether both LM convergence and constraint feasibility hold."""
        return self.termination == "converged"


class GoalResidual(NamedTuple):
    """Unweighted position residual, angle in radians and signed shape distance.

    A component is ``None`` for goals that do not measure it.
    """

    translation: float | None
    rotation: float | None
    distance: float | None


_Summary = TypeVar("_Summary", LmSummary, AlmSummary)


@dataclass(frozen=True, slots=True)
class IkSolution(Generic[_Summary]):
    """Joint coordinates, solver diagnostics and residuals in goal insertion order."""

    q: _Array
    summary: _Summary
    residuals: tuple[GoalResidual, ...]
    _worst: tuple[float, float] = field(repr=False)

    def worst_residual(self) -> tuple[float, float]:
        """Largest translation and rotation residuals across goals.

        Each component propagates NaN independently and is zero if absent.
        Signed separation distances are available in ``residuals``.
        """
        return self._worst


@dataclass(frozen=True, slots=True)
class Shape:
    """A distance-query shape in coordinates of its link or the fixed world."""

    _native: _ik.Shape

    def __post_init__(self) -> None:
        if not isinstance(self._native, _ik.Shape):
            raise TypeError("construct shapes with sphere or capsule")

    @staticmethod
    def sphere(center: ArrayLike, radius: float) -> Shape:
        """A ball around ``center`` with a finite nonnegative radius."""
        return Shape(_ik.Shape.sphere(_vector(center, 3, "center"), _scalar(radius, "radius")))

    @staticmethod
    def capsule(a: ArrayLike, b: ArrayLike, radius: float) -> Shape:
        """The segment from ``a`` to ``b`` swept by a finite nonnegative radius."""
        return Shape(_ik.Shape.capsule(
            _vector(a, 3, "a"), _vector(b, 3, "b"), _scalar(radius, "radius"),
        ))


def _link(link: int) -> int:
    """The upper bound is known only when attaching a goal to a problem."""
    i = operator.index(link)
    if i < 0:
        raise ValueError("link indices must be nonnegative")
    return i


@dataclass(frozen=True, slots=True)
class Goal:
    """A reusable geometric target with residual weights and an optional robust loss.

    All targets use world coordinates unless specified otherwise. Geometric
    inputs are copied at construction. Weights multiply the residual before
    the solver applies the loss, so doubling a weight quadruples squared cost.
    """

    _native: _ik.Goal
    _translation: float = 1.0
    _rotation: float = 1.0
    _kernel: tuple[str, float] = ("squared", 1.0)

    def __post_init__(self) -> None:
        if not isinstance(self._native, _ik.Goal):
            raise TypeError("construct goals with a geometric target such as Goal.pose")

    @staticmethod
    def pose(link: int, pose: ArrayLike) -> Goal:
        """Bring a link to a pose using body residual ``log(T*⁻¹ T)``."""
        return Goal(_ik.Goal.pose(_link(link), _vector(pose, 7, "pose")))

    @staticmethod
    def position(link: int, position: ArrayLike) -> Goal:
        """Place the link origin at a given three-dimensional position."""
        return Goal(_ik.Goal.position(_link(link), _vector(position, 3, "position")))

    @staticmethod
    def orientation(link: int, orientation: ArrayLike) -> Goal:
        """Turn the link to the rotation specified by a finite nonzero quaternion."""
        return Goal(_ik.Goal.orientation(_link(link), _vector(orientation, 4, "orientation")))

    @staticmethod
    def axis(link: int, point: ArrayLike, axis: ArrayLike) -> Goal:
        """Place the origin at ``point`` and align local +z to ``axis``, leaving roll free."""
        return Goal.axis_with(link, [0, 0, 1], point, axis)

    @staticmethod
    def axis_with(link: int, local_axis: ArrayLike, point: ArrayLike, axis: ArrayLike) -> Goal:
        """Place the origin at ``point`` and align a chosen local axis to a world axis."""
        return Goal(_ik.Goal.axis_with(
            _link(link), _vector(local_axis, 3, "local_axis"),
            _vector(point, 3, "point"), _vector(axis, 3, "axis"),
        ))

    @staticmethod
    def look_at(link: int, axis: ArrayLike, target: ArrayLike) -> Goal:
        """Aim the link-local ``axis`` from its origin at the world point ``target``.

        The bearing is undefined at coincidence. An initial coincidence
        produces a non-finite solve report.
        """
        return Goal(_ik.Goal.look_at(
            _link(link), _vector(axis, 3, "axis"), _vector(target, 3, "target"),
        ))

    @staticmethod
    def on_line(link: int, local_point: ArrayLike, plucker: ArrayLike) -> Goal:
        """Place a link-local point on a world PGA line ``[direction; moment]``."""
        return Goal(_ik.Goal.on_line(
            _link(link), _vector(local_point, 3, "local_point"),
            _vector(pga._simple(plucker), 6, "plucker"),
        ))

    @staticmethod
    def on_plane(link: int, local_point: ArrayLike, plane: ArrayLike) -> Goal:
        """Place a link-local point on a world PGA plane ``[d, a, b, c]``."""
        return Goal(_ik.Goal.on_plane(
            _link(link), _vector(local_point, 3, "local_point"), _vector(plane, 4, "plane"),
        ))

    @staticmethod
    def relative(link_a: int, link_b: int, a_from_b: ArrayLike) -> Goal:
        """Set the pose of link B in link A to the rigid motion ``a_from_b``."""
        return Goal(_ik.Goal.relative(
            _link(link_a), _link(link_b), _vector(a_from_b, 7, "a_from_b"),
        ))

    @staticmethod
    def separation(
        a: int | None, b: int | None, shape_a: Shape, shape_b: Shape, margin: float,
    ) -> Goal:
        """Penalize ``max(0, margin − distance)`` for two anchored shapes.

        Use ``None`` for a world anchor. At least one shape must sit on a link.
        """
        if not isinstance(shape_a, Shape) or not isinstance(shape_b, Shape):
            raise TypeError("expected two Shape objects")
        return Goal(_ik.Goal.separation(
            None if a is None else _link(a), None if b is None else _link(b),
            shape_a._native, shape_b._native, _scalar(margin, "margin"),
        ))

    def weight(self, weight: float) -> Goal:
        """Return a goal with the same weight on translation and rotation."""
        return self.weights(weight, weight)

    def weights(self, translation: float, rotation: float) -> Goal:
        """Set finite nonnegative residual weights for lengths and angles separately."""
        translation = _scalar(translation, "translation")
        rotation = _scalar(rotation, "rotation")
        if any(not math.isfinite(w) or w < 0 for w in (translation, rotation)):
            raise ValueError("weights must be finite and nonnegative")
        return replace(self, _translation=translation, _rotation=rotation)

    def loss(self, loss: Loss) -> Goal:
        """Apply ``'squared'``, ``('huber', scale)`` or ``('cauchy', scale)`` to this goal."""
        return replace(self, _kernel=_loss(loss))


class IkProblem:
    """A snapshot of a chain or tree with any number of goals and one optional prior.

    Each builder method returns an independent problem. Solve from a single
    joint vector of shape ``(n,)`` or from ``(k, n)`` starts. Joint limits use
    reflecting coordinates and equal finite bounds pin a joint.
    """

    def __init__(self, model: Chain | Tree) -> None:
        if not isinstance(model, (Chain, Tree)):
            raise TypeError("expected a Chain or Tree")
        self._native = _ik.IkProblem(model._native)

    @classmethod
    def _from_native(cls, native: _ik.IkProblem) -> IkProblem:
        problem = cls.__new__(cls)
        problem._native = native
        return problem

    def limit(self, joint: int, lower: float, upper: float) -> IkProblem:
        """Override a joint interval. It must contain a finite coordinate.

        Use ``-np.inf`` for no lower limit and ``np.inf`` for no upper limit.
        """
        i = _index(joint, len(self._native))
        return self._from_native(self._native.limit(
            i, _scalar(lower, "lower"), _scalar(upper, "upper"),
        ))

    def prior(self, rest: ArrayLike, weight: float) -> IkProblem:
        """Set or replace the joint prior with residual ``weight * (q − rest)``."""
        q = _vector(rest, len(self._native), "rest")
        return self._from_native(self._native.prior(q, _scalar(weight, "weight")))

    def _add(self, goal: Goal, hard: bool) -> IkProblem:
        if not isinstance(goal, Goal):
            raise TypeError("expected a Goal")
        return self._from_native(self._native.goal(
            goal._native, goal._translation, goal._rotation, goal._kernel, hard,
        ))

    def goal(self, goal: Goal) -> IkProblem:
        """Add a soft objective, retaining all previously added goals."""
        return self._add(goal, False)

    def constraint(self, goal: Goal) -> IkProblem:
        """Enforce a goal as a hard equality in :meth:`solve_constrained`.

        Weights must be positive and the loss squared. Weights scale the
        residuals tested against the feasibility tolerance.
        """
        return self._add(goal, True)

    def pose(self, link: int, pose: ArrayLike, weight: float = 1.0) -> IkProblem:
        """Add a pose goal with equal translation and rotation weights."""
        return self.goal(Goal.pose(link, pose).weight(weight))

    def position(self, link: int, position: ArrayLike, weight: float = 1.0) -> IkProblem:
        """Add a weighted position goal on a link origin."""
        return self.goal(Goal.position(link, position).weight(weight))

    def orientation(self, link: int, orientation: ArrayLike, weight: float = 1.0) -> IkProblem:
        """Add a weighted orientation goal given a quaternion."""
        return self.goal(Goal.orientation(link, orientation).weight(weight))

    def solve(self, q0: ArrayLike, options: LmOptions = LmOptions()) -> IkSolution[LmSummary]:
        """Minimize the soft objectives from one start, moved inside the joint limits."""
        start = _vector(q0, len(self._native), "q0")
        q, summary, residuals, worst = self._native.solve(start, _options(options))
        return IkSolution(
            q, LmSummary(*summary), tuple(GoalResidual(*r) for r in residuals), worst,
        )

    def solve_multistart(
        self, starts: ArrayLike, options: LmOptions = LmOptions(),
    ) -> IkSolution[LmSummary]:
        """Solve each row of ``(k, n)`` and return the lowest-cost solution.

        A numeric cost beats NaN. Ties, including an all-NaN set, keep the
        first input. This method accepts soft objectives only.
        """
        rows = float64_array(starts, "starts")
        if rows.ndim != 2:
            raise ValueError(f"expected starts of shape (k, {len(self._native)}), got {rows.shape}")
        q, summary, residuals, worst = self._native.solve_multistart(rows, _options(options))
        return IkSolution(
            q, LmSummary(*summary), tuple(GoalResidual(*r) for r in residuals), worst,
        )

    def solve_constrained(
        self, q0: ArrayLike, options: LmOptions = LmOptions(), outer: AlmOptions = AlmOptions(),
    ) -> IkSolution[AlmSummary]:
        """Minimize soft objectives subject to hard goals with an augmented Lagrangian.

        ``options`` configures each inner LM solve. Check ``summary.converged()``
        before relying on feasibility.
        """
        if not isinstance(outer, AlmOptions):
            raise TypeError("expected AlmOptions")
        count = operator.index(outer.max_iterations)
        if count < 1:
            raise ValueError("ALM max_iterations must be positive")
        settings = AlmOptions(
            count,
            _scalar(outer.constraint_tolerance, "constraint_tolerance"),
            _scalar(outer.initial_penalty, "initial_penalty"),
            _scalar(outer.reduction_ratio, "reduction_ratio"),
            _scalar(outer.penalty_growth, "penalty_growth"),
        )
        start = _vector(q0, len(self._native), "q0")
        q, summary, residuals, worst = self._native.solve_constrained(start, _options(options), settings)
        initial, final, violation, count, inner, termination = summary
        report = AlmSummary(initial, final, violation, count, LmSummary(*inner), termination)
        return IkSolution(q, report, tuple(GoalResidual(*r) for r in residuals), worst)


class AnalyticSeeds:
    """Closed-form starts for spherical-wrist or three-parallel six-axis arms."""

    def __init__(self, chain: Chain) -> None:
        if not isinstance(chain, Chain):
            raise TypeError("expected a Chain")
        self._native = _ik.AnalyticSeeds(chain._native)

    def starts(self, target: ArrayLike) -> _Array:
        """Return ``(k, 6)`` angles, shifted by whole turns toward the joint limits.

        Unreachable targets may give least-squares seeds. Check for an
        empty array before passing the starts to ``solve_multistart``.
        """
        starts = self._native.starts(_vector(target, 7, "target"))
        return np.asarray(starts, dtype=np.float64).reshape(-1, 6)


class General6R:
    """Homotopy solver for a general six-revolute arm with isolated solutions."""

    def __init__(self, chain: Chain) -> None:
        if not isinstance(chain, Chain):
            raise TypeError("expected a Chain")
        self._native = _ik.General6R(chain._native)

    def paths(self) -> int:
        """Number of homotopy paths tracked for each target."""
        return self._native.paths()

    def solve(self, target: ArrayLike) -> _Array:
        """Return up to 16 verified solutions of shape ``(k, 6)``, ignoring joint limits.

        Each row contains angles in radians. At a fold, branches whose midpoint
        reproduces the target to roundoff share one representative. An unreachable
        target gives shape ``(0, 6)``. Use nonempty results as starts for bounded optimization.
        """
        solutions = self._native.solve(_vector(target, 7, "target"))
        return np.asarray(solutions, dtype=np.float64).reshape(-1, 6)
