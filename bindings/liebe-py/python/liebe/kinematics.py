"""Space-frame screw kinematics with joint coordinates in base-to-tip order.

A pose is ``[w, x, y, z, tx, ty, tz]``. Each Jacobian column is a twist
``[v; ω]``. Coordinates and poses use float64. A tree's zero-based joint
index identifies both a coordinate and its moving link.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._array import float64_array, scalar as _scalar
from ._liebe import _kinematics as _kin

__all__ = [
    "Chain",
    "Fit",
    "IkOptions",
    "IkReport",
    "Kinematics",
    "LinkKinematics",
    "Screw",
    "SevenSrs",
    "Solutions",
    "SphericalWrist",
    "ThreeParallel",
    "Tree",
    "rotate_both_onto",
    "rotate_into_plane",
    "rotate_onto",
    "rotate_pairs_into_planes",
    "rotate_three_onto",
    "rotate_to_distance",
]

_Array = NDArray[np.float64]


def _vector(value: ArrayLike, length: int, name: str) -> _Array:
    """One finite vector of the requested length."""
    a = float64_array(value, name, (length,))
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _index(index: int, size: int) -> int:
    """Resolve an integer joint index without Python's negative indexing."""
    i = operator.index(index)
    if not 0 <= i < size:
        raise ValueError(f"unknown joint {i} for a model with {size} joints")
    return i


@dataclass(frozen=True, slots=True)
class Screw:
    """One space-frame joint axis, expressed at zero joint displacement."""

    _native: _kin.Screw

    def __post_init__(self) -> None:
        if not isinstance(self._native, _kin.Screw):
            raise TypeError("construct screws with revolute, prismatic or helical")

    @staticmethod
    def revolute(axis: ArrayLike, point: ArrayLike) -> Screw:
        """Rotation about a nonzero axis through a point, in radians."""
        return Screw.helical(axis, point, 0.0)

    @staticmethod
    def helical(axis: ArrayLike, point: ArrayLike, pitch: float) -> Screw:
        """Rotation about a line advancing by ``pitch`` per radian."""
        k, p = _vector(axis, 3, "axis"), _vector(point, 3, "point")
        return Screw(_kin.Screw.helical(k, p, _scalar(pitch, "pitch")))

    @staticmethod
    def prismatic(axis: ArrayLike) -> Screw:
        """Translation along a nonzero direction, in length units."""
        return Screw(_kin.Screw.prismatic(_vector(axis, 3, "axis")))

    def twist(self) -> _Array:
        """The joint twist ``[v; ω]``, shape ``(6,)``."""
        return np.asarray(self._native.twist())

    def pitch(self) -> float:
        """Advance per radian, undefined (NaN) for a prismatic joint."""
        return self._native.pitch()

    def axis(self) -> _Array | None:
        """PGA line ``[direction; moment]``, or ``None`` for a prismatic joint."""
        line = self._native.axis()
        return None if line is None else np.asarray(line)

    def revolute_axis(self) -> tuple[_Array, _Array] | None:
        """Return the unit direction and closest point of a revolute axis.

        The angular part must have unit length and the pitch must be zero
        to roundoff. Other screws return ``None``.
        """
        geometry = self._native.revolute_axis()
        if geometry is None:
            return None
        direction, point = geometry
        return np.asarray(direction), np.asarray(point)

    def motion(self, q: float) -> _Array:
        """The pose ``exp(S q)`` of this joint in isolation."""
        return np.asarray(self._native.motion(_scalar(q, "q")))


@dataclass(frozen=True, slots=True)
class Kinematics:
    """Pose and geometric Jacobians of a serial chain at one configuration."""

    pose: _Array
    space_jacobian: _Array
    body_jacobian: _Array


@dataclass(frozen=True, slots=True)
class LinkKinematics(Kinematics):
    """Link pose and Jacobians with one column per joint on ``path``."""

    path: tuple[int, ...]


def _forward(tree: _kin.Tree, q: ArrayLike, link: int | None) -> _Array:
    n = len(tree)
    a = float64_array(q, "q")
    if a.shape[-1:] != (n,):
        raise ValueError(f"q must have shape (..., {n}), got {a.shape}")
    batch = a.shape[:-1]
    rows = a.reshape((math.prod(batch), n))
    poses = tree.forward(rows, link)
    return poses.reshape(batch + ((n, 7) if link is None else (7,)))


class Tree:
    """Branching one-degree-of-freedom joints with space-frame home poses."""

    def __init__(self) -> None:
        self._native = _kin.Tree()

    def __len__(self) -> int:
        """Number of joints, also the length of one configuration."""
        return len(self._native)

    def add(self, parent: int | None, screw: Screw, home: ArrayLike) -> int:
        """Add a link with pose ``home`` at zero and return its index. Roots use ``None``."""
        if not isinstance(screw, Screw):
            raise TypeError("expected a Screw")
        i = None if parent is None else _index(parent, len(self))
        return self._native.add(i, screw._native, _vector(home, 7, "home"))

    def set_limits(self, joint: int, lower: float, upper: float) -> None:
        """Set a joint interval containing at least one finite coordinate.

        Use ``-np.inf`` for no lower limit and ``np.inf`` for no upper limit.
        On ``ValueError`` the previous interval remains in effect.
        """
        self._native.set_limits(
            _index(joint, len(self)), _scalar(lower, "lower"), _scalar(upper, "upper")
        )

    def limits(self, joint: int) -> tuple[float, float]:
        """Lower and upper bounds of a joint."""
        return self._native.limits(_index(joint, len(self)))

    def parent(self, joint: int) -> int | None:
        """Parent index, or ``None`` for a root."""
        return self._native.parent(_index(joint, len(self)))

    def path(self, joint: int) -> tuple[int, ...]:
        """Joints that move this link, in root-to-link order."""
        return tuple(self._native.path(_index(joint, len(self))))

    def screw(self, joint: int) -> Screw:
        """The space-frame screw of a joint."""
        return Screw(self._native.screw(_index(joint, len(self))))

    def home(self, joint: int) -> _Array:
        """The link pose at zero coordinates."""
        return np.asarray(self._native.home(_index(joint, len(self))))

    def forward(self, q: ArrayLike) -> _Array:
        """All link poses, mapping ``(..., n)`` to ``(..., n, 7)``."""
        return _forward(self._native, q, None)

    def kinematics(self, link: int, q: ArrayLike) -> LinkKinematics:
        """One link pose and ``(6, len(path))`` Jacobians at a single ``(n,)`` configuration."""
        i = _index(link, len(self))
        pose, path, space, body = self._native.kinematics(i, _vector(q, len(self), "q"))
        return LinkKinematics(np.asarray(pose), space, body, tuple(path))


class IkOptions(NamedTuple):
    """Damped least-squares settings in length units and radians.

    Translation tolerance is relative to the target distance or one unit,
    whichever is larger. Step tolerance scales likewise with the joint norm.
    Either damping can be zero. A singular solve then retries once with
    a diagonal shift at rounding scale.
    """

    translation_damping: float = 1e-3
    rotation_damping: float = 1e-3
    translation_tolerance: float = 1e-9
    rotation_tolerance: float = 1e-9
    step_tolerance: float = 1e-9
    max_step: float = 0.5
    max_iterations: int = 200


@dataclass(frozen=True, slots=True)
class IkReport:
    """Final joint vector, convergence status, iteration count and pose errors."""

    q: _Array
    _converged: bool
    iterations: int
    translation_error: float
    rotation_error: float
    manipulability: float

    def converged(self) -> bool:
        """Whether the pose and step tolerances were all met."""
        return self._converged


class Chain:
    """A nonempty serial chain ``T(q) = exp(S₁q₁) ⋯ exp(Sₙqₙ) M``."""

    def __init__(self, screws: Sequence[Screw], home: ArrayLike) -> None:
        if len(screws) == 0:
            raise ValueError("a chain needs at least one joint")
        tree = Tree()
        parent: int | None = None
        for i, screw in enumerate(screws):
            pose = home if i == len(screws) - 1 else [1, 0, 0, 0, 0, 0, 0]
            parent = tree.add(parent, screw, pose)
        self._native = tree._native

    def __len__(self) -> int:
        """Number of joints."""
        return len(self._native)

    def end_effector(self) -> int:
        """Index of the end effector in ``to_tree()``."""
        return len(self) - 1

    def to_tree(self) -> Tree:
        """An independent serial tree with the same joint limits and tip pose."""
        tree = Tree()
        tree._native = self._native.copy()
        return tree

    def with_limits(self, lower: ArrayLike, upper: ArrayLike) -> Chain:
        """An independent chain with one closed interval per joint.

        Each interval must contain a finite coordinate. Equal finite bounds
        fix the joint. Use ``-np.inf`` and ``np.inf`` for unbounded ends.
        """
        lo = float64_array(lower, "lower", (len(self),))
        hi = float64_array(upper, "upper", (len(self),))
        chain = Chain.__new__(Chain)
        chain._native = self._native.copy()
        for i, (a, b) in enumerate(zip(lo, hi)):
            chain._native.set_limits(i, a, b)
        return chain

    def limits(self) -> tuple[_Array, _Array]:
        """Lower and upper joint bounds in base-to-tip order."""
        pairs = [self._native.limits(i) for i in range(len(self))]
        lower, upper = np.asarray(pairs).T
        return lower, upper

    def screws(self) -> tuple[Screw, ...]:
        """Space-frame screws in base-to-tip order."""
        return tuple(Screw(self._native.screw(i)) for i in range(len(self)))

    def home(self) -> _Array:
        """End-effector pose at zero coordinates."""
        return np.asarray(self._native.home(self.end_effector()))

    def forward(self, q: ArrayLike) -> _Array:
        """End-effector pose, mapping ``(..., n)`` to ``(..., 7)``."""
        return _forward(self._native, q, self.end_effector())

    def kinematics(self, q: ArrayLike) -> Kinematics:
        """Pose and both ``(6, n)`` Jacobians at a single ``(n,)`` configuration."""
        pose, _, space, body = self._native.kinematics(
            self.end_effector(), _vector(q, len(self), "q")
        )
        return Kinematics(np.asarray(pose), space, body)

    def body_jacobian(self, q: ArrayLike) -> _Array:
        """Body Jacobian in ``T⁻¹ Ṫ = J_b q̇``."""
        return self.kinematics(q).body_jacobian

    def space_jacobian(self, q: ArrayLike) -> _Array:
        """Space Jacobian in ``Ṫ T⁻¹ = J_s q̇``."""
        return self.kinematics(q).space_jacobian

    def solve_ik(
        self, target: ArrayLike, q: ArrayLike, options: IkOptions = IkOptions()
    ) -> IkReport:
        """Solve for one configuration by damped least squares, supporting 1–40 joints.

        The solver projects a copy of the seed ``q`` into the joint limits.
        Check ``report.converged()`` before using ``report.q``.
        """
        if not isinstance(options, IkOptions):
            raise TypeError("expected IkOptions")
        count = operator.index(options.max_iterations)
        if count < 0:
            raise ValueError("max_iterations must be nonnegative")
        settings = IkOptions(
            _scalar(options.translation_damping, "translation_damping"),
            _scalar(options.rotation_damping, "rotation_damping"),
            _scalar(options.translation_tolerance, "translation_tolerance"),
            _scalar(options.rotation_tolerance, "rotation_tolerance"),
            _scalar(options.step_tolerance, "step_tolerance"),
            _scalar(options.max_step, "max_step"),
            count,
        )
        seed = _vector(q, len(self), "q")
        goal = _vector(target, 7, "target")
        joints, reached, steps, translation, rotation, measure = _kin.solve_ik(
            self._native, goal, seed, settings
        )
        return IkReport(np.asarray(joints), reached, steps, translation, rotation, measure)


class Fit(Enum):
    """Quality shared by every analytic solution in a result."""

    EXACT = "exact"
    LEAST_SQUARES = "least_squares"


@dataclass(frozen=True, slots=True)
class Solutions:
    """One row of joint angles per branch and a common fit classification."""

    angles: _Array
    fit: Fit

    def __len__(self) -> int:
        """Number of configurations, possibly zero."""
        return len(self.angles)

    def __iter__(self) -> Iterator[_Array]:
        """Joint vectors in the order returned by the Rust solver."""
        return iter(self.angles)


def _solutions(roots: tuple[list[list[float]], bool], width: int) -> Solutions:
    rows, exact = roots
    angles = np.asarray(rows, dtype=np.float64).reshape(-1, width)
    return Solutions(angles, Fit.EXACT if exact else Fit.LEAST_SQUARES)


class ThreeParallel:
    """Analytic IK for six revolute axes with three parallel axes, including UR arms."""

    def __init__(self, chain: Chain) -> None:
        self._native = _kin.ThreeParallel(chain._native)

    def solve(self, target: ArrayLike) -> Solutions:
        """Up to eight branches ignoring joint limits. Check ``fit`` for unreachable poses."""
        return _solutions(self._native.solve(_vector(target, 7, "target")), 6)


class SphericalWrist:
    """Analytic IK for six revolute joints with a spherical wrist."""

    def __init__(self, chain: Chain) -> None:
        self._native = _kin.SphericalWrist(chain._native)

    def solve(self, target: ArrayLike) -> Solutions:
        """Up to eight branches ignoring joint limits. Check ``fit`` for unreachable poses."""
        return _solutions(self._native.solve(_vector(target, 7, "target")), 6)


class SevenSrs:
    """Analytic IK for a spherical shoulder, revolute elbow and spherical wrist.

    Each row of ``Solutions.angles`` contains seven joint angles in chain order.
    ``feasible_psi`` returns pairs of swivel bounds in radians.
    """

    def __init__(self, chain: Chain) -> None:
        self._native = _kin.SevenSrs(chain._native)

    def psi(self, q: ArrayLike) -> float | None:
        """Signed elbow swivel in ``[−π, π]``, undefined for coincident joint centers.

        The swivel reference transports the base y-axis from +z to the
        shoulder-to-wrist direction u, starting from −z when u_z < −½ − 64ε.
        Recompute the swivel when crossing this chart boundary. When
        large turns make forward kinematics unreliable, the shoulder and
        elbow angles determine the chart directly.
        Arms folding along the hinge use the transported upper arm for
        all elbow angles so their swivel stays continuous through the fold.
        """
        return self._native.psi(_vector(q, 7, "q"))

    def solve(self, target: ArrayLike, psi: float) -> Solutions:
        """Up to eight exact branches ignoring limits, empty when unreachable.

        Elbow bends merge within relative distance 8ε of either reach
        extremum. Outside this band the two bends can still be close.
        """
        roots = self._native.solve(_vector(target, 7, "target"), _scalar(psi, "psi"), False)
        return _solutions(roots, 7)

    def solve_with_limits(self, target: ArrayLike, psi: float) -> Solutions:
        """One exact representative per feasible branch within the chain's joint limits.

        If a joint has less than one full turn available, keep distinct bends
        near extension or folding as the limits may distinguish them.
        When both rounded bends violate the limits, a double root within
        the reach roundoff budget can still satisfy them.
        Locking all three shoulder or wrist joints determines the bend
        from the full reach vector, even at extension.
        """
        roots = self._native.solve(_vector(target, 7, "target"), _scalar(psi, "psi"), True)
        return _solutions(roots, 7)

    def feasible_psi(self, target: ArrayLike) -> _Array:
        """Sorted, disjoint closed intervals ``[lo, hi]`` of shape ``(m, 2)``.

        The swivel is in ``[−π, π]`` and respects the chain's joint limits.
        A wrapping range is split at ±π. An isolated angle has ``lo == hi``.
        """
        intervals = self._native.feasible_psi(_vector(target, 7, "target"))
        return np.asarray(intervals, dtype=np.float64).reshape(-1, 2)


def rotate_onto(k: ArrayLike, p1: ArrayLike, p2: ArrayLike) -> Solutions:
    """SP1 solves ``R(k, θ) p₁ = p₂``, returning a single ``(1, 1)`` angle array."""
    return _solutions(
        _kin.rotate_onto(_vector(k, 3, "k"), _vector(p1, 3, "p1"), _vector(p2, 3, "p2")), 1
    )


def rotate_both_onto(
    k1: ArrayLike, p1: ArrayLike, k2: ArrayLike, p2: ArrayLike
) -> Solutions:
    """SP2 solves ``R(k₁, θ₁) p₁ = R(k₂, θ₂) p₂`` for nonparallel axes.

    Both points must be finite and nonzero. Scaling both by the same
    positive factor preserves the angles and fit.
    """
    roots = _kin.rotate_both_onto(
        _vector(k1, 3, "k1"), _vector(p1, 3, "p1"), _vector(k2, 3, "k2"), _vector(p2, 3, "p2")
    )
    return _solutions(roots, 2)


def rotate_to_distance(k: ArrayLike, p1: ArrayLike, p2: ArrayLike, d: float) -> Solutions:
    """SP3 solves ``‖R(k, θ) p₁ − p₂‖ = d``."""
    roots = _kin.rotate_to_distance(
        _vector(k, 3, "k"), _vector(p1, 3, "p1"), _vector(p2, 3, "p2"), _scalar(d, "d")
    )
    return _solutions(roots, 1)


def rotate_into_plane(h: ArrayLike, k: ArrayLike, p: ArrayLike, d: float) -> Solutions:
    """SP4 solves ``hᵀ R(k, θ) p = d``."""
    roots = _kin.rotate_into_plane(
        _vector(h, 3, "h"), _vector(k, 3, "k"), _vector(p, 3, "p"), _scalar(d, "d")
    )
    return _solutions(roots, 1)


def rotate_three_onto(
    p0: ArrayLike,
    k1: ArrayLike,
    p1: ArrayLike,
    k2: ArrayLike,
    p2: ArrayLike,
    k3: ArrayLike,
    p3: ArrayLike,
) -> Solutions:
    """SP5 solves ``p₀ + R₁ p₁ = R₂ (p₂ + R₃ p₃)`` for up to four angle triples."""
    roots = _kin.rotate_three_onto(
        _vector(p0, 3, "p0"),
        _vector(k1, 3, "k1"),
        _vector(p1, 3, "p1"),
        _vector(k2, 3, "k2"),
        _vector(p2, 3, "p2"),
        _vector(k3, 3, "k3"),
        _vector(p3, 3, "p3"),
    )
    return _solutions(roots, 3)


def rotate_pairs_into_planes(h: ArrayLike, k: ArrayLike, p: ArrayLike, d: ArrayLike) -> Solutions:
    """SP6 solves two sums of two plane projections for a shared pair of angles.

    Rows 0 and 1 of ``(h, k, p)`` contribute to ``d[0]``, rows 2 and 3 to
    ``d[1]``. Each input has shape ``(4, 3)`` except ``d`` of shape ``(2,)``.
    """

    def rows(value: ArrayLike, name: str) -> _Array:
        a = float64_array(value, name, (4, 3))
        if not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite")
        return a

    roots = _kin.rotate_pairs_into_planes(
        rows(h, "h"), rows(k, "k"), rows(p, "p"), _vector(d, 2, "d")
    )
    return _solutions(roots, 2)
