"""Named coordinate frames connected by rigid motions.

An edge stores the pose of a child in its parent. Each pose is one
``[w, x, y, z, tx, ty, tz]`` array in the :mod:`liebe.se3` layout.

>>> from liebe import frames
>>> tree = frames.FrameTree()
>>> world = tree.add_root("world")
>>> camera = tree.add("camera", world, [1, 0, 0, 0, 1, 0, 2])
>>> tree.act(world, camera, [0, 0, 1])
array([1., 0., 3.])
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import se3
from ._array import Floats
from ._liebe import _frames

__all__ = ["FrameTree"]


def _pose(parent_from_child: ArrayLike) -> NDArray[np.float64]:
    """Prepare exactly one pose for the native tree."""
    pose = np.asarray(parent_from_child)
    if pose.shape != (7,):
        raise ValueError(f"expected a pose of shape (7,), got {pose.shape}")
    if np.iscomplexobj(pose):
        raise ValueError("expected a real pose")
    return np.require(pose, dtype=np.float64, requirements=["C", "A"])


class FrameTree:
    """A forest of coordinate frames with double-precision rigid transforms.

    Frame IDs are zero-based indices in insertion order, local to this
    instance. Unknown indices and disconnected queries raise ``ValueError``.
    Inserting or replacing an edge copies a single real pose of shape ``(7,)``,
    normalizing its quaternion. A zero quaternion or nonfinite component
    raises ``ValueError`` and leaves the tree unchanged.
    """

    def __init__(self) -> None:
        """Start with no frames."""
        self._tree = _frames.FrameTree()

    def __len__(self) -> int:
        """Count all frames, including roots."""
        return len(self._tree)

    def add_root(self, name: str) -> int:
        """Start an independent tree and return its root ID."""
        return self._tree.add_root(name)

    def add(self, name: str, parent: int, parent_from_child: ArrayLike) -> int:
        """Add a child and return its ID. The pose maps child points into ``parent``."""
        return self._tree.add(name, parent, _pose(parent_from_child))

    def set(self, child: int, parent_from_child: ArrayLike) -> None:
        """Move a child relative to its parent. A root has no edge and raises ``ValueError``."""
        self._tree.set(child, _pose(parent_from_child))

    def parent(self, frame: int) -> int | None:
        """Return the parent ID, or ``None`` for a root."""
        return self._tree.parent(frame)

    def name(self, frame: int) -> str:
        """Return the name assigned at insertion."""
        return self._tree.name(frame)

    def find(self, name: str) -> int | None:
        """Return the first ID with this name, or ``None`` if there is no match."""
        return self._tree.find(name)

    def transform(self, dst: int, src: int) -> NDArray[np.float64]:
        """Return ``dst_from_src`` as a fresh ``float64`` array of shape ``(7,)``.

        Only edges up to the lowest common ancestor are traversed.
        """
        return self._tree.transform(dst, src)

    def act(self, dst: int, src: int, points: ArrayLike) -> Floats:
        """Map ``(..., 3)`` points in ``src`` to points in ``dst`` via :func:`liebe.se3.act`."""
        return se3.act(self.transform(dst, src), points)
