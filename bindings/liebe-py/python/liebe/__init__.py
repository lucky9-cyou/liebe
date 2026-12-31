"""liebe: singularity-free 3D spatial computing.

Geometry, trajectories and robot kinematics backed by Rust.

- :mod:`liebe.so3`: rotations as unit quaternions ``[w, x, y, z]``.
- :mod:`liebe.se3`: rigid motions ``[w, x, y, z, tx, ty, tz]``.
- :mod:`liebe.sim3`: similarities ``[w, x, y, z, tx, ty, tz, s]``.
- :mod:`liebe.rot`: 6D and 9D rotation representations with VJPs.
- :mod:`liebe.pga`: planes, points, lines and motors in ``R(3,0,1)``.
- :mod:`liebe.frames`: rigid transforms between named coordinate frames.
- :mod:`liebe.spline`: continuous trajectories with analytic control-point Jacobians.
- :mod:`liebe.kinematics`: serial chains, trees and inverse kinematics.
- :mod:`liebe.fit`: spline fitting to poses, velocities and IMU readings.
- :mod:`liebe.ik`: weighted and constrained inverse kinematics.
- :mod:`liebe.torch`: autograd functions (imported on demand, needs PyTorch).

>>> import numpy as np, liebe
>>> q = liebe.so3.exp([0.0, 0.0, np.pi / 2])
>>> np.round(liebe.so3.act(q, [1.0, 0.0, 0.0]), 12) + 0.0
array([0., 1., 0.])
"""

from . import fit, frames, ik, kinematics, pga, rot, se3, sim3, so3, spline

__all__ = ["fit", "frames", "ik", "kinematics", "pga", "rot", "se3", "sim3", "so3", "spline"]
