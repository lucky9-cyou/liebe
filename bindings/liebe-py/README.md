# liebe (Python)

NumPy kernels for rotations, rigid motions, similarities, projective geometry and
continuous rotation representations. A frame tree connects named coordinate
systems. Cubic splines describe continuous trajectories with analytic
derivatives. Kinematic chains and trees support forward and inverse
kinematics. Fit a trajectory to pose and inertial measurements or solve for
joint coordinates with weighted targets and hard constraints. PyTorch wrappers
provide first-order gradients.

## Move points

NumPy uses `*` for elementwise multiplication. In `so3`, `se3` and `sim3`,
`compose(a, b)` applies `b` first, then `a`. Use `act(g, p)` to transform `p` by `g`.

```python
import numpy as np
from liebe import pga, rot, se3, sim3, so3

q = so3.exp([[0, 0, 0], [0, 0, np.pi / 2]])
t = [1, 2, 3]
points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
poses = se3.new(q, t)
moved = se3.act(poses[:, None], points)
assert moved.shape == (2, 3, 3)
# Allow for quaternion normalization and products on these unit-scale vectors.
tol = 32 * np.finfo(float).eps
assert np.allclose(moved[1, 0], [1, 3, 3], atol=tol, rtol=0)

motors = pga.motor_new(q, t)
homogeneous = pga.act_point(motors[:, None], pga.point(points))
np.testing.assert_array_equal(pga.xyz(homogeneous), moved)
similarities = sim3.new(q, t, 2)
assert np.allclose(sim3.act(similarities[:, None], points), 2 * moved - t, atol=tol, rtol=0)
np.testing.assert_array_equal(sim3.to_matrix(similarities)[:, :3, :3], 2 * so3.to_matrix(q))
features = rot.rot6d_from_matrix(so3.to_matrix(q))
assert np.allclose(rot.rot6d_to_matrix(features), so3.to_matrix(q), atol=tol, rtol=0)
```

Use `pga.act_plane` for planes and `pga.act_line` for Plücker lines.
`pga.quaternion(m)` reads the Hamilton coefficients `[s, −e23, −e31, −e12]`
with the original sign and scale. Use `pga.normalize` for the Study projection.

```python
import numpy as np
from liebe import pga

m = pga.exp(xi=[0, 2, 0, 0, 0, 0])
np.testing.assert_array_equal(pga.quaternion(m), [1, 0, 0, 0])
axis = pga.line(through=[0, 0, 0], direction=[1, 0, 0])
np.testing.assert_array_equal(pga.act_line(m=m, plucker=axis), [1, 0, 0, 0, 0, -2])
```

## Query a frame tree

The rig is two metres above the world origin. A camera sits one metre along
the rig’s x-axis. Turning the rig through 90° moves the camera onto world y.

```python
import numpy as np
from liebe import frames, se3, so3

tree = frames.FrameTree()
world = tree.add_root("world")
rig = tree.add("rig", world, se3.new([1, 0, 0, 0], [0, 0, 2]))
camera = tree.add("camera", rig, se3.new([1, 0, 0, 0], [1, 0, 0]))
assert tree.find("camera") == camera
assert tree.parent(camera) == rig
assert tree.name(world) == "world"
world_from_camera = tree.transform(world, camera)
np.testing.assert_array_equal(se3.translation(world_from_camera), [1, 0, 2])
tree.set(rig, se3.new(so3.exp([0, 0, np.pi / 2]), [0, 0, 2]))
# The quarter turn and its action introduce a few rounding errors.
tol = 4 * np.finfo(float).eps
assert np.allclose(tree.act(world, camera, [0, 0, 0]), [0, 1, 2], atol=tol, rtol=0)
```

`transform(dst, src)` returns a fresh pose mapping source coordinates into the
destination. `act(dst, src, points)` applies it to `(..., 3)` points. The tree
stores and returns individual `float64` poses of shape `(7,)` in `se3` order.
Each insertion or update checks the shape and normalizes the quaternion.

IDs start at zero in insertion order and are local to one `FrameTree`.
`find` returns the first matching ID or `None`. A root has no parent.
Unknown IDs, queries between separate roots and updates to a root raise
`ValueError`. A disconnected query reports the destination ID first and the
source ID second.

## Sample a trajectory

A sample is a named tuple. Its fields cannot be reassigned, but the NumPy
arrays inside it are writable. Copy an array before editing it if you need
the pose and derivatives to keep describing the same sample.

Four controls one metre apart at half-second intervals give a single cubic
segment. Its position starts at one metre and its speed is 2 m/s.

```python
import numpy as np
from liebe import se3, spline

points = se3.new([1, 0, 0, 0], np.arange(4)[:, None] * [1, 0, 0])
path = spline.Se3Spline(points, start=1.0, step=0.5)
motion = path.sample([path.start, 1.25, path.end])
# Four cubic basis terms, with time derivatives scaled by 1 / step and 1 / step².
tol = 32 * np.finfo(float).eps
assert np.allclose(se3.translation(motion.pose)[:, 0], [1, 1.5, 2], atol=tol, rtol=0)
assert np.allclose(motion.velocity, [2, 0, 0, 0, 0, 0], atol=tol, rtol=0)
assert np.allclose(motion.acceleration, 0, atol=tol, rtol=0)

pose = path.linearize(1.25)
assert pose.first == 0 and pose.pose_jacobians.shape == (4, 6, 6)
imu = spline.SplitSe3Spline(points, start=1.0, step=0.5)
force = imu.sample(1.25).specific_force([0, 0, -9.81])
assert np.allclose(force, [0, 0, 9.81], atol=tol, rtol=0)
```

All four constructors take `points` and keyword arguments `start=0.0` and
`step=1.0`. Use at least four controls and keep adjacent rotations less than
a half turn apart. Rust caches the relative logarithms at construction.
The controls fix the precision for the trajectory, including its time axis.
Use `float32` controls for single precision. All other real inputs use `float64`.

| Class | Controls | Derivatives in `sample(t)` |
| --- | --- | --- |
| `So3Spline` | `(n, 4)` quaternions | Body angular velocity and acceleration |
| `Se3Spline` | `(n, 7)` rigid poses | Body twist `[v, ω]` and its time derivative |
| `Sim3Spline` | `(n, 8)` similarities | Body velocity `[v, ω, σ]` and its time derivative |
| `SplitSe3Spline` | `(n, 7)` rigid poses | Body angular velocity and acceleration, world linear velocity and acceleration |

`evaluate(t)` returns the pose. Every result has the shape of the query times
followed by the field's dimensions. The `n - 3` segments span the closed
interval `[start, start + (n - 3) * step]`. Nonfinite times or any time outside
this interval raise `ValueError` for the whole batch. Knot times must be finite
and strictly increasing. The step must be positive and `2 / step²`, the largest
absolute acceleration weight, must be finite in the control precision.
At a rounded interior knot, `linearize(t).first` names the segment to its
right. Querying `path.end` always evaluates the end of the last segment.

For the three cumulative splines, `linearize(t)` returns pose Jacobians and
`linearize_motion(t)` returns velocity and acceleration Jacobians. Each has
shape `(..., 4, D, D)`, with tangent dimension `D` equal to 3, 6 or 7.
Block `k` differentiates with respect to `T[first + k] exp(δ)`. The pose
increment is also on the right. For the split spline, `linearize(t)` includes
`rotation_jacobians`, `angular.velocity_jacobians` and
`angular.acceleration_jacobians`. Each of `weights.position`, `weights.velocity`
and `weights.acceleration` contains four coefficients. Multiplying a coefficient
by `I₃` gives the corresponding world position Jacobian.

## Move a robot arm

`liebe.kinematics` uses `float64` and measures angles in radians. Supply each
axis, point and zero-configuration pose in the **space frame**. This planar
arm has two one-metre links. Its tip is at `[2, 0, 0]` when both angles are zero.

```python
import numpy as np
from liebe.kinematics import Chain, IkOptions, Screw

z = [0, 0, 1]
arm = Chain(
    [Screw.revolute(z, [0, 0, 0]), Screw.revolute(z, [1, 0, 0])],
    [1, 0, 0, 0, 2, 0, 0],
).with_limits([-2, -2], [2, 2])
direction, point = arm.screws()[1].revolute_axis()
np.testing.assert_array_equal(direction, z)
np.testing.assert_array_equal(point, [1, 0, 0])
poses = arm.forward([[0, 0], [0.3, 0.9]])
report = arm.solve_ik(poses[1], [0.1, 0.5])
assert report.converged()
np.testing.assert_allclose(report.q, [0.3, 0.9], atol=IkOptions().step_tolerance, rtol=0)

tree = arm.to_tree()
tip = arm.end_effector()
state = tree.kinematics(tip, report.q)
assert state.path == (0, 1)
assert state.body_jacobian.shape == (6, 2)
np.testing.assert_allclose(state.pose, poses[1], atol=IkOptions().translation_tolerance, rtol=0)
```

A `Tree` can branch. Call `tree.add(parent, screw, home)` with `None` for a root.
The returned zero-based joint index also selects its link. For `n` joints,
`forward(q)` accepts `(..., n)` and returns `(..., 7)` on a chain or
`(..., n, 7)` on a tree. Jacobians take one configuration. Their columns
are twists `[v, ω]` in the space frame (`Ṫ T⁻¹`) or body frame (`T⁻¹ Ṫ`).
A tree reports only the columns along `state.path`.

`Chain.solve_ik` uses damped least squares for 1–40 joints. It projects a
copy of the starting coordinates into the limits and reports the final
configuration even if convergence fails. Forward kinematics and Jacobians
accept arbitrary joint counts.

### Analytic inverse kinematics

`ThreeParallel` and `SphericalWrist` solve six-revolute-joint arms ignoring
limits. Check `solutions.fit` for `Fit.EXACT` or `Fit.LEAST_SQUARES` before
using `solutions.angles`. Each row holds one branch. The six geometric
subproblems, `rotate_onto` through `rotate_pairs_into_planes`, use the same
layout, including one column for a single angle.

For a seven-axis arm with spherical shoulder and wrist, specify the elbow
swivel `psi`. Each solution has seven joint angles in chain order.
`solve_with_limits` and `feasible_psi` use the chain's limits. The latter
returns a sorted `(m, 2)` array of disjoint closed intervals `[lo, hi]` in
radians. An isolated swivel has equal endpoints. An unreachable pose gives
angles of shape `(0, 7)` and intervals of shape `(0, 2)`.

```python
import numpy as np
from liebe.kinematics import Chain, Screw, SevenSrs

y, z = np.eye(3)[1:]
joints = [
    Screw.revolute(k, h * z)
    for k, h in zip([z, y, z, y, z, y, z], [0, 0, 0, 0.4, 0.8, 0.8, 0.8])
]
q = np.array([0.2, -0.6, 0.1, 1.0, -0.5, 0.4, 0.2])
arm = Chain(joints, [1, 0, 0, 0, 0, 0, 0.9]).with_limits(q - 0.1, q + 0.1)
target = arm.forward(q)
solver = SevenSrs(arm)
psi = solver.psi(q)
assert psi is not None
assert any(lo <= psi <= hi for lo, hi in solver.feasible_psi(target))
solutions = solver.solve_with_limits(target, psi)
# Seven rotations in each direction, away from a singular posture.
np.testing.assert_allclose(solutions.angles, q[None], atol=512 * np.finfo(float).eps, rtol=0)
```

## Fit a trajectory to asynchronous observations

`fit.SplineFitter(group, point_count, start=0.0, step=1.0)` fits a cumulative
spline on `"so3"`, `"se3"` or `"sim3"`. With `n ≥ 4` control points the time
domain is `[start, start + (n − 3) * step]`. This example anchors one
orientation and fits constant angular velocity from gyroscope samples.

```python
import numpy as np
from liebe import fit, so3

spin = fit.SplineFitter("so3", point_count=5, step=0.5)
spin.add_pose(0.0, [1, 0, 0, 0])
t = np.linspace(0, 1, 21)
spin.add_velocity(t, np.eye(3), np.tile([0, 0, 0.4], (t.size, 1)))
result = spin.solve()
assert result.summary.converged()
centers = (np.arange(5) - 1) * result.step
# Default double-precision LM step tolerance.
assert np.allclose(so3.log(result.points)[:, 2], 0.4 * centers, atol=1e-10, rtol=0)
```

`add_velocity(times, h, z)` uses the residual `H ξ_body − z`. For `d`
tangent components, `H` has shape `(r, d)` with `1 ≤ r ≤ d`. Include any
whitening in both `H` and `z`. For example, an SE(3) gyroscope observes the
last three components of a twist with `H = [0 I] / σ` and `z = ω / σ`.

`fit.SplitSe3Fitter` fits attitude and world position separately. To fit
positions alone, set the last three diagonal weights to zero. The fitter
uses the supplied quaternions for initialization. Positions alone leave
attitude unobserved.

```python
import numpy as np
from liebe import fit, se3, spline

times = np.linspace(0, 1, 17)
positions = times[:, None] * [1, -0.5, 0.25]
poses = se3.new([1, 0, 0, 0], positions)
path = fit.SplitSe3Fitter(point_count=5, step=0.5)
path.add_pose(times, poses, sqrt_information=np.diag([1, 1, 1, 0, 0, 0]))
result = path.solve()
assert result.summary.converged()
curve = spline.SplitSe3Spline(result.points, step=result.step)
# Check the midpoint to the default LM step tolerance.
assert np.allclose(curve.evaluate(0.5)[4:], [0.5, -0.25, 0.125], atol=1e-10, rtol=0)
```

A level IMU moves at 1 m/s and turns about world z. It measures body angular
velocity and specific force `Rᵀ(p̈ − g)`, with gravity `g` in world axes.

```python
import numpy as np
from liebe import fit, se3, so3, spline

path = fit.SplitSe3Fitter(point_count=5, step=0.5)
attitudes = so3.exp([[0, 0, 0], [0, 0, 0.4]])
anchors = se3.new(attitudes, [[0, 0, 0], [1, 0, 0]])
path.add_pose([0, 1], anchors, np.eye(6) * 10, loss=("huber", 2.0))
path.add_gyroscope(np.linspace(0, 1, 21), np.tile([0, 0, 0.4], (21, 1)))
g = np.array([0, 0, -9.81])
path.add_accelerometer(np.linspace(0, 1, 11), np.tile(-g, (11, 1)), gravity=g)
path.add_smoothness(weight=1e-5, samples=4)
result = path.solve(fit.LmOptions(max_iterations=50))
assert result.summary.converged()
# Default double-precision LM step tolerance.
assert np.allclose(result.points[:, 4], [-0.5, 0, 0.5, 1, 1.5], atol=1e-10, rtol=0)
trajectory = spline.SplitSe3Spline(result.points, start=result.start, step=result.step)
assert np.allclose(trajectory.sample(0.5).linear_velocity, [1, 0, 0], atol=1e-10, rtol=0)
```

The LM report gives initial and final cost, iteration and accepted step counts,
and the precise termination reason. Absolute poses help anchor the trajectory.
Velocity and inertial measurements alone can leave motion unobservable.

Each stream accepts one time and reading or `(m,)` times with `(m, width)`
readings. For poses and IMU streams, `sqrt_information` multiplies each residual
before applying `"squared"`, `("huber", k)` or `("cauchy", k)` loss. Supply a
square matrix of the residual dimension or a stack of `m` matrices. Streams
are copied when added. Fitting uses `float32` only when all supplied observation
arrays, including times and weights, are `float32`. Invalid shapes, nonfinite
observations or timestamps outside the knot domain raise `ValueError`. Both
fitters check the same knot conditions as the splines in the fitting precision.

For both fitting and IK, the loss scale must be positive and finite at the
working precision. The solver evaluates the robust cost and its derivative
even when squaring the scale would overflow or round to zero. The squared
norm of each weighted residual must itself fit in the working precision.

## Solve for two links with a fixed separation

Slider A aims for x = 1 and slider B for x = 0. A rigid bar requires B
to stay 0.75 m ahead of A. First try a weighted spacing goal, then enforce
the bar length as a hard constraint. Both problems use the same joint limits.

```python
import numpy as np
from liebe import ik
from liebe.kinematics import Screw, Tree

tree = Tree()
home = [1, 0, 0, 0, 0, 0, 0]
slide = Screw.prismatic([1, 0, 0])
a = tree.add(None, slide, home)
b = tree.add(None, slide, home)
tree.set_limits(a, 0, 1)
tree.set_limits(b, 0, 1)

problem = ik.IkProblem(tree).position(a, [1, 0, 0]).position(b, [0, 0, 0])
spacing = ik.Goal.relative(a, b, [1, 0, 0, 0, 0.75, 0, 0])
soft = problem.goal(spacing.weight(3)).prior([0.5, 0.5], 0.1)
best = soft.solve_multistart([[0, 1], [1, 0]])
assert best.summary.converged()
assert best.residuals[2].translation > 0.09

rigid = problem.constraint(spacing).solve_constrained([0.25, 0.75])
assert rigid.summary.converged()
assert rigid.summary.violation <= ik.AlmOptions().constraint_tolerance
# Compare with the constrained minimizer to the inner LM step tolerance.
np.testing.assert_allclose(rigid.q, [0.125, 0.875], atol=1e-10, rtol=0)
```

`IkProblem` snapshots a `Chain` or `Tree`. Each builder call returns a new
problem. `limit(joint, lower, upper)` overrides one interval, with equal ends
fixing a joint. Coordinates use `float64`. Use `solve(q0)` for one `(n,)`
start or `solve_multistart(starts)` for a nonempty `(k, n)` array. The wheel
tries rows in sequence, preferring the earliest among equal minimum costs.
`AnalyticSeeds.starts` and `General6R.solve` supply starts for six-axis arms.

`Goal` covers poses, positions, orientations, relative transforms, axis
alignment, look-at targets and local points on PGA lines or planes.
`Goal.look_at(link, axis, target)` aims a local axis at a world point.
`Goal.on_line(link, local_point, plucker)` and
`Goal.on_plane(link, local_point, plane)` constrain a point expressed in
link coordinates. Supply the line or plane in world coordinates.
`Goal.separation` penalizes insufficient clearance between spheres or
capsules. Use `None` for the world anchor. A soft goal accepts
`.weights(translation, rotation)` and `.loss(("huber", scale))` or
`.loss(("cauchy", scale))`. Weights multiply residuals before the loss.
Hard goals require positive weights and squared loss. `AlmOptions.initial_penalty`
sets the minimum penalty. The solver raises it by the ratio of the squared
objective and equality Jacobian norms on free coordinates when this ratio
exceeds one. The minimum applies when the equality Jacobian is zero or the
scaled penalty would overflow. If the violation exceeds `reduction_ratio`
times its previous value, the penalty grows by `penalty_growth` (default 10).
The growth factor must be finite and greater than one. Feasibility
is measured in the weighted goal units.

`solution.residuals` lists unweighted results in goal insertion order.
Each `GoalResidual` has three read-only attributes. `translation` gives a
length and `rotation` an angle in radians. Separation goals report only
`distance`, which is negative for overlapping shapes. Unconstrained
components are `None`. `solution.worst_residual()` returns the largest
translation and rotation residuals separately. Check clearance in
`solution.residuals` as well. Goals can conflict even when
`solution.summary.converged()` is true.

## Differentiate a rotation loss

```python
import torch
import liebe.torch as lt

target = lt.so3_exp_matrix(torch.tensor([0.1, -0.2, 0.3]))
a = torch.tensor([1., 0., 0., 0., 1., 0.], requires_grad=True)
residual = lt.so3_log_matrix(target.mT @ lt.rot6d_to_matrix(a))
residual.square().sum().backward()
assert torch.isfinite(a.grad).all()
```

`lt.so3_exp_matrix` and `lt.so3_log_matrix` use 3 × 3 matrices.
`lt.se3_exp` and `lt.se3_log` use 4 × 4 matrices. Supply real floating-point
tensors with a NumPy-compatible dtype, such as `torch.float32` or `torch.float64`.
Kernels run on the CPU and copy results back to the input device and dtype.

## Layouts

| Object | Trailing shape | Layout |
| :--- | :--- | :--- |
| Rotation | `[..., 4]` | quaternion `[w, x, y, z]`, normalized on input |
| Rotation vector | `[..., 3]` | `ω = θ·axis` |
| Rigid motion | `[..., 7]` | `[w, x, y, z, tx, ty, tz]`, `p ↦ Rp + t` (`sim3` without the scale) |
| Homogeneous matrix | `[..., 4, 4]` | `se3.to_matrix` gives `[[R, t], [0, 1]]` and `sim3.to_matrix` gives `[[sR, t], [0, 1]]`, row-major |
| Similarity | `[..., 8]` | `[w, x, y, z, tx, ty, tz, s]`, `p ↦ sRp + t`, `s > 0` |
| `sim3` tangent | `[..., 7]` | `[v; ω; σ]`, `σ = ln s` |
| Matrix | `[..., 3, 3]` | row-major |
| 6D rotation | `[..., 6]` | first two **columns** `[a₁; a₂]` of `R` |
| PGA plane | `[..., 4]` | `[d, a, b, c]` for `ax + by + cz + d = 0` |
| PGA point | `[..., 4]` | homogeneous `[x, y, z, w]`, `w = 0` for directions |
| PGA line | `[..., 6]` | `[d; m]`: direction `[e23, e31, e12]`, moment `[e01, e02, e03]`, `d · m = 0` |
| PGA motor | `[..., 8]` | `[s, e23, e31, e12, e0123, e01, e02, e03]`, used as given (see `pga.normalize`) |
| Twist | `[..., 6]` | `[v; ω]`; `se3.exp` and `pga.exp` give the motion of `exp([ξ]^)` |
| `se3` Jacobian, adjoint | `[..., 6, 6]` | row-major on `[v; ω]`, right perturbation |

`se3.new` and `sim3.new` pack the supplied components. Kernels normalize finite
nonzero quaternions when computing rotations, even at `np.finfo(dtype).max` or
`np.finfo(dtype).smallest_subnormal`. A zero or nonfinite quaternion in any
row raises `ValueError` for the batch. Native SE(3) and Sim(3) operations
require finite translations. Invalid trailing shapes and nonpositive
or nonfinite similarity scales also raise `ValueError`.

For real-valued parameters, use NumPy arrays, sequences or scalars with an
integer or real floating-point dtype. Other dtypes, including complex and
`object`, raise `ValueError` before conversion can discard an imaginary part.

Use `so3.normalize(q)` or `sim3.normalize(g)` to get a copy with unit
quaternions. Both preserve quaternion signs. For example,
`sim3.normalize([0, -2, 0, 0, 1, 2, 3, 4])` returns
`[0, -1, 0, 0, 1, 2, 3, 4]`, keeping the translation and scale.

Geometry kernels broadcast leading dimensions and compute in `float32` when every input
is `float32`, otherwise in `float64`. The wrappers copy strided or unaligned arrays
as needed. Native kernels release the GIL and split batches of 4096 elements or more
across threads. SO(3) exp, log, composition, inverse, rotation of vectors and SE(3)
point transforms use [the Rust batch kernels](../../crates/liebe-core/src/batch).
`se3.act(g, p)` returns the first three coordinates of
`pga.act_point(se3.to_motor(g), pga.point(p))`. The scalar `Se3 * Vec3` formula
can round differently.

## Develop

From the repository root, with the toolchain environment loaded:

```bash
python3 -m venv bindings/liebe-py/.venv            # Python ≥ 3.10 with ensurepip
bindings/liebe-py/.venv/bin/pip install maturin numpy pytest scipy
bindings/liebe-py/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=$PWD/bindings/liebe-py/.venv \
  bindings/liebe-py/.venv/bin/maturin develop --release -m bindings/liebe-py/Cargo.toml
LIEBE_REQUIRE_TORCH=1 bindings/liebe-py/.venv/bin/python -m pytest bindings/liebe-py/tests
```

`maturin build --release -m bindings/liebe-py/Cargo.toml` produces an `abi3` wheel
that supports CPython 3.10 and later on the same platform.
