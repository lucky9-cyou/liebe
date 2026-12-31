# liebe (Python)

NumPy kernels for rotations, rigid motions, similarities, projective geometry and
continuous rotation representations. PyTorch wrappers provide first-order gradients.

## Move points

```python
import numpy as np
from liebe import pga, rot, se3, sim3, so3

q = so3.exp([[0, 0, 0], [0, 0, np.pi / 2]])
t = [1, 2, 3]
points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
poses = se3.new(q, t)
moved = se3.act(poses[:, None], points)
assert moved.shape == (2, 3, 3)
assert np.allclose(moved[1, 0], [1, 3, 3])

motors = pga.motor_new(q, t)
homogeneous = pga.act_point(motors[:, None], pga.point(points))
assert np.allclose(pga.xyz(homogeneous), moved)
similarities = sim3.new(q, t, 2)
assert np.allclose(sim3.act(similarities[:, None], points), 2 * moved - t)
assert np.allclose(sim3.to_matrix(similarities)[:, :3, :3], 2 * so3.to_matrix(q))
features = rot.rot6d_from_matrix(so3.to_matrix(q))
assert np.allclose(rot.rot6d_to_matrix(features), so3.to_matrix(q))
```

Use `pga.act_plane` and `pga.act_line` for planes and Plücker lines. PGA motors retain
their input scale. Use `pga.normalize` for the Study projection.

## Differentiate a rotation loss

```python
import torch
import liebe.torch as lt

target = lt.so3_exp_matrix(torch.tensor([0.1, -0.2, 0.3]))
a = torch.tensor([1., 0., 0., 0., 1., 0.], requires_grad=True)
error = lt.so3_log_matrix(lt.rot6d_to_matrix(a).mT @ target)
error.square().sum().backward()
assert torch.isfinite(a.grad).all()
```

`lt.so3_exp_matrix` and `lt.so3_log_matrix` use 3 × 3 matrices.
`lt.se3_exp` and `lt.se3_log` use 4 × 4 matrices. Kernels run on the CPU and copy
results back to the input device.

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

NumPy kernels broadcast leading dimensions and compute in `float32` when every input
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
