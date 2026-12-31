# liebe (Python)

Batched, multithreaded NumPy kernels for `SO(3)`, `Sim(3)`, projective geometric algebra
and continuous rotation representations, backed by the Rust crate `liebe-core`, plus PyTorch autograd functions.

```python
import numpy as np
import liebe

q = liebe.so3.exp(np.random.randn(1024, 3))     # [1024, 4] quaternions [w, x, y, z]
r = liebe.so3.to_matrix(q)                       # [1024, 3, 3]
p = liebe.so3.act(q[:, None], np.zeros((8, 3)))  # batch dims broadcast: [1024, 8, 3]

import torch
import liebe.torch as lt

a = torch.randn(32, 6, requires_grad=True)       # network output
loss = lt.so3_log(lt.rot6d_to_matrix(a).mT @ target).square().sum()
loss.backward()                                  # gradients from the Rust VJPs
```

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

Inputs of any float dtype are accepted: `float32` stays `float32`, everything else
computes in `float64`. Non-contiguous inputs are copied once. Kernels release the GIL
and split batches of 4096 elements or more across threads.

## Develop

From the repository root, with the toolchain environment loaded:

```bash
python3 -m venv bindings/liebe-py/.venv            # Python ≥ 3.10 with ensurepip
bindings/liebe-py/.venv/bin/pip install maturin numpy pytest scipy
bindings/liebe-py/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=$PWD/bindings/liebe-py/.venv \
  bindings/liebe-py/.venv/bin/maturin develop --release -m bindings/liebe-py/Cargo.toml
bindings/liebe-py/.venv/bin/python -m pytest bindings/liebe-py/tests
```

`maturin build --release -m bindings/liebe-py/Cargo.toml` produces one `abi3` wheel
for every CPython ≥ 3.10.
