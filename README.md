# liebe

*Lie + Liebe.* A Rust library for 3D spatial computing that stays exact where rotation
code usually breaks: at 0°, at 180°, at tiny and huge scales, and at the frame boundaries
between your sensors. It puts plane-based projective geometric algebra `R(3,0,1)`, the Lie
groups `SO(3)`, `SE(3)` and `Sim(3)` with closed-form Jacobians, compile-time coordinate
frames, and continuous-time Lie-group splines behind one consistent set of conventions —
`no_std`, allocation-free on the hot paths, and cross-checked against Lean 4 proofs.

Status: pre-alpha (milestone M1). APIs will change.

## Features

| Area | What | Status |
| :--- | :--- | :---: |
| Geometry | Planes, lines, points, meet `^`, join `&`, duality, reflections | ✅ |
| Rigid motion | `Motor`: composition, sandwich on every object, exp/log, Study normalization | ✅ |
| Conformal geometry | `cga::` (feature `cga`): spheres, circles, point pairs, inversion, similarity versors, PGA/`Sim3` bridges | ✅ |
| Rotations | `So3` on unit quaternions: exp/log through π, `J_l`, `J_r` and inverses | ✅ |
| Similarity | `Sim3`: exp/log for `s ∈ [1e-6, 1e6]`, adjoint, ⊞/⊟, `J_l`/`J_r` and inverses | ✅ |
| Rigid groups | `Se3` on top of `Motor`, with Barfoot's `Q` Jacobians and `ad` | ✅ |
| Learning | `Rot6D`, `Rot9D` (own 3×3 Jacobi SVD) with analytic VJPs | ✅ |
| Frames | `Transform<Dst, Src>`, `In<F, X>`, runtime `FrameTree` | ✅ |
| Trajectories | Cumulative cubic B-splines: pose, body velocity/acceleration, control-point Jacobians | ✅ |
| Optimization | Manifold Levenberg–Marquardt, Huber/Cauchy, `S²`, inverse depth | ✅ |
| Fitting & sparse | Spline fitting from async sensors and IMUs, block-sparse LDLᵀ, `faer` backend | ✅ |
| Kinematics | PoE chains and trees, space/body Jacobians, damped IK | ✅ |
| Inverse kinematics | Closed-form Paden–Kahan for UR and spherical-wrist arms; IK as manifold least squares with limits | ✅ |
| Batches | SoA kernels for rotations and motors, optional nightly `portable_simd` | ✅ |
| Python | Batched NumPy kernels, PyTorch autograd (`gradcheck`-verified) | ✅ |
| Proofs | Lean 4 checks of the algebra, group laws, spline and VJP formulas, replayed by Rust through a golden-fixture oracle | ✅ |

## A taste

```rust
use liebe::frames::{In, Transform, frames};
use liebe::spline::{Knots, So3Spline};
use liebe::{LieGroup, Plane, So3, Vec3};

frames!(World, Camera);

// Two planes meet in a line; the line meets a third plane in a point.
let (x1, y2, z0) = (Plane::new(1.0, 0.0, 0.0, -1.0), Plane::new(0.0, 1.0, 0.0, -2.0), Plane::new(0.0, 0.0, 1.0, 0.0));
let corner = z0 ^ (x1 ^ y2); // (1, 2, 0)

// Transforms only compose when their frames chain; the wrong order does not compile.
let world_from_camera: Transform<World, Camera, So3<f64>> = Transform::new(So3::exp(Vec3::new(0.0, 0.0, 1.0)));
let p_camera = In::<Camera, _>::new(Vec3::new(1.0, 0.0, 0.0));
let p_world: In<World, Vec3<f64>> = world_from_camera * p_camera;

// A C² trajectory with analytic body velocity, exactly on the group.
let spin = (0..8).map(|k| So3::exp(Vec3::new(0.0, 0.0, 0.2 * k as f64))).collect();
let velocity = So3Spline::new(Knots::new(0.0, 0.1, 8), spin).sample(0.25).velocity; // [0, 0, 2]
```

More in [`crates/liebe/examples`](crates/liebe/examples):

```bash
cargo run -p liebe --example rotations      # exp/log through 180°, Jacobians, Rot6D/Rot9D
cargo run -p liebe --example pga_geometry   # meet, join, reflections, motors on every object
cargo run -p liebe --example frames         # a typed camera rig and a runtime frame tree
cargo run -p liebe --example spline         # an SO(3) spline sampled by 10/30/60 Hz sensors
cargo run -p liebe --example similarity     # Sim(3) alignment of a wrongly scaled trajectory
```

## Crates

A crate boundary marks a change of environment or of dependencies; everything else is a
module.

| Crate | Needs | Contents |
| :--- | :--- | :--- |
| [`liebe-core`](crates/liebe-core) | `no_std`, no allocator, no dependencies | `Scalar`, `Vector`/`Matrix`, PGA, `So3`/`Se3`/`Sim3`, `series`, `rot`, `frames` (`FrameTree` with `alloc`), `batch` (`alloc`, `simd`), `cga` (`cga`) |
| [`liebe`](crates/liebe) | `no_std` + `alloc` | everything in `liebe-core` at the root, plus `spline` and `kinematics` (incl. `analytic`) |
| [`liebe-solve`](crates/liebe-solve) | `std`, optional `faer` | `Manifold`, `Problem`, `Factor`, `Loss`, `LevenbergMarquardt`, sparse solvers, `fit`, `ik` |
| [`bindings/liebe-py`](bindings/liebe-py) | Python ≥ 3.10 | PyO3 extension and the `liebe` Python package |
| [`proofs`](proofs) | Lean 4 | formula checks and the golden-fixture oracle |

Features: `liebe-core` has `std` (default, implies `alloc`), `alloc`, `libm`, `simd` and `cga`
(default); `liebe` forwards `std`, `libm`, `simd` and `cga`; `liebe-solve` has `faer`. A `no_std` build needs
`libm`.

## Correctness and speed

- **One place for every branch.** Removable singularities (`sin θ/θ`, `(θ − sin θ)/θ³`,
  `γ(θ)`, the `Sim(3)` `W(σ, θ)` coefficients) live in `liebe_core::series`, with switch
  points chosen from measured cancellation error, not guessed.
- **Property tests at the hard angles.** proptest drives every group through θ ∈ {0, 1e-12,
  around each series switch, π − 1e-12, π}, scales from 1e-6 to 1e6, and checks exp/log
  roundtrips, `J_l J_l⁻¹ = I`, adjoint identities, and every Jacobian and VJP against
  central differences. PGA products are checked against an independent 16-component
  reference algebra.
- **Lean 4 proofs.** [`proofs/`](proofs) machine-checks the PGA product table, duality,
  reflection signs, Study normalization, the `Sim(3)` group laws and adjoint, the spline
  basis and derivative recursions, and the `Rot9D` backward pass. It found and fixed real
  errors in the original design (see [`docs/decisions.md`](docs/decisions.md)).
- **Zero-cost abstractions.** Fixed-size arrays, `#[repr(transparent)]` newtypes, no
  allocation in evaluation; frames compile away entirely.

## Build and test

Nightly Rust (pinned by `rust-toolchain.toml`):

```bash
cargo test --workspace --all-features
cargo build -p liebe --no-default-features --features libm        # no_std
cd proofs && lake build                                            # Lean proofs
```

Python (≥ 3.10), see [`bindings/liebe-py/README.md`](bindings/liebe-py/README.md):

```bash
VIRTUAL_ENV=$PWD/bindings/liebe-py/.venv \
  bindings/liebe-py/.venv/bin/maturin develop --release -m bindings/liebe-py/Cargo.toml
bindings/liebe-py/.venv/bin/python -m pytest bindings/liebe-py/tests
```

## Documentation

- [`docs/guide.md`](docs/guide.md): the conventions explained, with pictures.
- [`docs/decisions.md`](docs/decisions.md): the source of truth for storage, conventions,
  thresholds, code style and commit format.
- [`docs/roadmap.md`](docs/roadmap.md): what is done and what comes next.
- [`docs/design.md`](docs/design.md) and [`docs/design-audit.md`](docs/design-audit.md):
  the technical design and the audit that revised it.

## License

MIT — see [`LICENSE`](LICENSE).
