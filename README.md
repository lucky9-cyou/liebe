# liebe

**3D geometry and robotics in Rust.** Carry a coordinate frame from a [plane intersection](crates/liebe/examples/pga_geometry.rs) through a [trajectory](crates/liebe/src/spline) to a [robot controller](crates/liebe/src/kinematics/differential), with Lie group formulas checked in [Lean 4](proofs).

[![CI](https://github.com/lucky9-cyou/liebe/actions/workflows/ci.yml/badge.svg)](https://github.com/lucky9-cyou/liebe/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-117864)](LICENSE)
[![Rust nightly 2026-12-30](https://img.shields.io/badge/Rust-nightly--2026--12--30-9c4221)](rust-toolchain.toml)
[![no_std core](https://img.shields.io/badge/no__std-core-244d77)](crates/liebe-core)

[Guide](docs/guide.md) · [Examples](crates/liebe/examples) · [Benchmarks](docs/benchmarks.md) · [Python](bindings/liebe-py) · [Changes since v0.1.0](CHANGELOG.md#unreleased)

## Move a tool to a plane

With [rustup](https://rustup.rs/) installed, the checkout selects the pinned nightly. Start with the [camera example](crates/liebe/examples/frames.rs).

```bash
git clone git@github.com:lucky9-cyou/liebe.git
cd liebe
cargo run -p liebe --example frames
```

A vertical slide carries a tool. Four control poses define a cubic trajectory.
At **0.5 s**, inverse kinematics should put the tool tip on the plane **z = 0.3 m**.

```rust
use liebe::{Plane, Point, Se3, Vec3, Vector, assert_close};
use liebe::frames::{In, frames};
use liebe::kinematics::{Chain, IkOptions, Screw};
use liebe::spline::{CubicSpline, Knots};

frames!(Base, Tool);
let lift = Chain::new([Screw::prismatic(Vec3::unit(2))], Se3::<f64>::IDENTITY)
    .in_frames::<Base, Tool>();

let poses = [0.0, 0.2, 0.4, 0.6].into_iter()
    .map(|z| lift.forward(&Vector([z]))).collect();
let path = CubicSpline::new(Knots::new(0.0, 1.0, 4), poses);
let mut q = Vector([0.0]);
let options = IkOptions::default();
let report = lift.solve_ik(&path.evaluate(0.5), &mut q, &options);
assert!(report.converged());

let tip = In::<Tool, _>::new(Point::new(0.0, 0.0, 0.0));
let base_tip = lift.forward(&q) * tip;
let plane = Plane::new(0.0, 0.0, 1.0, -0.3);
// The plane has a unit normal, so the incidence is a signed distance in metres.
assert_close!(plane ^ base_tip.into_inner(), 0.0, options.translation_tolerance);
```

The last line uses the [PGA incidence product](docs/guide.md#build-flat-geometry-from-planes). Run this page as a test with `cargo test -p liebe --doc readme`.

## What the checks cover

- **Rotations.** [SO(3) tests](crates/liebe-core/tests/so3.rs) verify exact identity at zero and quaternion round-trip error below `1e-12` at π, π − 10⁻¹² and π − 10⁻⁷, allowing for the double cover.
- **Coordinate frames.** [Ten compile-fail examples](crates/liebe-core/src/frames) check invalid compositions, incompatible motion and force types, and access to the internals of runtime transforms.
- **Formula verification.** [Lean generates 760 cases across 26 fixture files](proofs/fixtures), including exact half turns, Jacobians, spline derivatives and two-link dynamics. Each precision checks 3,809 API results.
- **Inverse kinematics.** [Analytic solvers](crates/liebe/src/kinematics/analytic), [constrained optimization](crates/liebe-solve/src/ik), [up to 16 solutions for a general 6R arm](crates/liebe-solve/src/ik/general.rs) and [bounded differential IK](docs/benchmarks.md#robot-control-and-rotation-averaging) cover tasks from pose queries to a measured **8.68 µs** seven-joint, three-task step.
- **Global optimization.** [Shonan certified a 10,000-rotation graph](docs/benchmarks.md#robot-control-and-rotation-averaging) at rank 3 in 4 trust-region steps and 16 CG iterations. [SE-Sync](crates/liebe-solve/src/global/se_sync) adds translation measurements. The optional `clarabel` feature bounds the best attainable pose error for a [joint-limited serial chain](crates/liebe-solve/src/ik/global).

`Transform<Dst, Src>` reads as `dst_from_src`. This example must fail to compile because the camera and tool are different [frames](docs/guide.md#read-a-transform-from-right-to-left).

```compile_fail
use liebe::frames::{Transform, frames};
use liebe::Se3;
frames!(World, Camera, Tool);
let world_from_camera = Transform::<World, Camera>::new(Se3::IDENTITY);
let tool_from_world = Transform::<Tool, World>::new(Se3::IDENTITY);
let _ = world_from_camera * tool_from_world;
```

## Performance

Median **ns per operation** for `f64` on an AMD EPYC 9K65, generic x86-64, Rust 1.103.0-nightly.
The [measurement notes](docs/benchmarks.md#method) include native builds, `f32` and shared-host variability.

| SO(3) operation | liebe | nalgebra 0.35.0 | glam 0.33.12 |
| --- | ---: | ---: | ---: |
| Compose rotations | 5.48 † | 11.26 | 11.07 |
| Rotate a vector | 3.89 † | 4.25 † | 4.39 † |
| Rotation vector → quaternion | 18.18 † | 19.91 | 18.77 † |
| Quaternion → matrix | 3.87 † | 4.59 | 3.33 † |

A † marks values where the spread across three runs exceeded 20% of the median on this shared host.

For **1 million** `f32` points with a different rigid motion per point, [batch transformation](docs/benchmarks-batch.md) took a median of 2.51 ns per point (1.83–2.64 ns) with the data already in columns. The scalar loop took 2.88 ns per point (2.69–3.12 ns).

## Choose a crate

```mermaid
flowchart BT
    core["liebe-core · no_std<br/>Lie groups · frames · PGA / CGA<br/>registration · batch kernels"]
    robot["liebe · no_std + alloc<br/>splines · kinematics · dynamics<br/>differential IK · estimation"]
    solve["liebe-solve · std<br/>nonlinear least squares · constrained IK<br/>spline fitting · homotopy · Shonan"]
    core -->|re-exported by| robot
    robot -->|used by| solve
    style core fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    style robot fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    style solve fill:#fef3c7,stroke:#b45309,color:#78350f
```

| Module | Available on `main` | Status |
| --- | --- | :---: |
| [Geometry](crates/liebe-core/src) | SO(3), SE(3), SE₂(3), Sim(3), projective and conformal geometry, Rot6D/9D and derivatives | ✅ |
| [Frames](crates/liebe-core/src/frames) | Typed transforms, twists and wrenches, runtime frame tree | ✅ |
| [Trajectories](crates/liebe/src/spline) | Cubic and split splines, body motion, control Jacobians and IMU predictions | ✅ |
| [Kinematics](crates/liebe/src/kinematics) | Chains, trees, analytic 6R, SRS and offset-wrist 7R, bounded and hierarchical velocity control | ✅ |
| [Dynamics](crates/liebe/src/dynamics) | Fixed and floating bases, RNEA, CRBA, ABA, centroidal momentum and time integration | ✅ |
| [Estimation](crates/liebe/src/estimation) | Invariant EKF for bias-corrected IMU data, position fixes and foot contacts | ✅ |
| [Optimization](crates/liebe-solve/src) | Robust LM, hard equalities, parallel multistart, [closed mechanisms](crates/liebe-solve/src/ik/closed), preconditioned Shonan and SE-Sync | ✅ |
| [Calibration](crates/liebe-solve/src/calibration) | Hand–eye calibration, camera intrinsics and reprojection factors | ✅ |
| [Robot models](crates/liebe/src/model) | Fixed-base trees from supported URDF and MJCF subsets | ✅ |
| [Python](bindings/liebe-py) | NumPy batches, PyTorch autograd, runtime frames, splines, fitting, kinematics and IK | ✅ |

## Install

The [v0.1.0 tag](https://github.com/lucky9-cyou/liebe/tree/v0.1.0) captures the first API release. This page describes [`main`](CHANGELOG.md#unreleased), including differential IK and estimation. From a Rust project with access to the repository, add the crates you use.

```bash
cargo add liebe --git ssh://git@github.com/lucky9-cyou/liebe.git --branch main
cargo add liebe-solve --git ssh://git@github.com/lucky9-cyou/liebe.git --branch main
```

| Feature | Where | Effect |
| --- | --- | --- |
| `std` | core, liebe · default | Standard math functions, implies `alloc` in core |
| `alloc` | core · always on in liebe | Runtime frame tree and structure-of-arrays batches |
| `libm` | core, liebe | Math for `no_std` builds with defaults off |
| `simd` | core, liebe | Nightly portable SIMD for selected batch operations |
| `cga` | core, liebe · default | Conformal geometric algebra |
| `serde` | core, liebe | Checked serialization for fixed-size geometry and static frames |
| `glam`, `nalgebra` | core, liebe | Conversions to and from the selected math library |
| `urdf`, `mjcf` | liebe | Robot model import for the selected XML format |
| `clarabel` | solve | Global IK with a [private SOCP kernel](crates/liebe-solve/src/ik/global/cone) |
| `rayon` | solve · default | Independent IK starts and homotopy paths in parallel |
| `faer` | solve | Sparse Cholesky with approximate minimum-degree ordering |
| `parry` | solve | Distance queries for collision avoidance |

For an allocator-free build, use [liebe-core](crates/liebe-core) with `--no-default-features --features libm`.

### Python 3.10+

From the checkout root, use [maturin](bindings/liebe-py/README.md) to install the NumPy extension. The binding guide also covers CPU PyTorch and gradient checks.

```bash
python3 -m venv bindings/liebe-py/.venv
source bindings/liebe-py/.venv/bin/activate
python -m pip install "maturin>=1.9,<2" numpy
maturin develop --release -m bindings/liebe-py/Cargo.toml
python -c 'from liebe import so3; print(so3.exp([0., 0., 0.]))'
```

## Verify the math

[Property tests](crates/liebe-core/tests) sample difficult angles and scales.
[Central differences](crates/liebe-core/src/numeric.rs) check derivatives.
Independent matrix exponentials, nalgebra and glam check the geometric results.
[Lean 4](proofs/README.md) proves algebraic identities and selected series limits, then evaluates reference cases with rational arithmetic.
[Rust tests](crates/liebe-core/tests/oracle.rs) replay them in both precisions with exact or condition-dependent error bounds.
These proofs cover the specified formulas. Floating-point code and complete solvers are exercised separately.

```bash
cargo test --workspace --all-features
(cd proofs && lake build && lake env lean CheckAxioms.lean && lake exe oracle)
git diff --exit-code -- proofs/fixtures
```

[Guide](docs/guide.md) · Local API docs via `cargo doc --workspace --all-features --no-deps --open` · [Roadmap](docs/roadmap.md)

Contributors can start with the [numerical conventions](docs/decisions.md) and [verification checklist](docs/handoff.md#3-质量门禁). Liebe uses the [MIT license](LICENSE). The optional [SOCP kernel adapted from Clarabel.rs](crates/liebe-solve/src/ik/global/cone) retains its [Apache-2.0 license](crates/liebe-solve/src/ik/global/cone/LICENSE.md) and [citation](crates/liebe-solve/src/ik/global/cone/CITATION.bib).
