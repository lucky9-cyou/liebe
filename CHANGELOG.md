# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0, a minor version bump may contain breaking changes.

## [Unreleased]

### Added

### Changed

### Fixed

- `Rot6D` is now scale-invariant: the `‖a₁‖ > ε` guard was absolute, so tiny columns (e.g. `1e-8` in `f32`) were replaced by `e₁`, and huge ones overflowed. Its VJP is exact wherever the map is smooth (it used to clamp `‖u‖` at `ε` while the forward pass did not) and zero on the degenerate fallback branches.
- `Mat3::svd` returns a right-handed `U` whenever `σ₃` is null, as documented; it used to read the sign of `−0.0` or rounding noise and could come out left-handed for rank-deficient matrices. `Rot9D` was unaffected.
- `IkOptions::default()` is reachable in `f32` and at any length scale: the `1e-9` tolerances (below one `f32` ulp at 1 m) are now `max(1e-9, 16 ε)`, and the translation and step tolerances are relative to `max(1, ‖t*‖)` and `max(1, ‖q‖)`.
- DLS IK stops unconverged on a non-finite step instead of taking it as a full step (`.min(1)` ignored NaN), and `Chain::clamp` keeps NaN joints NaN instead of snapping them onto a limit.
- In release builds, splines evaluated at a NaN time return NaN instead of the pose at the first knot (`Knots::locate` used NaN-ignoring `max`/`min`).

## [0.1.0] - TBD

First release. The workspace has three crates and a Python package. Each crate
boundary corresponds to a runtime environment:

| Crate | Environment | Features |
| :--- | :--- | :--- |
| `liebe-core` | `no_std`, no allocator, zero dependencies | `std` (default, implies `alloc`), `alloc`, `libm`, `simd` |
| `liebe` | `no_std` + `alloc`; re-exports `liebe-core` at its root | `std` (default), `libm`, `simd` |
| `liebe-solve` | `std` | `faer` |

### Added

#### `liebe-core`

- **Scalar and small linear algebra.** A `Scalar` trait sealed to `f32` and `f64`, backed by `std` or `libm`. Without either feature the crate stops at a `compile_error!`. Fixed-size `Vector` and `Matrix` types with operators that read like the formulas.
- **Removable singularities.** `series` holds every removable-singularity coefficient: `sinc`, `(1 − cos θ)/θ²`, `(θ − sin θ)/θ³`, `γ(θ)`, Barfoot's `Q` coefficients and Sim(3)'s `W(σ, θ)`. Each coefficient switches between its closed form and a series at a threshold graded by how much the closed form cancels, so call sites never branch on the angle.
- **Plane-based PGA `R(3,0,1)`.**
  - Types: `Plane`, `Line` (which enforces the Plücker condition), `Point`, `Bivector` and `Motor`.
  - Operators: `^` for meet, `&` for join, `!` for duality.
  - Motor exp/log on the principal branch, the sandwich product on every object, and reflections that follow the Lean-proven sign rules.
  - Closed-form Study normalization.
- **Lie groups.** `So3` (unit quaternions), `Se3` (unit motors) and `Sim3`, implementing `LieGroup`, `LieJacobian` and `LieAlgebra`.
  - Tangent order is `[v; ω; σ]` and perturbations are applied on the right.
  - Closed-form `J_l`, `J_r` and their inverses, including Barfoot's `Q` for SE(3).
  - `log` stays accurate through θ = π. Sim(3) `exp`/`log` covers scales from 1e-6 to 1e6.
- **Rotation representations for learning.** `Rot6D` (Gram–Schmidt) and `Rot9D` (SVD projection onto SO(3)), each with an analytic VJP. `Svd3` is a 3×3 one-sided Jacobi SVD.
- **Typed coordinate frames.** `frames` declares frames with `frames!` and provides `In<F, X>` and `Transform<Src, Dst, G>`. Composing in the wrong order or mixing frames fails to compile, and the types add no runtime cost. With `alloc`, a runtime `FrameTree` is also available.
- **Batch kernels.** `batch` (needs `alloc`) provides structure-of-arrays kernels for SO(3) exp/log/compose, rotating points and transforming them by motors. The `simd` feature adds nightly `portable_simd` lanes. Element-wise results are bit-identical to the scalar types.

#### `liebe`

- **Splines.** `spline` provides cumulative cubic B-splines on any Lie group: pose, body velocity and acceleration, plus analytic Jacobians with respect to the control points and the motion. `SplitSe3Spline` pairs an SO(3) spline with an R³ spline and returns IMU specific force.
- **Kinematics.** `kinematics` covers product-of-exponentials chains and trees, space and body Jacobians computed in one sweep, damped least-squares IK with damping scaled per unit, and manipulability.
- **Analytic IK.** `kinematics::analytic` implements the Paden–Kahan subproblems SP1–SP4 and closed-form solvers for spherical-wrist and UR-family 6R arms, returning up to eight solutions.
- **Examples.** Runnable examples for rotations, PGA geometry, frames, splines and similarity alignment.

#### `liebe-solve`

- **Levenberg–Marquardt on manifolds.**
  - Supported manifolds: every Lie group, Euclidean vectors, `S2`, `PositiveScalar` and `InverseDepth`.
  - Variables are stored per type and addressed by typed `VarId<M>` keys. Jacobian blocks have their shapes checked at compile time.
  - Robust kernels: Huber and Cauchy.
  - Includes a central-difference Jacobian checker.
- **Linear solvers.** Normal equations are assembled block-sparse. Backends are `DenseLdlt`, a dependency-free `SparseLdlt`, and `FaerCholesky` behind the `faer` feature; `FaerCholesky` uses AMD ordering and caches its symbolic factorization.
- **Spline fitting.** `fit` provides `SplineFitter` for So3, Se3 and Sim3, fitting asynchronous pose and velocity observations with smoothness priors. `SplitSe3Fitter` adds gyroscope and accelerometer factors.
- **Optimization-based IK.** `ik` supports pose, position and orientation goals on chains and trees, rest priors, joint limits through reflecting charts, robust losses and multistart.

#### Python (`bindings/liebe-py`)

- **Package.** An abi3 wheel for CPython ≥ 3.10, providing `liebe.so3`, `liebe.sim3`, `liebe.rot` and `liebe.pga`. The kernels are batched over NumPy arrays, broadcast, support both float32 and float64, and release the GIL.
- **PyTorch.** `liebe.torch` wraps Rot6D, Rot9D and SO(3) exp/log as autograd functions whose backward passes are the analytic Rust VJPs. All of them pass `gradcheck`.

#### Verification

- **Lean 4 proofs.** `proofs/` checks the PGA product table, duality, meet/join, the Study condition, the Sim(3) and SE(3) adjoints, the spline basis and derivative recursion, the control-point Jacobians, `J_l J_l⁻¹ = I`, and the Rot6D/Rot9D VJPs. It uses no axioms and no Mathlib.
- **Lean oracle.** `lake exe oracle` evaluates the proven definitions in exact rational arithmetic and writes golden fixtures. The Rust tests replay every case to within a few ulp, and CI fails if the fixtures go stale.
- **Differential tests.** Results are checked against nalgebra and glam, using branch-stressing angles and scales.

[Unreleased]: https://github.com/lucky9-cyou/liebe/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/lucky9-cyou/liebe/releases/tag/v0.1.0
