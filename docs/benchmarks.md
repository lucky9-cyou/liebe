# Benchmarks

`crates/liebe-core/benches/rotations.rs` compares liebe with `nalgebra` 0.35 and `glam` 0.34.

```bash
cargo bench -p liebe-core --bench rotations
```

Each measured iteration maps a fixed batch of 1024 pseudo-random inputs through one operation. Inputs and outputs go through `black_box` per element, so nothing is folded away but each kernel can still be inlined. Rotation angles are uniform in `[0, π)`, so the series branches are almost never taken.

## Results

AMD EPYC 9K65 (Zen 5), shared machine, Linux 5.15, `rustc 1.103.0-nightly (86e1353db 2026-12-29)`, fat LTO, one codegen unit, 2026-12-31. Times are **ns per operation**; lower is better. "native" is liebe built with `-C target-cpu=native`, which on this CPU enables AVX-512 and FMA. The other three columns use the default generic x86-64 target.

### `f64`

| op | liebe | nalgebra | glam | liebe, native |
| :--- | ---: | ---: | ---: | ---: |
| so3/compose | 3.0 | 9.9 | 10.0 | 3.1 |
| so3/rotate | 3.2 | 3.2 | 3.6 | 2.9 |
| so3/exp | 15.8 | 14.6 | 14.2 | 16.3 |
| so3/log | 19.1 | 19.2 | 18.3 | 19.6 |
| so3/matrix | 2.8 | 3.1 | 2.8 | 2.7 |
| so3/left_jacobian | 22.0 | — | — | 19.8 |
| so3/left_jacobian_inv | 20.9 | — | — | 47.7 |
| rot/rot6d | 16.2 | — | — | 31.0 |
| rot/rot6d_vjp | 40.0 | — | — | 54.5 |
| rot/svd | 452.9 | 558.3 | — | 476.1 |
| rot/rot9d | 475.0 | 574.6 | — | 495.1 |
| rot/rot9d_vjp | 532.5 | — | — | 505.7 |
| rot/rot9d_vjp_reuse | 45.4 | — | — | 39.9 |

### `f32`

| op | liebe | nalgebra | glam | liebe, native |
| :--- | ---: | ---: | ---: | ---: |
| so3/compose | 2.7 | 11.5 | 1.6 | 2.7 |
| so3/rotate | 3.2 | 3.3 | 2.7 | 2.7 |
| so3/exp | 7.0 | 6.0 | 29.0 | 7.1 |
| so3/log | 13.2 | 14.2 | 12.6 | 14.0 |
| so3/matrix | 2.7 | 4.6 | 3.7 | 2.8 |
| so3/left_jacobian | 16.2 | — | — | 11.7 |
| so3/left_jacobian_inv | 13.3 | — | — | 37.4 |
| rot/rot6d | 13.6 | — | — | 13.5 |
| rot/rot6d_vjp | 37.5 | — | — | 28.9 |
| rot/svd | 338.1 | 437.6 | — | 319.7 |
| rot/rot9d | 350.3 | 461.2 | — | 334.3 |
| rot/rot9d_vjp | 391.0 | — | — | 367.6 |
| rot/rot9d_vjp_reuse | 39.5 | — | — | 34.2 |

`rot9d/nalgebra` is nalgebra's SVD followed by the same `U diag(1, 1, d) Vᵀ` correction. `rot9d_vjp_reuse` reuses the forward pass's `Projection`, which is how training code should call it.

## Reading the numbers

- liebe is at parity or faster everywhere except three places:
  - `glam` `f32` `compose` and `rotate`, which are hand-written SSE (`glam::Quat` is a `__m128`). liebe gets explicit SIMD in M3.
  - `f64` `exp`, now 8% behind nalgebra (it was 25%). `series::sinc_cos` evaluates `sin` and `cos` unconditionally and only selects the series, so LLVM fuses them into one `sincos` call; see "Fixes so far".
- The 3 × 3 SVD (one-sided Jacobi on `M` itself) is 20% faster than nalgebra's.

## `target-cpu=native`

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench -p liebe-core --bench rotations
```

The repository never hardcodes a target CPU, because a published binary has to run on any x86-64. Use native builds for local experiments and for deployments that are built on the machine they run on.

**On this machine native is not uniformly faster.** `f64` `left_jacobian_inv` and `rot6d` get about 2× slower. Building with `-C target-feature=-fma` restores them (21.5 and 16.0 ns), so hardware FMA is the trigger. Replacing the `mul_add` folds in `Vector::dot` with plain sums fixed `rot6d` (17.3 ns) but made `f64` `left_jacobian` worse (43 ns). That points at code layout and at whether LLVM still merges `sin`/`cos` into `sincos`, rather than at FMA latency alone. `f32` `left_jacobian_inv` stays at about 38 ns even without FMA, so AVX-512 code generation has its own effect there. Treat native builds as something to measure per kernel, not a free win.

## Fixes so far

ns per operation, generic target:

| commit | op | before | after |
| :--- | :--- | ---: | ---: |
| `perf(so3)`: `[ω]×²` through `ωωᵀ − θ²I` | `f32` `left_jacobian` | 34.0 | 16.2 |
| | `f32` `left_jacobian_inv` | 33.8 | 13.3 |
| | `f64` `left_jacobian` | 22.7 | 22.0 |
| `perf(so3)`: doubled components in `matrix()` | `f32` `matrix` | 3.9 | 2.7 |
| | `f64` `matrix` | 3.0 | 2.8 |

| `perf(series)`: fused `sinc_cos` in `exp` | `f64` `so3/exp` | 18.3 | 15.8 |
| | `f64` `se3_exp` | 49.3 | 38.6 |
| | `f32` `se3_exp` | 31.7 | 31.0 |
| `perf(pga)`: trig-free `Motor::log` | `f64` `se3_log` | 49.7 | 24.8 |
| | `f32` `se3_log` | 31.6 | 22.1 |

With `-C target-cpu=native` the same changes give `f64` `so3/exp` 18.0 → 16.3, `f64` `se3_exp` 49.2 → 38.9, `f64` `se3_log` 51.7 → 33.2 (noisy) and `f32` `se3_log` 31.2 → 22.0 ns. `f32` `so3/exp` does not change on the default target (7.2 ns, `sinf`/`cosf` gain nothing from fusion) and goes 7.2 → 6.7 ns native.

glibc's `sincos` differs from separate `sin`/`cos` by 1 ulp on about 0.1% of inputs, so the fused `exp` can differ from the old one by 1 ulp. The batch kernels use the same fused pair, and the bitwise batch-vs-scalar tests still pass, with and without `simd` and with `target-cpu=native`. The Lean oracle fixtures pass unchanged.

`Motor::log` reads `sin u = ‖b‖` and `cos u = s` straight off the unit motor, so `u = atan2(‖b‖, s)` is its only transcendental and `u / sin u` is `atan2_over_y`. This drops one `sin` and one `sin_cos` per call.

The `f32` Jacobian slowdown came from LLVM's SLP vectorizer, which packed the 3-wide rows of the `k * k` matrix product into shuffle-heavy SSE code with stack spills. Expanding the square through the outer product avoids the matrix product entirely.

## Sparse normal equations (liebe-solve)

Time per Levenberg–Marquardt iteration (assemble `H = JᵀWJ`, factorize, solve,
evaluate the trial step) on a synthetic SE(3) grid pose graph: `rows × cols`
poses, odometry along rows and loop closures between neighbouring rows, about
two 6-dimensional relative-pose factors per pose. All three backends see the
same problem; the sparse ones assemble straight into the block pattern.

| poses | dim | `DenseLdlt` | `SparseLdlt` | `FaerCholesky` |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 600 | 15.4 ms | 0.9 ms | 0.6 ms |
| 1000 | 6000 | 25 465 ms | 109.3 ms | 5.0 ms |
| 5000 | 30000 | — | 3 362.7 ms | 39.6 ms |

- Dense at 5000 poses would need a 7.2 GB matrix and is skipped; at 1000 poses
  it is timed over 2 iterations, the others over 10.
- `SparseLdlt` factors in the order the variables were added. A grid added row
  by row stays banded (bandwidth ≈ one row of poses), so its cost grows like
  `n · b²`. `FaerCholesky` reorders by approximate minimum degree first, which
  is what makes it 20–85× faster here; use it for anything beyond a few hundred
  poses.
- Both sparse backends run the symbolic analysis once per solve and only
  refactorize values afterwards.

Machine: AMD EPYC 9K65 (single thread, `Par::Seq`), rustc 1.103.0-nightly
(2026-12-29), `--release`, no `target-cpu=native`, 2026-12-31. Reproduce with

```text
cargo test --release -p liebe-solve --features faer --test scaling -- --ignored --nocapture
```
