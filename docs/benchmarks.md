# Rotation and solver benchmarks

The [rotation benchmark](../crates/liebe-core/benches/rotations.rs) measures
individual calls in a loop. See [batch benchmarks](benchmarks-batch.md) for
structure-of-arrays kernels and [grid pose graphs](#sparse-normal-equations)
for solver timings.

## Results

Times are **nanoseconds per operation**. Each group of three columns compares
liebe, nalgebra 0.35.0 and glam 0.33.12 with the same compiler flags. The first
group uses the default x86-64 target. The second uses `-C target-cpu=native`,
which enables AVX-512 and FMA on this host. A dash means this benchmark has
no measurement for that library.

This host ran concurrent workloads. The three generic SO(3) `f64` logarithm
measurements for liebe ranged from 18.89 to 29.33 ns. The tables report
medians, and small differences are unlikely to transfer between machines.

On the generic target, liebe took 2.97 ns for `f64` composition and
14.82 ns for the exponential. For `f32` composition, glam took 1.52 ns
and liebe took 2.74 ns. Reusing the forward projection reduced the `f64`
Rot9D backward pass from 553.15 to 46.68 ns.

### `f64`

| Operation | liebe | nalgebra | glam | liebe native | nalgebra native | glam native |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `so3/compose` | 2.97 | 9.88 | 10.16 | 10.96 | 11.24 | 11.33 |
| `so3/rotate` | 3.17 | 3.17 | 3.58 | 2.74 | 2.83 | 3.56 |
| `so3/exp` | 14.82 | 14.21 | 14.12 | 15.52 | 14.00 | 14.22 |
| `so3/log` | 22.13 | 19.33 | 18.61 | 19.01 | 19.80 | 18.07 |
| `so3/matrix` | 2.80 | 3.08 | 2.81 | 2.76 | 3.78 | 3.01 |
| `so3/left_jacobian` | 21.94 | — | — | 28.27 | — | — |
| `so3/left_jacobian_inv` | 20.91 | — | — | 47.56 | — | — |
| `se3/exp` | 38.49 | — | — | 39.92 | — | — |
| `se3/log` | 24.65 | — | — | 66.66 | — | — |
| `rot/rot6d` | 40.22 | — | — | 40.14 | — | — |
| `rot/rot6d_vjp` | 57.28 | — | — | 54.41 | — | — |
| `rot/svd` | 473.09 | 558.87 | — | 497.95 | 580.62 | — |
| `rot/rot9d` | 496.55 | 576.06 | — | 509.99 | 594.98 | — |
| `rot/rot9d_vjp` | 553.15 | — | — | 541.82 | — | — |
| `rot/rot9d_vjp_reuse` | 46.68 | — | — | 34.41 | — | — |

### `f32`

| Operation | liebe | nalgebra | glam | liebe native | nalgebra native | glam native |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `so3/compose` | 2.74 | 11.45 | 1.52 | 2.75 | 2.00 | 1.78 |
| `so3/rotate` | 3.24 | 3.28 | 2.68 | 2.73 | 2.81 | 2.54 |
| `so3/exp` | 7.12 | 5.98 | 29.03 | 6.50 | 5.90 | 28.48 |
| `so3/log` | 13.24 | 14.24 | 12.74 | 16.51 | 15.86 | 19.94 |
| `so3/matrix` | 2.74 | 4.64 | 3.70 | 2.75 | 3.50 | 3.56 |
| `so3/left_jacobian` | 21.91 | — | — | 11.72 | — | — |
| `so3/left_jacobian_inv` | 13.33 | — | — | 38.94 | — | — |
| `se3/exp` | 30.65 | — | — | 32.59 | — | — |
| `se3/log` | 29.43 | — | — | 22.07 | — | — |
| `rot/rot6d` | 36.70 | — | — | 25.54 | — | — |
| `rot/rot6d_vjp` | 52.57 | — | — | 40.46 | — | — |
| `rot/svd` | 341.54 | 438.43 | — | 366.60 | 441.43 | — |
| `rot/rot9d` | 391.80 | 461.61 | — | 358.01 | 533.00 | — |
| `rot/rot9d_vjp` | 438.35 | — | — | 405.55 | — | — |
| `rot/rot9d_vjp_reuse` | 39.58 | — | — | 37.34 | — | — |

## Method

Measurements ran on 2026-12-31 on a shared AMD EPYC 9K65 Linux 5.15 host
with `rustc 1.103.0-nightly (86e1353db 2026-12-29)`, fat LTO and one
codegen unit. The generic and native runs were pinned to logical CPUs
103 and 104 on different physical cores. These commands use the same
build and sampling settings without requiring specific CPU numbers.

```bash
for run in 1 2 3
do
  CARGO_TARGET_DIR=target/generic CRITERION_HOME="target/generic-$run" \
    cargo bench --locked -p liebe-core --bench rotations -- \
    --sample-size 20 --warm-up-time 0.3 --measurement-time 1
  CARGO_TARGET_DIR=target/native CRITERION_HOME="target/native-$run" \
    RUSTFLAGS="-C target-cpu=native" cargo bench --locked -p liebe-core --bench rotations -- \
    --sample-size 20 --warm-up-time 0.3 --measurement-time 1
done
```

Each iteration processes the same 1,024 deterministic inputs (seed `0x5eed`).
Rotation angles are uniform in `[0, π)`. The loop passes each input and output
through `black_box`. Generation and setup run outside the timer. Each run uses
the median of its 20 samples (`median.point_estimate` in Criterion 0.8.2's
`new/estimates.json`). Divide by 1,024 and take the median of the three runs.
This measures throughput on independent inputs. A chain of dependent calls
may take a different time per operation.

For `rot9d`, both implementations compute an SVD and apply
`U diag(1, 1, sign(det(U Vᵀ))) Vᵀ`. The `rot9d_vjp` row includes
the SVD. The `rot9d_vjp_reuse` row times only the backward pass on a
`Projection` saved by [`Rot9D::project`](../crates/liebe-core/src/rot/mod.rs).

## Native code generation

Native `f64` composition showed two clusters. A separate run of
`so3/f64/compose` with `--sample-size 100` put 49 liebe samples below 6 ns
and 51 above it, with a median of 10.65 ns. Criterion varies the stack
allocation between samples, and the compiled loop copies each quaternion
pair through a 64-byte stack slot for `black_box`. Benchmark these short
kernels in the calling context of your application.

### Earlier compiler flag checks

The inverse left Jacobian also slowed down with `target-cpu=native`.
To isolate code generation, the following runs added one flag at a time to
the native build and selected `left_jacobian_inv/liebe` in the benchmark.
Each cell uses the same three-run median in ns per operation.

| Scalar | Generic | Native | `-C target-feature=-avx512f` | `-C target-feature=-fma` | `-C no-vectorize-slp` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `f64` | 20.91 | 47.56 | 22.07 | 28.59 | 21.72 |
| `f32` | 13.33 | 38.94 | 37.83 | 38.66 | 13.27 |

On this toolchain, `rustc --print cfg -C target-cpu=native -C target-feature=-fma`
also disables AVX-512. That switch alone cannot isolate the effect of FMA.
The build with `-C no-vectorize-slp` keeps both instruction sets available
and disables LLVM's pass that packs independent scalar operations together.
With that pass disabled, both precisions came within 4% of the generic
target for this kernel. The native `f64` loop used 512-bit permutations
to assemble the output matrix. The build without SLP kept those operations
scalar. These runs cover one kernel and give no estimate of the cost of
disabling SLP across an application.

### SO(3) Jacobians and the input to `black_box`

On the same EPYC 9K65, the native `f64` inverse took **47.60 ns** when
`black_box` received the rotation vector and **20.36 ns** when it received
a reference. Both cases pass a `Vec3` by value to the same
[`So3` implementation](../crates/liebe-core/src/so3.rs) and pass the
resulting matrix to `black_box`. The [benchmark](../crates/liebe-core/benches/rotations.rs)
keeps the original measurements and adds `_ref` controls that copy each
vector **after** the input barrier, using `*black_box(w)` in place of
`black_box(*w)` for a borrowed `w`.

These are separate three-run medians in ns per operation on logical CPU 119
with the [same sampling settings](#method) and LLVM 23.1.8. The final
column adds `-C no-vectorize-slp` to the native flags for diagnosis.

| Scalar | Benchmark | Generic | Native | Native without SLP |
| :--- | :--- | ---: | ---: | ---: |
| `f64` | `left_jacobian` | 21.96 | 19.83 | 22.58 |
| `f64` | `left_jacobian_ref` | 20.91 | 19.81 | 23.04 |
| `f64` | `left_jacobian_inv` | 20.95 | 47.60 | 21.76 |
| `f64` | `left_jacobian_inv_ref` | 19.41 | 20.36 | 20.32 |
| `f32` | `left_jacobian` | 16.26 | 11.71 | 15.04 |
| `f32` | `left_jacobian_ref` | 16.22 | 11.72 | 14.95 |
| `f32` | `left_jacobian_inv` | 13.37 | 37.39 | 13.29 |
| `f32` | `left_jacobian_inv_ref` | 13.30 | 12.99 | 13.32 |

Both native `f64` inverse loops still used two 512-bit `vpermt2pd`
instructions to assemble the output. The original loop stored `x, y`
together and `z` separately on the stack, then loaded `y, z` as a pair.
That 16-byte load crossed the boundary between the two stores. The
`_ref` loop loaded the same pair straight from the input slice. Disabling
SLP changed both the input loads and the output assembly. The reference
control shows that the output permutations alone cannot explain the
slowdown. The three native `f64` inverse medians ranged from 47.50 to
47.63 ns by value and from 20.32 to 25.57 ns by reference.

Changing `Mat3::diagonal(...)` to a scaled identity in `quadratic_in_skew`
brought the native `f64` inverse down to 21.51 ns by value but raised the
generic `f32` forward Jacobian from 16.26 to 34.17 ns. Its input load then
spanned two stack stores as well. We kept the formula and build settings
unchanged. Use the control closest to how the application supplies its
input, and measure the surrounding loop before tuning this kernel.

In separate correctness tests, the [Lean oracle](decisions.md#lean-oracle)
checked left and right Jacobians and their inverses on 24 SO(3) inputs.
The largest reported errors were 1.00 ulp for `f64` and 1.05 ulp for
`f32` in each of the generic, native and generic `libm` builds.

Run the following in the workspace root to reproduce the timings. Replace
119 with an available CPU number. To inspect the loads, run
`objdump -Cd -Mintel` on the executable printed by `cargo bench --no-run`
with the same target, flags and benchmark selection.

```bash
for run in 1 2 3
do
  for mode in generic native noslp
  do
    flags=""
    if [ "$mode" != generic ]; then flags="-C target-cpu=native"; fi
    if [ "$mode" = noslp ]; then flags="$flags -C no-vectorize-slp"; fi
    CARGO_TARGET_DIR="target/$mode" CRITERION_HOME="$PWD/target/jacobian-$mode-$run" \
      RUSTFLAGS="$flags" taskset -c 119 cargo bench --locked -p liebe-core --bench rotations -- \
      left_jacobian --sample-size 20 --warm-up-time 0.3 --measurement-time 1
  done
done
```

## Sparse normal equations

The [scaling test](../crates/liebe-solve/tests/scaling.rs) times one complete
Levenberg–Marquardt solve on a [grid of SE(3) poses](../crates/liebe-solve/tests/common/se3.rs)
and divides elapsed time by the iteration count. It includes linearization,
assembly, factorization, the linear solve and trial evaluation. Each backend
starts from the same noisy odometry and relative pose measurements (seed 43).
Each pose has six tangent coordinates. Fixing the first pose leaves
`6(n − 1)` unknowns for `n` poses.

| Grid | Poses | Pose dimensions | Free dimensions | `DenseLdlt` | `SparseLdlt` natural | `SparseLdlt` default | `FaerCholesky` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 × 10 | 100 | 600 | 594 | 17.7 ms | 4.0 ms | 1.7 ms | 1.7 ms |
| 25 × 40 | 1,000 | 6,000 | 5,994 | 29,048.1 ms | 504.0 ms | 80.1 ms | 9.6 ms |
| 50 × 100 | 5,000 | 30,000 | 29,994 | — | 15,248.2 ms | 998.6 ms | 63.5 ms |

The solve uses up to 10 iterations per case, with a cap of 2 for the
1,000-pose dense solve. At 5,000 poses the dense matrix alone would use
7.2 GB, so the test omits that case. `SparseLdlt::natural_order()` follows
insertion order. The default `SparseLdlt` eliminates the block of minimum
scalar degree at each step, breaking ties by block index. `FaerCholesky`
uses approximate minimum degree. Both sparse solvers reuse their symbolic
analysis within a solve.

The table below counts structural entries strictly below the diagonal.
Fill is the increase in that count from `H` to `L`. On the 5,000-pose grid,
minimum degree reduced fill by 85.9% and total off-diagonal storage in
`L` by 83.8%. A problem-specific order can still give less fill.

| Grid | `H` | `L` natural | `L` minimum degree |
| :--- | ---: | ---: | ---: |
| 10 × 10 | 7,893 | 33,525 | 19,377 |
| 25 × 40 | 84,573 | 1,395,945 | 395,757 |
| 50 × 100 | 429,513 | 17,711,385 | 2,868,513 |

The scaling test ran in release mode on logical CPU 201 of the EPYC 9K65
with the generic x86-64 target and sequential faer 0.24.4. Each time is the
mean per iteration of one solve, including a share of the setup cost.
Replace `201` with an available logical CPU when reproducing the run.

```bash
taskset -c 201 cargo test --locked --release -p liebe-solve --features faer --test scaling -- --ignored --nocapture
```

## Multistart inverse kinematics

The [UR5 benchmark](../crates/liebe-solve/benches/ik.rs) uses the same
[targets and starts](../crates/liebe-solve/tests/common/ik.rs) as the
[IK tests](../crates/liebe-solve/tests/ik.rs). Joint limits are ±3 rad,
the random seed is `0x5eed` and LM has a budget of 200 iterations per start.
Criterion reports time per batch and throughput in targets per second.

- The seeding batch covers 200 targets. It compares 16 random starts,
  analytic starts and analytic starts plus the first four random ones.
  The timed loop includes generating analytic solutions. Random samples,
  forward kinematics for the targets and problem setup are outside it.
- Each 16- or 64-start batch solves 16 targets. `serial_reference` calls
  `solve` for each start and selects the lowest cost. The `rayon` and
  `serial` cases both call `solve_multistart` in their respective builds.

```bash
RAYON_NUM_THREADS=4 cargo bench --locked -p liebe-solve --bench ik
cargo bench --locked -p liebe-solve --bench ik --no-default-features
```

## Robot control and rotation averaging

On the same EPYC 9K65 host and nightly toolchain, the
[seven-joint controller](../crates/liebe/benches/differential.rs) took
**5.22 µs per step** on generic x86-64. Criterion reported 5.2199–5.2230 µs
over 100 samples, about 960,000 iterations. Each step computes forward
kinematics, linearizes a pose, a pointing task and a joint posture, then solves
the bounded velocity QP. The control interval is 2 ms. Measurements exclude
sensor I/O and scheduling delays.

The [Shonan scaling test](../crates/liebe-solve/tests/global.rs) runs both
settings of `ShonanOptions::precondition` from the same chordal initialization.
Each solve includes certification with sequential `faer`. The default also
includes building one incomplete LDLᵀ factor of the scalar graph Laplacian.
The iteration columns show the change from plain CG to preconditioned CG.

| Graph | Chordal | Plain solve | Default solve | Trust-region steps | CG iterations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 ring | 41.26 ms | 489.41 ms | 287.40 ms | 4 → 4 | 1,456 → 16 |
| 1,000 small world | 8.99 ms | 66.08 ms | 62.93 ms | 4 → 4 | 42 → 20 |
| 10,000 small world | 104.99 ms | 7.58 s | 6.10 s | 19 → 4 | 785 → 16 |

All six solves certified at rank 3. Each pair agreed on the cost to 13
significant digits. Timings are medians of three runs on logical CPU 214
of the same EPYC host, using generic x86-64 release builds. The seed is 70.
The ring joins each node to its next two neighbors. The small-world cases
add one random long edge per node. Different graphs can require higher ranks.

```bash
cargo bench --locked -p liebe --bench differential
taskset -c 214 cargo test --locked --release -p liebe-solve --all-features --test global shonan_scaling -- --ignored --nocapture
```
