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

The tables report medians from three runs on a shared host. For 59 of
the 116 results, the fastest and slowest runs differed by more than 20%
of the median. A † marks those entries.

For native `f64` composition, liebe took 3.03, 11.61 and 2.99 ns.
The corresponding glam times were 11.55, 11.74 and 2.80 ns. Their
order reversed in the last run. Measure short operations in the context
of your own application.

For the `f64` Rot9D backward pass on generic x86-64, liebe took **75.43 ns**
with a saved forward projection and **635.24 ns** when recomputing the SVD.

### `f64`

| Operation | liebe | nalgebra | glam | liebe native | nalgebra native | glam native |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `so3/compose` | 5.48 † | 11.26 | 11.07 | 3.03 † | 11.83 † | 11.55 † |
| `so3/rotate` | 3.89 † | 4.25 † | 4.39 † | 2.93 † | 3.00 | 4.61 † |
| `so3/exp` | 18.18 † | 19.91 | 18.77 † | 24.58 † | 20.35 † | 20.89 † |
| `so3/log` | 25.29 | 21.85 † | 24.39 | 42.11 † | 27.37 † | 25.48 † |
| `so3/matrix` | 3.87 † | 4.59 | 3.33 † | 3.02 | 3.85 † | 3.08 |
| `so3/left_jacobian` | 31.34 † | — | — | 22.76 † | — | — |
| `so3/left_jacobian_ref` | 27.98 † | — | — | 26.92 † | — | — |
| `so3/left_jacobian_inv` | 25.28 | — | — | 50.61 | — | — |
| `so3/left_jacobian_inv_ref` | 24.25 | — | — | 20.84 † | — | — |
| `se3/exp` | 39.56 | — | — | 40.25 | — | — |
| `se3/log` | 33.96 † | — | — | 37.52 † | — | — |
| `rot/rot6d` | 46.06 | — | — | 26.76 † | — | — |
| `rot/rot6d_vjp` | 77.95 | — | — | 73.44 † | — | — |
| `rot/svd` | 541.78 | 584.46 | — | 521.91 | 599.88 | — |
| `rot/rot9d` | 552.87 | 597.57 | — | 542.88 | 647.66 | — |
| `rot/rot9d_vjp` | 635.24 | — | — | 578.30 | — | — |
| `rot/rot9d_vjp_reuse` | 75.43 | — | — | 77.20 | — | — |

### `f32`

| Operation | liebe | nalgebra | glam | liebe native | nalgebra native | glam native |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `so3/compose` | 3.32 | 11.87 | 2.04 † | 2.95 † | 2.23 † | 1.95 † |
| `so3/rotate` | 3.77 | 3.82 | 3.28 † | 2.75 † | 3.23 † | 2.92 |
| `so3/exp` | 10.75 † | 8.03 † | 29.65 | 6.99 | 5.99 | 29.49 |
| `so3/log` | 20.31 † | 15.37 † | 14.56 † | 34.99 | 16.00 † | 16.09 † |
| `so3/matrix` | 4.75 † | 6.16 † | 4.98 † | 3.03 † | 2.48 | 3.45 † |
| `so3/left_jacobian` | 19.94 † | — | — | 14.78 † | — | — |
| `so3/left_jacobian_ref` | 18.34 † | — | — | 16.42 † | — | — |
| `so3/left_jacobian_inv` | 15.90 | — | — | 37.59 | — | — |
| `so3/left_jacobian_inv_ref` | 15.09 † | — | — | 15.84 † | — | — |
| `se3/exp` | 32.12 | — | — | 33.06 † | — | — |
| `se3/log` | 28.51 † | — | — | 26.16 | — | — |
| `rot/rot6d` | 42.93 | — | — | 31.32 † | — | — |
| `rot/rot6d_vjp` | 74.19 | — | — | 64.40 | — | — |
| `rot/svd` | 394.03 | 474.14 | — | 375.67 | 439.96 | — |
| `rot/rot9d` | 406.05 | 477.79 | — | 409.71 | 516.54 | — |
| `rot/rot9d_vjp` | 461.87 | — | — | 470.04 | — | — |
| `rot/rot9d_vjp_reuse` | 79.75 † | — | — | 70.53 | — | — |

## Method

Measurements ran on 2026-12-31 on a shared AMD EPYC 9K65 under KVM
with Linux 5.15, `rustc 1.103.0-nightly (86e1353db 2026-12-29)` and
LLVM 23.1.8. Both builds used the default `liebe-core` features (`std` and
`cga`), fat LTO and one codegen unit.

The virtual machine exposed 256 logical CPUs. The one-minute Linux load
average, sampled every five seconds during the runs, ranged from
114.55 to 360.22.

Each of three rounds ran the generic build first, then the native build,
both pinned to logical CPU 119. Run these commands from the workspace
root, replacing 119 with an available CPU number.

```bash
for run in 1 2 3
do
  for mode in generic native
  do
    flags=""
    if [ "$mode" = native ]; then flags="-C target-cpu=native"; fi
    CRITERION_HOME="$PWD/target/rotations-$mode-$run" RUSTFLAGS="$flags" \
      taskset -c 119 cargo bench --locked -p liebe-core --bench rotations -- \
      --sample-size 20 --warm-up-time 0.3 --measurement-time 1
  done
done
```

Each iteration processes the same 1,024 deterministic inputs (seed `0x5eed`).
The generator draws rotation angles uniformly in `[0, π)`. Input generation
and setup run outside the timer. Each input and output passes through
`black_box`. The Jacobian rows ending in `_ref` pass the input by reference
through `black_box` and then copy it. Both variants call the same function
with a vector passed by value.

For each run, divide the median of its 20 samples by 1,024. Criterion
0.8.2 stores the median in `new/estimates.json` as `median.point_estimate`.
The tables show the median of the three results for each build. These
times measure throughput on independent inputs. A chain of dependent
calls may take a different time per operation.

Criterion lists the `se3/exp` and `se3/log` rows under `so3/<precision>`
as `se3_exp/liebe` and `se3_log/liebe`. The nalgebra comparison for the
`rot/rot9d` row is `rot9d/nalgebra_svd`.

For `rot9d`, both implementations compute an SVD and apply
`U diag(1, 1, sign(det(U Vᵀ))) Vᵀ`. The `rot9d_vjp` row includes
the SVD. The `rot9d_vjp_reuse` row times only the backward pass on a
`Projection` saved by [`Rot9D::project`](../crates/liebe-core/src/rot/mod.rs).

## Native code generation

The experiments in this section used earlier builds on the same host.
Their timings and assembly observations are separate from the
[current measurements](#results).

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

The [scaling test](../crates/liebe-solve/tests/scaling.rs) times one
Levenberg–Marquardt solve on a [grid of SE(3) poses](../crates/liebe-solve/tests/common/se3.rs)
and divides elapsed time by the iteration count. The timer starts after
graph construction and includes solver setup, linearization, assembly,
factorization, the linear solve and trial evaluation. Each backend starts
from the same noisy odometry and relative pose measurements (seed 43).
Each pose has six tangent coordinates. Fixing the first pose leaves
`6(n − 1)` unknowns for `n` poses.

| Grid | Poses | Pose dimensions | Free dimensions | `DenseLdlt` | `SparseLdlt` natural | `SparseLdlt` default | `FaerCholesky` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 × 10 | 100 | 600 | 594 | 20.4 ms | 6.9 ms | 2.7 ms | 2.0 ms |
| 25 × 40 | 1,000 | 6,000 | 5,994 | 39,705.8 ms | 943.2 ms | 148.6 ms | 12.3 ms |
| 50 × 100 | 5,000 | 30,000 | 29,994 | — | 28,232.5 ms | 1,788.3 ms | 79.9 ms |

The test sets the gradient, step and cost tolerances to zero and caps
each solve at 10 iterations, or 2 for the 1,000-pose dense solve.
At 5,000 poses the dense matrix alone would use 7.2 GB, so the test
omits that case.

`SparseLdlt::natural_order()` follows insertion order. The default
`SparseLdlt` eliminates the block of minimum scalar degree at each step,
breaking ties by block index. `FaerCholesky` uses approximate minimum degree.
Both sparse solvers reuse their symbolic analysis within a solve.

The table below counts structural entries strictly below the diagonal.
In `H`, each free pose contributes 15 entries within its diagonal block
and each edge between free poses contributes 36. Fill is the increase
in the count from `H` to `L`. On the 5,000-pose grid, minimum degree
reduced fill by 85.9% and total off-diagonal storage in `L` by 83.8%.
A problem-specific order can still give less fill.

| Grid | `H` | `L` natural | `L` minimum degree |
| :--- | ---: | ---: | ---: |
| 10 × 10 | 7,893 | 33,525 | 19,377 |
| 25 × 40 | 84,573 | 1,395,945 | 395,757 |
| 50 × 100 | 429,513 | 17,711,385 | 2,868,513 |

The grid, control and Shonan benchmarks used the generic x86-64
[release settings](#method) on the shared EPYC 9K65 (256 logical CPUs).
We sampled the one-minute Linux load average every 2 s and rounded it to
whole numbers. The grid test ran on logical CPU 201 with sequential
faer 0.24.4 and a load average of 115–360. The control and Shonan runs
overlapped the grid test on a separate core. Replace `201` with an
available logical CPU.

```bash
taskset -c 201 cargo test --locked --release -p liebe-solve --features faer \
  --test scaling -- --ignored --nocapture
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

The table gives Criterion point estimates in **milliseconds per batch**
from 10 samples. The Rayon build used four threads on CPUs 213–216.
The serial build used CPU 214. One-minute load averages at the start
and end of each run were 174 and 155 for Rayon, 163 and 176 for serial.
The sequential reference in each build helps gauge the effect of host
load and code generation.

| Starts | Targets | Serial build | Reference in serial build | Rayon build | Reference in Rayon build |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 random | 200 | 365.98 | — | 150.22 | — |
| Analytic | 200 | 30.08 | — | 25.49 | — |
| Analytic + 4 random | 200 | 144.13 | — | 64.22 | — |
| 16 random | 16 | 28.31 | 34.90 | 10.17 | 29.55 |
| 64 random | 16 | 114.71 | 118.71 | 40.24 | 107.90 |

The analytic seeds use the geometry of this particular arm.
Other joint layouts can require a different choice of initial guesses.

```bash
RAYON_NUM_THREADS=4 taskset -c 213-216 cargo bench --locked -p liebe-solve --bench ik
taskset -c 214 cargo bench --locked -p liebe-solve --bench ik --no-default-features
```

## Robot control and rotation averaging

We ran the [seven-joint controller](../crates/liebe/benches/differential.rs)
on logical CPU 214. The first two runs used the same executable at
different host loads. The last run used the updated IK code.
Each used Criterion 0.8.2 with a 3 s warm-up, a 5 s
measurement target and 100 samples. The time per step and its 95%
confidence interval come from the slope of elapsed time against step count.

| Run | One-minute load average | Timed steps | Time per step | 95% confidence interval |
| --- | ---: | ---: | ---: | ---: |
| First | 330–332 | 383,800 | 11.47 µs | 10.75–12.32 µs |
| Repeat | 142–148 | 671,650 | 7.57 µs | 7.56–7.59 µs |
| Updated IK | 188–196 | 545,400 | 8.68 µs | 8.39–8.98 µs |

Each step starts from the same joint angles, computes forward kinematics,
linearizes pose, pointing and posture tasks, then solves the bounded
velocity QP for a 2 ms control interval. The timer includes scheduling
delays and excludes sensor I/O and joint integration.

The [Shonan scaling test](../crates/liebe-solve/tests/global.rs) runs both
settings of `ShonanOptions::precondition` from the same chordal initialization.
The test times initialization separately. Each solve includes certification
with sequential `faer`. The default also includes building one incomplete
LDLᵀ factor of the shifted scalar graph Laplacian.
The iteration columns show the change from plain CG to preconditioned CG.

| Graph | Chordal | Plain solve | Default solve | Trust-region steps | CG iterations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 ring | 63.77 ms | 668.89 ms | 346.54 ms | 4 → 4 | 1,456 → 16 |
| 1,000 small world | 13.35 ms | 80.89 ms | 79.82 ms | 4 → 4 | 42 → 20 |
| 10,000 small world | 167.37 ms | 11.18 s | 9.22 s | 19 → 4 | 785 → 16 |

Timings are medians of three runs on logical CPU 214 with a one-minute
load average of 305–360. The default solve on the 10,000-node graph
ranged from 8.14 to 9.45 s. All 18 solves produced numerical certificates
at rank 3. Each pair agreed on all 13 significant digits of the printed cost.

The ring joins each node to its next two neighbors. The small-world cases
add one random long edge per node. The test uses seed 70 and unit edge
weights. Different graphs can require higher ranks.

Run the first command once per load condition. Replace `214` with an
available logical CPU.

```bash
taskset -c 214 cargo bench --locked -p liebe --bench differential
for run in 1 2 3
do
  taskset -c 214 cargo test --locked --release -p liebe-solve --all-features \
    --test global shonan_scaling -- --ignored --nocapture
done
```
