# Batch kernel benchmarks

Applying a different motor to each of one million `f32` points took
**2.51 ns per point** with `Vec3Batch::transform_each` and **2.88 ns**
in the scalar loop. These are three-run medians for generic x86-64 with
default features. The [benchmark](../crates/liebe-core/benches/batch.rs)
excludes conversion between layouts.

On this shared host, the three batch runs took 2.51, 1.83 and 2.64 ns
per point. The scalar loop took 3.12, 2.69 and 2.88 ns in the same order.
Measure with the batch size and load expected in your application.

- **One rotation for many points.** `rotate_one` had the largest measured
  speedup. The batch reuses one matrix. The scalar reference also pays for
  an optimization barrier per point, so the ratio depends on the benchmark.
- **One rotation per point.** At one million `f32` points, the batch had
  1.73× the scalar throughput on the generic target and 0.93× on the native
  target with default features.
- **Exponential and logarithm.** For 1,000 `f32` rotations in the native
  build, the batch exponential took 14.1 ns per element with default
  features and 10.4 ns with `simd`. The batch logarithm took 39.6 and
  17.8 ns respectively. [Earlier SIMD experiments](#simd-choices-for-the-exponential-and-logarithm)
  compare the speed and rounding of alternative trigonometric calls.

## Results

Each cell shows **scalar → batch** in nanoseconds per element, followed by
**scalar time / batch time**. A ratio above 1 favors the batch. The scalar
loop processes an array of structs. The batch stores a separate array for
each coordinate. LLVM can vectorize both loops.

A † marks a pair where the fastest and slowest of three runs differed by
more than 20% of the median for either measurement. This affected 86 of the
96 pairs. Treat those ratios as approximate, especially when comparing two
compiler configurations that execute the same kernel.

### `f32` · 1,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 1.89 → 0.843 (2.25×) † | 1.89 → 0.851 (2.22×) † | 0.479 → 0.247 (1.94×) † | 0.605 → 0.332 (1.83×) † |
| `rotate_one` | 3.76 → 0.758 (4.96×) † | 3.83 → 0.591 (6.48×) † | 4.09 → 0.182 (22.41×) † | 4.19 → 0.159 (26.38×) † |
| `compose` | 2.60 → 0.993 (2.62×) † | 1.52 → 0.730 (2.09×) † | 0.538 → 0.273 (1.97×) | 0.620 → 0.273 (2.27×) † |
| `exp` | 13.6 → 15.3 (0.89×) † | 11.6 → 8.50 (1.37×) † | 14.3 → 14.1 (1.01×) † | 15.0 → 10.4 (1.44×) † |
| `log` | 24.6 → 25.4 (0.97×) | 14.8 → 18.6 (0.80×) † | 39.0 → 39.6 (0.98×) † | 40.6 → 17.8 (2.28×) † |
| `transform_each` | 2.91 → 1.83 (1.59×) † | 4.06 → 1.76 (2.30×) † | 1.19 → 0.510 (2.33×) † | 1.12 → 0.485 (2.30×) † |

### `f32` · 1,000,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 1.94 → 1.12 (1.73×) † | 1.99 → 1.03 (1.93×) † | 0.816 → 0.881 (0.93×) † | 0.699 → 0.671 (1.04×) † |
| `rotate_one` | 3.79 → 0.598 (6.34×) | 4.14 → 0.471 (8.80×) † | 3.00 → 0.182 (16.49×) † | 3.63 → 0.172 (21.13×) † |
| `compose` | 2.06 → 1.17 (1.76×) † | 2.02 → 1.13 (1.79×) † | 0.987 → 0.980 (1.01×) † | 0.881 → 0.842 (1.05×) |
| `exp` | 13.0 → 14.6 (0.89×) † | 8.54 → 7.66 (1.11×) † | 12.3 → 13.2 (0.93×) † | 13.4 → 11.6 (1.16×) † |
| `log` | 21.9 → 22.6 (0.97×) † | 23.5 → 16.6 (1.41×) † | 39.1 → 39.4 (0.99×) † | 41.1 → 19.9 (2.07×) † |
| `transform_each` | 2.88 → 2.51 (1.15×) † | 2.63 → 1.83 (1.43×) † | 1.82 → 1.65 (1.10×) † | 1.65 → 1.63 (1.01×) |

### `f64` · 1,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 2.68 → 1.71 (1.56×) † | 2.01 → 1.27 (1.58×) † | 1.10 → 0.534 (2.05×) † | 0.954 → 0.715 (1.34×) † |
| `rotate_one` | 3.99 → 1.17 (3.40×) † | 4.92 → 0.964 (5.10×) † | 3.02 → 0.285 (10.61×) † | 3.11 → 0.338 (9.22×) |
| `compose` | 2.15 → 1.73 (1.24×) † | 1.75 → 1.72 (1.02×) † | 0.930 → 0.559 (1.66×) † | 1.34 → 0.561 (2.38×) † |
| `exp` | 21.8 → 25.4 (0.86×) † | 17.7 → 19.5 (0.91×) † | 24.0 → 29.0 (0.83×) † | 19.7 → 17.5 (1.12×) † |
| `log` | 25.5 → 26.5 (0.96×) † | 25.8 → 21.1 (1.22×) † | 43.1 → 43.8 (0.98×) † | 38.1 → 25.0 (1.52×) |
| `transform_each` | 4.02 → 3.49 (1.15×) † | 3.67 → 3.42 (1.07×) † | 4.75 → 0.946 (5.02×) † | 5.02 → 1.08 (4.66×) † |

### `f64` · 1,000,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 2.29 → 2.07 (1.11×) † | 2.01 → 1.94 (1.04×) † | 1.93 → 1.65 (1.17×) † | 1.78 → 1.88 (0.95×) † |
| `rotate_one` | 3.48 → 1.30 (2.68×) † | 3.71 → 1.26 (2.94×) † | 4.31 → 0.554 (7.77×) † | 3.46 → 0.578 (5.98×) † |
| `compose` | 2.67 → 2.59 (1.03×) † | 5.08 → 2.79 (1.82×) † | 1.74 → 1.90 (0.91×) † | 1.76 → 1.85 (0.95×) † |
| `exp` | 20.4 → 19.9 (1.02×) † | 25.2 → 22.4 (1.13×) † | 23.8 → 27.2 (0.87×) | 25.9 → 21.6 (1.20×) |
| `log` | 21.8 → 29.9 (0.73×) † | 23.5 → 25.9 (0.90×) † | 42.7 → 44.3 (0.96×) | 40.9 → 26.8 (1.53×) † |
| `transform_each` | 4.00 → 3.63 (1.10×) † | 4.60 → 3.45 (1.33×) † | 15.3 → 3.52 (4.36×) † | 15.8 → 3.69 (4.27×) † |

## How to reproduce the measurements

[The benchmark](../crates/liebe-core/benches/batch.rs) runs six operations in
two layouts, at two sizes and two precisions. Each round runs all four
builds in table order, 48 cases per build. We compiled all four before
timing. On Linux x86-64, choose an available logical CPU for `cpu`.
Cargo's runner pins each benchmark to it.
To repeat a single operation, add a Criterion filter such as `'/exp/'`
or `'/log/'` just after `--`.

```sh
cpu=142
run_batch() (
    export CRITERION_HOME="$PWD/target/criterion/$1" RUSTFLAGS="$2"
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="taskset -c $cpu"
    shift 2
    cargo bench --locked -p liebe-core --bench batch "$@" -- \
        --noplot --save-baseline "$round"
)
for round in base second third; do
    run_batch plain ""
    run_batch simd "" --features simd
    run_batch native "-C target-cpu=native"
    run_batch native-simd "-C target-cpu=native" --features simd
done
```

- **Machine** — AMD EPYC 9K65 under KVM, Linux 5.15.0-190-generic,
  glibc 2.35, 2026-12-31. All runs used logical CPU 142 on a shared host
  with 256 logical CPUs. Samples of the one-minute load average taken
  every five seconds and at run boundaries ranged from 114.55 to 482.13.
- **Compiler** — `rustc 1.103.0-nightly (86e1353db 2026-12-29)`, LLVM 23.1.8,
  workspace bench profile with fat LTO and one codegen unit. Generic
  x86-64 enables SSE2. The native target also enables AVX2, AVX-512 and FMA
  on this machine.
- **Statistic** — Criterion 0.8.2 takes 20 samples per case after a 300 ms
  warm-up. Some million-element cases exceeded the one-second target
  to collect all 20 samples. For each build and case, read
  `median.point_estimate` from the three
  `target/criterion/<build>/<case>/{base,second,third}/estimates.json` files.
  Divide the median of these three estimates by the element count. Compute
  ratios before rounding.

## What the timings include

Both layouts start from the same deterministic vectors. Each rotation is the
exponential of a vector with components `3 sin(k(i + 1))` for `k ∈ {0.7, 1.3, 2.9}`.
The points use `12 sin(k(i + 1))` for `k ∈ {3.1, 0.5, 1.7}`. The timer excludes
input generation and conversion between layouts.

| Operation | Work in the timed loop |
| --- | --- |
| `rotate_each` | Apply a different quaternion to each point. |
| `rotate_one` | Apply the middle quaternion to every point. The batch builds a single matrix per call. |
| `compose` | Multiply each rotation on the right by the corresponding rotation from the reversed input. |
| `exp` | Convert rotation vectors to unit quaternions and allocate the output. |
| `log` | Convert unit quaternions to principal rotation vectors and allocate the output. |
| `transform_each` | Apply a different motor to each point. Motor `i` uses rotation `i` and the initial point `i` as its translation. |

Four operations update one working copy repeatedly. Its initial clone happens
outside the timer. For `exp` and `log`, both layouts allocate and drop the
output on every iteration. Only the batch calls wrap the input reference
in `black_box` for these two operations. The [batch implementation](../crates/liebe-core/src/batch/so3.rs)
allocates one vector per output coordinate.

The `rotate_one` scalar loop passes the quaternion through `black_box` once
per point. The batch version does so once per call. That comparison includes
the cost of this optimization barrier and the benefit of sharing a matrix.
The matrix path can round differently by a few ulps. The element-wise kernels
are [tested for bitwise agreement](../crates/liebe-core/tests/batch.rs).

`So3Batch::exp` and `So3Batch::log` use
[explicit SIMD lanes](../crates/liebe-core/src/batch/mod.rs).
With `simd` enabled, the [lane width](../crates/liebe-core/src/lanes.rs) is
128 bits for the generic build and 256 bits for the native build here. LLVM
chooses how to vectorize the other four loops, including
[`Vec3Batch::transform_each`](../crates/liebe-core/src/batch/motor.rs).
The trigonometric calls in [the shared formulas](../crates/liebe-core/src/series.rs)
still evaluate `sin_cos` and `atan2` per element.

## SIMD choices for the exponential and logarithm

**Earlier experiments.** The timings and bit comparisons below come from
a separate study with the same CPU model and compiler version. It used
CPU 73 for generic builds and CPU 145 for native builds. The tables above
report fresh measurements of the public kernels.

### Keep the scalar rounding

With `simd`, the exponential computes norms, `sinc` coefficients and
quaternion vector parts in parallel. It still calls `Scalar::sin_cos` once
per rotation. To repeat the experiment, run the three-round `batch`
benchmark with `simd` and the `'/exp/'` filter for both settings of
[`Exp::EXPLICIT_LANES`](../crates/liebe-core/src/batch/so3.rs). Each entry
is **`false` → `true`** in ns per rotation.

| Input | Generic + `simd` | Native + `simd` |
| --- | ---: | ---: |
| `f32` × 1,000 | 8.93 → 7.11 (1.26×) † | 8.79 → 6.34 (1.39×) |
| `f32` × 1,000,000 | 9.04 → 7.37 (1.23×) | 8.88 → 6.76 (1.31×) |
| `f64` × 1,000 | 16.18 → 13.33 (1.21×) | 16.63 → 12.58 (1.32×) † |
| `f64` × 1,000,000 | 16.86 → 14.18 (1.19×) | 17.28 → 13.90 (1.24×) |

### Test alternative trigonometric calls

A [separate benchmark](../crates/liebe-core/benches/transcendentals/main.rs)
uses 65,536 rotation vectors. The half angles are
`0.05 + (π − 0.1) · fract(i√2)` for `0 ≤ i < 65,536`. The inputs to every
logarithm come from scalar `So3::exp`, so errors in a trial exponential
cannot affect the logarithm comparison.

The `batch` rows time the public kernels. The other rows share a SIMD loop
with one allocation per output column. That loop uses only the closed
forms. The benchmark checks the domain before timing, excluding the small
angle branches, exact half turns and partial vectors. Compare `exp`
candidates to `exp/paired` and `log` candidates to `log/scalar` to isolate
the cost of the trigonometric calls. All times are ns per rotation with
`simd`. Here † applies to an individual timing.

| Kernel | Generic `f32` | Native `f32` | Generic `f64` | Native `f64` |
| --- | ---: | ---: | ---: | ---: |
| `exp/batch` | 6.83 † | 6.19 † | 13.94 | 12.92 |
| `exp/paired` · scalar `sin_cos` per lane | 6.68 † | 6.18 † | 13.59 | 12.86 |
| `exp/std` · SIMD `sin` and `cos` | 4.96 † | 4.15 † | 13.01 | 12.35 |
| `exp/poly` · SIMD polynomials | 3.44 | 1.33 | 8.96 | 3.15 |
| `log/batch` | 11.68 † | 10.39 † | 15.44 | 13.06 |
| `log/scalar` · scalar `atan2` per lane | 10.37 † | 9.83 | 13.76 | 12.46 † |
| `log/poly` · SIMD polynomial | 3.39 | 1.15 | 11.75 † | 3.73 |

The [polynomials](../crates/liebe-core/benches/transcendentals/series.rs)
reduce sine and cosine to `[−π/4, π/4]` and center `atan2` at 0, π/4 or π/2.
For `f32`, the Taylor polynomials for sine, cosine and arctangent have
degrees 11, 10 and 17. For `f64`, the degrees are 17, 16 and 39.
On native `f64`, they increased throughput by 4.08× for `exp` and about
3.34× for `log` in that loop. The scalar `atan2` control varied widely.
Both polynomial candidates changed the low bits of many results.
A changed result is a quaternion or vector with at least one component
whose bits differ from the corresponding scalar operation in the same
build. The errors below are maximum absolute component differences.

| Target | Changed `exp/poly` | Error | Changed `log/poly` | Error (rad) |
| --- | ---: | ---: | ---: | ---: |
| Generic `f32` | 21,994 | 1.19e−7 | 20,178 | 4.77e−7 |
| Native `f32` | 20,953 | 1.19e−7 | 19,567 | 4.77e−7 |
| Generic `f64` | 20,929 | 2.22e−16 | 17,529 | 8.88e−16 |
| Native `f64` | 20,073 | 2.22e−16 | 16,536 | 8.88e−16 |

The public kernels, the two controls and `exp/std` each had zero changed
results in all four configurations. In both binaries, `objdump -Cd` shows
one glibc `sincosf` or `sincos` call per lane in the `exp/std` loop.
Whether separate `sin` and `cos` calls fuse depends on the call site.
The library keeps the [single shared call](../crates/liebe-core/src/scalar.rs)
to preserve rounding across callers. Both polynomial candidates stay in
the benchmark.

Run the experiment with the same three-round statistic as above. The
benchmark prints the bit comparisons outside the timed loops. Pass
`-- --test` instead of the Criterion options to check the counts alone.

```sh
for round in base second third; do
    CARGO_TARGET_DIR=target/simd RUSTFLAGS="" \
        cargo bench --locked -p liebe-core --features simd --bench transcendentals \
        -- --noplot --save-baseline "$round"
    CARGO_TARGET_DIR=target/native-simd RUSTFLAGS="-C target-cpu=native" \
        cargo bench --locked -p liebe-core --features simd --bench transcendentals \
        -- --noplot --save-baseline "$round"
done
```
