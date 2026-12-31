# Batch kernel benchmarks

Applying a different motor to each of one million `f32` points took
**1.65 ns per point** with `Vec3Batch::transform_each` and **2.66 ns**
in the scalar loop. These are medians for generic x86-64 with default
features. The [benchmark](../crates/liebe-core/benches/batch.rs) starts with data already
in each layout.

At 1,000 points the result varied with load on this shared EPYC host.
The three batch runs took 1.41, 1.41 and 5.29 ns per point. The scalar
runs took 2.58, 2.58 and 4.87 ns. The faster layout changed in the third
run, so measure with the batch size and load expected in your application.

- **One rotation for many points.** `rotate_one` had the largest measured
  speedup. The batch reuses one matrix. The scalar reference also pays for
  an optimization barrier per point, so the ratio depends on the benchmark.
- **One rotation per point.** At one million points the generic `f32`
  batch measured 1.82× the scalar throughput. On the native target the
  ratio was 0.98×.
- **Exponential and logarithm.** For 1,000 `f32` rotations in the native
  build, the batch logarithm took 14.0 ns per element with default features
  and 10.1 ns with `simd`. The batch exponential took 8.71 and 6.34 ns
  respectively. [The SIMD experiment](#simd-choices-for-the-exponential-and-logarithm)
  compares the speed and rounding of three trigonometric alternatives.

## Results

Each cell shows **scalar → batch** in nanoseconds per element, followed by
**scalar time / batch time**. A ratio above 1 favors the batch. The scalar
loop processes an array of structs. The batch stores a separate array for
each coordinate. LLVM can vectorize both loops.

A † marks a pair where the fastest and slowest of three runs differed by
more than 20% of the median for either measurement. This affected 51 of the
96 pairs. Treat those ratios as approximate, especially when comparing two
compiler configurations that execute the same kernel.

### `f32` · 1,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 1.50 → 0.632 (2.37×) † | 1.49 → 0.630 (2.36×) † | 0.401 → 0.227 (1.77×) † | 0.393 → 0.227 (1.73×) † |
| `rotate_one` | 3.34 → 0.443 (7.55×) † | 3.32 → 0.448 (7.41×) † | 2.46 → 0.103 (23.82×) † | 2.45 → 0.100 (24.42×) † |
| `compose` | 1.48 → 0.706 (2.10×) † | 1.49 → 0.708 (2.10×) † | 0.431 → 0.237 (1.82×) † | 0.425 → 0.245 (1.74×) † |
| `exp` | 8.38 → 8.94 (0.94×) | 8.41 → 7.11 (1.18×) † | 8.09 → 8.71 (0.93×) | 8.12 → 6.34 (1.28×) |
| `log` | 14.2 → 15.4 (0.92×) † | 14.0 → 12.4 (1.13×) | 13.9 → 14.0 (0.99×) | 13.9 → 10.1 (1.37×) |
| `transform_each` | 2.58 → 1.41 (1.83×) † | 2.58 → 1.41 (1.83×) † | 0.995 → 0.351 (2.83×) † | 0.979 → 0.349 (2.81×) † |

### `f32` · 1,000,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 1.58 → 0.864 (1.82×) † | 1.57 → 0.874 (1.80×) † | 0.617 → 0.632 (0.98×) † | 0.618 → 0.649 (0.95×) |
| `rotate_one` | 3.07 → 0.449 (6.84×) † | 3.08 → 0.450 (6.84×) † | 2.47 → 0.149 (16.58×) † | 2.46 → 0.145 (17.02×) † |
| `compose` | 1.62 → 0.934 (1.74×) † | 1.59 → 0.963 (1.65×) † | 0.721 → 0.763 (0.94×) | 0.709 → 0.798 (0.89×) † |
| `exp` | 8.37 → 9.02 (0.93×) | 8.51 → 7.37 (1.15×) | 8.10 → 8.81 (0.92×) | 8.11 → 6.76 (1.20×) |
| `log` | 14.4 → 14.6 (0.98×) | 14.3 → 13.2 (1.08×) | 14.2 → 14.5 (0.98×) † | 14.2 → 12.0 (1.18×) |
| `transform_each` | 2.66 → 1.65 (1.62×) | 2.69 → 1.62 (1.66×) | 1.29 → 1.18 (1.09×) | 1.30 → 1.18 (1.10×) |

### `f64` · 1,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 1.77 → 1.25 (1.42×) | 1.78 → 1.26 (1.41×) | 0.762 → 0.390 (1.95×) | 0.753 → 0.402 (1.87×) |
| `rotate_one` | 3.06 → 0.878 (3.48×) | 3.07 → 0.877 (3.50×) | 2.43 → 0.221 (10.98×) † | 2.48 → 0.218 (11.38×) † |
| `compose` | 1.70 → 1.40 (1.21×) | 1.70 → 1.40 (1.21×) | 0.856 → 0.492 (1.74×) | 0.849 → 0.497 (1.71×) † |
| `exp` | 15.6 → 16.0 (0.98×) | 15.7 → 13.3 (1.17×) | 15.9 → 16.3 (0.98×) | 15.9 → 12.6 (1.27×) |
| `log` | 15.8 → 16.5 (0.96×) † | 15.8 → 16.0 (0.99×) | 15.2 → 16.3 (0.93×) | 15.3 → 13.6 (1.12×) |
| `transform_each` | 6.09 → 5.01 (1.22×) † | 3.38 → 4.93 (0.69×) † | 2.99 → 0.809 (3.69×) † | 4.28 → 0.708 (6.04×) † |

### `f64` · 1,000,000 elements

| Kernel | Generic | Generic + `simd` | Native | Native + `simd` |
| --- | ---: | ---: | ---: | ---: |
| `rotate_each` | 1.85 → 2.63 (0.70×) † | 1.84 → 2.00 (0.92×) † | 1.29 → 1.34 (0.96×) † | 1.33 → 1.35 (0.99×) † |
| `rotate_one` | 3.10 → 0.973 (3.18×) † | 3.16 → 0.926 (3.41×) † | 2.51 → 0.538 (4.67×) † | 2.50 → 0.468 (5.34×) † |
| `compose` | 2.02 → 1.97 (1.03×) † | 1.81 → 1.94 (0.93×) † | 1.49 → 1.56 (0.95×) † | 1.38 → 1.62 (0.85×) |
| `exp` | 16.0 → 17.2 (0.93×) | 15.9 → 14.2 (1.12×) | 16.3 → 17.0 (0.96×) | 16.3 → 13.9 (1.17×) |
| `log` | 16.4 → 17.4 (0.94×) | 16.4 → 16.5 (0.99×) | 15.7 → 17.2 (0.91×) | 15.7 → 14.5 (1.08×) |
| `transform_each` | 5.56 → 3.08 (1.80×) † | 3.52 → 3.36 (1.05×) † | 12.8 → 2.54 (5.03×) † | 12.9 → 2.47 (5.23×) |

## How to reproduce the measurements

[The benchmark](../crates/liebe-core/benches/batch.rs) runs six operations at
two sizes and two precisions. Each configuration runs 48 cases three times
with the workspace bench profile (fat LTO, one codegen unit). The commands
below use one target directory per configuration. To repeat only the
exponential or logarithm measurements, insert the Criterion filter
`'/exp/'` or `'/log/'` just after `--`.

```sh
run_batch() (
    export CARGO_TARGET_DIR="$PWD/target/$1"
    export RUSTFLAGS="$2"
    shift 2
    for round in base second third; do
        cargo bench --locked -p liebe-core --bench batch "$@" -- --noplot --save-baseline "$round"
    done
)
run_batch plain ""
run_batch simd "" --features simd
run_batch native "-C target-cpu=native"
run_batch native-simd "-C target-cpu=native" --features simd
```

- **Machine** — AMD EPYC 9K65 under KVM, Linux 5.15.0-190-generic, 2026-12-31.
  The `exp` and `log` rows and the experiments below used `taskset` on CPU 73
  for generic builds and CPU 145 for native builds, with glibc 2.35.
  For the other rows the four configurations ran concurrently on CPUs
  9, 41, 73 and 111 in command order. The commands above run sequentially
  so they also work on smaller machines.
- **Compiler** — `rustc 1.103.0-nightly (86e1353db 2026-12-29)`, LLVM 23.1.8.
  The generic x86-64 target enables SSE2. The native target also enables
  AVX2, AVX-512 and FMA on this machine.
- **Statistic** — Criterion 0.8.2 takes 20 samples per case after a 300 ms
  warm-up, targeting one second of measurement. For each configuration and
  case, read `median.point_estimate` from the three
  `criterion/…/{base,second,third}/estimates.json` files. Divide the median
  of those three estimates by the number of elements. Speedups use the
  unrounded values.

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

### Keep the scalar rounding

With `simd`, the exponential now computes norms, `sinc` coefficients and
quaternion vector parts in parallel. It still calls `Scalar::sin_cos` once
per rotation. Repeat the three-round `batch` benchmark with `simd` and
the `'/exp/'` filter for each setting of the lane flag. Set
[`Exp::EXPLICIT_LANES`](../crates/liebe-core/src/batch/so3.rs) to `false`
for the previous implementation and `true` for the current one. Each entry
is **previous → current** in ns per rotation.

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
