# Batch kernel benchmarks

Scalar loops over array-of-structs data (`So3`, `Motor`, `Vec3`) versus
`liebe_core::batch` structure-of-arrays kernels, in ns per element (lower is
better). Each kernel is applied in place, over and over, to one working copy, so
no allocation or setup is inside the measurement.

- Machine: AMD EPYC 9K65 (Zen 5, AVX-512), shared host under load.
- Toolchain: rustc 1.103.0-nightly (86e1353db 2026-12-29), `[profile.bench]` defaults.
- Date: 2026-12-31.
- Command: `cargo bench -p liebe-core --bench batch [--features simd]`, with or
  without `RUSTFLAGS="-C target-cpu=native"`.

Configurations:

- **plain**: default target (x86-64, SSE2), `simd` off. Every kernel is a
  bounds-check-free scalar loop that LLVM autovectorizes.
- **simd**: default target, `simd` on. Kernels with `EXPLICIT_LANES` (`log`,
  `transform_each`) run on 128-bit `Simd` lanes; the rest as in plain.
- **native** / **native-simd**: the same, with `-C target-cpu=native` (256-bit
  lanes, FMA).

## Summary

Batch ns/element and speedup over the scalar loop, f32, n = 1,000 (in cache).

| op | plain | simd | native | native-simd |
| :--- | ---: | ---: | ---: | ---: |
| rotate_each | 0.63 (2.3×) | 0.64 (2.3×) | 0.18 (2.3×) | 0.19 (2.1×) |
| rotate_one | 0.44 (6.9×) | 0.44 (6.9×) | 0.09 (26.6×) | 0.10 (24.5×) |
| compose | 0.72 (2.1×) | 0.70 (2.1×) | 0.22 (1.9×) | 0.24 (1.8×) |
| exp | 5.96 (1.1×) | 6.02 (1.1×) | 4.38 (1.0×) | 4.84 (1.0×) |
| log | 15.95 (0.8×) | 12.63 (1.0×) | 19.53 (0.7×) | 10.32 (1.3×) |
| transform_each | 18.21 (0.1×) | 2.18 (1.2×) | 6.99 (0.1×) | 1.09 (0.9×) |

## Full results

### plain

| op | type | n | scalar | batch | speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rotate_each | f32 | 1,000 | 1.47 | 0.63 | 2.3× |
| rotate_one | f32 | 1,000 | 3.04 | 0.44 | 6.9× |
| compose | f32 | 1,000 | 1.50 | 0.72 | 2.1× |
| exp | f32 | 1,000 | 6.78 | 5.96 | 1.1× |
| log | f32 | 1,000 | 13.55 | 15.95 | 0.8× |
| transform_each | f32 | 1,000 | 2.58 | 18.21 | 0.1× |
| rotate_each | f32 | 1,000,000 | 1.52 | 0.68 | 2.2× |
| rotate_one | f32 | 1,000,000 | 3.07 | 0.45 | 6.8× |
| compose | f32 | 1,000,000 | 1.54 | 0.81 | 1.9× |
| exp | f32 | 1,000,000 | 6.81 | 6.25 | 1.1× |
| log | f32 | 1,000,000 | 13.47 | 16.17 | 0.8× |
| transform_each | f32 | 1,000,000 | 2.65 | 18.27 | 0.1× |
| rotate_each | f64 | 1,000 | 1.76 | 1.25 | 1.4× |
| rotate_one | f64 | 1,000 | 3.05 | 0.88 | 3.5× |
| compose | f64 | 1,000 | 1.73 | 1.42 | 1.2× |
| exp | f64 | 1,000 | 18.52 | 12.96 | 1.4× |
| log | f64 | 1,000 | 14.88 | 17.56 | 0.8× |
| transform_each | f64 | 1,000 | 3.36 | 18.13 | 0.2× |
| rotate_each | f64 | 1,000,000 | 1.83 | 1.59 | 1.1× |
| rotate_one | f64 | 1,000,000 | 3.09 | 0.93 | 3.3× |
| compose | f64 | 1,000,000 | 1.81 | 1.76 | 1.0× |
| exp | f64 | 1,000,000 | 18.53 | 13.37 | 1.4× |
| log | f64 | 1,000,000 | 15.43 | 18.26 | 0.8× |
| transform_each | f64 | 1,000,000 | 3.49 | 18.22 | 0.2× |

### simd

| op | type | n | scalar | batch | speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rotate_each | f32 | 1,000 | 1.48 | 0.64 | 2.3× |
| rotate_one | f32 | 1,000 | 3.05 | 0.44 | 6.9× |
| compose | f32 | 1,000 | 1.50 | 0.70 | 2.1× |
| exp | f32 | 1,000 | 6.61 | 6.02 | 1.1× |
| log | f32 | 1,000 | 13.20 | 12.63 | 1.0× |
| transform_each | f32 | 1,000 | 2.57 | 2.18 | 1.2× |
| rotate_each | f32 | 1,000,000 | 1.52 | 0.68 | 2.2× |
| rotate_one | f32 | 1,000,000 | 3.05 | 0.44 | 6.9× |
| compose | f32 | 1,000,000 | 1.58 | 0.79 | 2.0× |
| exp | f32 | 1,000,000 | 6.81 | 6.17 | 1.1× |
| log | f32 | 1,000,000 | 13.45 | 13.20 | 1.0× |
| transform_each | f32 | 1,000,000 | 2.65 | 2.24 | 1.2× |
| rotate_each | f64 | 1,000 | 1.81 | 1.25 | 1.4× |
| rotate_one | f64 | 1,000 | 3.05 | 0.88 | 3.5× |
| compose | f64 | 1,000 | 1.71 | 1.39 | 1.2× |
| exp | f64 | 1,000 | 18.36 | 12.99 | 1.4× |
| log | f64 | 1,000 | 14.87 | 15.96 | 0.9× |
| transform_each | f64 | 1,000 | 3.36 | 4.34 | 0.8× |
| rotate_each | f64 | 1,000,000 | 1.84 | 1.62 | 1.1× |
| rotate_one | f64 | 1,000,000 | 3.09 | 0.91 | 3.4× |
| compose | f64 | 1,000,000 | 2.32 | 1.90 | 1.2× |
| exp | f64 | 1,000,000 | 18.75 | 13.43 | 1.4× |
| log | f64 | 1,000,000 | 15.64 | 16.41 | 1.0× |
| transform_each | f64 | 1,000,000 | 3.60 | 4.68 | 0.8× |

### native

| op | type | n | scalar | batch | speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rotate_each | f32 | 1,000 | 0.41 | 0.18 | 2.3× |
| rotate_one | f32 | 1,000 | 2.48 | 0.09 | 26.6× |
| compose | f32 | 1,000 | 0.42 | 0.22 | 1.9× |
| exp | f32 | 1,000 | 4.49 | 4.38 | 1.0× |
| log | f32 | 1,000 | 13.63 | 19.53 | 0.7× |
| transform_each | f32 | 1,000 | 0.99 | 6.99 | 0.1× |
| rotate_each | f32 | 1,000,000 | 0.57 | 0.66 | 0.9× |
| rotate_one | f32 | 1,000,000 | 2.49 | 0.13 | 18.5× |
| compose | f32 | 1,000,000 | 0.63 | 0.68 | 0.9× |
| exp | f32 | 1,000,000 | 4.89 | 4.75 | 1.0× |
| log | f32 | 1,000,000 | 13.90 | 19.94 | 0.7× |
| transform_each | f32 | 1,000,000 | 1.26 | 7.63 | 0.2× |
| rotate_each | f64 | 1,000 | 0.77 | 0.42 | 1.8× |
| rotate_one | f64 | 1,000 | 2.48 | 0.23 | 10.8× |
| compose | f64 | 1,000 | 0.86 | 0.48 | 1.8× |
| exp | f64 | 1,000 | 12.61 | 12.32 | 1.0× |
| log | f64 | 1,000 | 14.98 | 19.02 | 0.8× |
| transform_each | f64 | 1,000 | 2.93 | 7.09 | 0.4× |
| rotate_each | f64 | 1,000,000 | 1.26 | 1.36 | 0.9× |
| rotate_one | f64 | 1,000,000 | 2.56 | 0.45 | 5.6× |
| compose | f64 | 1,000,000 | 1.47 | 1.83 | 0.8× |
| exp | f64 | 1,000,000 | 13.09 | 13.83 | 0.9× |
| log | f64 | 1,000,000 | 15.41 | 19.51 | 0.8× |
| transform_each | f64 | 1,000,000 | 12.60 | 8.63 | 1.5× |

### native-simd

| op | type | n | scalar | batch | speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rotate_each | f32 | 1,000 | 0.41 | 0.19 | 2.1× |
| rotate_one | f32 | 1,000 | 2.48 | 0.10 | 24.5× |
| compose | f32 | 1,000 | 0.42 | 0.24 | 1.8× |
| exp | f32 | 1,000 | 4.70 | 4.84 | 1.0× |
| log | f32 | 1,000 | 13.63 | 10.32 | 1.3× |
| transform_each | f32 | 1,000 | 0.98 | 1.09 | 0.9× |
| rotate_each | f32 | 1,000,000 | 0.49 | 0.41 | 1.2× |
| rotate_one | f32 | 1,000,000 | 2.49 | 0.14 | 18.0× |
| compose | f32 | 1,000,000 | 0.54 | 0.61 | 0.9× |
| exp | f32 | 1,000,000 | 5.04 | 5.15 | 1.0× |
| log | f32 | 1,000,000 | 13.92 | 12.23 | 1.1× |
| transform_each | f32 | 1,000,000 | 1.23 | 1.46 | 0.8× |
| rotate_each | f64 | 1,000 | 0.78 | 0.41 | 1.9× |
| rotate_one | f64 | 1,000 | 2.48 | 0.18 | 13.8× |
| compose | f64 | 1,000 | 0.87 | 0.49 | 1.8× |
| exp | f64 | 1,000 | 12.59 | 12.48 | 1.0× |
| log | f64 | 1,000 | 14.94 | 13.17 | 1.1× |
| transform_each | f64 | 1,000 | 2.94 | 2.21 | 1.3× |
| rotate_each | f64 | 1,000,000 | 1.18 | 1.24 | 1.0× |
| rotate_one | f64 | 1,000,000 | 2.49 | 0.37 | 6.7× |
| compose | f64 | 1,000,000 | 1.42 | 1.63 | 0.9× |
| exp | f64 | 1,000,000 | 12.66 | 13.44 | 0.9× |
| log | f64 | 1,000,000 | 15.38 | 13.62 | 1.1× |
| transform_each | f64 | 1,000,000 | 8.94 | 3.05 | 2.9× |

## Findings

- **Bounds checks were the bottleneck.** The first version indexed columns by
  offset and ran 14 bounds checks per chunk, so even 8-lane SIMD only reached
  1.1–1.2× over scalar, and the width-1 path ran 3–4× slower than scalar.
  Splitting the columns with `as_chunks` and asserting equal lengths once removed
  every check (the wide loop went from 851 to 229 lines of assembly) and let LLVM
  autovectorize the width-1 loops.
- **One transform for many points is the big win:** 7–27× via the 3×3 matrix
  (`rotate_one`; `transform` is the same kernel with a translation).
- **Element-wise rotation and composition:** about 2× in cache. At n = 10⁶ they
  are memory-bound, and the SoA layout's extra streams make them roughly equal to
  AoS.
- **`exp`/`log` are bound by per-lane `sin`/`cos`/`atan2`.** Explicit lanes help
  `log` (its hemisphere selects block autovectorization); `exp` stays at about 1×.
  A vectorized polynomial `sin`/`cos`/`atan2` is the next step for both.
- **`transform_each` needs `simd`.** It reads 11 columns, more than LLVM's runtime
  alias-check budget, so the plain build stays scalar and runs 3–7× slower than
  the AoS loop. With `simd` it reaches 0.8–2.9×. Plain builds can raise the
  budget with `-C llvm-args=-runtime-memory-check-threshold=32`.
- **Explicit lanes lose on short branch-free kernels.** On `compose` and
  `rotate_each`, LLVM's own vectorization (it picks the width and unrolls) beats
  hand-written 256-bit lanes, hence `EXPLICIT_LANES = false` for them.
- **512-bit lanes measured no faster than 256-bit** on this machine.
