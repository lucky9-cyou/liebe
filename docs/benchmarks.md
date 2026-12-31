# Benchmarks

## Sparse normal equations (liebe-optim)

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
cargo test --release -p liebe-optim --features faer --test scaling -- --ignored --nocapture
```
