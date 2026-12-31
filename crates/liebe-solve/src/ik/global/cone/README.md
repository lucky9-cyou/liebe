# The conic step in global IK

The private [solver](clarabel.rs) adapts the predictor and corrector in
[Clarabel.rs 0.11.1](https://github.com/oxfordcontrol/Clarabel.rs/tree/25540f559592068d0c8a80e46ded1b21760212a1)
for one problem. In each joint box it minimizes `t` subject to
`(t, a + Bx) ∈ Q₁₃` and `1 ± xᵢ ≥ 0`. The twelve coordinates are the
entries of a 3 × 4 pose residual. Both primal and dual starting points
are strictly feasible. Eliminating the epigraph and paired bound
variables gives one system with as many unknowns as joints. Both steps
reuse a Householder QR factorization of the whitened columns stacked
with the diagonal bound factors. This avoids squaring the condition
number at nearly parallel joints.

The solver proposes a direction and joint coordinates. The [interval
envelope](../envelope.rs) recomputes the bound independently. An early
stop can cost more subdivisions. It cannot certify a box by itself.

## Maintenance and attribution

The source is adapted from the 0.11.1 release of the
[Clarabel package](https://crates.io/crates/clarabel/0.11.1).
The original archive has SHA-256
`d950c870fad4feed732bc3f7da489d223ba3911eac0522e6512eed7e659cfafe`.
The adapted file identifies the original modules and the local changes.
Retain the [Apache 2.0 license](LICENSE.md) and attribution when
redistributing it. Changes to the solver live in this repository.

Please cite Paul J. Goulart and Yuwen Chen,
[Clarabel: An interior-point solver for conic programs with quadratic
objectives](https://arxiv.org/abs/2405.12762), 2024. See [BibTeX](CITATION.bib).

Run the unit and integration checks from the repository root.

```bash
cargo test -p liebe-solve --no-default-features --features clarabel --lib ik::global
cargo test -p liebe-solve --no-default-features --features clarabel --test global_ik
```
