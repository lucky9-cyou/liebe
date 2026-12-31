#!/usr/bin/env python3
"""Generates the 3D conformal geometric algebra R(4,1) tables for Lean and Rust.

The algebra is built directly on the null basis {e1, e2, e3, e0, ei} (ei = e∞) with the
bilinear form e_i·e_j = δ_ij (i, j ≤ 3), e0·ei = −1 and e0² = ei² = 0, through the Chevalley
recursion `v B = v⌋B + v∧B`. The form is integral, so every product of storage blades has
integer coefficients and the tables need no division.

Nothing here is trusted: `LiebeProofs/Cga.lean` proves that the emitted geometric product is
associative, that the generators satisfy the form, and that each storage element is the
generator word of `docs/decisions.md`; `crates/liebe-core/tests/cga.rs` checks the Rust kernels
against an independent product on the orthonormal basis {e1, e2, e3, e+, e−}.

Run from `proofs/`:
- `python3 gen/cga.py lean > LiebeProofs/Cga/Algebra.lean`
- `python3 gen/cga.py rust > ../crates/liebe-core/src/cga/kernel.rs`
"""

import sys
from fractions import Fraction
from functools import lru_cache

# Generators, in canonical order: 0..2 = e1..e3, 3 = e0, 4 = ei.
GEN = ["1", "2", "3", "0", "i"]
E0, EI = 3, 4


def form(a, b):
    if a == b:
        return 1 if a < 3 else 0
    return -1 if {a, b} == {E0, EI} else 0


# Storage basis in the field order of `docs/decisions.md`, as generator words (wedge order).
BASIS = [
    ("s", ""),
    ("e1", "1"), ("e2", "2"), ("e3", "3"), ("e0", "0"), ("ei", "i"),
    ("e23", "23"), ("e31", "31"), ("e12", "12"),
    ("e1i", "1i"), ("e2i", "2i"), ("e3i", "3i"),
    ("e01", "01"), ("e02", "02"), ("e03", "03"),
    ("e0i", "0i"),
    ("e123", "123"),
    ("e23i", "23i"), ("e31i", "31i"), ("e12i", "12i"),
    ("e023", "023"), ("e031", "031"), ("e012", "012"),
    ("e10i", "10i"), ("e20i", "20i"), ("e30i", "30i"),
    ("e0123", "0123"),
    ("e123i", "123i"),
    ("e230i", "230i"), ("e310i", "310i"), ("e120i", "120i"),
    ("e1230i", "1230i"),
]
NAMES = [n for n, _ in BASIS]
N = len(BASIS)
GRADE = [len(w) for _, w in BASIS]
assert N == 32


def word(w):
    return tuple(GEN.index(c) for c in w)


def sort_sign(t):
    """(sign, sorted tuple) of a word of distinct generators."""
    t, sign = list(t), 1
    for i in range(len(t)):
        for j in range(len(t) - 1 - i):
            if t[j] > t[j + 1]:
                t[j], t[j + 1] = t[j + 1], t[j]
                sign = -sign
    return sign, tuple(t)


def add(acc, blade, c):
    if c:
        acc[blade] = acc.get(blade, 0) + c
        if acc[blade] == 0:
            del acc[blade]


def wedge_vec(g, blade):
    """g ∧ blade for a sorted blade: dict."""
    if g in blade:
        return {}
    k = sum(1 for b in blade if b < g)
    return {tuple(sorted(blade + (g,))): (-1) ** k}


def contract_vec(g, blade):
    """g ⌋ blade = Σ (−1)^k (g·b_k) blade∖b_k."""
    out = {}
    for k, b in enumerate(blade):
        c = form(g, b)
        if c:
            add(out, blade[:k] + blade[k + 1:], (-1) ** k * c)
    return out


def vec_mul(g, mv):
    out = {}
    for blade, c in mv.items():
        for part in (contract_vec(g, blade), wedge_vec(g, blade)):
            for b, d in part.items():
                add(out, b, c * d)
    return out


@lru_cache(maxsize=None)
def blade_mul(a, b):
    """Geometric product of two sorted outer-basis blades, as a frozen dict."""
    if not a:
        return tuple(sorted({b: 1}.items()))
    g, rest = a[0], a[1:]
    # a = g ∧ rest = g rest − g⌋rest, so a b = g (rest b) − (g⌋rest) b.
    out = vec_mul(g, dict(blade_mul(rest, b)))
    for blade, c in contract_vec(g, rest).items():
        for bb, d in blade_mul(blade, b):
            add(out, bb, -c * d)
    return tuple(sorted(out.items()))


STORAGE = {}  # sorted blade -> (index, sign of the storage element w.r.t. the sorted blade)
for idx, (_, w) in enumerate(BASIS):
    sign, blade = sort_sign(word(w))
    STORAGE[blade] = (idx, sign)
assert len(STORAGE) == N


def storage_product(i, j, outer=False):
    """basis_i * basis_j as {k: coefficient} in storage coordinates."""
    si, bi = sort_sign(word(BASIS[i][1]))
    sj, bj = sort_sign(word(BASIS[j][1]))
    if outer:
        if set(bi) & set(bj):
            return {}
        s, b = sort_sign(bi + bj)
        k, sk = STORAGE[b]
        return {k: s * si * sj * sk}
    out = {}
    for blade, c in blade_mul(bi, bj):
        k, sk = STORAGE[blade]
        add(out, k, c * si * sj * sk)
    return out


GP = [[storage_product(i, j) for j in range(N)] for i in range(N)]
OP = [[storage_product(i, j, outer=True) for j in range(N)] for i in range(N)]
PSEUDO = N - 1


def reverse_sign(k):
    return -1 if GRADE[k] % 4 in (2, 3) else 1


def involute_sign(k):
    return -1 if GRADE[k] % 2 else 1


def times_pseudo(right_inverse):
    """Linear map x ↦ x I⁻¹ (or x I): {k: [(j, c)]} with result_k = Σ c x_j."""
    # I² = −1, so I⁻¹ = −I.
    factor = -1 if right_inverse else 1
    out = {k: [] for k in range(N)}
    for j in range(N):
        for k, c in GP[j][PSEUDO].items():
            out[k].append((j, factor * c))
    return out


# ---- index sets ---------------------------------------------------------------------------

G = {g: [k for k in range(N) if GRADE[k] == g] for g in range(6)}
EVEN = G[0] + G[2] + G[4]
ODD = G[1] + G[3] + G[5]


def bilinear(a_idx, b_idx, o_idx, table):
    """{o: [(coefficient, i, j)]} over local positions."""
    terms = {o: [] for o in range(len(o_idx))}
    for ia, i in enumerate(a_idx):
        for jb, j in enumerate(b_idx):
            for k, c in table[i][j].items():
                if k in o_idx:
                    terms[o_idx.index(k)].append((c, ia, jb))
                elif c:
                    terms.setdefault(("leak", k), []).append((c, ia, jb))
    return terms


# ---- Rust ---------------------------------------------------------------------------------


def rust_sum(terms, a="a", b="b"):
    parts = []
    for c, i, j in terms:
        mono = f"{a}[{i}] * {b}[{j}]" if b is not None else f"{a}[{i}]"
        if abs(c) == 1:
            parts.append(("+ " if c > 0 else "- ") + mono)
        else:
            parts.append(("+ " if c > 0 else "- ") + f"S::lit({float(abs(c))}) * {mono}")
    if not parts:
        return "S::ZERO"
    text = " ".join(parts)
    return text[2:] if text.startswith("+ ") else "-" + text[2:]


KERNELS = [
    # name, doc, a, b, out, table
    ("wedge_1_1", "Outer product of two vectors (grade 2).", G[1], G[1], G[2], OP),
    ("wedge_2_1", "Outer product of a bivector and a vector (grade 3).", G[2], G[1], G[3], OP),
    ("wedge_3_1", "Outer product of a trivector and a vector (grade 4).", G[3], G[1], G[4], OP),
    ("even_even", "Geometric product of two even elements.", EVEN, EVEN, EVEN, GP),
    ("even_vector", "Geometric product of an even element and a vector (odd layout).", EVEN, G[1], ODD, GP),
    ("even_bivector", "Geometric product of an even element and a bivector (even layout).", EVEN, G[2], EVEN, GP),
    ("even_trivector", "Geometric product of an even element and a trivector (odd layout).", EVEN, G[3], ODD, GP),
    ("odd_even_1", "Grade-1 part of an odd element times an even one.", ODD, EVEN, G[1], GP),
    ("even_even_2", "Grade-2 part of the product of two even elements.", EVEN, EVEN, G[2], GP),
    ("odd_even_3", "Grade-3 part of an odd element times an even one.", ODD, EVEN, G[3], GP),
    ("vector_vector", "Geometric product of two vectors (even layout).", G[1], G[1], EVEN, GP),
    ("even_vector_1", "Grade-1 part of an even element times a vector.", EVEN, G[1], G[1], GP),
    ("trivector_vector", "Geometric product of a trivector and a vector (even layout).", G[3], G[1], EVEN, GP),
    ("even_trivector_1", "Grade-1 part of an even element times a trivector.", EVEN, G[3], G[1], GP),
    ("bivector_vector_1", "Grade-1 part of a bivector times a vector.", G[2], G[1], G[1], GP),
    ("vector_bivector_1", "Grade-1 part of a vector times a bivector: the left contraction.", G[1], G[2], G[1], GP),
    ("vector_trivector_2", "Grade-2 part of a vector times a trivector: the left contraction.", G[1], G[3], G[2], GP),
    ("bivector_bivector_0", "Scalar part of the product of two bivectors.", G[2], G[2], G[0], GP),
    ("trivector_trivector_0", "Scalar part of the product of two trivectors.", G[3], G[3], G[0], GP),
]

# (inverse, grade): `x I⁻¹` is the IPNS form of an OPNS object, `x I` the other way.
DUALS = [(True, 2), (True, 3), (True, 4), (False, 1), (False, 2), (False, 3)]


def emit_rust():
    out = []
    w = out.append
    w("//! Generated by `proofs/gen/cga.py rust` — do not edit by hand.")
    w("//!")
    w("//! Expanded products of `R(4,1)` on the null basis, one function per pair of grade blocks.")
    w("//! Layouts are the storage orders of `docs/decisions.md`: grade 1 `[e1, e2, e3, e0, ei]`,")
    w("//! grade 2 `[e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i]`, grade 3 `[e123, e23i, e31i,")
    w("//! e12i, e023, e031, e012, e10i, e20i, e30i]`, grade 4 `[e0123, e123i, e230i, e310i, e120i]`;")
    w("//! even elements are `[s; grade 2; grade 4]` and odd ones `[grade 1; grade 3; e1230i]`.")
    w("//! `tests/cga.rs` checks every kernel against an independent orthonormal-basis product.")
    w("")
    w("#![allow(clippy::all, clippy::pedantic, clippy::nursery)]")
    w("")
    w("use crate::Scalar;")
    w("")
    for name, doc, a_idx, b_idx, o_idx, table in KERNELS:
        terms = bilinear(a_idx, b_idx, o_idx, table)
        assert not any(isinstance(k, tuple) for k in terms if terms[k]) or name.endswith(("_0", "_1", "_2", "_3")), name
        w(f"/// {doc}")
        w("#[inline]")
        w(f"pub(crate) fn {name}<S: Scalar>(a: &[S; {len(a_idx)}], b: &[S; {len(b_idx)}]) -> [S; {len(o_idx)}] {{")
        w("    [")
        for o in range(len(o_idx)):
            w(f"        {rust_sum(terms[o])},")
        w("    ]")
        w("}")
        w("")
    for inverse, g in DUALS:
        h = 5 - g
        name = f"{'dual' if inverse else 'undual'}_{g}"
        m = times_pseudo(inverse)
        w(f"/// `x {'I⁻¹' if inverse else 'I'}` of a grade-{g} element (grade {h}).")
        w("#[inline]")
        w(f"pub(crate) fn {name}<S: Scalar>(a: &[S; {len(G[g])}]) -> [S; {len(G[h])}] {{")
        w("    [")
        for k in G[h]:
            terms = [(c, G[g].index(j), None) for j, c in m[k] if j in G[g]]
            w(f"        {rust_sum(terms, b=None)},")
        w("    ]")
        w("}")
        w("")
    rev = [reverse_sign(k) for k in EVEN]
    w("/// Reversion of an even element: grade 2 changes sign.")
    w("#[inline]")
    w("pub(crate) fn reverse_even<S: Scalar>(a: &[S; 16]) -> [S; 16] {")
    w("    [")
    for i, s in enumerate(rev):
        w(f"        {'' if s > 0 else '-'}a[{i}],")
    w("    ]")
    w("}")
    return "\n".join(out) + "\n"


# ---- Lean ---------------------------------------------------------------------------------


def lean_sum(terms):
    parts = []
    for c, i, j in terms:
        mono = f"a.{NAMES[i]} * b.{NAMES[j]}"
        if abs(c) != 1:
            mono = f"{abs(c)} * {mono}"
        parts.append(("+ " if c > 0 else "- ") + mono)
    if not parts:
        return "0"
    text = " ".join(parts)
    return text[2:] if text.startswith("+ ") else "-" + text[2:]


def emit_lean():
    out = []
    w = out.append
    w("/-! Generated by `gen/cga.py lean` — do not edit by hand.")
    w("")
    w("3D conformal geometric algebra `R(4,1)` on the null basis `{e1, e2, e3, e0, ei}` over a")
    w("commutative ring, with `e0 · ei = −1` and `e0² = ei² = 0`. Field order follows")
    w("`docs/decisions.md`; each field is the coefficient of the outer product of its generator")
    w("word (`e0i = e0 ∧ ei`, `e31 = e3 ∧ e1`, …). -/")
    w("")
    w("namespace Liebe.Cga")
    w("")
    w("/-- A multivector of `R(4,1)`, one coefficient per storage basis element. -/")
    w("@[ext] structure MV (α : Type) where")
    for n in NAMES:
        w(f"  {n} : α")
    w("")
    w("variable {α : Type} [Lean.Grind.CommRing α]")
    w("")
    w("namespace MV")
    w("")

    def structure(exprs):
        lines = ["  {"]
        for n, e in zip(NAMES, exprs):
            lines.append(f"    {n} := {e}")
        lines.append("  }")
        return "\n".join(lines)

    w("/-- The zero multivector. -/")
    w("def zero : MV α := ⟨" + ", ".join("0" for _ in NAMES) + "⟩")
    w("instance : Zero (MV α) := ⟨zero⟩")
    w("theorem zero_def : (0 : MV α) = zero := rfl")
    w("")
    for op, sym, doc in (("add", "+", "sum"), ("sub", "-", "difference")):
        w(f"/-- Componentwise {doc}. -/")
        w(f"def {op} (a b : MV α) : MV α :=")
        w(structure([f"a.{n} {sym} b.{n}" for n in NAMES]))
        w(f"instance : {op.capitalize()} (MV α) := ⟨{op}⟩")
        w("")
    w("/-- Componentwise negation. -/")
    w("def neg (a : MV α) : MV α :=")
    w(structure([f"-a.{n}" for n in NAMES]))
    w("instance : Neg (MV α) := ⟨neg⟩")
    w("")
    w("/-- Scalar multiple `k a`. -/")
    w("def smul (k : α) (a : MV α) : MV α :=")
    w(structure([f"k * a.{n}" for n in NAMES]))
    w("instance : HMul α (MV α) (MV α) := ⟨smul⟩")
    w("")
    for name, doc, table in (("gp", "The geometric product.", GP),
                             ("wedge", "The outer product `a ∧ b`: meet of IPNS objects.", OP)):
        full = bilinear(list(range(N)), list(range(N)), list(range(N)), table)
        w(f"/-- {doc} -/")
        w(f"def {name} (a b : MV α) : MV α :=")
        w(structure([lean_sum(full[k]) for k in range(N)]))
        if name == "gp":
            w("instance : Mul (MV α) := ⟨gp⟩")
        w("")
    w("/-- Reversion `ã`: grade signs `(+, +, −, −, +, +)`. -/")
    w("def reverse (a : MV α) : MV α :=")
    w(structure([f"{'-' if reverse_sign(k) < 0 else ''}a.{n}" for k, n in enumerate(NAMES)]))
    w("")
    w("/-- Grade involution `â = (−1)ᵏ a` on grade `k`. -/")
    w("def involute (a : MV α) : MV α :=")
    w(structure([f"{'-' if involute_sign(k) < 0 else ''}a.{n}" for k, n in enumerate(NAMES)]))
    w("")
    w("/-- Basis multivector: coefficient `1` on one storage element. -/")
    for n in NAMES:
        w(f"def {n}' : MV α := {{ (0 : MV α) with {n} := 1 }}")
    w("")
    w("end MV")
    w("")
    w("end Liebe.Cga")
    return "\n".join(out) + "\n"


ZERO = "zero_mul', mul_zero', add_zero', zero_add', sub_zero', neg_zero'"


def emit_assoc():
    """Associativity of the 32-component product, one basis component of `a` at a time.

    `(a b) c = a (b c)` in one piece exceeds what `grind`'s ring solver accepts. Since the product
    is linear in its first argument, it suffices to split `a` into its components: each
    `assoc_<name>` is small, and `gp_assoc` reassembles them through left distributivity.
    """
    out = []
    w = out.append
    w("import LiebeProofs.Cga.Algebra")
    w("")
    w("/-! Generated by `gen/cga.py assoc` — do not edit by hand.")
    w("")
    w("Associativity of `MV.gp`, proven one basis component of the first factor at a time. -/")
    w("")
    w("namespace Liebe.Cga.MV")
    w("")
    w("variable {α : Type} [Lean.Grind.CommRing α]")
    w("")
    w("-- Unfolding `gp` twice builds terms with ~10⁵ zero products before `simp` prunes them.")
    w("set_option maxHeartbeats 20000000")
    w("set_option linter.unusedSimpArgs false")
    w("")
    w("/-- The `k`-th component of `a` alone. -/")
    for n in NAMES:
        w(f"def only_{n} (a : MV α) : MV α := {{ (0 : MV α) with {n} := a.{n} }}")
    w("")
    w("theorem add_eq (a b : MV α) : a + b = add a b := rfl")
    w("")
    w("/-! Zero elimination: a product with a one-component factor is sparse, and `simp` must")
    w("drop the vanishing terms before the ring solver sees the polynomial. -/")
    w("theorem zero_mul' (x : α) : 0 * x = 0 := by grind")
    w("theorem mul_zero' (x : α) : x * 0 = 0 := by grind")
    w("theorem add_zero' (x : α) : x + 0 = x := by grind")
    w("theorem zero_add' (x : α) : 0 + x = x := by grind")
    w("theorem sub_zero' (x : α) : x - 0 = x := by grind")
    w("theorem zero_sub' (x : α) : 0 - x = -x := by grind")
    w("theorem neg_zero' : -(0 : α) = 0 := by grind")
    w("")
    singles = " + ".join(f"only_{n} a" for n in NAMES)
    w("/-- Every multivector is the sum of its components. -/")
    w(f"theorem decompose (a : MV α) : a = {singles} := by")
    w("  ext <;> simp only [add_eq, add, zero_def, zero, " + ", ".join(f"only_{n}" for n in NAMES) + "] <;> grind")
    w("")
    w("/-- The product is additive in its first factor. -/")
    w("theorem gp_add_left (x y b : MV α) : gp (x + y) b = gp x b + gp y b := by")
    w("  ext <;> simp only [add_eq, add, gp] <;> grind")
    w("")
    for n in NAMES:
        w(f"theorem assoc_{n} (a b c : MV α) : gp (gp (only_{n} a) b) c = gp (only_{n} a) (gp b c) := by")
        w(f"  ext <;> simp only [gp, only_{n}, zero_def, zero, {ZERO}] <;> grind")
        w("")
    w("/-- The geometric product is associative. -/")
    w("theorem gp_assoc_split (a b c : MV α) : gp (gp a b) c = gp a (gp b c) := by")
    w("  rw [decompose a]")
    w("  simp only [gp_add_left, " + ", ".join(f"assoc_{n}" for n in NAMES) + "]")
    w("")
    w("end Liebe.Cga.MV")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "lean"
    print({"lean": emit_lean, "rust": emit_rust, "assoc": emit_assoc}[mode](), end="")
