"""Tiny exact symbolic R(3,0,1), used to derive and check liebe's expanded PGA formulas.

Run `python3 -I tools/derive_pga.py` to print every product in liebe's named basis.
"""

from fractions import Fraction
from itertools import product

METRIC = {0: 0, 1: 1, 2: 1, 3: 1}

# liebe's named basis -> (sign, canonical sorted blade)
NAMED = {
    "1": (1, ()),
    "e0": (1, (0,)),
    "e1": (1, (1,)),
    "e2": (1, (2,)),
    "e3": (1, (3,)),
    "e23": (1, (2, 3)),
    "e31": (-1, (1, 3)),
    "e12": (1, (1, 2)),
    "e01": (1, (0, 1)),
    "e02": (1, (0, 2)),
    "e03": (1, (0, 3)),
    "e032": (-1, (0, 2, 3)),
    "e013": (1, (0, 1, 3)),
    "e021": (-1, (0, 1, 2)),
    "e123": (1, (1, 2, 3)),
    "e0123": (1, (0, 1, 2, 3)),
}
CANON = {blade: (sign, name) for name, (sign, blade) in NAMED.items()}


def blade_mul(a, b):
    arr, sign = list(a) + list(b), 1
    for i in range(len(arr)):
        for j in range(len(arr) - 1 - i):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                sign = -sign
    out, i = [], 0
    while i < len(arr):
        if i + 1 < len(arr) and arr[i] == arr[i + 1]:
            if METRIC[arr[i]] == 0:
                return 0, None
            i += 2
        else:
            out.append(arr[i])
            i += 1
    return sign, tuple(out)


# polynomials: {sorted tuple of variable names: Fraction}
def padd(p, q):
    r = dict(p)
    for k, v in q.items():
        r[k] = r.get(k, 0) + v
        if r[k] == 0:
            del r[k]
    return r


def pmul(p, q):
    r = {}
    for (k1, v1), (k2, v2) in product(p.items(), q.items()):
        k = tuple(sorted(k1 + k2))
        r[k] = r.get(k, 0) + v1 * v2
        if r[k] == 0:
            del r[k]
    return r


def pscale(p, c):
    return {k: v * c for k, v in p.items() if v * c != 0}


def poly(x):
    if isinstance(x, str):
        return {(x,): Fraction(1)}
    if isinstance(x, (int, Fraction)):
        return {(): Fraction(x)} if x else {}
    return x


def mv(**named):
    r = {}
    for name, coeff in named.items():
        sign, blade = NAMED[name]
        r[blade] = padd(r.get(blade, {}), pscale(poly(coeff), sign))
    return {k: v for k, v in r.items() if v}


def _bilinear(a, b, keep):
    r = {}
    for (ba, pa), (bb, pb) in product(a.items(), b.items()):
        if not keep(ba, bb):
            continue
        s, bl = blade_mul(ba, bb)
        if s == 0:
            continue
        r[bl] = padd(r.get(bl, {}), pscale(pmul(pa, pb), s))
    return {k: v for k, v in r.items() if v}


def gp(a, b):
    return _bilinear(a, b, lambda x, y: True)


def outer(a, b):
    return _bilinear(a, b, lambda x, y: not (set(x) & set(y)))


def reverse(a):
    sign = {0: 1, 1: 1, 2: -1, 3: -1, 4: 1}
    return {b: pscale(p, sign[len(b)]) for b, p in a.items()}


def involute(a):
    return {b: pscale(p, (-1) ** len(b)) for b, p in a.items()}


# right complement x* with x ∧ x* = e0123 on every named basis blade
COMPLEMENT = {
    "1": "e0123", "e0": "e123", "e1": "e032", "e2": "e013", "e3": "e021",
    "e01": "e23", "e02": "e31", "e03": "e12", "e23": "e01", "e31": "e02", "e12": "e03",
    "e032": "e1", "e013": "e2", "e021": "e3", "e123": "e0", "e0123": "1",
}


def named(a):
    out = {}
    for blade, p in a.items():
        sign, name = CANON[blade]
        out[name] = pscale(p, sign)
    return out


def from_named(d):
    return mv(**d)


def complement(a):
    """Right complement, sign fixed so x ∧ x* = +e0123 per named blade."""
    out = {}
    for name, p in named(a).items():
        target = COMPLEMENT[name]
        s = named(outer(mv(**{name: 1}), mv(**{target: 1})))["e0123"][()]
        out[target] = padd(out.get(target, {}), pscale(p, s))
    return mv(**out)


def inv_complement(a):
    """x^{-*} = (-1)^{k(4-k)} x^*."""
    out = complement(a)
    # grade of the source blade k; complement has grade 4-k, k(4-k) odd iff k odd
    return {b: pscale(p, -1 if (4 - len(b)) % 2 else 1) for b, p in out.items()}


def regressive(a, b):
    return complement(outer(inv_complement(a), inv_complement(b)))


def fmt(p):
    if not p:
        return "0"
    terms = []
    for k, v in sorted(p.items(), key=lambda kv: (len(kv[0]), kv[0])):
        mono = "*".join(k) if k else "1"
        sign = "+" if v > 0 else "-"
        terms.append(f"{sign}{mono}" if abs(v) == 1 else f"{sign}{abs(v)}*{mono}")
    return " ".join(terms)


def evaluate(p, env):
    total = 0.0
    for k, v in p.items():
        t = float(v)
        for x in k:
            t *= env[x]
        total += t
    return total
