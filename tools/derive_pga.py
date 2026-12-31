"""Prints liebe's PGA products in the named basis (see crates/liebe-core/src/pga)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ga import *  # noqa: E402,F403

MOTOR = mv(**{"1": "s", "e23": "b1", "e31": "b2", "e12": "b3",
              "e0123": "c", "e01": "m1", "e02": "m2", "e03": "m3"})
MOTOR2 = mv(**{"1": "t", "e23": "d1", "e31": "d2", "e12": "d3",
               "e0123": "f", "e01": "n1", "e02": "n2", "e03": "n3"})
POINT = mv(e032="x", e013="y", e021="z", e123="w")
POINT2 = mv(e032="X", e013="Y", e021="Z", e123="W")
PLANE = mv(e0="pd", e1="pa", e2="pb", e3="pc")
PLANE2 = mv(e0="qd", e1="qa", e2="qb", e3="qc")
LINE = mv(e23="l1", e31="l2", e12="l3", e01="k1", e02="k2", e03="k3")


def show(title, value):
    print(f"== {title}")
    for name, p in sorted(named(value).items()):
        print(f"  {name:6} = {fmt(p)}")


def sandwich(m, x):
    return gp(gp(m, x), reverse(m))


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    table = {
        "mm": lambda: show("motor * motor", gp(MOTOR, MOTOR2)),
        "mx": lambda: show("motor ⋅ point ⋅ motor~", sandwich(MOTOR, POINT)),
        "mp": lambda: show("motor ⋅ plane ⋅ motor~", sandwich(MOTOR, PLANE)),
        "ml": lambda: show("motor ⋅ line ⋅ motor~", sandwich(MOTOR, LINE)),
        "mmr": lambda: show("motor ⋅ motor~", gp(MOTOR, reverse(MOTOR))),
        "pp": lambda: show("plane ∧ plane", outer(PLANE, PLANE2)),
        "pl": lambda: show("plane ∧ line", outer(PLANE, LINE)),
        "xx": lambda: show("point ∨ point", regressive(POINT, POINT2)),
        "xl": lambda: show("point ∨ line", regressive(POINT, LINE)),
        "lx": lambda: show("line ∨ point", regressive(LINE, POINT)),
        "px": lambda: show("plane ∧ point", outer(PLANE, POINT)),
        "ll": lambda: show("line ∧ line", outer(LINE, LINE)),
        "bb": lambda: show("bivector²", gp(LINE, LINE)),
        "rp": lambda: show("plane ⋅ point^ ⋅ plane", gp(gp(PLANE, involute(POINT)), PLANE)),
        "rl": lambda: show("plane ⋅ line^ ⋅ plane", gp(gp(PLANE, involute(LINE)), PLANE)),
        "rq": lambda: show("plane ⋅ plane^ ⋅ plane", gp(gp(PLANE, involute(PLANE2)), PLANE)),
        "pp2": lambda: show("plane * plane", gp(PLANE, PLANE2)),
        "dual": lambda: [show(f"!{n}", complement(v)) for n, v in
                         [("plane", PLANE), ("line", LINE), ("point", POINT)]],
    }
    for key in table if which == ["all"] else which:
        table[key]()
