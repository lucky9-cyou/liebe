"""Reference IK by the Manocha–Canny quadratic eigenvalue method.

Regenerate in this directory with Python 3.10+, SymPy 1.14.0 and mpmath 1.3.0.

    python generate.py > cases.txt

D. Manocha and J. F. Canny, IEEE Trans. Robotics and Automation 10 (1994),
648–657, https://doi.org/10.1109/70.326569. Equation numbers below refer to
the authors' report, https://gamma-web.iacs.umd.edu/papers/documents/technicalreports/tr92000.pdf.

The inputs are rational test cases, including two perturbations of the arm
in Example 5.1. Each block gives the DH rows a, d, tan(alpha/2), then the
target translation and homogeneous quaternion (w,x,y,z). Output angles are
in radians, ordered by joint 3.
"""

from itertools import product

import mpmath as mp
import sympy as sp


MODELS = """\
0.8 0.6 0.1 0.1 0.1 0.5
-0.5 0.3 0.5 0.1 0.5 0.3
0.4 0.3 -1.7 -0.6 1.3 0.3
-0.3 1.4 -1.4
-1 1 1 5

0.9 0.8 0.1 0.3 0.9 0.1
-0.2 -0.3 0.5 0.4 -0.3 0.1
-0.9 -1.7 -0.4 -0.7 -0.7 1.5
-1.2 0.2 0.8
6 -5 6 -2

0.5 0.2 0.2 0.4 0.6 0.4
0.5 -0.2 0.2 0.5 -0.3 0.3
-0.8 1.4 -0.4 1.7 -0.6 1.6
0.5 -1.1 1.4
4 4 -4 -1

0.6 0.6 0.4 0.5 0.2 0.2
0.4 -0.4 0.2 0.5 0.4 0.1
1.6 1.6 0.7 1.7 -0.4 -1.5
0.2 1 1
-6 -5 -2 -1

0.5 0.8 0.1 0.6 0.2 0.5
-0.4 -0.1 0.3 -0.1 -0.3 -0.3
-1.4 -1.5 -0.8 0.9 0.7 1.1
-0.8 0.2 -0.9
3 2 -3 -6

0.3 0.7 0.4 0.8 0.2 0.2
0.4 -0.1 0.2 0.2 -0.4 0.2
-1.1 -1.6 -1.2 -1.7 -1.6 -0.7
1.4 -0.2 0.7
4 -4 2 -5

0.8 0.2 0.8 0.1 0.9 0.9
0.4 -0.3 -0.3 -0.4 -0.2 -0.1
0.9 1.2 -1.6 -1.3 0.6 -0.4
0.4 0.5 -0.3
5 -1 2 -1

0.38 1.05 0.12 1.58 0.06 0.1
-0.04 0.1 0.23 -0.03 -0.05 0.02
0.87 -0.08 0.95 0.13 0.9 0.15
-1.2 -0.11 -0.1
30 -23 72 63

0.44 1.08 0.11 1.55 0.08 0.06
-0.1 -0.13 0.22 -0.12 0.14 -0.07
1.06 -0.1 0.98 -0.09 0.95 0.03
-1.27 0.13 -0.13
26 -14 67 67"""


def dh(a, d, t):
    """A(0) in (1), with t = tan(alpha/2) keeping the entries rational."""
    c, s = (1 - t**2) / (1 + t**2), 2 * t / (1 + t**2)
    return sp.Matrix([[1, 0, 0, a], [0, c, -s, 0], [0, s, c, d], [0, 0, 0, 1]])


def rz(c, s):
    """A(theta) = Rz(theta) A(0)."""
    return sp.Matrix([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def lift(pose):
    """Columns 4 and 3 give six equations, and (5) gives eight more."""
    p, axis = pose[:3, 3], pose[:3, 2]
    pp, pa = p.dot(p), p.dot(axis)
    return sp.Matrix([*p, *axis, pp, pa, *p.cross(axis), *(pp * axis - 2 * pa * p)])


def check_axes(links):
    """Nonzero scalar triple products exclude both parallel and intersecting axes."""
    pose = sp.eye(4)
    axes = []
    for link in links:
        p, u = pose[:3, 3], pose[:3, 2]
        for q, v in axes:
            assert (p - q).dot(u.cross(v)) != 0
        axes.append((p, u))
        pose = pose * link


def eliminate(links, target):
    """Return the companion of (15)–(16) and the back substitution map from (6)."""
    first, second, third, fourth, fifth, last = links
    base_from_wrist = target * last.inv()
    link_from_base = first.inv()
    turns = [rz(1, 0), rz(0, 1), rz(-1, 0)]

    # In (3) express the joint-6 origin and axis in the frame just after Rz(q2).
    # Each of the 14 components is linear in (1, cos q, sin q) for each joint.
    # Recover their coefficients by sampling at q = 0, pi/2, pi.
    left = [
        lift(v.T * link_from_base * u.T * base_from_wrist)
        for u, v in product(turns, repeat=2)
    ]
    basis = sp.Matrix([[1, 1, -1], [0, 0, 2], [1, -1, -1]]) / 2
    lhs = sp.Matrix.hstack(*left) * sp.kronecker_product(basis, basis)
    Q = lhs[:, 1:]
    kernel = sp.Matrix.hstack(*Q.T.nullspace()).T
    assert kernel.shape == (6, 14)

    # On the other side interpolate the numerator in (1,x,x²) directly,
    # where x = tan(q/2) and the denominator is 1 + x².
    right = [
        lift(second * u * third * v * fourth * w * fifth) - lhs[:, 0]
        for u, v, w in product(turns, repeat=3)
    ]
    powers = sp.Matrix([[1, -1, 0], [0, 2, 0], [0, -1, 1]])
    P = sp.Matrix.hstack(*right) * sp.kronecker_product(powers, powers, powers)
    sigma = kernel * P

    # (8)–(9) append x4 times each equation. Columns index x4^i x5^j
    # in lexicographic order, i = 0..3 and j = 0..2.
    def dialytic(block):
        zero = sp.zeros(6, 3)
        return sp.Matrix.vstack(block.row_join(zero), zero.row_join(block))

    C, B, A = (dialytic(sigma[:, i : i + 9]) for i in (0, 9, 18))
    companion = sp.zeros(12).row_join(sp.eye(12)).col_join(-A.inv() * C.row_join(B))
    # Using rational arithmetic preserves the exact left inverse of Q.
    return companion, (Q.T * Q).inv() * Q.T * P


def half_angle_tangents(companion):
    """Read x3, x4 and x5 from each real eigenpair, in ascending monomial order."""
    x = sp.Symbol("x")
    characteristic = companion.charpoly(x).as_poly()
    # Lemma 2.1. The remaining 16 eigenvalues are finite since A is invertible.
    genuine = characteristic.exquo(sp.Poly((1 + x**2)**4, x))
    assert genuine.degree() == 16 and genuine.is_sqf
    intervals = genuine.intervals(eps=sp.Rational(1, 10**40))
    values, vectors = mp.eig(mp.matrix(companion.tolist()))
    # Match one numerical eigenpair per exact isolating interval. Keep 40
    # of the 80 digits for rounding and conditioning.
    for (lo, hi), multiplicity in intervals:
        lower, upper = mp.mpf(lo), mp.mpf(hi)
        (i,) = (i for i, z in enumerate(values) if lower <= z.real <= upper)
        assert multiplicity == 1 and abs(values[i].imag) < mp.mpf("1e-40")
        v = vectors[:, i]
        yield values[i].real, (v[3] / v[0]).real, (v[1] / v[0]).real


def recover(tangents, back, links, target):
    """Recover joints 1 and 2 by (6), then joint 6 by the remaining z rotation."""
    powers = [(1, t, t**2) for t in tangents]
    weights = sp.Matrix([u * v * w for u, v, w in product(*powers)])
    denominator = mp.fprod(1 + t**2 for t in tangents)
    c2, s2, c1, _, _, s1, _, _ = back * weights / denominator
    joints = [mp.atan2(s1, c1), mp.atan2(s2, c2), *(2 * mp.atan(t) for t in tangents)]
    rotation = target[:3, :3] * links[5][:3, :3].T
    for angle, link in zip(joints, links[:5], strict=True):
        rotation = (rz(mp.cos(angle), mp.sin(angle)) * link)[:3, :3].T * rotation
    return [*joints, mp.atan2(rotation[1, 0], rotation[0, 0])]


def verify(joints, links, target):
    """Check the DH product and bound the inverse Jacobian for the Rust test."""
    pose = sp.eye(4)
    columns = []
    for angle, link in zip(joints, links, strict=True):
        axis = pose[:3, 2]
        radius = target[:3, 3] - pose[:3, 3]
        columns.append(axis.cross(radius).col_join(axis))
        pose = pose * rz(mp.cos(angle), mp.sin(angle)) * link
    assert (pose - target).norm() < sp.Rational(1, 10**40)
    assert sp.Matrix.hstack(*columns).inv().norm() < 16


def solve(model):
    """Produce every real branch for one rational arm and target."""
    a, d, t, p, q = [[sp.Rational(x) for x in row.split()] for row in model.splitlines()]
    links = [dh(*args) for args in zip(a, d, t, strict=True)]
    check_axes(links)
    target = sp.eye(4)
    target[:3, :3] = sp.Quaternion(*q).to_rotation_matrix()
    target[:3, 3] = sp.Matrix(p)
    companion, back = eliminate(links, target)
    for tangents in half_angle_tangents(companion):
        joints = recover(tangents, back, links, target)
        verify(joints, links, target)
        yield joints


if __name__ == "__main__":
    mp.mp.dps = 80
    for index, model in enumerate(MODELS.split("\n\n")):
        roots = list(solve(model))
        assert len(roots) == 2 * index
        if index:
            print()
        print(model)
        for angles in roots:
            print(*(float(angle) for angle in angles))
