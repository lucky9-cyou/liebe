"""Check the arithmetic assumptions of the replay budgets without running Rust."""

import json
import unittest
from fractions import Fraction
from itertools import chain
from pathlib import Path

from check_replay import unique_object
from gen import cga


def cases(category):
    path = Path(__file__).parent / "fixtures" / f"{category}.json"
    return json.loads(path.read_text(), object_pairs_hook=unique_object)["cases"]


def rational(array):
    return [Fraction(value) for value, _ in array]


class DyadicProducts(unittest.TestCase):
    """Bound every partial sum after clearing a common power-of-two denominator."""

    def test_polynomial_inputs_are_small_quarters(self):
        for category in ("pga_products", "cga_products", "cga_sandwich", "cga_geometry"):
            for case in cases(category):
                for key, entries in case["in"].items():
                    if category == "cga_geometry" and key in ("quaternion", "scale"):
                        continue  # Only the nonzero-budget rotations and dilations use these.
                    for value in rational(entries):
                        numerator = 4 * value
                        self.assertEqual(numerator.denominator, 1, (case["name"], key))
                        self.assertLessEqual(abs(numerator), 12, (case["name"], key))

    def test_pga_products_fit_the_f32_significand(self):
        # For fixed blade i and result k the other blade is i XOR k. In
        # typed meets and joins the unit pair is added twice and corrected.
        for case in cases("pga_products"):
            a, b = (rational(case["in"][key]) for key in ("a", "b"))
            self.assertEqual(len(a), len(b))
            bound = (len(a) + 2) * max(map(abs, a)) * max(map(abs, b))
            self.assertLess(16 * bound, 2**24, case["name"])

    def test_cga_products_and_sandwiches_fit_the_f32_significand(self):
        weight = {}
        for name, _, left, right, output, table in cga.KERNELS:
            rows = cga.bilinear(left, right, output, table)
            weight[name] = max(
                sum(abs(c) for c, _, _ in rows[i]) for i in range(len(output))
            )
        # Duality is a signed permutation. Reversion only changes signs.
        for row in cga.GP:
            self.assertEqual(sum(map(abs, row[cga.PSEUDO].values())), 1)
        self.assertEqual(len({next(iter(row[cga.PSEUDO])) for row in cga.GP}), 32)

        for name in ("even_even", "wedge_1_1", "wedge_2_1"):
            self.assertLess(weight[name] * 12**2, 2**24)
        for first, second in (
            ("even_vector", "odd_even_1"),
            ("even_bivector", "even_even_2"),
            ("even_trivector", "odd_even_3"),
        ):
            self.assertLess(weight[first] * weight[second] * 12**3, 2**24)

        # 32 X = (8 k, 32, k·k) and 8 T = (8, −4 t) for x = k/4.
        point = 3 * 12**2
        self.assertLess(weight["wedge_1_1"] * point**2, 2**24)
        self.assertLess(weight["even_vector"] * weight["odd_even_1"] * point * 12**2, 2**24)
        self.assertLess(3 * (2 * 12)**2, 2**24)  # squared Euclidean distance


def rows(array, width):
    return [array[i:i + width] for i in range(0, len(array), width)]


def skew(v):
    x, y, z = v
    return [[0, -z, y], [z, 0, -x], [-y, x, 0]]


def dot(x, y):
    return sum(i * j for i, j in zip(x, y, strict=True))


def product(a, b):
    return [[dot(row, column) for column in zip(*b)] for row in a]


def sensitivity(derivative, weights):
    """Infinity norm of the weighted derivative, max_i Σ_j |D_ij w_j|."""
    return max(sum(abs(d * w) for d, w in zip(row, weights, strict=True)) for row in derivative)


class Similarity(unittest.TestCase):
    """Propagate componentwise perturbations through the reference Jacobian blocks."""

    def test_condition_numbers_fit_the_exp_and_log_budgets(self):
        for case in cases("jacobians"):
            if case["name"].startswith("sim3/"):
                with self.subTest(case=case["name"]):
                    self.check_maps(rational(case["in"]["tangent"]), case["out"])

    def check_maps(self, zeta, outputs):
        rotation = rows(rational(outputs["rotation"]), 3)
        t = rational(outputs["translation"])
        j = rows(rational(outputs["jl"]), 7)
        inverse = rows(rational(outputs["jl_inv"]), 7)
        identity = [[int(i == k) for k in range(7)] for i in range(7)]

        # All inputs, in particular the log-scale, are exact even in binary32.
        for x in zeta:
            self.assertEqual(x.denominator & (x.denominator - 1), 0)
            self.assertLessEqual(x.denominator, 2**126)
            self.assertLess(abs(x.numerator), 2**24)

        # J dζ = (a,b,h), with dt = a − [t]× b + h t and dR = [b]× R.
        dt = [
            row[:3] + [-a for a in col] + [x]
            for row, col, x in zip(identity[:3], skew(t), t, strict=True)
        ]
        translation = product(dt, j)
        rotation_columns = []
        for b in zip(*j[3:6]):
            rotation_columns.append(list(chain.from_iterable(product(skew(b), rotation))))
        self.assertLessEqual(2 * sensitivity(translation, zeta), 7 * max(map(abs, t)))
        largest = max(map(abs, chain.from_iterable(rotation)))
        self.assertLessEqual(2 * sensitivity(zip(*rotation_columns), zeta), 7 * largest)

        # dζ = J⁻¹ (dt + [t]× b − h t, b, h). Here h = ds/s.
        da = [row[:3] + col + [-x] for row, col, x in zip(identity[:3], skew(t), t, strict=True)]
        logarithm = product(inverse, da + identity[3:])
        self.assertLessEqual(3 * sensitivity(logarithm, t + [1] * 4), 15 * max(map(abs, zeta)))

        # W and W⁻¹ are the leading blocks. No nearly singular translation solve.
        def norm_w(matrix):
            return sensitivity([row[:3] for row in matrix[:3]], [1] * 3)

        self.assertLessEqual(norm_w(j) * norm_w(inverse), 4)

        # Check cancellation in the three-term formula Wv even at the half-turn limit.
        v, omega = zeta[:3], zeta[3:6]
        if any(omega):
            w = [row[:3] for row in j[:3]]
            a = dot(omega, [dot(row, omega) for row in w]) / dot(omega, omega)
            for i, column in enumerate(zip(*w)):
                av = a * v[i]
                bkv = (dot(w[i], v) - dot(column, v)) / 2
                ckkv = t[i] - av - bkv
                self.assertLessEqual(2 * (abs(av) + abs(bkv) + abs(ckkv)), 7 * max(map(abs, t)))

        # The logarithm has a cut at π. Shepperd extracts 4 q_k w as the
        # difference of two rounded entries when the trace is negative.
        diagonal = [rotation[i][i] for i in range(3)]
        if sum(diagonal) < 0:
            k = diagonal.index(max(diagonal))
            self.assertGreater(-2**24 * sum(diagonal), 4 * sum(map(abs, diagonal)))
            self.assertGreater(diagonal[k], 0)
            i, m = (k + 1) % 3, (k + 2) % 3
            for other in (diagonal[i], diagonal[m]):
                self.assertGreater(2**24 * (diagonal[k] - other), diagonal[k] + abs(other))
            a, b = rotation[m][i], rotation[i][m]
            self.assertGreater((a - b) * zeta[3 + k], 0)
            self.assertGreater(2**24 * abs(a - b), abs(a) + abs(b))


if __name__ == "__main__":
    unittest.main()
