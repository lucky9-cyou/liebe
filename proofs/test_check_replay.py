"""Mutate a real Rust replay log. Run with the same stdin as check_replay.py."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_replay


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = [line for line in sys.stdin if line.startswith("oracle-checked ")]
        if not cls.lines:
            raise ValueError("feed the Rust replay log on stdin")

    def status(self, lines):
        with patch.object(sys, "stdin", iter(lines)), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            return check_replay.main()

    def test_complete_replay(self):
        self.assertEqual(self.status(self.lines), 0)

    def test_shared_results_require_every_api_in_each_precision(self):
        for precision in ("f32", "f64"):
            for comparison in (
                "motor_exp motor_exp/0 motor",
                "half_turn half_turn/0 twist",
                "pga_products products/0 gp",
                "spline_basis basis/0 du",
                "spline so3/start pose",
                "spline se3/interior velocity",
                "spline sim3/near_pi acceleration",
                "multibody multibody/0 tau",
                "direction direction/0 angle",
                "direction direction/0 turn_z",
            ):
                with self.subTest(precision=precision, comparison=comparison):
                    prefix = f"oracle-checked {precision} {comparison} "
                    lines = self.lines.copy()
                    lines.remove(next(line for line in lines if line.startswith(prefix)))
                    self.assertNotEqual(self.status(lines), 0)

    def test_replacing_one_api_with_another_does_not_count(self):
        lines = self.lines.copy()
        first, second, *_ = [
            i for i, line in enumerate(lines)
            if line.startswith("oracle-checked f32 motor_exp motor_exp/0 motor")
        ]
        lines[first] = lines[second]
        self.assertNotEqual(self.status(lines), 0)

    def test_duplicate_record_is_an_error(self):
        self.assertNotEqual(self.status(self.lines + self.lines[:1]), 0)

    def test_unknown_record_is_an_error(self):
        extra = "oracle-checked f64 motor_exp motor_exp/0 motor Unknown::exp\n"
        self.assertNotEqual(self.status(self.lines + [extra]), 0)

    def test_missing_inverse_map_is_an_error(self):
        prefix = "oracle-checked f32 jacobians sim3/0 in.tangent Sim3::log"
        self.assertNotEqual(self.status(line for line in self.lines if not line.startswith(prefix)), 0)

    def test_component_budgets_require_all_coefficients(self):
        prefix = "oracle-checked f64 sim3_w sim3_w/0 abc series::sim3_w.2"
        self.assertNotEqual(self.status(line for line in self.lines if not line.startswith(prefix)), 0)

    def check_fixture(self, mutate, error):
        directory = Path(__file__).parent / "fixtures"
        path = directory / "motor_exp.json"
        original = Path.read_text
        text = mutate(path.read_text())

        def read(p):
            return text if p == path else original(p)

        with patch.object(Path, "read_text", read), self.assertRaisesRegex(ValueError, error):
            check_replay.expected_fields(directory)

    def test_duplicate_json_keys_at_any_depth_are_errors(self):
        for key in ("category", "out", "twist", "motor"):
            with self.subTest(key=key):
                self.check_fixture(
                    lambda text: text.replace(f'"{key}":', f'"{key}": null, "{key}":', 1),
                    "duplicate.*key",
                )

    def test_unregistered_outputs_cannot_hide_as_metadata(self):
        def add_field(text):
            fixture = json.loads(text)
            outputs = fixture["cases"][0]["out"]
            outputs["condition"] = outputs["bound"]
            return json.dumps(fixture)

        self.check_fixture(add_field, "unmatched output fields")

    def test_repeated_inputs_and_names_are_errors(self):
        for key in ("in", "name"):
            with self.subTest(key=key):
                def duplicate(text):
                    fixture = json.loads(text)
                    fixture["cases"][1][key] = fixture["cases"][0][key]
                    return json.dumps(fixture)

                self.check_fixture(duplicate, "duplicate input" if key == "in" else "duplicate name")

    def test_removing_a_case_from_both_fixture_and_log_is_an_error(self):
        def remove_case(text):
            fixture = json.loads(text)
            fixture["cases"].pop()
            return json.dumps(fixture)

        self.check_fixture(remove_case, "case count")


if __name__ == "__main__":
    unittest.main()
