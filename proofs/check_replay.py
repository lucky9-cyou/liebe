"""Check which output arrays the Rust tests compared with each Lean case."""

import json
import sys
from pathlib import Path

# These fields describe rounding and truncation. They are not kernel results.
METADATA = {
    "bound", "condition", "condition_r", "condition_sq", "condition_f32",
    "truncation", "truncation_f32",
}


def expected_fields(directory):
    fields = set()
    cases = 0
    categories = 0
    for path in sorted(directory.glob("*.json")):
        fixture = json.loads(path.read_text())
        category = path.stem
        if fixture["category"] != category or not fixture["cases"]:
            raise ValueError(f"empty or mislabelled fixture {path}")
        names = set()
        inputs = set()
        for case in fixture["cases"]:
            name = case["name"]
            keys = case["out"].keys() - METADATA
            if name in names or not keys:
                raise ValueError(f"duplicate name or missing results in {category}/{name}")
            # Distinct functions (e.g. sine and cosine) may use the same argument.
            operation = name.rsplit("/", 1)[0]
            signature = (operation, json.dumps(case["in"], sort_keys=True))
            if signature in inputs:
                raise ValueError(f"duplicate input in {category}/{name}")
            inputs.add(signature)
            names.add(name)
            fields.update(
                (precision, category, name, key)
                for precision in ("f32", "f64")
                for key in keys
            )
        cases += len(names)
        categories += 1
    if not categories:
        raise ValueError(f"no fixtures in {directory}")
    print(f"{categories} categories, {cases} cases, {len(fields) // 2} arrays per precision")
    return fields


def main():
    expected = expected_fields(Path(__file__).parent / "fixtures")
    observed = {
        tuple(line.split()[1:]) for line in sys.stdin if line.startswith("oracle-checked ")
    }
    for label, fields in (("missing", expected - observed), ("unknown", observed - expected)):
        for field in sorted(fields):
            print(label, *field, file=sys.stderr)
    return int(expected != observed)


if __name__ == "__main__":
    sys.exit(main())
