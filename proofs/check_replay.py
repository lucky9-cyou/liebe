"""Require each Rust API to compare every applicable Lean case in f32 and f64."""

import json
import sys
from collections import Counter
from pathlib import Path

# Keep the contracts independent of Rust's reports and of the generated output keys.
# Each entry gives the case count, rounding metadata and API -> reference arrays.
# "in." denotes a check of an inverse map against the original argument.
JACOBIANS = {
    "LieAlgebra::ad": "ad",
    "LieJacobian::left_jacobian": "jl",
    "LieJacobian::left_jacobian_inv": "jl_inv",
    "LieJacobian::right_jacobian": "jr",
    "LieJacobian::right_jacobian_inv": "jr_inv",
}
SERIES_COMPONENTS = {
    "se3_c3": "se3_q.1", "se3_c4": "se3_q.2",
    "se3_d1": "se3_q_derivatives.0", "se3_d2": "se3_q_derivatives.1",
    "se3_d3": "se3_q_derivatives.2",
}
CONTRACTS = {
    "adjoint": (16, "", {"Se3::adjoint": "se3", "Sim3::adjoint": "sim3"}),
    "cga_geometry": (24, "", {
        "Motor::translator*Point": "translated",
        "Motor::rotor*Point": "rotated",
        "Similarity::dilator*Point": "dilated",
        "Similarity*Point": "similarity",
        "Point::distance_squared": "inner_xy",
    }),
    "cga_products": (24, "", {
        "Versor*Versor": "v_times_w", "Versor::reverse": "reverse_v",
        "Sphere^Sphere": "a_meet_b", "Circle^Sphere": "circle_meet_a",
        "!Sphere": "dual_a", "Point::new": "point_x", "Point&Point": "x_join_y",
    }),
    "cga_sandwich": (24, "", {
        "Versor*Sphere": "sphere", "Versor*Circle": "circle", "Versor*PointPair": "pair",
    }),
    "direction": (29, "", {
        "task::axis_with": "angle turn_x turn_y turn_z",
        "task::look_at": "angle turn_x turn_y turn_z move_x move_y move_z",
    }),
    "half_turn": (10, "", {
        "So3::log": "so3_log", "Motor::new": "motor", "Motor::log": "twist", "Se3::log": "twist",
    }),
    "jacobians": (72, "condition condition_r bound", JACOBIANS),
    "motor_exp": (46, "bound", {
        "Motor::exp": "motor", "Se3::exp": "motor",
        "So3::exp": "motor", "So3::exp(vector)": "motor",
        "Motor::log": "in.twist", "Se3::log": "in.twist",
        "So3::log(q)": "in.twist", "So3::log(-q)": "in.twist",
    }),
    "multibody": (12, "condition", {
        "Multibody::inverse_dynamics": "tau", "Multibody::bias_forces": "bias",
        "Multibody::mass_matrix": "mass", "Multibody::forward_dynamics": "acceleration",
        "Multibody::inverse_dynamics_derivatives": "tau dq dqd dqdd",
    }),
    "pga_incidence": (24, "", {
        "Plane^Plane": "p_meet_q", "Plane^Line": "p_meet_l", "Line^Plane": "l_meet_p",
        "Plane^Point": "p_meet_x", "Point^Plane": "x_meet_p", "Line^Line": "l_meet_k",
        "Point&Point": "x_join_y", "Point&Line": "x_join_l", "Line&Point": "l_join_x",
        "!Plane": "dual_p", "!Point": "dual_x", "!Line": "dual_l",
    }),
    "pga_motor": (24, "", {
        "Motor*Motor": "m_times_n", "Motor::reverse": "reverse_m",
        "Motor::study_residuals": "study_m", "Motor::inverse": "inverse_m",
        "Plane*Plane": "p_times_q", "Motor::normalized": "normalized_raw",
        "Motor::new": "rigid", "Motor::translation": "in.translation",
    }),
    "pga_products": (24, "", {
        "reference_products": "gp wedge join reverse involute rcomp",
        "typed_products": "gp wedge join reverse involute rcomp",
    }),
    "pga_reflect": (24, "", {
        "Plane::reflect(Plane)": "plane", "Plane::reflect(Point)": "point_x",
        "Plane::reflect(Line)": "line reflected_join", "Point&Point": "join_of_reflections",
    }),
    "pga_sandwich": (24, "", {
        "Motor*Plane": "plane", "Motor*Point": "point",
        "Motor*Line": "line", "Motor*Bivector": "bivector",
    }),
    "proximity": (17, "", {
        "ShapePair::contact": "distance normal point_a point_b",
        "Contact::gradient": "gradient_a gradient_b",
    }),
    "rot6d": (30, "condition_sq", {"Rot6D::to_matrix": "matrix", "Rot6D::vjp": "gradient"}),
    "rot9d": (16, "", {"Rot9D::project": "rotation", "Projection::vjp": "gradient"}),
    "rot9d_cut": (28, "", {
        "Rot9D::project": "rotation", "Projection::vjp": "scaled_gradient",
    }),
    "se23": (12, "condition condition_r bound", {
        **JACOBIANS, "Se23::adjoint": "adjoint",
        "Se23::exp": "rotation velocity position", "Se23::log": "in.tangent",
    }),
    "series": (41, "bound", {"series::{operation}": "value reference"}),
    "series_full": (147, "bound truncation condition truncation_f32 condition_f32", {
        "series::{operation}": "value",
    }),
    "sim3": (24, "", {
        "Sim3*Sim3": "ab_rotation ab_translation ab_scale",
        "Sim3*Vec3": "a_point",
        "Sim3::inverse": "a_inverse_rotation a_inverse_translation a_inverse_scale",
    }),
    "sim3_w": (19, "bound truncation condition", {
        "series::sim3_w.0": "abc", "series::sim3_w.1": "abc", "series::sim3_w.2": "abc",
    }),
    "so3": (24, "", {
        "So3::from_quaternion": "a_unit", "So3::to_matrix": "a_matrix",
        "So3*So3": "a_times_b a_times_b_matrix", "So3*Vec3": "a_times_vector",
    }),
    "spline": (12, "bound", {
        "Segment::evaluate": "pose", "Segment::sample": "pose velocity acceleration",
        "Segment::linearize": "pose pose_jacobians",
        "Segment::linearize_motion":
            "pose velocity acceleration velocity_jacobians acceleration_jacobians",
    }),
    "spline_basis": (13, "", {
        "Basis::at(1)": "value du du2", "Basis::at(1/4)": "value du du2",
    }),
}


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def expected_fields(directory):
    fields = set()
    cases = arrays = 0
    paths = {path.stem: path for path in directory.glob("*.json")}
    unmatched = paths.keys() ^ CONTRACTS.keys()
    if unmatched:
        raise ValueError(f"missing fixtures or API contracts for {sorted(unmatched)}")
    for category, (count, metadata, checks) in CONTRACTS.items():
        path = paths[category]
        fixture = json.loads(path.read_text(), object_pairs_hook=unique_object)
        if fixture["category"] != category or len(fixture["cases"]) != count:
            raise ValueError(f"wrong label or case count in {path}, expected {category} × {count}")
        names = set()
        inputs = set()
        for case in fixture["cases"]:
            name = case["name"]
            if name in names:
                raise ValueError(f"duplicate name in {category}/{name}")
            names.add(name)
            # Distinct functions (e.g. sine and cosine) may use the same argument.
            operation = name.rsplit("/", 1)[0]
            signature = (operation, json.dumps(case["in"], sort_keys=True))
            if signature in inputs:
                raise ValueError(f"duplicate input in {category}/{name}")
            inputs.add(signature)
            required = checks
            if category == "jacobians" and operation == "sim3":
                required = checks | {"Sim3::exp": "rotation translation scale", "Sim3::log": "in.tangent"}
            outputs = set()
            component = SERIES_COMPONENTS.get(operation, operation)
            for api, keys in required.items():
                for key in keys.split():
                    if key.startswith("in."):
                        if key[3:] not in case["in"]:
                            raise ValueError(f"missing {key} in {category}/{name}")
                    else:
                        outputs.add(key)
                    for precision in ("f32", "f64"):
                        fields.add((precision, category, name, key, api.format(operation=component)))
            difference = case["out"].keys() ^ (outputs | set(metadata.split()))
            if difference:
                raise ValueError(f"unmatched output fields in {category}/{name}: {sorted(difference)}")
            arrays += len(outputs)
            cases += 1
    print(f"{len(paths)} categories, {cases} cases, {arrays} arrays per precision, "
          f"{len(fields) // 2} API comparisons per precision")
    return fields


def main():
    try:
        expected = expected_fields(Path(__file__).parent / "fixtures")
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    observed = Counter(
        tuple(line.split()[1:]) for line in sys.stdin if line.startswith("oracle-checked ")
    )
    duplicates = {field for field, count in observed.items() if count > 1}
    for label, fields in (
        ("missing", expected - observed.keys()),
        ("unknown", observed.keys() - expected),
        ("duplicate", duplicates),
    ):
        for field in sorted(fields):
            print(label, *field, file=sys.stderr)
    return int(expected != observed.keys() or bool(duplicates))


if __name__ == "__main__":
    sys.exit(main())
