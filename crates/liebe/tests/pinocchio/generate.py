"""Generate reference.json with Pinocchio 3.9.0 and CPython 3.12 on Linux x86-64.

Run these commands in this directory with a fresh virtual environment.

    python -m pip install --index-url https://pypi.org/simple -r requirements.txt
    python generate.py | cmp - reference.json

After changing model.json, use `python generate.py > reference.json` to refresh it.

In model.json, parent 0 denotes the base. Each link stores its placement in its
parent at q = 0, a local joint axis, a local wrench [force, torque], and inertia
about its COM. Rotations are rotation vectors. The floating base uses body
velocity and its component derivative in linear, angular order. Output matrices
are row-major except for the centroidal map and body Jacobian, which are
returned as lists of columns.
"""

import json
from pathlib import Path

import numpy as np
import pinocchio as pin


def pose(body):
    return pin.SE3(pin.exp3(np.array(body["rotation"])), np.array(body["translation"]))


def inertia(body):
    return pin.Inertia(body["mass"], np.array(body["com"]), np.array(body["inertia"]))


def joint(link):
    axis = np.array(link["axis"], dtype=float)
    axis /= np.linalg.norm(axis)
    match link["joint"]:
        case "revolute":
            return pin.JointModelRevoluteUnaligned(axis)
        case "prismatic":
            return pin.JointModelPrismaticUnaligned(axis)
        case "helical":
            return pin.JointModelHelicalUnaligned(axis, link["pitch"])
        case _:
            raise ValueError(link["joint"])


def symmetric(matrix):
    # Only the upper triangle of the mass matrix is required from Pinocchio.
    return np.triu(matrix) + np.triu(matrix, 1).T


def reference(case, floating):
    model = pin.Model()
    model.gravity.linear = np.array(case["gravity"])
    external = pin.StdVec_Force()
    external.append(pin.Force.Zero())  # universe
    q, qd, qdd, tau = (np.array(case[key]) for key in ("q", "qd", "qdd", "tau"))
    root = 0
    if floating:
        base = case["base"]
        root = model.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "base")
        model.appendBodyToJoint(root, inertia(base), pin.SE3.Identity())
        external.append(pin.Force.Zero())  # the applied base wrench is part of tau
        q = np.r_[pin.SE3ToXYZQUAT(pose(base)), q]
        qd = np.r_[base["velocity"], qd]
        qdd = np.r_[base["acceleration"], qdd]
        tau = np.r_[base["wrench"], tau]

    for index, link in enumerate(case["links"], 1):
        parent = root + link["parent"]
        child = model.addJoint(parent, joint(link), pose(link), f"link{index}")
        model.appendBodyToJoint(child, inertia(link), pin.SE3.Identity())
        external.append(pin.Force(np.array(link["external"])))

    # Independent inputs for RNEA and ABA keep a shared sign error observable.
    workspace = model.createData()
    centroidal = model.createData()
    pin.ccrba(model, centroidal, q, qd)
    outputs = {
        "rnea": pin.rnea(model, workspace, q, qd, qdd, external).copy(),
        "aba": pin.aba(model, workspace, q, qd, tau, external).copy(),
        "bias": pin.nonLinearEffects(model, workspace, q, qd).copy(),
        "mass": symmetric(pin.crba(model, workspace, q)),
        "energy": np.array([
            pin.computeKineticEnergy(model, workspace, q, qd),
            pin.computePotentialEnergy(model, workspace, q),
        ]),
        "com": centroidal.com[0],
        "momentum": centroidal.hg.vector,
        "inertia": centroidal.Ig.matrix(),
        "columns": centroidal.Ag.T,
    }
    if floating:
        tip = model.njoints - 1
        outputs["tip_pose"] = centroidal.oMi[tip].homogeneous
        outputs["tip_columns"] = pin.computeJointJacobian(model, workspace, q, tip).T
    else:
        derivatives = model.createData()
        dq, dqd, dqdd = pin.computeRNEADerivatives(model, derivatives, q, qd, qdd, external)
        outputs.update(dq=dq, dqd=dqd, dqdd=symmetric(dqdd))
    return {name: matrix.ravel().tolist() for name, matrix in outputs.items()}


if __name__ == "__main__":
    case = json.loads(Path(__file__).with_name("model.json").read_text())
    results = {"fixed": reference(case, False), "floating": reference(case, True)}
    print(json.dumps(results, allow_nan=False, indent=2))
