"""Optimization IK against closed-form geometry and independent least squares."""

from __future__ import annotations

import ast
import inspect
from importlib.resources import files

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from liebe import _liebe, ik, pga, se3
from liebe.kinematics import Chain, Screw, Tree

X, Y, Z = np.eye(3)
ORIGIN = np.zeros(3)
IDENTITY = np.array([1.0, 0, 0, 0, 0, 0, 0])
# These unit-scale systems have well-conditioned Jacobians. The default
# double-precision LM gradient and absolute step tolerances are both 1e-10.
LM_TOL = 1e-10


def slides():
    tree = Tree()
    a = tree.add(None, Screw.prismatic(X), IDENTITY)
    b = tree.add(None, Screw.prismatic(X), IDENTITY)
    return tree, a, b


def test_weighted_branches_relative_pose_and_prior_match_direct_least_squares():
    tree, a, b = slides()
    relative = ik.Goal.relative(a, b, [1, 0, 0, 0, 0.75, 0, 0]).weight(3)
    problem = ik.IkProblem(tree).position(a, X, 2).goal(relative).position(b, -X)
    solution = problem.prior([0.25, 0.5], 1).solve(np.zeros(2, dtype=np.float32))

    matrix = np.array([[2, 0], [-3, 3], [0, 1], [1, 0], [0, 1]])
    rhs = np.array([2, 2.25, -1, 0.25, 0.5])
    q = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    assert solution.summary.converged()
    assert solution.q.dtype == np.float64
    np.testing.assert_allclose(solution.q, q, atol=LM_TOL, rtol=0)
    residual = matrix @ solution.q - rhs
    np.testing.assert_allclose(
        [r.translation for r in solution.residuals], np.abs(residual[:3]) / [2, 3, 1],
        atol=8 * np.finfo(float).eps, rtol=0,
    )
    assert [r.rotation for r in solution.residuals] == [None, 0.0, None]
    assert solution.worst_residual() == (solution.residuals[2].translation, 0.0)
    assert solution.summary.initial_cost == rhs @ rhs / 2
    assert solution.summary.final_cost == pytest.approx(residual @ residual / 2, rel=2e-15, abs=0)


def test_first_lm_step_matches_a_central_difference_of_the_weighted_residual(rng):
    chain = Chain([Screw.revolute(Z, ORIGIN)], [1, 0, 0, 0, 1, 0, 0])
    options = ik.LmOptions(max_iterations=1, initial_lambda=0.2)
    # For the unit circle the centered difference balances round-off and
    # second-order truncation at h = ε^(1/3). Its error is O(h²).
    h = np.cbrt(np.finfo(float).eps)

    def tip(angle):
        return np.array([np.cos(angle), np.sin(angle), 0])

    for start in rng.uniform(-np.pi, np.pi, size=32):
        target = tip(start + 0.3)
        rest = start - 0.4
        problem = ik.IkProblem(chain).position(0, target, 2).prior([rest], 0.25)

        def residual(angle):
            return np.r_[2 * (tip(angle) - target), 0.25 * (angle - rest)]

        jacobian = (residual(start + h) - residual(start - h)) / (2 * h)
        gradient = jacobian @ residual(start)
        curvature = jacobian @ jacobian
        expected = start - gradient / ((1 + options.initial_lambda) * curvature)
        solution = problem.solve([start], options)
        assert solution.summary.successful_steps == 1
        np.testing.assert_allclose(solution.q, [expected], atol=4 * h**2, rtol=0)


def test_tree_and_target_snapshots_survive_later_edits():
    tree, a, b = slides()
    tree.set_limits(a, 0.25, 0.25)
    target = X.copy()
    goal = ik.Goal.position(a, target)
    original = ik.IkProblem(tree).goal(goal)
    target.fill(0)
    tree.set_limits(a, 0.5, 0.5)
    tree.add(b, Screw.prismatic(Z), IDENTITY)
    start = np.array([10, -2], dtype=np.float32)
    assert original.solve(start).residuals == (ik.GoalResidual(0.75, None, None),)
    updated = original.limit(a, -np.inf, np.inf).limit(b, -1, np.inf)
    np.testing.assert_allclose(updated.solve(start).q, [1, -1], atol=LM_TOL, rtol=0)
    np.testing.assert_array_equal(original.solve(start).q, [0.25, -2])
    np.testing.assert_array_equal(start, [10, -2])


@pytest.mark.parametrize(
    "lo, hi", [(-1e308, 1e308), (-1e20, 1e20), (-np.inf, 1e20), (-1e20, np.inf)]
)
def test_wide_joint_limits_preserve_interior_coordinates(lo, hi):
    slider = Chain([Screw.prismatic(X)], IDENTITY)
    problem = ik.IkProblem(slider).limit(0, lo, hi)
    idle = problem.solve([1.0])
    assert idle.summary.converged()
    np.testing.assert_array_equal(idle.q, [1.0])
    moved = problem.position(0, X).solve([0.0])
    assert moved.summary.converged()
    np.testing.assert_allclose(moved.q, [1.0], rtol=0, atol=LM_TOL)


def test_limited_planar_arm_multistart_keeps_lowest_cost_solve():
    arm = Chain(
        [Screw.revolute(Z, ORIGIN), Screw.revolute(Z, X)], [1, 0, 0, 0, 2, 0, 0],
    ).with_limits([-3, 0], [3, 3])
    problem = ik.IkProblem(arm).position(arm.end_effector(), [1, 1, 0])
    starts = np.asfortranarray([[0, -0.5], [0, 0.5], [1, 1], [-1, 1.8]])[::-1]
    before = starts.copy()
    singles = [problem.solve(row) for row in starts]
    costs = [s.summary.final_cost for s in singles]
    assert np.all(np.isfinite(costs))
    expected = singles[np.argmin(costs)]
    best = problem.solve_multistart(starts)
    np.testing.assert_array_equal(best.q, expected.q)
    assert best.summary == expected.summary
    assert best.residuals == expected.residuals
    np.testing.assert_allclose(best.q, [0, np.pi / 2], atol=LM_TOL, rtol=0)
    np.testing.assert_array_equal(starts, before)


def test_multistart_prefers_numeric_cost_and_keeps_first_start_on_ties():
    tree, a, _ = slides()
    problem = ik.IkProblem(tree).goal(ik.Goal.look_at(a, X, ORIGIN))
    starts = [[0, 5], [0, 3], [-1, 7], [-1, 6]]
    best = problem.solve_multistart(starts)
    np.testing.assert_array_equal(best.q, starts[2])
    assert best.summary.final_cost == 0
    undefined = problem.solve_multistart(starts[:2])
    np.testing.assert_array_equal(undefined.q, starts[0])
    assert not undefined.summary.converged()
    assert undefined.summary.termination == "non_finite"
    assert np.isnan(undefined.summary.final_cost)
    assert np.isnan(undefined.worst_residual()[1])
    assert undefined.worst_residual()[0] == 0.0


def test_empty_tree_has_a_unique_empty_configuration():
    solution = ik.IkProblem(Tree()).solve_multistart(np.empty((2, 0)))
    assert solution.q.shape == (0,)
    assert solution.summary.converged()
    assert solution.residuals == ()
    assert solution.worst_residual() == (0.0, 0.0)


@pytest.mark.parametrize("loss", ["squared", ("huber", 2), ("cauchy", 2)])
def test_robust_loss_applies_after_separate_pose_weights(loss):
    chain = Chain([Screw.prismatic(Z)], IDENTITY)
    angle = np.pi / 2
    goal = ik.Goal.pose(0, [3, 0, 0, 3, 0, 0, 2]).weights(3, 0.5).loss(loss)
    result = ik.IkProblem(chain).goal(goal).solve([0], ik.LmOptions(max_iterations=0))
    norm_sq = 6**2 + (0.5 * angle) ** 2
    expected = {
        "squared": norm_sq,
        ("huber", 2): 4 * np.sqrt(norm_sq) - 4,
        ("cauchy", 2): 4 * np.log1p(norm_sq / 4),
    }[loss]
    assert result.summary.termination == "max_iterations"
    assert not result.summary.converged()
    assert result.summary.final_cost == pytest.approx(expected / 2, rel=2e-15, abs=0)
    np.testing.assert_allclose(result.worst_residual(), [2, angle], atol=2e-15, rtol=0)


@pytest.mark.parametrize("scale", [1e156, 1e-156])
def test_cauchy_keeps_a_nonzero_position_gradient_at_extreme_scales(scale):
    chain = Chain([Screw.prismatic(X)], IDENTITY)
    goal = ik.Goal.position(0, X).loss(("cauchy", scale))
    options = ik.LmOptions(max_iterations=0, gradient_tolerance=0)
    summary = ik.IkProblem(chain).goal(goal).solve([0], options).summary
    # At these scales ½ k² ln(1 + 1/k²) rounds to ½ or −k² ln k.
    expected = 0.5 if scale > 1 else -scale * (scale * np.log(scale))
    assert summary.initial_cost == expected
    assert summary.termination == "max_iterations"


def test_two_large_position_goals_have_a_finite_total_cost():
    chain = Chain([Screw.prismatic(X)], IDENTITY)
    distance = np.sqrt(np.finfo(float).max)
    goal = ik.Goal.position(0, distance * X)
    problem = ik.IkProblem(chain).goal(goal).goal(goal)
    summary = problem.solve([0], ik.LmOptions(max_iterations=0)).summary
    assert summary.initial_cost == distance * distance
    assert summary.termination == "max_iterations"


@pytest.mark.parametrize("kind", ["orientation", "axis", "axis_with", "look_at"])
def test_quarter_turn_aligns_the_selected_axis(kind):
    chain = Chain([Screw.revolute(Y, ORIGIN)], IDENTITY)
    problem = ik.IkProblem(chain)
    if kind == "orientation":
        problem = problem.orientation(0, [-4, 0, -4, 0])
    elif kind == "axis":
        problem = problem.goal(ik.Goal.axis(0, ORIGIN, 3 * X))
    elif kind == "axis_with":
        problem = problem.goal(ik.Goal.axis_with(0, 2 * X, ORIGIN, -Z))
    else:
        problem = problem.goal(ik.Goal.look_at(link=0, axis=X, target=-4 * Z))
    solution = problem.solve([0])
    assert solution.summary.converged()
    np.testing.assert_allclose(solution.q, [np.pi / 2], atol=LM_TOL, rtol=0)
    assert solution.residuals[0].rotation < LM_TOL


def test_local_point_meets_a_line_and_plane_at_their_intersection():
    chain = Chain([Screw.prismatic(axis) for axis in (X, Y, Z)], IDENTITY)
    local = np.array([1, -1, 2])
    line = pga.line([0, 2, 3], 5 * X)
    plane = pga.plane(2 * X, -8)
    on_line = ik.Goal.on_line(link=2, local_point=local, plucker=line)
    on_plane = ik.Goal.on_plane(link=2, local_point=local, plane=plane)
    result = ik.IkProblem(chain).goal(on_line).goal(on_plane).solve([0, 0, 0])
    np.testing.assert_allclose(result.q + local, [4, 2, 3], atol=LM_TOL, rtol=0)
    assert result.worst_residual()[0] < LM_TOL


def test_capsule_and_world_sphere_report_signed_distance_and_hinge_cost():
    chain = Chain([Screw.prismatic(X)], IDENTITY)
    capsule = ik.Shape.capsule(-Y, Y, 0.1)
    sphere = ik.Shape.sphere(X, 0.2)
    goal = ik.Goal.separation(0, None, capsule, sphere, 0.2).weight(2)
    solution = ik.IkProblem(chain).position(0, X).goal(goal).solve([0])
    # The active objective is ((q − 1)² + 4(q − 0.5)²)/2.
    np.testing.assert_allclose(solution.q, [0.6], atol=LM_TOL, rtol=0)
    assert solution.residuals[1].distance == pytest.approx(0.1, abs=LM_TOL, rel=0)
    assert solution.summary.final_cost == pytest.approx(0.1, rel=2e-15, abs=0)


def test_hard_relative_pose_preserves_spacing_despite_conflicting_soft_goals():
    tree, a, b = slides()
    relative = ik.Goal.relative(a, b, [1, 0, 0, 0, 0.75, 0, 0])
    problem = ik.IkProblem(tree).position(a, X).constraint(relative).position(b, ORIGIN)
    result = problem.solve_constrained([0, 0])
    assert result.summary.converged() and result.summary.inner.converged()
    assert result.summary.violation <= ik.AlmOptions().constraint_tolerance
    assert result.residuals[1].translation == result.summary.violation
    # Minimizing (a − 1)² + b² along b = a + 0.75 gives a = 0.125.
    np.testing.assert_allclose(result.q, [0.125, 0.875], atol=LM_TOL, rtol=0)
    assert result.summary.final_cost == pytest.approx(0.875**2, abs=LM_TOL, rel=0)
    assert result.summary.inner.final_cost > result.summary.final_cost


def test_stiff_goal_reaches_a_hard_position_with_half_the_default_outer_budget():
    chain = Chain([Screw.prismatic(X)], IDENTITY)
    problem = ik.IkProblem(chain).position(0, 5 * X, 1e6).constraint(ik.Goal.position(0, X))
    outer = ik.AlmOptions(max_iterations=ik.AlmOptions().max_iterations // 2)
    result = problem.solve_constrained([0], outer=outer)
    assert result.summary.converged()
    np.testing.assert_allclose(result.q, [1.0], rtol=0, atol=outer.constraint_tolerance)


def test_infeasible_constraints_keep_their_violation_in_the_outer_report():
    chain = Chain([Screw.prismatic(X)], IDENTITY)
    problem = ik.IkProblem(chain).limit(0, 0, 0).constraint(ik.Goal.position(0, X))
    result = problem.solve_constrained([0], outer=ik.AlmOptions(max_iterations=2))
    assert not result.summary.converged()
    assert result.summary.termination == "max_iterations"
    assert result.summary.iterations == 2
    assert result.summary.violation == 1
    assert result.summary.final_cost == 0


def test_penalty_growth_scales_the_next_subproblem_for_a_fixed_violation():
    chain = Chain([Screw.prismatic(X)], IDENTITY)
    problem = ik.IkProblem(chain).limit(0, 0, 0).constraint(ik.Goal.position(0, X))
    outer = ik.AlmOptions(max_iterations=2, initial_penalty=2, penalty_growth=4)
    result = problem.solve_constrained([0], outer=outer)
    # c = −1 gives λ = −2 and μ = 8 at the start of the second inner solve.
    assert result.summary.inner.initial_cost == 4 * (1 + 2 / 8) ** 2


def test_spherical_wrist_seeds_include_turns_selected_by_the_joint_limits():
    wrist = [0.9, 0, 1.2]
    arm = Chain(
        [
            Screw.revolute(Z, ORIGIN),
            Screw.revolute(Y, [0.1, 0, 0.5]),
            Screw.revolute(Y, [0.1, 0, 1.2]),
            Screw.revolute(X, wrist),
            Screw.revolute(Y, wrist),
            Screw.revolute(X, wrist),
        ],
        [1, 0, 0, 0, 1, 0, 1.2],
    ).with_limits([6, -2, -2, -2, -2, -2], [7, 2, 2, 2, 2, 2])
    q = np.array([2 * np.pi + 0.4, -0.3, 0.8, 0.2, 0.6, -1.1])
    target = arm.forward(q)
    starts = ik.AnalyticSeeds(arm).starts(target)
    assert starts.shape[1] == 6
    assert (np.linalg.norm(starts - q, axis=1) < 1e-12).any()
    result = ik.IkProblem(arm).pose(arm.end_effector(), target).solve_multistart(starts)
    assert result.summary.converged()
    np.testing.assert_allclose(result.q, q, rtol=0, atol=1e-12)


def test_general_six_axis_solutions_reproduce_the_target_and_include_the_original():
    axes = np.array([Z, [0, 1, 0.2], [0.3, 1, 0], [1, 0, 0.4], [0, 0.6, 1], [1, 0.3, 0]])
    points = np.array([
        ORIGIN, [0.1, 0, 0.4], [0.5, 0.1, 0.5], [0.8, 0, 0.6],
        [0.9, 0.2, 0.3], [1, 0.1, 0.4],
    ])
    home = [1.1, 0.1, 0.4]
    joints = [Screw.revolute(axis, p) for axis, p in zip(axes, points)]
    chain = Chain(joints, [1, 0, 0, 0, *home])
    q = np.array([0.3, -0.7, 1.1, 0.4, -0.9, 0.6])
    # Construct the target independently by applying rotations from tip to base.
    rotations = Rotation.from_rotvec(axes * (q / np.linalg.norm(axes, axis=1))[:, None])
    attitude = Rotation.identity()
    position = np.asarray(home)
    for rotation, p in zip(rotations[::-1], points[::-1]):
        position = p + rotation.apply(position - p)
        attitude = rotation * attitude
    target = np.r_[np.roll(attitude.as_quat(), 1), position]
    solver = ik.General6R(chain)
    assert solver.paths() == 48
    roots = solver.solve(target)
    assert roots.shape[1] == 6 and 1 <= len(roots) <= 16
    assert (np.linalg.norm(roots - q, axis=1) < 1e-12).any()
    # Comparing matrices removes the quaternion sign ambiguity.
    poses = se3.to_matrix(chain.forward(roots))
    expected = np.broadcast_to(se3.to_matrix(target), poses.shape)
    np.testing.assert_allclose(poses, expected, rtol=0, atol=1e-12)
    assert solver.solve([1, 0, 0, 0, 20, 20, 20]).shape == (0, 6)


@pytest.mark.parametrize("solver", [ik.AnalyticSeeds, ik.General6R])
def test_six_axis_solvers_reject_wrong_count_and_prismatic_joints(solver):
    for n in [1, 6]:
        with pytest.raises(ValueError):
            solver(Chain([Screw.prismatic(X)] * n, IDENTITY))


@pytest.mark.parametrize("build", [
    lambda: ik.Goal.pose(0, np.zeros(7)),
    lambda: ik.Goal.pose(0, IDENTITY[None, :]),
    lambda: ik.Goal.orientation(0, [0, 0, 0, 0]),
    lambda: ik.Goal.position(0, [1, 2, np.inf]),
    lambda: ik.Goal.axis(0, ORIGIN, ORIGIN),
    lambda: ik.Goal.axis_with(0, ORIGIN, ORIGIN, X),
    lambda: ik.Goal.look_at(0, X, [0, np.nan, 0]),
    lambda: ik.Goal.on_line(0, X, [1, 0, 0, 1, 0, 0]),
    lambda: ik.Goal.on_line(0, X, [0, 0, 0, 0, 1, 0]),
    lambda: ik.Goal.on_line(0, X, np.zeros(6, dtype=complex)),
    lambda: ik.Goal.on_line(0, X, np.array([np.complex128(1 + 2j), 0, 0, 0, 0, 0], dtype=object)),
    lambda: ik.Goal.on_plane(0, X, [1, 0, 0, 0]),
    lambda: ik.Goal.relative(0, -1, IDENTITY),
    lambda: ik.Shape.sphere(X, -1),
    lambda: ik.Shape.sphere(X, np.complex128(1 + 2j)),
    lambda: ik.Shape.capsule(X, Y, [2]),
    lambda: ik.Shape.capsule(X, Y, np.nan),
    lambda: ik.Goal.separation(None, None, ik.Shape.sphere(X, 1), ik.Shape.sphere(Y, 1), 0),
    lambda: ik.Goal.separation(0, None, ik.Shape.sphere(X, 1), ik.Shape.sphere(Y, 1), np.inf),
    lambda: ik.Goal.position(0, X).weights(1, np.inf),
    lambda: ik.Goal.position(0, X).weight(np.array([1])),
    lambda: ik.Goal.position(0, X).loss(("huber", np.complex128(2j))),
    lambda: ik.Goal.position(0, X).loss(("huber", 0)),
    lambda: ik.Goal.position(0, X).loss(("cauchy", np.nan)),
    lambda: ik.Goal.position(0, X).loss("unknown"),
])
def test_invalid_goal_geometry_and_weights_raise_value_errors(build):
    with pytest.raises(ValueError):
        build()


@pytest.fixture
def problem():
    return ik.IkProblem(Chain([Screw.prismatic(X)], IDENTITY))


@pytest.mark.parametrize("call", [
    lambda p: p.position(1, ORIGIN),
    lambda p: p.constraint(ik.Goal.relative(0, 1, IDENTITY)),
    lambda p: p.limit(-1, 0, 1),
    lambda p: p.limit(0, [0], 1),
    lambda p: p.limit(0, 1, 0),
    lambda p: p.limit(0, np.nan, 0),
    lambda p: p.limit(0, np.inf, np.inf),
    lambda p: p.prior([1, 2], 1),
    lambda p: p.prior([np.nan], 1),
    lambda p: p.prior([1], -1),
    lambda p: p.prior([1], np.complex128(2j)),
    lambda p: p.solve([0, 0]),
    lambda p: p.solve([[0]]),
    lambda p: p.solve([np.inf]),
    lambda p: p.solve([0], ik.LmOptions(max_iterations=-1)),
    lambda p: p.solve([0], ik.LmOptions(initial_lambda=np.nan)),
    lambda p: p.solve([0], ik.LmOptions(step_tolerance=[1])),
    lambda p: p.solve_multistart(np.zeros((0, 1))),
    lambda p: p.solve_multistart(np.zeros((1, 2))),
    lambda p: p.solve_multistart([0]),
    lambda p: p.solve_multistart([[0], [np.nan]]),
    lambda p: p.solve_multistart([[1j]]),
    lambda p: p.constraint(ik.Goal.position(0, X).weight(0)),
    lambda p: p.constraint(ik.Goal.position(0, X).loss(("huber", 1))),
    lambda p: p.constraint(ik.Goal.position(0, X)).solve([0]),
    lambda p: p.constraint(ik.Goal.position(0, X)).solve_multistart([[0]]),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(max_iterations=0)),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(initial_penalty=np.inf)),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(initial_penalty=np.complex128(2j))),
    lambda p: p.solve_constrained(
        [0], outer=ik.AlmOptions(initial_penalty=np.array(np.complex128(1 + 2j), dtype=object))
    ),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(constraint_tolerance=0)),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(reduction_ratio=1)),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(penalty_growth=1)),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(penalty_growth=np.inf)),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(penalty_growth=np.nan)),
    lambda p: p.solve_constrained([0], outer=ik.AlmOptions(penalty_growth=np.complex128(2 + 1j))),
])
def test_invalid_problem_inputs_raise_value_errors(problem, call):
    with pytest.raises(ValueError):
        call(problem)


def test_native_shape_rejects_complex_radius():
    with pytest.raises(TypeError, match="real"):
        _liebe._ik.Shape.sphere(X, np.complex128(complex(1, np.nan)))


def test_native_ik_checks_solver_preconditions_before_calling_rust():
    native = _liebe._ik
    tree, _, _ = slides()
    problem = native.IkProblem(tree._native)
    goal = native.Goal.position(0, X)
    with pytest.raises(ValueError, match="one finite coordinate"):
        problem.solve(np.zeros(3), ik.LmOptions())
    with pytest.raises(ValueError, match="one finite coordinate"):
        problem.prior(np.array([0, np.nan]), 1)
    with pytest.raises(TypeError, match="C-contiguous"):
        problem.solve_multistart(np.asfortranarray(np.ones((4, 2))), ik.LmOptions())
    with pytest.raises(ValueError, match="scale"):
        problem.goal(goal, 1, 1, ("huber", -1), False)
    with pytest.raises(ValueError, match="positive weights"):
        problem.goal(goal, 1, 0, ("squared", 1), True)
    with pytest.raises(ValueError, match="ALM"):
        problem.solve_constrained(np.zeros(2), ik.LmOptions(), (0, 1e-10, 1, 0.25, 10))


def test_outer_report_retains_failed_inner_termination(problem):
    constrained = problem.constraint(ik.Goal.position(0, X))
    result = constrained.solve_constrained([0], ik.LmOptions(max_iterations=0))
    assert not result.summary.converged()
    assert result.summary.termination == "inner_failure"
    assert result.summary.inner.termination == "max_iterations"


@pytest.mark.parametrize("cls", [ik.Goal, ik.Shape])
def test_native_goal_and_shape_factories_share_public_keywords(cls):
    native = getattr(_liebe._ik, cls.__name__)
    for name in dir(native):
        if not name.startswith("_"):
            factory = getattr(cls, name)
            keywords = inspect.signature(getattr(native, name)).parameters
            assert list(inspect.signature(factory).parameters) == list(keywords), name


def test_ik_wheel_stubs_match_native_classes_and_keywords():
    source = files("liebe").joinpath("_ik_native.pyi").read_text(encoding="utf-8")
    classes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
    assert set(classes) == {name for name in dir(_liebe._ik) if not name.startswith("_")}
    for name, cls in classes.items():
        native = getattr(_liebe._ik, name)
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        assert {m for m in methods if not m.startswith("_")} == {
            m for m in dir(native) if not m.startswith("_")
        }
        for method, stub in methods.items():
            args = [arg.arg for arg in stub.args.args]
            if method == "__init__":
                assert list(inspect.signature(native).parameters) == args[1:]
            else:
                assert list(inspect.signature(getattr(native, method)).parameters) == args
