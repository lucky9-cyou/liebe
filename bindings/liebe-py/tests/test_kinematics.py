"""Space-frame screw models, analytic branches and independent matrix checks."""

from __future__ import annotations

import ast
import inspect
import re
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from liebe import _liebe, ik
from liebe import kinematics as kin
from liebe import se3

X, Y, Z = np.eye(3)
ORIGIN = np.zeros(3)
IDENTITY = np.array([1.0, 0, 0, 0, 0, 0, 0])
EPS = np.finfo(float).eps


def matrix(pose):
    """SciPy reads the quaternion with its scalar last."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(np.roll(pose[:4], -1)).as_matrix()
    transform[:3, 3] = pose[4:]
    return transform


def rotation(axis, angle, point=ORIGIN):
    """Homogeneous rotation R about a point, with translation (I − R) p."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
    transform[:3, 3] = point - transform[:3, :3] @ point
    return transform


def translation(displacement):
    transform = np.eye(4)
    transform[:3, 3] = displacement
    return transform


def twist(derivative):
    omega = derivative[[2, 0, 1], [1, 2, 0]]
    return np.r_[derivative[:3, 3], omega]


def test_helical_twist_and_pga_line_match_the_axis():
    screw = kin.Screw.helical(3 * Z, X, 0.25)
    np.testing.assert_array_equal(screw.twist(), np.r_[-Y + 0.25 * Z, Z])
    np.testing.assert_array_equal(screw.axis(), np.r_[Z, -Y])
    assert screw.pitch() == 0.25
    motion = translation(0.25 * 1.2 * Z) @ rotation(Z, 1.2, X)
    np.testing.assert_allclose(matrix(screw.motion(1.2)), motion, atol=8 * EPS, rtol=0)
    slide = kin.Screw.prismatic(X)
    assert slide.axis() is None and np.isnan(slide.pitch())
    np.testing.assert_array_equal(matrix(slide.motion(-0.375)), translation(-0.375 * X))


def test_revolute_axis_gives_the_closest_point_and_requires_zero_pitch():
    direction, point = kin.Screw.revolute(2 * Z, X + 3 * Z).revolute_axis()
    np.testing.assert_array_equal(direction, Z)
    np.testing.assert_array_equal(point, X)
    assert kin.Screw.prismatic(X).revolute_axis() is None
    assert kin.Screw.helical(Z, X, 0.25).revolute_axis() is None


@pytest.mark.parametrize("factor", [np.finfo(float).smallest_subnormal, np.finfo(float).max])
def test_axis_normalization_at_extreme_scales(factor):
    for axis in (X, X + Y - Z):
        np.testing.assert_array_equal(
            kin.Screw.prismatic(factor * axis).twist(), kin.Screw.prismatic(axis).twist()
        )


def mixed_chain():
    return kin.Chain(
        [kin.Screw.revolute(Z, X), kin.Screw.prismatic(Y), kin.Screw.helical(X, Z, 0.1)],
        [2, 0, 0, 2, 1, 0.5, -0.25],
    )


def mixed_pose(q):
    a, b, c = q
    home = translation(np.array([1, 0.5, -0.25])) @ rotation(Z, np.pi / 2)
    return rotation(Z, a, X) @ translation(b * Y + 0.1 * c * X) @ rotation(X, c, Z) @ home


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided_batch_fk_matches_scipy_products(dtype, rng):
    chain = mixed_chain()
    q = rng.uniform(-2, 2, (2, 4, 6)).astype(dtype)[..., ::-2]
    poses = chain.forward(q)
    assert poses.shape == (2, 4, 7) and poses.dtype == np.float64
    np.testing.assert_array_equal(poses, np.stack([chain.forward(row) for row in q]))
    for index in np.ndindex(q.shape[:-1]):
        # Products of four transforms and normalization of the tool quaternion.
        np.testing.assert_allclose(
            matrix(poses[index]), mixed_pose(q[index].astype(float)), atol=64 * EPS, rtol=0
        )
    np.testing.assert_array_equal(chain.forward(np.zeros(3)), chain.home())
    assert chain.forward(np.empty((2, 0, 3))).shape == (2, 0, 7)


def test_jacobians_are_the_trivialized_matrix_derivatives(rng):
    chain = mixed_chain()
    # Central differences balance O(h²) truncation with O(eps/h) rounding.
    h = EPS ** (1 / 3)
    for q in rng.uniform(-1.5, 1.5, (12, 3)):
        state = chain.kinematics(q)
        np.testing.assert_array_equal(state.pose, chain.forward(q))
        np.testing.assert_array_equal(state.space_jacobian, chain.space_jacobian(q))
        np.testing.assert_array_equal(state.body_jacobian, chain.body_jacobian(q))
        inverse = np.linalg.inv(mixed_pose(q))
        for i, dq in enumerate(h * np.eye(3)):
            derivative = (mixed_pose(q + dq) - mixed_pose(q - dq)) / (2 * h)
            for jacobian, expected in (
                (state.body_jacobian, twist(inverse @ derivative)),
                (state.space_jacobian, twist(derivative @ inverse)),
            ):
                np.testing.assert_allclose(jacobian[:, i], expected, atol=24 * h**2, rtol=0)


def test_tree_columns_follow_ancestors_and_home_poses_are_absolute():
    tree = kin.Tree()
    assert tree.forward([]).shape == (0, 7)
    assert tree.forward(np.empty((2, 0))).shape == (2, 0, 7)
    root = tree.add(None, kin.Screw.revolute(Z, ORIGIN), se3.new(IDENTITY[:4], 3 * X))
    left = tree.add(root, kin.Screw.prismatic(X), IDENTITY)
    right = tree.add(root, kin.Screw.prismatic(Y), se3.new(IDENTITY[:4], 2 * X))
    q = np.array([0.7, 2.0, 0.3])
    poses = tree.forward(q)
    state = tree.kinematics(right, q)
    assert (root, left, right) == (0, 1, 2)
    assert tree.parent(root) is None and tree.parent(right) == root
    assert tree.path(right) == state.path == (root, right)
    np.testing.assert_array_equal(tree.home(root)[4:], 3 * X)
    np.testing.assert_array_equal(tree.screw(right).twist(), np.r_[Y, ORIGIN])
    np.testing.assert_allclose(state.pose, poses[right], atol=8 * EPS, rtol=0)
    expected = rotation(Z, q[root]) @ translation(2 * X + 0.3 * Y)
    np.testing.assert_allclose(matrix(state.pose), expected, atol=8 * EPS, rtol=0)
    np.testing.assert_array_equal(tree.forward(q + 10 * Y)[right], poses[right])
    h = EPS ** (1 / 3)
    inverse = np.linalg.inv(matrix(state.pose))
    for col, joint in enumerate(state.path):
        dq = h * np.eye(3)[joint]
        plus = matrix(tree.forward(q + dq)[right])
        minus = matrix(tree.forward(q - dq)[right])
        derivative = (plus - minus) / (2 * h)
        for jacobian, expected in (
            (state.body_jacobian, twist(inverse @ derivative)),
            (state.space_jacobian, twist(derivative @ inverse)),
        ):
            np.testing.assert_allclose(jacobian[:, col], expected, atol=24 * h**2, rtol=0)


def test_chain_to_tree_copies_limits_and_home_pose():
    original = mixed_chain()
    lower = np.array([-np.inf, -0.5, -1])
    upper = np.array([np.inf, 0.5, 1])
    chain = original.with_limits(lower, upper)
    tree = chain.to_tree()
    assert len(tree) == len(chain) == 3
    assert chain.end_effector() == 2
    assert tree.limits(1) == (-0.5, 0.5)
    tree.set_limits(1, 0.2, 0.2)
    np.testing.assert_array_equal(chain.limits(), (lower, upper))
    assert np.isneginf(original.limits()[0]).all()
    for i, screw in enumerate(chain.screws()):
        np.testing.assert_array_equal(screw.twist(), tree.screw(i).twist())
    np.testing.assert_array_equal(tree.home(2), chain.home())
    np.testing.assert_array_equal(tree.home(1), IDENTITY)
    q = np.array([[0.3, 0.2, -0.1], [0, 0, 0]])
    np.testing.assert_allclose(tree.forward(q)[:, 2], chain.forward(q), atol=16 * EPS, rtol=0)


def test_damped_solve_recovers_configuration_and_preserves_seed():
    chain = mixed_chain()
    q = np.array([0.7, -0.4, 0.1])
    seed = np.zeros(3)
    target = chain.forward(q)
    options = kin.IkOptions(
        rotation_tolerance=1e-12, translation_tolerance=1e-12, step_tolerance=1e-12
    )
    report = chain.solve_ik(target, seed, options)
    np.testing.assert_array_equal(seed, np.zeros(3))
    assert report.converged() and 0 < report.iterations <= options.max_iterations
    assert report.translation_error < 2e-12 and report.rotation_error < 1e-12
    np.testing.assert_allclose(report.q, q, atol=2e-12, rtol=0)
    singular = np.linalg.svd(chain.body_jacobian(report.q), compute_uv=False)
    np.testing.assert_allclose(report.manipulability, singular.prod(), rtol=32 * EPS, atol=0)


@pytest.mark.parametrize("y", [1e-200, 1e200])
def test_damped_solve_reports_a_finite_unreachable_offset(y):
    slider = kin.Chain([kin.Screw.prismatic(X)], IDENTITY)
    options = kin.IkOptions(translation_tolerance=0.0)
    report = slider.solve_ik([1, 0, 0, 0, 0, y, 0], [0.0], options)
    assert report.translation_error == y
    assert not report.converged()


@pytest.mark.parametrize("v, w", [(0.0, 0.0), (0.0, 1e-3), (1e-3, 0.0)])
def test_zero_damping_recognizes_an_exact_slider_pose(v, w):
    slider = kin.Chain([kin.Screw.prismatic(X)], IDENTITY)
    target = slider.forward([0.2])
    options = kin.IkOptions(translation_damping=v, rotation_damping=w)
    exact = slider.solve_ik(target, [0.2], options)
    assert exact.converged() and exact.iterations == 0
    np.testing.assert_array_equal(exact.q, [0.2])
    moved = slider.solve_ik(target, [0], options)
    assert moved.converged()
    np.testing.assert_allclose(moved.q, [0.2], atol=options.translation_tolerance, rtol=0)


def test_zero_damping_allows_rounding_in_a_revolute_pose():
    joint = kin.Screw.revolute(0.1 * X + 0.2 * Y + 0.7 * Z, Y)
    chain = kin.Chain([joint], [1, 0, 0, 0, 1, 2, -4])
    options = kin.IkOptions(translation_damping=0.0, rotation_damping=0.0)
    report = chain.solve_ik(chain.forward([0.3]), [0.3], options)
    assert report.converged() and report.iterations == 0
    np.testing.assert_array_equal(report.q, [0.3])


def test_damped_solve_projects_an_infeasible_seed_before_stopping():
    chain = kin.Chain([kin.Screw.prismatic(X)], IDENTITY).with_limits([0], [1])
    report = chain.solve_ik(chain.forward([2]), [2], kin.IkOptions(max_iterations=3))
    assert not report.converged()
    assert report.iterations == 3 and report.translation_error == 1
    np.testing.assert_array_equal(report.q, [1])


def test_fixed_sizes_are_confined_to_the_damped_solver():
    slide = kin.Screw.prismatic(Y)
    for count in range(1, 41):
        chain = kin.Chain([slide] * count, IDENTITY)
        assert chain.solve_ik(IDENTITY, np.zeros(count)).converged()
    long = kin.Chain([slide] * 41, IDENTITY)
    np.testing.assert_array_equal(long.forward(np.ones(41))[4:], 41 * Y)
    with pytest.raises(ValueError, match="40"):
        long.solve_ik(IDENTITY, np.zeros(41))


def ur5():
    # Dimensions in metres, Modern Robotics, Example 4.5.
    elbow = 0.425 * X + 0.089 * Z
    wrist = elbow + 0.392 * X
    axes = [Z, Y, Y, Y, -Z, Y]
    points = [ORIGIN, 0.089 * Z, elbow, wrist, wrist + 0.109 * Y, wrist - 0.095 * Z]
    home = se3.new([0, 0, 1, 1], wrist + 0.191 * Y - 0.095 * Z)
    return kin.Chain([kin.Screw.revolute(k, p) for k, p in zip(axes, points)], home)


def industrial():
    wrist = np.array([0.75, 0.12, 1.3])
    points = [ORIGIN, [0.15, 0, 0.5], [0.15, 0.12, 1.2], wrist, wrist, wrist]
    axes = [Z, Y, Y, X, Y, X]
    joints = [kin.Screw.revolute(k, p) for k, p in zip(axes, points)]
    return kin.Chain(joints, se3.new(IDENTITY[:4], wrist + 0.08 * X))


def srs():
    axes = [Z, Y, Z, Y, Z, Y, Z]
    heights = [0, 0, 0, 0.4, 0.8, 0.8, 0.8]
    joints = [kin.Screw.revolute(k, h * Z) for k, h in zip(axes, heights)]
    return kin.Chain(joints, se3.new(IDENTITY[:4], 0.9 * Z))


@pytest.mark.parametrize(
    "model, solver", [(ur5, kin.ThreeParallel), (industrial, kin.SphericalWrist)]
)
def test_all_six_axis_branches_reproduce_the_target(model, solver):
    chain = model()
    q = np.array([0.3, -0.8, 1.1, 0.4, -0.9, 0.6])
    target = chain.forward(q)
    roots = solver(chain).solve(target)
    assert roots.fit is kin.Fit.EXACT and roots.angles.shape == (8, 6)
    # These regular poses are away from merging branches.
    assert np.min(np.linalg.norm(roots.angles - q, axis=1)) < 1e-12
    for solution in roots:
        actual = matrix(chain.forward(solution))
        np.testing.assert_allclose(actual, matrix(target), atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "model, solver", [(ur5, kin.ThreeParallel), (industrial, kin.SphericalWrist)]
)
def test_unreachable_six_axis_pose_is_marked_least_squares(model, solver):
    roots = solver(model()).solve(se3.new(IDENTITY[:4], [3, 1, 0.5]))
    assert roots.fit is kin.Fit.LEAST_SQUARES
    assert len(roots) > 0 and np.isfinite(roots.angles).all()


def test_swivel_intervals_track_the_limited_joint_branch():
    q = np.array([0.2, -0.6, 0.1, 1.0, -0.5, 0.4, 0.2])
    chain = srs().with_limits(q - 0.1, q + 0.1)
    solver = kin.SevenSrs(chain)
    target = chain.forward(q)
    psi = solver.psi(q)
    assert psi is not None
    roots = solver.solve(target, psi)
    assert roots.fit is kin.Fit.EXACT and roots.angles.shape == (8, 7)
    for solution in roots:
        actual = matrix(chain.forward(solution))
        np.testing.assert_allclose(actual, matrix(target), atol=1e-12, rtol=0)
    limited = solver.solve_with_limits(target, psi)
    np.testing.assert_allclose(limited.angles, q[None], atol=1e-12, rtol=0)
    intervals = solver.feasible_psi(target)
    assert any(lo <= psi <= hi for lo, hi in intervals)
    assert np.all(intervals[:-1, 1] < intervals[1:, 0])
    for lo, hi in intervals:
        assert -np.pi <= lo <= hi <= np.pi
        assert solver.solve_with_limits(target, (lo + hi) / 2)


def test_locked_joints_keep_a_single_swivel_and_the_original_joint_order():
    q = np.array([0.2, -0.6, 0.1, 1.0, -0.5, 0.4, 0.2])
    chain = srs().with_limits(q, q)
    solver = kin.SevenSrs(chain)
    target = chain.forward(q)
    intervals = solver.feasible_psi(target)
    assert intervals.shape == (1, 2)
    lo, hi = intervals[0]
    assert lo == hi
    # SP1 recovers the isolated angle after a forward sweep and two rotations.
    assert abs(lo - solver.psi(q)) <= 64 * np.finfo(float).eps
    np.testing.assert_array_equal(solver.solve_with_limits(target, lo).angles, q[None])


def test_coincident_centers_and_unreachable_swivel():
    solver = kin.SevenSrs(srs())
    assert solver.psi([0, 0, 0, np.pi, 0, 0, 0]) is None
    target = se3.new(IDENTITY[:4], 3 * Z)
    assert solver.solve(target, 0).angles.shape == (0, 7)
    assert solver.feasible_psi(target).shape == (0, 2)
    with pytest.raises(ValueError, match="psi"):
        solver.solve(target, np.nan)


def rotate(axis, angle, p):
    return Rotation.from_rotvec(axis * angle).apply(p)


def test_sp1_distinguishes_axial_offset_from_perfect_alignment():
    exact = kin.rotate_onto(2 * Z, X, Y)
    close = kin.rotate_onto(Z, X, Y + Z)
    assert exact.fit is kin.Fit.EXACT and close.fit is kin.Fit.LEAST_SQUARES
    np.testing.assert_array_equal(exact.angles, [[np.pi / 2]])
    np.testing.assert_array_equal(close.angles, exact.angles)


def test_sp2_finds_both_circle_intersections():
    roots = kin.rotate_both_onto(X, Z, Y, Z)
    assert roots.fit is kin.Fit.EXACT and roots.angles.shape == (2, 2)
    for a, b in roots:
        np.testing.assert_allclose(rotate(X, a, Z), rotate(Y, b, Z), atol=2 * EPS, rtol=0)


def test_sp1_and_sp2_resolve_a_radial_miss_at_the_pole():
    offset = Z + 1e-4 * X
    assert kin.rotate_onto(Z, Z, offset).fit is kin.Fit.LEAST_SQUARES
    assert kin.rotate_both_onto(Z, Z, X, offset).fit is kin.Fit.LEAST_SQUARES


@pytest.mark.parametrize("scale", [np.finfo(float).smallest_subnormal, np.finfo(float).max])
def test_sp1_and_sp2_work_at_extreme_length_scales(scale):
    angle = kin.rotate_onto(Z, scale * X, scale * Y)
    assert angle.fit is kin.Fit.EXACT
    np.testing.assert_array_equal(angle.angles, [[np.pi / 2]])
    pairs = kin.rotate_both_onto(Z, scale * X, X, scale * Z)
    assert pairs.fit is kin.Fit.EXACT and pairs.angles.shape == (2, 2)
    for a, b in pairs:
        np.testing.assert_allclose(rotate(Z, a, X), rotate(X, b, Z), atol=2 * EPS, rtol=0)


def test_sp3_and_sp4_hit_the_circle_at_the_prescribed_distance_and_height():
    roots = kin.rotate_to_distance(Z, X, Y, 0.75)
    assert roots.fit is kin.Fit.EXACT and roots.angles.shape == (2, 1)
    for (theta,) in roots:
        assert abs(np.linalg.norm(rotate(Z, theta, X) - Y) - 0.75) < 8 * EPS
    tangent = kin.rotate_into_plane(2 * X, Z, X, 2.0)
    assert tangent.fit is kin.Fit.EXACT and tangent.angles.shape == (1, 1)
    np.testing.assert_array_equal(tangent.angles, [[0.0]])
    assert kin.rotate_into_plane(X, Z, X, 1.5).fit is kin.Fit.LEAST_SQUARES


@pytest.mark.parametrize("radius", [1.0, 1e-4, 1e-200, 1e200])
def test_sp3_diameter_is_a_half_turn_at_any_scale(radius):
    roots = kin.rotate_to_distance(Z, radius * X, radius * X, 2 * radius)
    assert roots.fit is kin.Fit.EXACT
    np.testing.assert_array_equal(roots.angles, [[np.pi]])


@pytest.mark.parametrize("scale", [1.0, 1e-8, 1e-200, 1e200])
def test_sp4_scaled_plane_has_the_same_two_crossings(scale):
    roots = kin.rotate_into_plane(scale * X, Z, X, 0.0)
    assert roots.fit is kin.Fit.EXACT
    np.testing.assert_array_equal(np.sort(roots.angles[:, 0]), [-np.pi / 2, np.pi / 2])
    assert kin.rotate_into_plane(scale * X, Z, X, 1.5 * scale).fit is kin.Fit.LEAST_SQUARES


def test_sp5_closes_all_three_rotations():
    p1, p2, p3 = X + 0.3 * Y, 0.4 * Z + 0.2 * X, Y + 0.5 * Z
    q = np.array([0.7, -1.1, 2.3])
    p0 = rotate(Y, q[1], p2 + rotate(X, q[2], p3)) - rotate(Z, q[0], p1)
    roots = kin.rotate_three_onto(p0, Z, p1, Y, p2, X, p3)
    assert roots.fit is kin.Fit.EXACT
    assert np.min(np.linalg.norm(roots.angles - q, axis=1)) < 1e-12
    for a, b, c in roots:
        lhs = p0 + rotate(Z, a, p1)
        rhs = rotate(Y, b, p2 + rotate(X, c, p3))
        np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=0)


def test_sp6_pairs_rows_into_two_equations(rng):
    h, p = rng.normal(size=(2, 4, 3))
    k = np.array([X, Z, X, Z])

    def projections(a, b):
        terms = [h[i] @ rotate(k[i], t, p[i]) for i, t in enumerate([a, b, a, b])]
        return np.array(terms).reshape(2, 2).sum(axis=1)

    d = projections(0.7, -0.6)
    roots = kin.rotate_pairs_into_planes(h, k, p, d)
    assert roots.fit is kin.Fit.EXACT and 0 < len(roots) <= 4
    for a, b in roots:
        np.testing.assert_allclose(projections(a, b), d, atol=1e-12, rtol=0)
    degenerate = kin.rotate_pairs_into_planes([Z] * 4, [Z] * 4, p, [0, 0])
    assert degenerate.angles.shape == (0, 2)


@pytest.mark.parametrize("d", [1e-3, 1e-4, 1e-5])
def test_sp6_small_circle_keeps_both_intersections(d):
    roots = kin.rotate_pairs_into_planes([X] * 4, [Z] * 4, [X, d * X, X, -d * Y], [d, 0])
    assert roots.fit is kin.Fit.EXACT and roots.angles.shape == (4, 2)
    for theta, phi in roots:
        row1 = np.cos(theta) + d * np.cos(phi)
        row2 = np.cos(theta) + d * np.sin(phi)
        np.testing.assert_allclose([row1, row2], [d, 0], rtol=0, atol=32 * EPS)
    for theta, phi in [(np.pi / 2, 0), (np.arccos(d), -np.pi / 2)]:
        for sign in (-1, 1):
            gap = np.abs(roots.angles - [sign * theta, phi])
            assert np.any(np.all(gap <= 32 * EPS, axis=1))


@pytest.mark.parametrize(
    "axis",
    [
        ORIGIN, [1, 2], [[0, 0, 1]], [1, np.inf, 2], [0, np.nan, 2],
        np.array([np.complex128(complex(1, np.nan)), 0, 0], dtype=object),
    ],
)
def test_joint_axes_must_be_finite_nonzero_vectors(axis):
    with pytest.raises(ValueError, match="axis"):
        kin.Screw.prismatic(axis)
    with pytest.raises(ValueError, match="axis"):
        kin.Screw.revolute(axis, ORIGIN)


@pytest.mark.parametrize("home", [np.zeros(7), [1] * 6, [IDENTITY], [1, 0, 0, 0, np.nan, 0, 0]])
def test_invalid_pose_leaves_tree_unchanged(home):
    tree = kin.Tree()
    with pytest.raises(ValueError):
        tree.add(None, kin.Screw.prismatic(X), home)
    assert len(tree) == 0
    with pytest.raises(ValueError):
        mixed_chain().solve_ik(home, np.zeros(3))


@pytest.mark.parametrize("joint", [-1, 3, 2**127])
def test_invalid_joint_indices_are_rejected_before_mutation(joint):
    tree = mixed_chain().to_tree()
    with pytest.raises(ValueError, match="joint"):
        tree.add(joint, kin.Screw.prismatic(X), IDENTITY)
    with pytest.raises(ValueError, match="joint"):
        tree.set_limits(joint, 1, 2)
    with pytest.raises(ValueError, match="joint"):
        tree.kinematics(joint, np.zeros(3))
    assert len(tree) == 3 and tree.limits(2) == (-np.inf, np.inf)


@pytest.mark.parametrize(
    "lower, upper", [(1, 0), (np.nan, 0), (0, np.nan), (-np.inf, -np.inf), (np.inf, np.inf)]
)
def test_invalid_joint_limits_preserve_the_old_interval(lower, upper):
    tree = mixed_chain().to_tree()
    tree.set_limits(1, -1, 1)
    with pytest.raises(ValueError, match="limits"):
        tree.set_limits(1, lower, upper)
    assert tree.limits(1) == (-1, 1)
    with pytest.raises(ValueError, match="limits"):
        mixed_chain().with_limits([0, lower, 0], [1, upper, 1])


@pytest.mark.parametrize("q", [np.zeros(2), [0, np.inf, 0], [0, 0, np.nan], 0, [0, 1j, 1]])
def test_configuration_width_and_finiteness_are_checked_before_computation(q):
    chain = mixed_chain()
    with pytest.raises(ValueError):
        chain.forward(q)
    with pytest.raises(ValueError):
        chain.kinematics(q)
    with pytest.raises(ValueError):
        chain.solve_ik(IDENTITY, q)


def test_scalar_inputs_cannot_silently_discard_nonfinite_imaginary_parts():
    invalid = np.complex128(complex(1.0, np.nan))
    with pytest.raises(ValueError, match="real"):
        kin.Screw.helical(X, ORIGIN, invalid)
    with pytest.raises(ValueError, match="real"):
        kin.Screw.prismatic(Z).motion(invalid)
    with pytest.raises(ValueError, match="real"):
        mixed_chain().to_tree().set_limits(0, 0, invalid)


def test_serial_solvers_check_chain_shape_and_structure():
    with pytest.raises(ValueError, match="one joint"):
        kin.Chain([], IDENTITY)
    with pytest.raises(ValueError, match="shape"):
        mixed_chain().with_limits([0], [1])
    with pytest.raises(ValueError, match="shape"):
        mixed_chain().kinematics(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="6 joints"):
        kin.ThreeParallel(mixed_chain())
    with pytest.raises(ValueError, match="revolute"):
        kin.SphericalWrist(kin.Chain([kin.Screw.prismatic(X)] * 6, IDENTITY))
    with pytest.raises(ValueError, match="7 joints"):
        kin.SevenSrs(ur5())


@pytest.mark.parametrize(
    "options",
    [
        kin.IkOptions(max_iterations=-1),
        kin.IkOptions(max_step=0),
        kin.IkOptions(translation_tolerance=-1),
        kin.IkOptions(rotation_damping=np.nan),
        kin.IkOptions(step_tolerance=np.inf),
        kin.IkOptions(max_step=np.array(np.complex128(complex(1, np.nan)), dtype=object)),
    ],
)
def test_invalid_damped_solver_settings_report_input_errors(options):
    with pytest.raises(ValueError):
        mixed_chain().solve_ik(IDENTITY, np.zeros(3), options)


def test_degenerate_subproblems_are_checked_at_the_boundary():
    with pytest.raises(ValueError, match="non-parallel"):
        kin.rotate_both_onto(X, X, -X, Y)
    with pytest.raises(ValueError, match="nonzero"):
        kin.rotate_both_onto(X, ORIGIN, Y, Z)
    with pytest.raises(ValueError, match="distance"):
        kin.rotate_to_distance(X, Y, X, -1)
    with pytest.raises(ValueError, match="plane"):
        kin.rotate_into_plane(ORIGIN, X, Y, 1)
    with pytest.raises(ValueError, match="shape"):
        kin.rotate_pairs_into_planes([Z] * 4, [X] * 4, [Y] * 3, [0, 1])


def test_native_models_guard_rust_preconditions():
    tree = mixed_chain().to_tree()._native
    with pytest.raises(ValueError, match="coordinate"):
        tree.forward(np.zeros((1, 2)), None)
    with pytest.raises(ValueError, match="coordinate"):
        tree.kinematics(0, np.zeros(2))
    with pytest.raises(ValueError, match="C-contiguous"):
        tree.forward(np.asfortranarray(np.zeros((2, 3))), None)
    with pytest.raises(ValueError, match="joint"):
        tree.home(3)


@pytest.mark.parametrize("dtype", [complex, object])
def test_native_screw_requires_real_coordinates(dtype):
    axis = np.array([np.complex128(complex(1, np.nan)), 0, 0], dtype=dtype)
    with pytest.raises(TypeError):
        _liebe._kinematics.Screw.prismatic(axis)


def test_native_screw_motion_rejects_complex_displacement():
    screw = _liebe._kinematics.Screw.prismatic(X)
    with pytest.raises(TypeError, match="real"):
        screw.motion(np.complex128(complex(1, np.nan)))


@pytest.mark.parametrize("cls", [
    kin.ThreeParallel, kin.SphericalWrist, kin.SevenSrs, ik.AnalyticSeeds, ik.General6R, ik.IkProblem,
])
def test_solver_constructors_share_public_and_native_keywords(cls):
    module = _liebe._ik if cls.__module__ == "liebe.ik" else _liebe._kinematics
    native = getattr(module, cls.__name__)
    assert list(inspect.signature(cls).parameters) == list(inspect.signature(native).parameters)


def test_kinematics_stubs_match_the_installed_native_signatures():
    stub = ast.parse(files("liebe").joinpath("_kinematics_native.pyi").read_text(encoding="utf-8"))
    native = _liebe._kinematics
    api = [node for node in stub.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    assert {node.name for node in api} == {name for name in dir(native) if not name.startswith("_")}
    for node in api:
        obj = getattr(native, node.name)
        if isinstance(node, ast.FunctionDef):
            assert list(inspect.signature(obj).parameters) == [arg.arg for arg in node.args.args]
            continue
        methods = [member for member in node.body if isinstance(member, ast.FunctionDef)]
        declared = {m.name for m in methods if not m.name.startswith("_")}
        assert declared == {name for name in dir(obj) if not name.startswith("_")}
        for method in methods:
            params = [arg.arg for arg in method.args.args]
            if method.name == "__init__":
                assert list(inspect.signature(obj).parameters) == params[1:]
            else:
                assert list(inspect.signature(getattr(obj, method.name)).parameters) == params


def test_kinematics_readme_examples_run_independently():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    section = readme.read_text(encoding="utf-8").split("## Move a robot arm", 1)[1]
    examples = re.findall(r"```python\n(.*?)\n```", section.split("\n## ", 1)[0], re.DOTALL)
    assert len(examples) >= 2
    for example in examples:
        exec(compile(example, str(readme), "exec"), {})


def test_unaligned_configuration_is_copied_before_borrowing():
    q = np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1)
    q[:] = [0.3, 0.2, -0.1]
    assert not q.flags.aligned
    chain = mixed_chain()
    target = chain.forward(q.copy())
    np.testing.assert_array_equal(chain.forward(q), target)
    np.testing.assert_array_equal(chain.kinematics(q).pose, target)
    assert chain.solve_ik(target, q).converged()
