"""PGA kernels against plain NumPy geometry: ``R p + t``, incidence and containment."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import (
    MOTION_TOL, ROTATION_TOL, assert_close, rotation_vectors, same_rotation, unit_quaternions,
)

from liebe import _liebe, ik, pga, so3


def random_motors(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` unit motors with their rotation matrices and translations."""
    q, t = unit_quaternions(rng, n), rng.normal(size=(n, 3))
    return pga.motor_new(q, t), so3.to_matrix(q), t


def random_planes(rng: np.random.Generator, n: int) -> np.ndarray:
    return pga.plane(rng.normal(size=(n, 3)), rng.normal(size=n))


def on_plane(p: np.ndarray, x: np.ndarray, atol: float = MOTION_TOL) -> bool:
    """``N · x + d w = 0`` for every point, relative to the sizes involved."""
    scale = np.linalg.norm(p[..., 1:], axis=-1) * np.linalg.norm(x, axis=-1)
    residual = np.sum(p[..., 1:] * x[..., :3], -1) + p[..., 0] * x[..., 3]
    return np.all(np.abs(residual) <= atol * scale)


def on_line(line: np.ndarray, x: np.ndarray, atol: float = MOTION_TOL) -> bool:
    """The Euclidean point ``x`` satisfies ``x × d = m``."""
    d, m = line[..., :3], line[..., 3:]
    return np.allclose(np.cross(pga.xyz(x), d), m, atol=atol * (1 + np.abs(m).max()), rtol=0)


def parallel(a: np.ndarray, b: np.ndarray, atol: float = MOTION_TOL) -> bool:
    """``a`` and ``b`` are proportional: their normalized forms agree up to sign."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    sign = np.sign(np.sum(a * b, axis=-1, keepdims=True))
    return np.allclose(a, sign * b, atol=atol, rtol=0)


# ---- Motors ----------------------------------------------------------------------------


def test_points_move_by_rotation_then_translation(rng):
    m, r, t = random_motors(rng, 128)
    p = rng.normal(size=(128, 3))
    moved = pga.xyz(pga.act_point(m, pga.point(p)))
    assert_close(moved, np.einsum("nij,nj->ni", r, p) + t, MOTION_TOL)


def test_directions_only_rotate(rng):
    m, r, _ = random_motors(rng, 64)
    u = np.concatenate([rng.normal(size=(64, 3)), np.zeros((64, 1))], -1)
    moved = pga.act_point(m, u)
    assert_close(moved[..., :3], np.einsum("nij,nj->ni", r, u[..., :3]), MOTION_TOL)
    assert np.all(moved[..., 3] == 0)


def test_quaternion_preserves_motor_scale_and_hamilton_signs():
    m = np.array([-2.0, 3, -4, 5, 6, 7, 8, 9])
    expected = [-2, -3, 4, -5]
    np.testing.assert_array_equal(pga.quaternion(m=m), expected)
    np.testing.assert_array_equal(_liebe.pga_quaternion(m=m), expected)
    assert not hasattr(pga, "rotation")
    assert not hasattr(_liebe, "pga_rotation")


def test_pga_keyword_arguments_translate_a_plucker_line():
    xi = np.array([0.0, 2, 0, 0, 0, 0])
    line = pga.line(through=[0, 0, 0], direction=[1, 0, 0])
    # The shifted x-axis has moment (0, 2, 0) × (1, 0, 0).
    expected = [1, 0, 0, 0, 0, -2]
    np.testing.assert_array_equal(pga.act_line(plucker=line, m=pga.exp(xi=xi)), expected)
    native = _liebe.pga_act_line(plucker=line, m=_liebe.pga_exp(xi=xi))
    np.testing.assert_array_equal(native, expected)


def test_rotation_translation_round_trip(rng):
    q, t = unit_quaternions(rng, 64), rng.normal(size=(64, 3))
    m = pga.motor_new(q, t)
    assert same_rotation(pga.quaternion(m), q)
    assert_close(pga.translation(m), t, MOTION_TOL)


def test_compose_applies_the_right_factor_first(rng):
    (a, _, _), (b, _, _) = random_motors(rng, 64), random_motors(rng, 64)
    x = pga.point(rng.normal(size=(64, 3)))
    once = pga.act_point(pga.compose(a, b), x)
    twice = pga.act_point(a, pga.act_point(b, x))
    assert_close(pga.xyz(once), pga.xyz(twice), MOTION_TOL)


def test_reverse_inverts_unit_motors(rng):
    m, _, _ = random_motors(rng, 64)
    identity = np.broadcast_to(np.eye(8)[0], m.shape)
    assert_close(pga.compose(m, pga.reverse(m)), identity, MOTION_TOL)
    assert_close(pga.inverse(m), pga.reverse(m), MOTION_TOL)


def test_inverse_handles_non_unit_motors(rng):
    m = rng.normal(size=(64, 8))
    identity = np.broadcast_to(np.eye(8)[0], m.shape)
    assert_close(pga.compose(m, pga.inverse(m)), identity, MOTION_TOL)


def test_normalize_restores_the_study_condition(rng):
    m, _, _ = random_motors(rng, 64)
    drifted = m * rng.uniform(0.5, 2.0, size=(64, 1)) + 1e-3 * rng.normal(size=(64, 8))
    unit = pga.normalize(drifted)
    s, b, c, k = unit[..., 0], unit[..., 1:4], unit[..., 4], unit[..., 5:]
    assert_close(s**2 + np.sum(b**2, -1), 1.0, MOTION_TOL)
    assert_close(s * c - np.sum(b * k, -1), 0.0, MOTION_TOL)
    assert_close(pga.normalize(m), m, MOTION_TOL)


def test_exp_matches_so3_and_the_left_jacobian(rng):
    omega, v = rotation_vectors(rng, 128), rng.normal(size=(128, 3))
    m = pga.exp(np.concatenate([v, omega], -1))
    assert same_rotation(pga.quaternion(m), so3.exp(omega))
    expected_t = np.einsum("nij,nj->ni", so3.left_jacobian(omega), v)
    assert_close(pga.translation(m), expected_t, MOTION_TOL)


def test_log_inverts_exp(rng):
    xi = np.concatenate([rng.normal(size=(128, 3)), rotation_vectors(rng, 128)], -1)
    assert_close(pga.log(pga.exp(xi)), xi, MOTION_TOL)


def test_pure_translation_twists(rng):
    v = rng.normal(size=(32, 3))
    m = pga.exp(np.concatenate([v, np.zeros((32, 3))], -1))
    assert np.array_equal(pga.translation(m), v)
    assert np.array_equal(pga.log(m)[..., :3], v)


# ---- Planes and lines under motion -----------------------------------------------------


def test_plane_action_rotates_normal_and_shifts_offset(rng):
    motor, r, t = random_motors(rng, 64)
    n, d = rng.normal(size=(64, 3)), rng.normal(size=64)
    moved = pga.act_plane(motor, pga.plane(n, d))
    rn = np.einsum("nij,nj->ni", r, n)
    assert_close(moved[..., 1:], rn, MOTION_TOL)
    assert_close(moved[..., 0], d - np.sum(rn * t, axis=-1), MOTION_TOL)


def test_line_action_transforms_plucker_coordinates(rng):
    motor, r, t = random_motors(rng, 64)
    p, u = rng.normal(size=(64, 3)), rng.normal(size=(64, 3))
    moved = pga.act_line(motor, pga.line(p, u))
    ru = np.einsum("nij,nj->ni", r, u)
    rm = np.einsum("nij,nj->ni", r, np.cross(p, u))
    assert_close(moved[..., :3], ru, MOTION_TOL)
    assert_close(moved[..., 3:], rm + np.cross(t, ru), MOTION_TOL)


def test_moved_planes_contain_moved_points(rng):
    m, _, _ = random_motors(rng, 64)
    p, q, r = (pga.point(rng.normal(size=(64, 3))) for _ in range(3))
    plane = pga.join_point_line(p, pga.join_points(q, r))
    moved = pga.act_plane(m, plane)
    assert all(on_plane(moved, pga.act_point(m, x)) for x in (p, q, r))


def test_moved_lines_contain_moved_points(rng):
    m, _, _ = random_motors(rng, 64)
    p, q = (pga.point(rng.normal(size=(64, 3))) for _ in range(2))
    moved = pga.act_line(m, pga.join_points(p, q))
    assert on_line(moved, pga.act_point(m, p))
    assert on_line(moved, pga.act_point(m, q))


# ---- Incidence -------------------------------------------------------------------------


def test_join_points_contains_both_and_runs_from_first_to_second(rng):
    p, q = rng.normal(size=(128, 3)), rng.normal(size=(128, 3))
    line = pga.join_points(pga.point(p), pga.point(q))
    assert on_line(line, pga.point(p)) and on_line(line, pga.point(q))
    assert np.array_equal(line[..., :3], q - p)


def test_join_point_line_contains_the_point_and_the_line(rng):
    p, q, r = (pga.point(rng.normal(size=(128, 3))) for _ in range(3))
    plane = pga.join_point_line(r, pga.join_points(p, q))
    assert on_plane(plane, p) and on_plane(plane, q) and on_plane(plane, r)
    normal = np.cross(pga.xyz(q) - pga.xyz(p), pga.xyz(r) - pga.xyz(p))
    assert parallel(plane[..., 1:], normal)


def test_meet_planes_lies_in_both(rng):
    p, q = random_planes(rng, 128), random_planes(rng, 128)
    line = pga.meet_planes(p, q)
    assert parallel(line[..., :3], np.cross(p[..., 1:], q[..., 1:]))
    x = pga.meet_plane_line(random_planes(rng, 128), line)
    assert on_plane(p, x) and on_plane(q, x)


def test_meet_plane_line_is_the_piercing_point(rng):
    p, u, plane = rng.normal(size=(128, 3)), rng.normal(size=(128, 3)), random_planes(rng, 128)
    x = pga.meet_plane_line(plane, pga.line(p, u))
    n, d = plane[..., 1:], plane[..., 0]
    s = -(np.sum(n * p, -1) + d) / np.sum(n * u, -1)
    # A near-parallel line amplifies division errors in proportion to the distance.
    expected = p + s[:, None] * u
    assert_close(pga.xyz(x), expected, ROTATION_TOL * np.max(np.abs(expected)))


def test_parallel_planes_meet_in_an_ideal_line():
    p, q = pga.plane([0.0, 0.0, 1.0], 0.0), pga.plane([0.0, 0.0, 2.0], -3.0)
    line = pga.meet_planes(p, q)
    np.testing.assert_array_equal(line, [0, 0, 0, 0, 0, 3])


def test_three_planes_meet_in_their_common_point(rng):
    x = rng.normal(size=(64, 3))
    normals = rng.normal(size=(3, 64, 3))
    planes = [pga.plane(n, -np.sum(n * x, -1)) for n in normals]
    corner = pga.meet_plane_line(planes[2], pga.meet_planes(planes[0], planes[1]))
    # Each intersection solves Nx = −d, sensitive to nearly dependent normals.
    conditioning = np.max(np.linalg.cond(normals.swapaxes(0, 1)))
    assert_close(pga.xyz(corner), x, MOTION_TOL * conditioning)


# ---- Reflections -----------------------------------------------------------------------


def test_reflect_point_mirrors_across_the_plane(rng):
    plane, p = random_planes(rng, 128), rng.normal(size=(128, 3))
    n, d = plane[..., 1:], plane[..., 0]
    householder = p - 2 * ((np.sum(n * p, -1) + d) / np.sum(n * n, -1))[:, None] * n
    mirrored = pga.reflect_point(plane, pga.point(p))
    assert np.all(mirrored[..., 3] == -1.0)
    assert_close(pga.xyz(mirrored), householder, MOTION_TOL)


def test_reflections_preserve_meets(rng):
    mirror, p, q = random_planes(rng, 64), random_planes(rng, 64), random_planes(rng, 64)
    before = pga.reflect_line(mirror, pga.meet_planes(p, q))
    after = pga.meet_planes(pga.reflect_plane(mirror, p), pga.reflect_plane(mirror, q))
    assert_close(before, after, MOTION_TOL)


def test_reflections_negate_joins(rng):
    mirror = random_planes(rng, 64)
    x, y = (pga.point(rng.normal(size=(64, 3))) for _ in range(2))
    before = pga.reflect_line(mirror, pga.join_points(x, y))
    after = pga.join_points(pga.reflect_point(mirror, x), pga.reflect_point(mirror, y))
    assert_close(before, -after, MOTION_TOL)


def test_reflect_line_contains_mirrored_points(rng):
    mirror = random_planes(rng, 64)
    x, y = (pga.point(rng.normal(size=(64, 3))) for _ in range(2))
    mirrored = pga.reflect_line(mirror, pga.join_points(x, y))
    assert on_line(mirrored, pga.reflect_point(mirror, x))


# ---- Validation and dtypes -------------------------------------------------------------


def test_screws_are_not_lines():
    with pytest.raises(ValueError, match="Plücker"):
        pga.act_line(np.eye(8)[0], [1.0, 0, 0, 1.0, 0, 0])


def test_lines_through_the_origin_pass_validation():
    axis = [0.0, 0, 1, 0, 0, 0]
    np.testing.assert_array_equal(pga.act_line(np.eye(8)[0], axis), axis)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_line_with_one_ulp_offset_preserves_its_moment_and_passes_validation(dtype):
    direction = np.array([1, 3, 5], dtype=dtype)
    point = direction.copy()
    point[0] = np.nextafter(dtype(1), dtype(2))
    line = pga.line(through=point, direction=direction)
    moment = np.array([0, -5, 3], dtype=dtype) * np.finfo(dtype).eps
    np.testing.assert_array_equal(line, np.concatenate((direction, moment)))
    np.testing.assert_array_equal(pga.act_line(np.eye(8, dtype=dtype)[0], line), line)
    ik.Goal.on_line(0, np.zeros(3), line)


def test_float32_geometry(rng):
    m, r, t = random_motors(rng, 32)
    p = rng.normal(size=(32, 3))
    moved = pga.xyz(pga.act_point(m.astype(np.float32), pga.point(p.astype(np.float32))))
    assert moved.dtype == np.float32
    # Two motor products and homogeneous division at the output scale.
    expected = np.einsum("nij,nj->ni", r, p) + t
    assert_close(moved, expected, 16 * np.finfo(np.float32).eps * np.max(np.abs(expected)))


def test_nonunit_motor_preserves_homogeneous_weight_factor():
    m = 2 * pga.motor_new([1, 0, 0, 0], [1, 2, 3])
    points = np.array([[1, 2, 3, 0], [1, 2, 3, -2], [1, 2, 3, 1]])
    moved = pga.act_point(m, points)
    np.testing.assert_array_equal(moved, [[4, 8, 12, 0], [-4, -8, -12, -8], [8, 16, 24, 4]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_plucker_validation_handles_extreme_scales(dtype):
    scales = [np.finfo(dtype).smallest_subnormal, np.finfo(dtype).max]
    identity = np.eye(8, dtype=dtype)[0]
    for scale in scales:
        d = np.array([scale, 0, 0], dtype=dtype)
        m = np.array([0, scale, 0], dtype=dtype)
        with pytest.raises(ValueError, match="Plücker"):
            pga.act_line(identity, np.concatenate((d, d)))
        valid = np.concatenate((d, m))
        np.testing.assert_array_equal(pga.act_line(identity, valid), valid)


@pytest.mark.parametrize("dtype", [np.int64, np.float16, np.float32, np.float64])
def test_geometry_constructors_broadcast_and_promote(dtype):
    p = np.array([1, 2, 3], dtype=dtype)
    u = np.array([[1, 0, 0], [0, 1, 0]], dtype=dtype)
    d = np.array([-1, -2], dtype=dtype)
    expected = np.float32 if dtype is np.float32 else np.float64
    lines = pga.line(p, u)
    planes = pga.plane(u, d)
    assert lines.dtype == planes.dtype == pga.point(p).dtype == expected
    np.testing.assert_array_equal(lines, [[1, 0, 0, 0, 3, -2], [0, 1, 0, -3, 0, 1]])
    np.testing.assert_array_equal(planes, [[-1, 1, 0, 0], [-2, 0, 1, 0]])


def test_pga_element_widths_are_not_broadcast_dimensions():
    with pytest.raises(ValueError, match=r"\.\.\., 3"):
        pga.point([1, 2])
    with pytest.raises(ValueError, match=r"\.\.\., 4"):
        pga.xyz([1, 2, 3])
    with pytest.raises(ValueError, match=r"\.\.\., 3"):
        pga.plane([1], 3)
    with pytest.raises(ValueError, match=r"\.\.\., 3"):
        pga.line([1, 2, 3], [0])


def test_line_validation_uses_precision_before_promotion():
    # A residual of ε32 lies below √ε32 and above √ε64.
    line = np.array([1, 0, 0, np.finfo(np.float32).eps, 1, 0], dtype=np.float32)
    motor = np.eye(8)[0]
    np.testing.assert_array_equal(pga.act_line(motor, line), line)
    with pytest.raises(ValueError, match="Plücker"):
        pga.act_line(motor, line.astype(np.float64))
