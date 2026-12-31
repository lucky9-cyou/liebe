"""PGA kernels against plain NumPy geometry: ``R p + t``, incidence and containment."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import rotation_vectors, same_rotation, unit_quaternions

from liebe import pga, so3


def random_motors(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` unit motors with their rotation matrices and translations."""
    q, t = unit_quaternions(rng, n), rng.normal(size=(n, 3))
    return pga.from_rotation_translation(q, t), so3.to_matrix(q), t


def random_planes(rng: np.random.Generator, n: int) -> np.ndarray:
    return pga.plane(rng.normal(size=(n, 3)), rng.normal(size=n))


def on_plane(p: np.ndarray, x: np.ndarray, atol: float = 1e-10) -> bool:
    """``N · x + d w = 0`` for every point, relative to the sizes involved."""
    scale = np.linalg.norm(p[..., 1:], axis=-1) * np.linalg.norm(x, axis=-1)
    return np.all(np.abs(np.sum(p[..., 1:] * x[..., :3], -1) + p[..., 0] * x[..., 3]) <= atol * scale)


def on_line(line: np.ndarray, x: np.ndarray, atol: float = 1e-10) -> bool:
    """The Euclidean point ``x`` satisfies ``x × d = m``."""
    d, m = line[..., :3], line[..., 3:]
    return np.allclose(np.cross(pga.xyz(x), d), m, atol=atol * (1 + np.abs(m).max()))


def parallel(a: np.ndarray, b: np.ndarray, atol: float = 1e-10) -> bool:
    """``a`` and ``b`` are proportional: their normalized forms agree up to sign."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    sign = np.sign(np.sum(a * b, axis=-1, keepdims=True))
    return np.allclose(a, sign * b, atol=atol)


# ---- Motors ----------------------------------------------------------------------------


def test_points_move_by_rotation_then_translation(rng):
    m, r, t = random_motors(rng, 128)
    p = rng.normal(size=(128, 3))
    moved = pga.xyz(pga.transform_point(m, pga.point(p)))
    assert np.allclose(moved, np.einsum("nij,nj->ni", r, p) + t, atol=1e-12)


def test_directions_only_rotate(rng):
    m, r, _ = random_motors(rng, 64)
    u = np.concatenate([rng.normal(size=(64, 3)), np.zeros((64, 1))], -1)
    moved = pga.transform_point(m, u)
    assert np.allclose(moved[..., :3], np.einsum("nij,nj->ni", r, u[..., :3]), atol=1e-12)
    assert np.all(moved[..., 3] == 0)


def test_rotation_translation_round_trip(rng):
    q, t = unit_quaternions(rng, 64), rng.normal(size=(64, 3))
    m = pga.from_rotation_translation(q, t)
    assert same_rotation(pga.rotation(m), q)
    assert np.allclose(pga.translation(m), t, atol=1e-12)


def test_compose_applies_the_right_factor_first(rng):
    (a, _, _), (b, _, _) = random_motors(rng, 64), random_motors(rng, 64)
    x = pga.point(rng.normal(size=(64, 3)))
    once = pga.transform_point(pga.compose(a, b), x)
    twice = pga.transform_point(a, pga.transform_point(b, x))
    assert np.allclose(pga.xyz(once), pga.xyz(twice), atol=1e-10)


def test_reverse_inverts_unit_motors(rng):
    m, _, _ = random_motors(rng, 64)
    identity = np.broadcast_to(np.eye(8)[0], m.shape)
    assert np.allclose(pga.compose(m, pga.reverse(m)), identity, atol=1e-12)
    assert np.allclose(pga.inverse(m), pga.reverse(m), atol=1e-12)


def test_inverse_handles_non_unit_motors(rng):
    m = rng.normal(size=(64, 8))
    identity = np.broadcast_to(np.eye(8)[0], m.shape)
    assert np.allclose(pga.compose(m, pga.inverse(m)), identity, atol=1e-9)


def test_normalize_restores_the_study_condition(rng):
    m, _, _ = random_motors(rng, 64)
    drifted = m * rng.uniform(0.5, 2.0, size=(64, 1)) + 1e-3 * rng.normal(size=(64, 8))
    unit = pga.normalize(drifted)
    s, b, c, k = unit[..., 0], unit[..., 1:4], unit[..., 4], unit[..., 5:]
    assert np.allclose(s**2 + np.sum(b**2, -1), 1.0, atol=1e-12)
    assert np.allclose(s * c - np.sum(b * k, -1), 0.0, atol=1e-12)
    assert np.allclose(pga.normalize(m), m, atol=1e-12)


def test_exp_matches_so3_and_the_left_jacobian(rng):
    omega, v = rotation_vectors(rng, 128), rng.normal(size=(128, 3))
    m = pga.exp(np.concatenate([v, omega], -1))
    assert same_rotation(pga.rotation(m), so3.exp(omega))
    expected_t = np.einsum("nij,nj->ni", so3.left_jacobian(omega), v)
    assert np.allclose(pga.translation(m), expected_t, atol=1e-12)


def test_log_inverts_exp(rng):
    xi = np.concatenate([rng.normal(size=(128, 3)), rotation_vectors(rng, 128)], -1)
    assert np.allclose(pga.log(pga.exp(xi)), xi, atol=1e-10)


def test_pure_translation_twists(rng):
    v = rng.normal(size=(32, 3))
    m = pga.exp(np.concatenate([v, np.zeros((32, 3))], -1))
    assert np.allclose(pga.translation(m), v, atol=1e-14)
    assert np.allclose(pga.log(m)[..., :3], v, atol=1e-14)


# ---- Planes and lines under motion -----------------------------------------------------


def test_moved_planes_contain_moved_points(rng):
    m, _, _ = random_motors(rng, 64)
    p, q, r = (pga.point(rng.normal(size=(64, 3))) for _ in range(3))
    plane = pga.join_point_line(p, pga.join_points(q, r))
    moved = pga.transform_plane(m, plane)
    assert all(on_plane(moved, pga.transform_point(m, x)) for x in (p, q, r))


def test_moved_lines_contain_moved_points(rng):
    m, _, _ = random_motors(rng, 64)
    p, q = (pga.point(rng.normal(size=(64, 3))) for _ in range(2))
    moved = pga.transform_line(m, pga.join_points(p, q))
    assert on_line(moved, pga.transform_point(m, p))
    assert on_line(moved, pga.transform_point(m, q))


# ---- Incidence -------------------------------------------------------------------------


def test_join_points_contains_both_and_runs_from_first_to_second(rng):
    p, q = rng.normal(size=(128, 3)), rng.normal(size=(128, 3))
    line = pga.join_points(pga.point(p), pga.point(q))
    assert on_line(line, pga.point(p)) and on_line(line, pga.point(q))
    assert np.allclose(line[..., :3], q - p, atol=1e-12)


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
    assert np.allclose(pga.xyz(x), p + s[:, None] * u, atol=1e-8)


def test_parallel_planes_meet_in_an_ideal_line():
    p, q = pga.plane([0.0, 0.0, 1.0], 0.0), pga.plane([0.0, 0.0, 2.0], -3.0)
    line = pga.meet_planes(p, q)
    assert np.allclose(line[:3], 0) and not np.allclose(line[3:], 0)


def test_three_planes_meet_in_their_common_point(rng):
    x = rng.normal(size=(64, 3))
    planes = [pga.plane(n, -np.sum(n * x, -1)) for n in rng.normal(size=(3, 64, 3))]
    corner = pga.meet_plane_line(planes[2], pga.meet_planes(planes[0], planes[1]))
    assert np.allclose(pga.xyz(corner), x, atol=1e-8)


# ---- Reflections -----------------------------------------------------------------------


def test_reflect_point_mirrors_across_the_plane(rng):
    plane, p = random_planes(rng, 128), rng.normal(size=(128, 3))
    n, d = plane[..., 1:], plane[..., 0]
    householder = p - 2 * ((np.sum(n * p, -1) + d) / np.sum(n * n, -1))[:, None] * n
    mirrored = pga.reflect_point(plane, pga.point(p))
    assert np.allclose(mirrored[..., 3], -1.0)
    assert np.allclose(pga.xyz(mirrored), householder, atol=1e-10)


def test_reflections_preserve_meets(rng):
    mirror, p, q = random_planes(rng, 64), random_planes(rng, 64), random_planes(rng, 64)
    before = pga.reflect_line(mirror, pga.meet_planes(p, q))
    after = pga.meet_planes(pga.reflect_plane(mirror, p), pga.reflect_plane(mirror, q))
    assert np.allclose(before, after, atol=1e-10)


def test_reflections_negate_joins(rng):
    mirror = random_planes(rng, 64)
    x, y = (pga.point(rng.normal(size=(64, 3))) for _ in range(2))
    before = pga.reflect_line(mirror, pga.join_points(x, y))
    after = pga.join_points(pga.reflect_point(mirror, x), pga.reflect_point(mirror, y))
    assert np.allclose(before, -after, atol=1e-10)


def test_reflect_line_contains_mirrored_points(rng):
    mirror = random_planes(rng, 64)
    x, y = (pga.point(rng.normal(size=(64, 3))) for _ in range(2))
    mirrored = pga.reflect_line(mirror, pga.join_points(x, y))
    assert on_line(mirrored, pga.reflect_point(mirror, x))


# ---- Validation and dtypes -------------------------------------------------------------


def test_screws_are_not_lines():
    with pytest.raises(ValueError, match="Plücker"):
        pga.transform_line(np.eye(8)[0], [1.0, 0, 0, 1.0, 0, 0])


def test_lines_through_the_origin_pass_validation():
    assert np.allclose(pga.transform_line(np.eye(8)[0], [0.0, 0, 1, 0, 0, 0]), [0, 0, 1, 0, 0, 0])


def test_float32_geometry(rng):
    m, r, t = random_motors(rng, 32)
    p = rng.normal(size=(32, 3))
    moved = pga.xyz(pga.transform_point(m.astype(np.float32), pga.point(p.astype(np.float32))))
    assert moved.dtype == np.float32
    assert np.allclose(moved, np.einsum("nij,nj->ni", r, p) + t, atol=1e-5)
