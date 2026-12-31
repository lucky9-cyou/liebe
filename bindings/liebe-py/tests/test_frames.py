"""Runtime frame queries against independent homogeneous matrix products."""

from __future__ import annotations

import ast
import inspect
from importlib.resources import files

import numpy as np
import pytest
from conftest import unit_quaternions

from liebe import _liebe, frames, se3

IDENTITY = np.array([1.0, 0, 0, 0, 0, 0, 0])


def test_ids_follow_insertion_order_and_find_returns_the_first_match():
    tree = frames.FrameTree()
    assert len(tree) == 0
    world = tree.add_root("world")
    camera = tree.add("相机", world, IDENTITY)
    other = tree.add_root("相机")
    assert (world, camera, other) == (0, 1, 2)
    assert len(tree) == 3
    assert tree.name(camera) == "相机"
    assert tree.find("相机") == camera
    assert tree.find("missing") is None
    assert tree.parent(camera) == world
    assert tree.parent(world) is tree.parent(other) is None


def test_transform_matches_homogeneous_matrices_between_all_branches(rng):
    tree = frames.FrameTree()
    world = tree.add_root("world")
    parents = [world, 1, 2, 1, 4, world]
    world_from = [np.eye(4)]
    for parent, q in zip(parents, unit_quaternions(rng, len(parents))):
        t = rng.uniform(-1, 1, 3)
        tree.add(str(len(tree)), parent, [*q, *t])
        w, x, y, z = q
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        edge = np.eye(4)
        edge[:3, :3] += 2 * (w * k + k @ k)
        edge[:3, 3] = t
        world_from.append(world_from[parent] @ edge)

    # At most six unit-scale rigid products plus a 4 x 4 solve.
    for dst, world_from_dst in enumerate(world_from):
        for src, world_from_src in enumerate(world_from):
            expected = np.linalg.solve(world_from_dst, world_from_src)
            actual = se3.to_matrix(tree.transform(dst=dst, src=src))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=64 * np.finfo(float).eps)
        np.testing.assert_array_equal(tree.transform(dst, dst), IDENTITY)


def test_transform_avoids_round_off_above_the_common_ancestor():
    tree = frames.FrameTree()
    world = tree.add_root("world")
    rig = tree.add("rig", world, [1, 0, 0, 0, 2**60, 0, 0])
    left = tree.add("left", rig, [1, 0, 0, 0, 1, 0, 0])
    right = tree.add("right", rig, [1, 0, 0, 0, 2, 0, 0])
    np.testing.assert_array_equal(tree.transform(left, right), [1, 0, 0, 0, 1, 0, 0])


def test_set_moves_descendants_and_keeps_their_local_edges():
    tree = frames.FrameTree()
    world = tree.add_root("world")
    rig = tree.add("rig", world, IDENTITY)
    rig_from_camera = [1, 0, 0, 0, 1, 0, 0]
    camera = tree.add("camera", rig, rig_from_camera)
    tree.set(child=rig, parent_from_child=[0, 0, 0, 1, 3, 0, 0])
    np.testing.assert_array_equal(tree.transform(world, camera), [0, 0, 0, 1, 2, 0, 0])
    np.testing.assert_array_equal(tree.transform(rig, camera), rig_from_camera)


@pytest.mark.parametrize("scale", [np.finfo(float).max, np.finfo(float).smallest_subnormal])
def test_pose_storage_normalizes_quaternions_and_owns_its_values(scale):
    tree = frames.FrameTree()
    world = tree.add_root("world")
    pose = np.empty(14)[::2]
    pose[:] = [scale, 0, 0, 0, 1, 2, 3]
    camera = tree.add(name="camera", parent=world, parent_from_child=pose)
    pose[:] = 0
    result = tree.transform(world, camera)
    result[:] = 0
    np.testing.assert_array_equal(tree.transform(world, camera), [1, 0, 0, 0, 1, 2, 3])


def test_act_rotates_and_translates_point_batches_in_double_precision():
    tree = frames.FrameTree()
    world = tree.add_root("world")
    camera = tree.add("camera", world, np.array([0, 0, 0, 1, 1, 2, 3], dtype=np.float32))
    points = np.arange(36, dtype=np.float32).reshape(2, 3, 6)[..., ::2]
    moved = tree.act(world, camera, points)
    assert moved.dtype == tree.transform(world, camera).dtype == np.float64
    np.testing.assert_array_equal(moved, points * [-1, -1, 1] + [1, 2, 3])
    assert tree.act(world, camera, np.empty((2, 0, 3))).shape == (2, 0, 3)
    with pytest.raises(ValueError, match=r"\.\.\., 3"):
        tree.act(world, camera, np.zeros((3, 2)))


def test_frame_action_rejects_complex_points():
    tree = frames.FrameTree()
    world = tree.add_root("world")
    with pytest.raises(ValueError, match="real"):
        tree.act(world, world, [1 + 1j, 2, 3])


@pytest.mark.parametrize(
    ("pose", "reason"),
    [
        (1, "shape"),
        (np.ones(6), "shape"),
        (np.ones(8), "shape"),
        (np.ones((1, 7)), "shape"),
        (np.ones((7, 1)), "shape"),
        (np.eye(4), "shape"),
        ([1, 0, 0, 0, 0, 0, complex(2, np.nan)], "real"),
        (np.array([1, 0, 0, 0, np.complex128(complex(1, np.nan)), 0, 0], dtype=object), "real"),
        (np.zeros(7), "quaternion"),
        ([1, np.nan, 0, 0, 0, 0, 0], "quaternion"),
        ([1, 0, 0, 0, 0, np.inf, 0], "translation"),
    ],
)
def test_invalid_poses_leave_the_tree_unchanged(pose, reason):
    tree = frames.FrameTree()
    world = tree.add_root("world")
    rig = tree.add("rig", world, IDENTITY)
    with pytest.raises(ValueError, match=reason):
        tree.add("camera", rig, pose)
    with pytest.raises(ValueError, match=reason):
        tree.set(rig, pose)
    assert len(tree) == 2
    assert tree.find("camera") is None
    np.testing.assert_array_equal(tree.transform(world, rig), IDENTITY)


@pytest.mark.parametrize("unknown", [-1, 1, 2**63, -(2**127), 2**127])
def test_unknown_ids_never_wrap_or_insert(unknown):
    tree = frames.FrameTree()
    root = tree.add_root("world")
    with pytest.raises(ValueError, match="unknown frame"):
        tree.add("camera", unknown, IDENTITY)
    with pytest.raises(ValueError, match="unknown frame"):
        tree.set(unknown, IDENTITY)
    with pytest.raises(ValueError, match="unknown frame"):
        tree.name(unknown)
    with pytest.raises(ValueError, match="unknown frame"):
        tree.parent(unknown)
    with pytest.raises(ValueError, match="unknown frame"):
        tree.transform(root, unknown)
    with pytest.raises(ValueError, match="unknown frame"):
        tree.transform(unknown, root)
    assert len(tree) == 1


def test_separate_roots_have_no_relative_pose():
    tree = frames.FrameTree()
    world = tree.add_root("world")
    camera = tree.add("camera", world, IDENTITY)
    other = tree.add_root("other")
    with pytest.raises(ValueError, match=f"frames {camera} and {other} are not connected"):
        tree.transform(camera, other)
    with pytest.raises(ValueError, match="root"):
        tree.set(world, IDENTITY)


def test_native_tree_rejects_unknown_indices_outside_signed_machine_range():
    native = _liebe._frames.FrameTree()
    native.add_root("root")
    with pytest.raises(ValueError, match="unknown frame"):
        native.name(2**63)


def test_wrapper_aligns_poses_and_native_tree_validates_storage():
    tree = frames.FrameTree()
    world = tree.add_root("world")
    pose = np.ndarray((7,), dtype=np.float64, buffer=bytearray(57), offset=1)
    pose[:] = IDENTITY
    camera = tree.add("camera", world, pose)
    np.testing.assert_array_equal(tree.transform(world, camera), IDENTITY)

    native = _liebe._frames.FrameTree()
    root = native.add_root("root")
    with pytest.raises(TypeError, match="aligned"):
        native.add("camera", root, pose)
    with pytest.raises(ValueError, match="shape"):
        native.add("camera", root, np.ones(6))
    assert len(native) == 1


def test_native_frame_stubs_match_the_wheel():
    stub = files("liebe").joinpath("_frames_native.pyi").read_text(encoding="utf-8")
    (declaration,) = (node for node in ast.parse(stub).body if isinstance(node, ast.ClassDef))
    native = getattr(_liebe._frames, declaration.name)
    methods = {node.name: node for node in declaration.body if isinstance(node, ast.FunctionDef)}
    assert {name for name in methods if not name.startswith("_")} == {
        name for name in dir(native) if not name.startswith("_")
    }
    for name, method in methods.items():
        if not name.startswith("_"):
            signature = inspect.signature(getattr(native, name))
            assert list(signature.parameters) == [arg.arg for arg in method.args.args]
