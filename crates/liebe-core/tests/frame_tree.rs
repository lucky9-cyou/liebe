//! Runtime frames: `FrameTree`, `DynTransform`, static ↔ dynamic conversion.
#![cfg(feature = "alloc")]

mod se2;

use liebe_core::frames::{FrameError, FrameId, FrameTree, In, Transform, frames};
use liebe_core::{LieGroup, Vector};
use proptest::prelude::*;
use se2::{Se2, any_se2, distance};

frames!(World, Camera);

// Each edge has ‖t‖ ≤ √50 < 8. A round trip composes two four-edge paths,
// with a sine, a cosine, range reduction and two short dot products per edge.
const TOL: f64 = 8.0 * 8.0 * f64::EPSILON * 32.0;

/// `world ─ base ─ arm ─ hand` and `world ─ camera`, plus an unrelated root.
#[derive(Debug)]
struct Scene {
    tree: FrameTree<Se2>,
    world: FrameId,
    base: FrameId,
    arm: FrameId,
    hand: FrameId,
    camera: FrameId,
    elsewhere: FrameId,
    poses: [Se2; 4],
}

fn scene(poses: [Se2; 4]) -> Scene {
    let [world_from_base, base_from_arm, arm_from_hand, world_from_camera] = poses;
    let mut tree = FrameTree::new();
    let world = tree.add_root("world");
    let base = tree.add("base", world, world_from_base).unwrap();
    let arm = tree.add("arm", base, base_from_arm).unwrap();
    let hand = tree.add("hand", arm, arm_from_hand).unwrap();
    let camera = tree.add("camera", world, world_from_camera).unwrap();
    let elsewhere = tree.add_root("elsewhere");
    Scene { tree, world, base, arm, hand, camera, elsewhere, poses }
}

fn any_scene() -> impl Strategy<Value = Scene> {
    [any_se2(), any_se2(), any_se2(), any_se2()].prop_map(scene)
}

proptest! {
    #[test]
    fn tree_composes_through_the_common_ancestor(s in any_scene()) {
        let [world_from_base, base_from_arm, arm_from_hand, world_from_camera] = s.poses;
        let expected = world_from_camera.inverse() * world_from_base * base_from_arm * arm_from_hand;

        let camera_from_hand = s.tree.transform(s.camera, s.hand).unwrap();
        prop_assert_eq!((camera_from_hand.dst(), camera_from_hand.src()), (s.camera, s.hand));
        prop_assert!(distance(camera_from_hand.into_inner(), expected) < TOL);
    }

    #[test]
    fn tree_lookups_are_mutually_inverse(s in any_scene()) {
        let camera_from_hand = s.tree.transform(s.camera, s.hand).unwrap();
        let hand_from_camera = s.tree.transform(s.hand, s.camera).unwrap();
        let roundtrip = hand_from_camera.try_mul(camera_from_hand).unwrap();
        prop_assert_eq!((roundtrip.dst(), roundtrip.src()), (s.hand, s.hand));
        prop_assert!(distance(roundtrip.into_inner(), Se2::IDENTITY) < TOL);
    }

    #[test]
    fn composition_keeps_the_outer_frames_and_multiplies_in_order(s in any_scene()) {
        let camera_from_base = s.tree.transform(s.camera, s.base).unwrap();
        let base_from_hand = s.tree.transform(s.base, s.hand).unwrap();
        let camera_from_hand = camera_from_base.try_mul(base_from_hand).unwrap();
        prop_assert_eq!((camera_from_hand.dst(), camera_from_hand.src()), (s.camera, s.hand));
        let expected = camera_from_base.into_inner() * base_from_hand.into_inner();
        prop_assert_eq!(camera_from_hand.into_inner(), expected);
    }

    #[test]
    fn inverse_swaps_the_frames_and_inverts_the_group_element(s in any_scene()) {
        let camera_from_hand = s.tree.transform(s.camera, s.hand).unwrap();
        let hand_from_camera = camera_from_hand.inverse();
        prop_assert_eq!((hand_from_camera.dst(), hand_from_camera.src()), (s.hand, s.camera));
        prop_assert_eq!(hand_from_camera.into_inner(), camera_from_hand.get().inverse());
    }

    #[test]
    fn ancestor_lookup_is_the_parent_chain(s in any_scene()) {
        let [world_from_base, base_from_arm, _, _] = s.poses;
        let world_from_arm = s.tree.transform(s.world, s.arm).unwrap();
        prop_assert!(distance(world_from_arm.into_inner(), world_from_base * base_from_arm) < TOL);
        let base_from_base = s.tree.transform(s.base, s.base).unwrap();
        prop_assert!(distance(base_from_base.into_inner(), Se2::IDENTITY) < TOL);
    }

    #[test]
    fn dynamic_application_matches_static(a in any_se2(), x in -3.0..3.0f64, y in -3.0..3.0f64) {
        let Scene { camera, world, .. } = scene([Se2::IDENTITY; 4]);
        let world_from_camera = Transform::<World, Camera, Se2>::new(a);
        let p_camera = In::<Camera, _>::new(Vector([x, y]));

        let dynamic = world_from_camera.into_dyn(world, camera);
        let position = dynamic.try_mul(p_camera.into_dyn(camera)).unwrap();
        prop_assert_eq!(position.frame(), world);
        prop_assert_eq!(position.into_inner(), (world_from_camera * p_camera).into_inner());
    }
}

#[test]
fn mismatched_frames_are_rejected() {
    let s = scene([Se2::IDENTITY; 4]);
    let camera_from_hand = s.tree.transform(s.camera, s.hand).unwrap();
    let world_from_base = s.tree.transform(s.world, s.base).unwrap();
    assert_eq!(
        camera_from_hand.try_mul(world_from_base),
        Err(FrameError::Mismatch { expected: s.hand, found: s.world }),
    );

    let point = s.tree.tag(s.world, Vector([0.0, 0.0])).unwrap();
    assert_eq!(
        camera_from_hand.try_mul(point),
        Err(FrameError::Mismatch { expected: s.hand, found: s.world }),
    );
}

#[test]
fn disconnected_and_unknown_frames_are_errors() {
    let s = scene([Se2::IDENTITY; 4]);
    assert_eq!(
        s.tree.transform(s.elsewhere, s.hand),
        Err(FrameError::Disconnected { dst: s.elsewhere, src: s.hand }),
    );
    let unknown = s.tree.clone().add_root("other");
    assert_eq!(s.tree.transform(unknown, s.hand), Err(FrameError::Unknown(unknown)));
}

#[test]
fn tagging_requires_an_index_in_the_tree() {
    let empty = FrameTree::<Se2>::new();
    let unknown = scene([Se2::IDENTITY; 4]).world;
    assert_eq!(empty.tag(unknown, Vector([0.0, 0.0])), Err(FrameError::Unknown(unknown)));
}

#[test]
fn tagged_values_can_be_borrowed_and_recovered_without_copying() {
    let s = scene([Se2::IDENTITY; 4]);
    let points = vec![Vector([1.0, 2.0]), Vector([3.0, 4.0])];
    let address = points.as_ptr();
    let cloud = s.tree.tag(s.camera, points).unwrap();
    assert_eq!(cloud.frame(), s.camera);
    assert_eq!(cloud.get().as_ptr(), address);
    let recovered = cloud.into_inner();
    assert_eq!(recovered.as_ptr(), address);
    assert_eq!(recovered, [Vector([1.0, 2.0]), Vector([3.0, 4.0])]);
}

#[test]
fn disconnected_error_lists_destination_before_source() {
    let s = scene([Se2::IDENTITY; 4]);
    let error = s.tree.transform(s.elsewhere, s.hand).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("frames {} and {} are not connected", s.elsewhere.index(), s.hand.index()),
    );
}

#[test]
fn tree_indices_resolve_names_parents_and_updated_poses() {
    let mut s = scene([Se2::IDENTITY; 4]);
    assert_eq!(s.arm.index(), 2);
    assert_eq!(s.tree.find("arm"), Some(s.arm));
    assert_eq!(s.tree.name(s.hand), Ok("hand"));
    assert_eq!(s.tree.parent(s.hand), Ok(Some(s.arm)));
    assert_eq!(s.tree.parent(s.world), Ok(None));

    let moved = Se2 { theta: 0.5, t: Vector([1.0, 2.0]) };
    s.tree.set(s.camera, moved).unwrap();
    let world_from_camera = s.tree.transform(s.world, s.camera).unwrap();
    assert!(distance(world_from_camera.into_inner(), moved) < TOL);
}

#[test]
fn static_round_trip_checks_ids() {
    let Scene { camera, world, .. } = scene([Se2::IDENTITY; 4]);
    let a = Se2 { theta: 0.3, t: Vector([1.0, -1.0]) };
    let dynamic = Transform::<World, Camera, Se2>::new(a).into_dyn(world, camera);

    let back = dynamic.try_into_static::<World, Camera>(world, camera).unwrap();
    assert_eq!(back.into_inner(), a);
    assert_eq!(
        dynamic.try_into_static::<World, Camera>(world, world).map(Transform::into_inner),
        Err(FrameError::Mismatch { expected: world, found: camera }),
    );

    let p = In::<Camera, _>::new(Vector([1.0, 2.0])).into_dyn(camera);
    assert_eq!(p.try_into_static::<Camera>(camera).map(In::into_inner), Ok(Vector([1.0, 2.0])));
    assert_eq!(
        p.try_into_static::<Camera>(world).map(In::into_inner),
        Err(FrameError::Mismatch { expected: world, found: camera }),
    );
}
