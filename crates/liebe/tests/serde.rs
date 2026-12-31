//! The `liebe/serde` feature enables Serde on re-exported core types.
#![cfg(feature = "serde")]

use liebe::frames::{Transform, frames};
use liebe::{Se3, Vec3};

#[test]
fn tagged_poses_roundtrip_through_the_liebe_feature() {
    frames!(World, Tool);
    let world_from_tool = Transform::<World, Tool>::new(Se3::from_translation(Vec3::unit(2)));
    let encoded = serde_json::to_string(&world_from_tool).unwrap();
    let decoded: Transform<World, Tool> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, world_from_tool);
    assert!(serde_json::from_str::<Transform<Tool, World>>(&encoded).is_err());
}
