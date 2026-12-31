//! The `liebe/serde` feature enables Serde on re-exported core types.
#![cfg(feature = "serde")]

use liebe::frames::{Transform, frames};
use liebe::{Se3, Vec3};

frames!(World, Tool);

fn world_from_tool() -> Transform<World, Tool> {
    Transform::new(Se3::from_translation(Vec3::unit(2)))
}

#[test]
fn tagged_poses_roundtrip_through_the_liebe_feature() {
    let world_from_tool = world_from_tool();
    let encoded = serde_json::to_string(&world_from_tool).unwrap();
    let decoded: Transform<World, Tool> = serde_json::from_str(&encoded).unwrap();
    // The unit translation and all its motor coefficients are exact binary fractions.
    assert_eq!(decoded, world_from_tool);
}

#[test]
fn reversed_frame_tags_are_rejected() {
    let encoded = serde_json::to_string(&world_from_tool()).unwrap();
    let error = serde_json::from_str::<Transform<Tool, World>>(&encoded).unwrap_err();
    assert!(error.to_string().contains(r#"expected frame "Tool""#), "{error}");
}
