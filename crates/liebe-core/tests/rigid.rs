//! Rigid components of a pose.

use liebe_core::{LieGroup, Se3, Sim3, So3, Vec3};

#[test]
fn applying_translation_after_rotation_gives_the_pose() {
    let rotation = So3::exp(Vec3::new(0.2, -0.1, 0.5));
    let translation = Vec3::new(1.0, 2.0, 3.0);
    let pose = Se3::from_translation(translation) * Se3::from_rotation(rotation);
    assert_eq!(pose, Se3::new(rotation, translation));
    let similarity = Sim3::from_translation(translation) * Sim3::from_rotation(rotation);
    assert_eq!(similarity, Sim3::new(rotation, translation, 1.0));
}
