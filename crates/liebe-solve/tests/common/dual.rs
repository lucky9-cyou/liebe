//! Two seven-axis arms with shoulders separated by 60 cm.

use liebe::kinematics::{JointId, Tree};
use liebe::{Se3, So3, Vec3};

use crate::robots::arm7;

pub fn dual_arm() -> (Tree<f64>, JointId, JointId) {
    let arm = arm7();
    let mut tree = Tree::new();
    let [left, right] = [0.3, -0.3].map(|offset| {
        let mount = Se3::new(So3::IDENTITY, Vec3::new(0.0, offset, 0.0));
        let mut parent = None;
        for screw in arm.screws() {
            parent = Some(tree.add(parent, mount * *screw, mount * arm.home()).unwrap());
        }
        parent.expect("seven joints per branch")
    });
    (tree, left, right)
}
