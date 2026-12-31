//! Robot models shared by kinematics, inverse kinematics and continuation tests.

use liebe::kinematics::{Chain, Screw};
use liebe::{Matrix, Se3, So3, Vec3};

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// The UR5 in its zero configuration (Lynch & Park, *Modern Robotics*, Example 4.5).
pub fn ur5() -> Chain<f64, 6> {
    let (w1, w2, l1, l2, h1, h2) = (0.109, 0.082, 0.425, 0.392, 0.089, 0.095);
    let (y, z) = (v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let screws = [
        Screw::revolute(z, v3(0.0, 0.0, 0.0)),
        Screw::revolute(y, v3(0.0, 0.0, h1)),
        Screw::revolute(y, v3(l1, 0.0, h1)),
        Screw::revolute(y, v3(l1 + l2, 0.0, h1)),
        Screw::revolute(-z, v3(l1 + l2, w1, 0.0)),
        Screw::revolute(y, v3(l1 + l2, 0.0, h1 - h2)),
    ];
    let r = So3::from_matrix(&Matrix([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]));
    Chain::new(screws, Se3::new(r, v3(l1 + l2, w1 + w2, h1 - h2)))
}

/// A 7-DoF anthropomorphic arm: spherical shoulder, elbow, spherical wrist.
pub fn arm7() -> Chain<f64, 7> {
    let (x, y, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let (shoulder, elbow, wrist) = (v3(0.0, 0.0, 0.3), v3(0.0, 0.0, 0.7), v3(0.0, 0.0, 1.1));
    let screws = [
        Screw::revolute(z, shoulder),
        Screw::revolute(y, shoulder),
        Screw::revolute(z, shoulder),
        Screw::revolute(y, elbow),
        Screw::revolute(z, wrist),
        Screw::revolute(y, wrist),
        Screw::revolute(x, wrist),
    ];
    Chain::new(screws, Se3::from_translation(v3(0.0, 0.0, 1.2)))
}

/// An industrial arm with a shoulder offset, an elbow offset, a lateral offset along the
/// parallel axes, and a spherical wrist (KUKA/ABB/PUMA layout).
pub fn industrial() -> Chain<f64, 6> {
    let (a1, d1, a2, a3, d4, lateral, d6) = (0.15, 0.5, 0.7, 0.1, 0.6, 0.12, 0.08);
    let (x, y, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let wrist = v3(a1 + d4, lateral, d1 + a2 + a3);
    let screws = [
        Screw::revolute(z, v3(0.0, 0.0, 0.0)),
        Screw::revolute(y, v3(a1, 0.0, d1)),
        Screw::revolute(y, v3(a1, lateral, d1 + a2)),
        Screw::revolute(x, wrist),
        Screw::revolute(y, wrist),
        Screw::revolute(x, wrist),
    ];
    let tool = So3::from_axis_angle(v3(0.3, -0.5, 1.0), 0.7);
    Chain::new(screws, Se3::new(tool, wrist + x * d6))
}
