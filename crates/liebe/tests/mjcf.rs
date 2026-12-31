//! MJCF kinematics and dynamics against hand-built models in world coordinates.

#![cfg(feature = "mjcf")]

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use liebe::dynamics::multibody::{Multibody, SpatialInertia};
use liebe::kinematics::{Screw, Tree};
use liebe::model::RobotModel;
use liebe::numeric::central_difference;
use liebe::{LieGroup, Mat3, Matrix, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;

const ARM: &str = include_str!("fixtures/arm.mjcf");
const GRAVITY: Vec3<f64> = Vec3::new(0.0, -2.0, -9.0);

fn hand_built_arm() -> (Tree<f64>, Multibody<f64>) {
    // At q = 0 the mount's +90° yaw cancels the hinge's −90° reference offset.
    let mut tree = Tree::new();
    let pivot = Screw::revolute(Vec3::unit(2), Vec3::new(1.0, 3.25, 3.0));
    let arm = tree.add(None, pivot, Se3::from_translation(Vec3::new(0.75, 3.25, 3.0))).unwrap();
    let hand = Se3::new(So3::exp(Vec3::unit(1) * FRAC_PI_2), Vec3::new(2.125, 3.25, 3.0));
    let _reach = tree.add(Some(arm), Screw::prismatic(Vec3::unit(0)), hand).unwrap();
    let elbow = Se3::new(So3::exp(Vec3::unit(0) * FRAC_PI_2), Vec3::new(0.75, 4.25, 3.0));
    let _bend =
        tree.add(Some(arm), Screw::revolute(Vec3::unit(0), elbow.translation()), elbow).unwrap();

    let diagonal =
        |mass, center, moments| SpatialInertia::new(mass, center, Mat3::diagonal(&moments));
    // Both inertia frames are already rotated into the arm. The bracket is welded to it.
    let arm = diagonal(2.0, Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.4, 0.3, 0.5));
    let bracket = diagonal(0.75, Vec3::new(1.0, 0.0, -0.1), Vec3::new(0.09, 0.08, 0.07));
    let hand = SpatialInertia::new(
        3.0,
        Vec3::new(0.1, 0.2, 0.3),
        Matrix([[2.0, 0.25, -0.1], [0.25, 3.0, 0.125], [-0.1, 0.125, 4.0]]),
    );
    let elbow = diagonal(1.0, Vec3::new(0.0, 0.4, 0.0), Vec3::new(0.3, 0.2, 0.2));
    let robot = Multibody::new(&tree, &[arm + bracket, hand, elbow], GRAVITY);
    (tree, robot)
}

fn assert_pose(actual: Se3<f64>, expected: Se3<f64>) {
    // A handful of unit motor products per link with coordinates below 6 m.
    assert_close!(actual.to_matrix(), expected.to_matrix(), 16.0 * f64::EPSILON * 6.0);
}

fn assert_dynamics(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        // World-to-link adjoints and three passes over the tree, including cancellation.
        assert_close!(a, b, 384.0 * f64::EPSILON * (1.0 + b.abs()));
    }
}

#[test]
fn fixed_frames_and_branch_order_match_the_world_frame_tree() {
    let model = RobotModel::<f64>::try_from_mjcf(ARM).unwrap();
    let (tree, _) = hand_built_arm();
    assert_eq!(model.name(), "two branches");
    assert_eq!(model.link("world").unwrap().offset(), Se3::IDENTITY);
    assert_eq!(model.base_inertia().mass(), 10.0);
    let [pivot, reach, bend] = ["pivot", "reach", "bend"].map(|name| model.joint(name).unwrap());
    assert_eq!([pivot, reach, bend].map(|id| id.index()), [0, 1, 2]);
    assert_eq!(model.tree().parent(reach), Some(pivot));
    assert_eq!(model.tree().parent(bend), Some(pivot));
    assert_eq!(model.link("bracket").unwrap().joint(), Some(pivot));
    // The angular limits only require a degrees-to-radians conversion.
    let (lower, upper) = model.tree().limits(pivot);
    assert_close!(lower, -FRAC_PI_4, 2.0 * f64::EPSILON * FRAC_PI_4);
    assert_close!(upper, 2.0 * PI / 3.0, 2.0 * f64::EPSILON * PI);
    assert_eq!(model.tree().limits(reach), (0.0, 0.75));
    assert_eq!(model.tree().limits(bend), (f64::NEG_INFINITY, f64::INFINITY));
    for q in [[0.0; 3], [FRAC_PI_2, 0.125, 0.0], [-0.4, 0.3, 0.7]] {
        let poses = model.tree().forward(&q);
        let expected = tree.forward(&q);
        for (&pose, &target) in poses.iter().zip(&expected) {
            assert_pose(pose, target);
        }
        let arm_from_bracket = Se3::new(So3::exp(Vec3::unit(1) * FRAC_PI_2), Vec3::unit(0));
        assert_pose(model.link("bracket").unwrap().pose(&poses), expected[0] * arm_from_bracket);
    }
}

#[test]
fn a_hinge_through_the_center_of_mass_has_zero_gravity_torque_far_from_world() {
    let xml = document(
        r#"<body pos="100000 0 0" euler="30 10 40">
          <joint name="pivot"/>
          <inertial mass="1" pos="0 0 0" diaginertia=".001 .001 .001"/>
        </body>"#,
    );
    let robot = RobotModel::<f32>::try_from_mjcf(&xml).unwrap();
    let pivot = robot.joint("pivot").unwrap();
    let dynamics = robot.multibody(Vec3::new(0.0, 0.0, -9.81));
    assert_eq!(dynamics.gravity_torques(&[0.0]), [0.0]);
    assert_eq!(dynamics.axis(pivot).linear(), Vec3::zeros());
    assert_eq!(dynamics.axis(pivot).angular(), Vec3::unit(2));
    assert_eq!(dynamics.mass_matrix(&[0.5]), [0.001]);
}

#[test]
fn a_tilted_hinge_keeps_its_local_rotation_rate_after_many_turns() {
    let xml = document(r#"<body euler="30 10 40"><joint name="pivot"/></body>"#);
    let robot = RobotModel::<f32>::try_from_mjcf(&xml).unwrap();
    let tree = robot.tree();
    let pivot = robot.joint("pivot").unwrap();
    let angle = 1000.0;
    let expected = tree.home(pivot).rotation() * So3::exp(Vec3::unit(2) * angle);
    // The unit local axis makes the angle exact. Allow a few ulps each
    // for the quaternion product, normalization and matrix conversion.
    for pose in [tree.forward(&[angle])[0], tree.kinematics(pivot, &[angle]).pose()] {
        assert_close!(pose.rotation().to_matrix(), expected.to_matrix(), 12.0 * f32::EPSILON);
    }
}

#[test]
fn a_compound_joint_keeps_its_anchor_and_reference_in_the_body_jacobian() {
    let xml = document(
        r#"<body pos="16777216 0 0">
          <joint pos=".25 0 0"/>
          <joint name="feed" type="slide" axis="1 0 0" ref=".125"/>
        </body>"#,
    );
    let robot = RobotModel::<f32>::try_from_mjcf(&xml).unwrap();
    let feed = robot.joint("feed").unwrap();
    // At q = 0 the slide origin lies .125 to the left of the body origin
    // and .375 to the left of the hinge. Both offsets are below one world ulp.
    let link = robot.tree().kinematics(feed, &[0.0, 0.0]);
    assert_eq!(link.body_jacobian()[0], Vector([0.0, -0.375, 0.0, 0.0, 0.0, 1.0]));
}

#[test]
fn extending_an_imported_tree_keeps_the_local_geometry_of_its_ancestors() {
    let xml = document(r#"<body pos="16777216 0 0"><joint name="pivot" pos=".25 0 0"/></body>"#);
    let robot = RobotModel::<f32>::try_from_mjcf(&xml).unwrap();
    let pivot = robot.joint("pivot").unwrap();
    let mut tree = robot.tree().clone();
    let y = Vec3::unit(1);
    let home = tree.home(pivot) * Se3::from_translation(y);
    let tip = tree.add(Some(pivot), Screw::prismatic(y), home).unwrap();
    let q = [0.0, 0.5];
    let link = tree.kinematics(tip, &q);
    assert_eq!(tree.forward(&q)[tip.index()], link.pose());
    assert_eq!(link.pose().translation()[1], 1.5);
    // z × (−.25, 1.5, 0) is the velocity induced by the imported hinge.
    assert_eq!(link.body_jacobian()[0], Vector([-1.5, -0.25, 0.0, 0.0, 0.0, 1.0]));
    assert_eq!(link.body_jacobian()[1], Screw::prismatic(y).twist());
}

#[test]
fn opposite_weld_and_center_offsets_preserve_joint_inertia() {
    let source = |offset, moment| {
        document(&format!(
            r#"<body><joint/><body pos="{offset} 0 0">
              <inertial pos="-{offset} 0 0" mass="1" diaginertia="{moment} {moment} {moment}"/>
            </body></body>"#
        ))
    };
    // The center lies on the hinge. Its axial moment is the whole mass matrix.
    let single = RobotModel::<f32>::try_from_mjcf(&source("1", "1e-8")).unwrap();
    let dynamics = single.multibody(Vec3::zeros());
    assert_eq!(dynamics.mass_matrix(&[0.0]), [1e-8]);
    assert_eq!(dynamics.forward_dynamics(&[0.0], &[0.0], &[1e-8]), [1.0]);
    let double = RobotModel::<f64>::try_from_mjcf(&source("1e8", "1")).unwrap();
    let dynamics = double.multibody(Vec3::zeros());
    assert_eq!(dynamics.mass_matrix(&[0.0]), [1.0]);
    assert_eq!(dynamics.forward_dynamics(&[0.0], &[0.0], &[1.0]), [1.0]);
}

#[test]
fn rotated_principal_moments_and_full_tensors_match_hand_built_dynamics() {
    let model = RobotModel::<f64>::try_from_mjcf(ARM).unwrap();
    let (_, expected) = hand_built_arm();
    let actual = model.multibody(GRAVITY);
    for joint in model.tree().joints() {
        // Two tensor products plus the fixed bracket's parallel-axis shift.
        assert_close!(
            actual.inertia(joint).to_matrix(),
            expected.inertia(joint).to_matrix(),
            24.0 * f64::EPSILON,
        );
    }
    let qd = [0.2, -0.3, 0.8];
    let qdd = [-0.4, 0.6, 0.1];
    for q in [[0.0; 3], [1.2, 0.6, -0.7], [-0.4, 0.3, 0.7]] {
        assert_dynamics(&actual.mass_matrix(&q), &expected.mass_matrix(&q));
        let tau = expected.inverse_dynamics(&q, &qd, &qdd);
        assert_dynamics(&actual.inverse_dynamics(&q, &qd, &qdd), &tau);
        assert_dynamics(&actual.forward_dynamics(&q, &qd, &tau), &qdd);
    }
}

const COMPOUND: &str = r#"
<mujoco>
  <compiler angle="radian" autolimits="false"/>
  <worldbody>
    <body name="tool" pos="1 0 0">
      <joint name="turn" pos="0 1 0" ref=".25" range="-1 2" limited="true"/>
      <joint name="feed" type="slide" axis="1 0 0" ref=".2"/>
      <inertial pos="0 0 0" mass="2" diaginertia=".5 .5 .5"/>
    </body>
    <body name="sibling">
      <joint name="independent"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
    </body>
  </worldbody>
</mujoco>"#;

/// Rotate about the anchor first, then slide along the rotated x-axis.
fn tool_pose(Vector([turn, feed]): Vector<f64, 2>) -> Se3<f64> {
    let rotation = So3::exp(Vec3::unit(2) * (turn - 0.25));
    let anchor = Vec3::new(1.0, 1.0, 0.0);
    Se3::new(rotation, anchor + rotation * Vec3::new(feed - 0.2, -1.0, 0.0))
}

proptest! {
    #[test]
    fn compound_joints_follow_document_order(turn in -1.0..2.0_f64, feed in -1.0..1.0_f64) {
        let model = RobotModel::try_from_mjcf(COMPOUND).unwrap();
        let poses = model.tree().forward(&[turn, feed, 0.0]);
        let body = model.link("tool").unwrap();
        assert_pose(body.pose(&poses), tool_pose(Vector([turn, feed])));
    }
}

#[test]
fn compound_joint_columns_differentiate_the_direct_pose() {
    let model = RobotModel::<f64>::try_from_mjcf(COMPOUND).unwrap();
    let turn = model.joint("turn").unwrap();
    let feed = model.joint("feed").unwrap();
    assert_eq!(model.tree().limits(turn), (-1.0, 2.0));
    assert_eq!(model.inertias()[turn.index()], SpatialInertia::ZERO);
    assert_eq!(model.inertias()[feed.index()].mass(), 2.0);
    assert_eq!(model.tree().parent(model.joint("independent").unwrap()), None);
    let q = Vector([1.25, -0.1]);
    let kinematics = model.tree().kinematics(feed, &[q[0], q[1], 0.0]);
    assert_eq!(kinematics.path(), [turn, feed]);
    let h = f64::EPSILON.cbrt();
    let reference: Matrix<f64, 6, 2> = central_difference(|delta| tool_pose(q + delta), h);
    for (i, &column) in kinematics.body_jacobian().iter().enumerate() {
        // Central differences balance h² and ε/h, with a few products per pose.
        assert_close!((column - reference.column(i)).norm(), 0.0, 12.0 * f64::EPSILON / h);
    }
}

fn document(contents: &str) -> String {
    format!("<mujoco><worldbody>{contents}</worldbody></mujoco>")
}

#[test]
fn anonymous_joints_keep_order_and_generated_names_in_single_precision() {
    let source = document(
        r#"
        <body>
          <joint type="slide" axis="0 3 0" range="-1 2" limited="auto"/>
          <joint ref="90" range="-180 180"/>
          <inertial pos="0 0 0" mass="2" diaginertia=".5 .5 .5"/>
        </body>
        <body/>
    "#,
    );
    let model = RobotModel::<f32>::try_from_mjcf(&source).unwrap();
    let slide = model.joint("joint[0]").unwrap();
    let turn = model.joint("joint[1]").unwrap();
    assert_eq!(model.link("body[1]").unwrap().joint(), Some(turn));
    assert_eq!(model.link("intermediate[0]").unwrap().joint(), Some(slide));
    assert_eq!(model.link("body[2]").unwrap().joint(), None);
    assert_eq!(model.tree().limits(slide), (-1.0, 2.0));
    assert_eq!(model.tree().limits(turn), (-core::f32::consts::PI, core::f32::consts::PI));
    let q = [0.75, core::f32::consts::FRAC_PI_2];
    let pose = model.link("body[1]").unwrap().pose(&model.tree().forward(&q));
    // The two half-angle quaternion products each round at single precision.
    assert_close!((pose.translation() - Vec3::unit(1) * 0.75).norm(), 0.0, 6.0 * f32::EPSILON);
    assert_close!(pose.rotation().angle(), 0.0, 6.0 * f32::EPSILON);
    // Two joint projections of a 2 kg inertia.
    let mass = model.multibody(Vec3::zeros()).mass_matrix(&q);
    assert_close!(&mass[..], &[2.0, 0.0, 0.0, 0.5][..], 12.0 * f32::EPSILON * 2.0);
}

#[test]
fn joint_lookup_preserves_coordinate_order_for_explicit_and_generated_names() {
    let source = document(
        r#"<body><joint name="z"/><joint/><joint name="a"/></body>
           <body><joint name="joint[10]"/></body>"#,
    );
    let model = RobotModel::<f64>::try_from_mjcf(&source).unwrap();
    let names = ["z", "joint[1]", "a", "joint[10]"];
    assert_eq!(model.tree().len(), names.len());
    for (id, name) in model.tree().joints().zip(names) {
        assert_eq!(model.joint(name), Some(id));
        assert_eq!(model.joint_name(id), name);
    }
    assert_eq!(model.joint("joint[0]"), None);
    assert_eq!(model.joint("joint[11]"), None);

    let duplicate = source.replace("joint[10]", "joint[1]");
    let error = RobotModel::<f64>::try_from_mjcf(&duplicate).unwrap_err();
    assert!(error.to_string().contains("duplicate joint 'joint[1]'"));
}

#[test]
fn euler_sequence_distinguishes_intrinsic_and_extrinsic_axes() {
    let x = So3::exp(Vec3::unit(0) * FRAC_PI_2);
    let y = So3::exp(Vec3::unit(1) * FRAC_PI_4);
    let z = So3::exp(Vec3::unit(2) * PI);
    for (compiler, expected) in [
        ("", x * y * z),
        (r#"<compiler eulerseq="XYZ"/>"#, z * y * x),
        (r#"<compiler eulerseq="xYz" angle="degree" coordinate="local"/>"#, y * x * z),
    ] {
        let source = format!(
            r#"
          <mujoco><worldbody><body name="mount" euler="90 45 180"/></worldbody>
          {compiler}</mujoco>"#
        );
        let model = RobotModel::try_from_mjcf(&source).unwrap();
        assert_pose(model.link("mount").unwrap().offset(), Se3::from_rotation(expected));
    }
}

#[test]
fn axis_frames_orthogonalize_y_and_use_the_shortest_arc_from_z() {
    let source = document(
        r#"
        <body name="xy" xyaxes="0 2 0 -1 3 0"/>
        <body name="east" zaxis="3 0 0"/>
        <body name="south" zaxis="0 0 -1"/>
        <body name="near_south" zaxis="1e-9 0 -1"/>
    "#,
    );
    let model = RobotModel::try_from_mjcf(&source).unwrap();
    for (name, axis, angle) in [
        ("xy", 2, FRAC_PI_2),
        ("east", 1, FRAC_PI_2),
        ("south", 0, PI),
        ("near_south", 1, PI - 1e-9),
    ] {
        let expected = So3::exp(Vec3::unit(axis) * angle);
        assert_pose(model.link(name).unwrap().offset(), Se3::from_rotation(expected));
    }
}

#[test]
fn scaled_parallel_and_antiparallel_axes_do_not_define_an_orientation() {
    for y in [".1 .2 .3", "-.1 -.2 -.3"] {
        let source = document(&format!("<body xyaxes='1 2 3 {y}'/>"));
        let single = RobotModel::<f32>::try_from_mjcf(&source).unwrap_err();
        let double = RobotModel::<f64>::try_from_mjcf(&source).unwrap_err();
        for error in [single, double] {
            assert!(error.to_string().contains("linearly independent"), "{error}");
        }
    }
}

#[test]
fn geometry_is_skipped_without_opening_assets() {
    let source = r#"
        <mujoco>
          <asset><mesh name="mesh" file="missing.stl"/></asset>
          <compiler inertiafromgeom="false"/>
          <worldbody><body name="mount">
            <inertial pos="0 0 0" mass="4" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="mesh"/><site/><camera/><light/>
          </body></worldbody>
        </mujoco>"#;
    let model = RobotModel::<f64>::try_from_mjcf(source).unwrap();
    assert_eq!(model.base_inertia().mass(), 4.0);
    assert!(model.tree().is_empty());
}

fn rejected(source: &str) {
    let result = RobotModel::<f64>::try_from_mjcf(source);
    assert!(result.is_err(), "accepted invalid MJCF: {source}");
}

#[test]
fn malformed_documents_and_ambiguous_names_fail() {
    for source in [
        "<robot/>",
        "<mujoco>",
        "<mujoco/>",
        "<mujoco><worldbody/><worldbody/></mujoco>",
        "<mujoco><compiler/><compiler/><worldbody/></mujoco>",
        "<mujoco><worldbody><joint/></worldbody></mujoco>",
        "<mujoco><worldbody><body></worldbody></mujoco>",
        "<!DOCTYPE mujoco [<!ENTITY a 'joint'>]><mujoco><worldbody/></mujoco>",
        "<mujoco xmlns='other'><worldbody/></mujoco>",
    ] {
        rejected(source);
    }
    for contents in [
        "<body name='world'/>",
        "<body name=''/>",
        "<body name='a'><body name='a'/></body>",
        "<body><joint name='a'/></body><body><joint name='a'/></body>",
        "<body><joint/><joint/><joint/><joint/><joint/><joint/><joint/></body>",
        "<body>unexpected text</body>",
    ] {
        rejected(&document(contents));
    }
}

#[test]
fn unsupported_semantics_are_identified_in_errors() {
    for (element, key) in [
        ("<default><joint axis='1 0 0'/></default>", "default"),
        ("<include file='part.xml'/>", "include"),
        ("<compiler inertiafromgeom='true'/>", "inertiafromgeom"),
        ("<compiler coordinate='global'/>", "local"),
        ("<compiler balanceinertia='true'/>", "balanceinertia"),
        ("<option gravity='0 0 0'/>", "option"),
        ("<equality/>", "equality"),
        ("<actuator/>", "actuator"),
    ] {
        let source = format!("<mujoco>{element}<worldbody/></mujoco>");
        let message = RobotModel::<f64>::try_from_mjcf(&source).unwrap_err().to_string();
        assert!(message.contains(key), "{message}");
    }
    for (body, key) in [
        ("<body childclass='arm'/>", "childclass"),
        ("<body><joint class='arm'/></body>", "class"),
        ("<body><freejoint/></body>", "freejoint"),
        ("<body><joint type='ball'/></body>", "ball"),
        ("<body><joint type='free'/></body>", "free"),
        ("<body><joint damping='.1'/></body>", "damping"),
        ("<body><joint armature='.1'/></body>", "armature"),
        ("<body><geom size='1'/></body>", "inertial"),
    ] {
        let message = RobotModel::<f64>::try_from_mjcf(&document(body)).unwrap_err().to_string();
        assert!(message.contains(key), "{message}");
    }
}

#[test]
fn invalid_limit_modes_ranges_and_axes_fail() {
    for attributes in [
        "axis='0 0 0'",
        "axis='NaN 1 0'",
        "axis='0 1'",
        "axis='1 2 3 4'",
        "pos='0 0 inf'",
        "limited='true'",
        "limited='yes'",
        "range='0 0'",
        "range='2 1'",
        "range='-1 NaN'",
        "limited='false' range='-- 1'",
        "ref='NaN'",
    ] {
        rejected(&document(&format!("<body><joint {attributes}/></body>")));
    }
    for compiler in [
        "angle='degrees'",
        "eulerseq='XY'",
        "eulerseq='xxp'",
        "autolimits='auto'",
        "autolimits='false'",
    ] {
        rejected(&format!(
            "<mujoco><compiler {compiler}/><worldbody><body>
            <joint range='0 1'/></body></worldbody></mujoco>"
        ));
    }
}

#[test]
fn invalid_frames_and_nonfinite_results_fail_without_panicking() {
    for attributes in [
        "pos='0 0 1e600'",
        "quat='0 0 0 0'",
        "euler='1 2 3' quat='1 0 0 0'",
        "axisangle='0 0 0 90'",
        "euler='1e300 0 0'",
        "xyaxes='0 1 0 0 1 0'",
        "zaxis='0 0 0'",
        "axisangle='1 0 0 1' xyaxes='1 0 0 0 1 0'",
    ] {
        rejected(&document(&format!("<body {attributes}/>")));
    }
    let huge = document("<body pos='0 0 1e45'/>");
    let error = RobotModel::<f32>::try_from_mjcf(&huge).unwrap_err();
    assert!(error.to_string().contains("3 finite numbers"), "{error}");
    rejected(&document("<body><joint ref='1e300'/></body>"));
}

#[test]
fn a_finite_world_pose_cannot_hide_an_overflowing_local_offset() {
    // The child sits at 3e38 in world coordinates but its parent-relative
    // translation is 4e38, outside f32 even though the motor stores half of it.
    let source = document(
        r#"<body pos="-1e38 0 0"><joint type="slide"/>
          <body pos="3e38 0 0">
            <body pos="1e38 0 0"><joint type="slide"/></body>
          </body>
        </body>"#,
    );
    let error = RobotModel::<f32>::try_from_mjcf(&source).unwrap_err();
    assert!(error.to_string().contains("overflows"), "{error}");
    assert!(RobotModel::<f64>::try_from_mjcf(&source).is_ok());
}

#[test]
fn full_inertia_cannot_have_zero_moment_about_an_oblique_hinge() {
    // Each tensor has principal moments (s, s, 0), with the hinge in its kernel.
    let rod = |axis, tensor| {
        document(&format!(
            r#"<body><joint axis="{axis}"/>
              <inertial pos="0 0 0" mass="1" fullinertia="{tensor}"/>
            </body>"#
        ))
    };
    let single = rod("1 1 6", "37 37 2 -1 -6 -6");
    let double = rod("1 1 3", "10 10 2 -1 -3 -3");
    let single = RobotModel::<f32>::try_from_mjcf(&single).unwrap_err();
    let double = RobotModel::<f64>::try_from_mjcf(&double).unwrap_err();
    for error in [single, double] {
        assert!(error.to_string().contains("positive definite"), "{error}");
    }
}

#[test]
fn a_nonfinite_spectrum_cannot_bypass_the_triangle_inequality() {
    // A subnormal product of inertia can overflow a Jacobi rotation parameter.
    rejected(&document(
        "<body><inertial pos='0 0 0' mass='1' fullinertia='1 .1 1e-311 0 0 1e-311'/></body>",
    ));
}

#[test]
fn ambiguous_or_unphysical_inertias_fail() {
    for attributes in [
        "mass='1' diaginertia='1 1 1'",
        "pos='0 0 0' mass='-1' diaginertia='1 1 1'",
        "pos='0 0 0' mass='1' diaginertia='1 1 3'",
        "pos='0 0 0' mass='1' fullinertia='1 1 1 2 0 0'",
        "pos='0 0 0' mass='1' fullinertia='1 1 1 0 0 0' euler='0 0 90'",
        "pos='0 0 0' mass='1' fullinertia='1 1 1 0 0 0' diaginertia='1 1 1'",
        "pos='0 0 0' mass='1'",
        "pos='0 0 0' fullinertia='1 1 1 0 0 0'",
        "pos='0 0 0' mass='1' diaginertia='1 1 NaN'",
        "pos='1e300 0 0' mass='1' diaginertia='1 1 1'",
    ] {
        rejected(&document(&format!("<body><inertial {attributes}/></body>")));
    }
    rejected(&document("<body><inertial/><inertial/></body>"));
}

#[cfg(feature = "urdf")]
#[test]
fn equivalent_urdf_and_mjcf_have_the_same_poses_and_torques_by_name() {
    let urdf = RobotModel::<f64>::try_from_urdf(include_str!("fixtures/branch.urdf")).unwrap();
    let mjcf = RobotModel::<f64>::try_from_mjcf(include_str!("fixtures/branch.mjcf")).unwrap();
    assert_eq!(urdf.name(), mjcf.name());

    // URDF uses breadth-first order, MJCF uses depth-first order.
    let names = ["hinge", "slide", "spin"];
    let indices = names.map(|name| urdf.joint(name).unwrap().index());
    assert_eq!(indices, [0, 2, 1]);
    for (id, name) in mjcf.tree().joints().zip(names) {
        assert_eq!(mjcf.joint_name(id), name);
        assert_eq!(urdf.tree().limits(urdf.joint(name).unwrap()), mjcf.tree().limits(id));
    }
    let q = [0.4, 1.25, -0.15];
    let qd = [-0.25, 0.3, 0.5];
    let qdd = [0.125, 0.75, -0.25];
    let reorder = |coordinates: &[f64]| indices.map(|index| coordinates[index]);
    let urdf_poses = urdf.tree().forward(&q);
    let mjcf_poses = mjcf.tree().forward(&reorder(&q));
    for (name, frame) in urdf.links() {
        let expected = frame.pose(&urdf_poses);
        let actual = mjcf.link(name).unwrap().pose(&mjcf_poses);
        assert_pose(actual, expected);
    }
    let urdf_torque = urdf.multibody(GRAVITY).inverse_dynamics(&q, &qd, &qdd);
    let mjcf_torque =
        mjcf.multibody(GRAVITY).inverse_dynamics(&reorder(&q), &reorder(&qd), &reorder(&qdd));
    assert_dynamics(&mjcf_torque, &reorder(&urdf_torque));
}

#[test]
fn deep_fixed_hierarchy_preserves_the_final_joint_frame() {
    let mut bodies = "<body pos='0 0 .125'>".repeat(2048);
    bodies.push_str("<body name='tool'><joint type='slide'/></body>");
    bodies.push_str(&"</body>".repeat(2048));
    let model = RobotModel::<f32>::try_from_mjcf(&document(&bodies)).unwrap();
    assert_eq!(model.tree().len(), 1);
    let poses = model.tree().forward(&[0.5]);
    let pose = model.link("tool").unwrap().pose(&poses);
    assert_eq!(pose.translation(), Vec3::new(0.0, 0.0, 256.5));
}

#[test]
fn repeated_moving_mounts_keep_a_unit_motor_at_home() {
    let mut bodies = "<body euler='0 0 5'><joint/>".repeat(2048);
    bodies.push_str(&"</body>".repeat(2048));
    let model = RobotModel::<f32>::try_from_mjcf(&document(&bodies)).unwrap();
    let tree = model.tree();
    let q = vec![0.0; tree.len()];
    let tip = tree.joints().next_back().unwrap();
    for pose in [tree.forward(&q)[tip.index()], tree.kinematics(tip, &q).pose()] {
        assert!(
            Se3::try_from_motor(pose.motor()).is_some(),
            "{:?}",
            pose.motor().study_residuals()
        );
    }
}
