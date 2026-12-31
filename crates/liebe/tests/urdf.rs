//! URDF import against a hand-built space-frame tree and inertias.

#![cfg(feature = "urdf")]

use liebe::dynamics::multibody::{Multibody, SpatialInertia};
use liebe::kinematics::{Screw, Tree};
use liebe::model::RobotModel;
use liebe::numeric::central_difference;
use liebe::{LieGroup, Mat3, Matrix, Scalar, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;

const BRANCH: &str = include_str!("fixtures/branch.urdf");
const GRAVITY: Vec3<f64> = Vec3::new(0.5, -3.5, -9.5);

// The base and shoulder quarter turns permute x → y → z → x.
fn reference_tree() -> Tree<f64> {
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    let orientation = So3::from_matrix(&Mat3::from_columns(&y, &z, &x));
    let mut tree = Tree::new();
    let shoulder = Vec3::new(1.0, 3.0, 0.0);
    let hinge =
        tree.add(None, Screw::revolute(x, shoulder), Se3::new(orientation, shoulder)).unwrap();
    tree.set_limits(hinge, -1.0, 1.5).unwrap();
    let wheel = Vec3::new(1.0, 3.0, 0.25);
    let _spin =
        tree.add(Some(hinge), Screw::revolute(z, wheel), Se3::new(orientation, wheel)).unwrap();
    let cart = Vec3::new(1.5, 3.5, 1.0);
    let slide = tree.add(Some(hinge), Screw::prismatic(y), Se3::new(orientation, cart)).unwrap();
    tree.set_limits(slide, -0.3, 0.8).unwrap();
    tree
}

fn body(mass: f64, com: Vec3<f64>, moments: Vec3<f64>) -> SpatialInertia<f64> {
    SpatialInertia::new(mass, com, Mat3::diagonal(&moments))
}

// Independent rotation and parallel-axis shifts, with no XML transforms.
fn reference_inertias() -> [SpatialInertia<f64>; 3] {
    let arm = SpatialInertia::new(
        2.0,
        Vec3::new(0.1, -0.2, 0.3),
        Matrix([[4.0, -0.2, -0.3], [-0.2, 3.0, -0.1], [-0.3, -0.1, 5.0]]),
    );
    let bracket = body(0.5, Vec3::new(0.5, 0.25, 0.25), Vec3::new(0.375, 0.25, 0.5));
    let tool = body(1.5, Vec3::new(0.5, 1.0, 0.125), Vec3::new(1.0, 1.0, 2.0));
    let wheel = body(2.0, Vec3::new(0.25, -0.5, 0.0), Vec3::new(0.25, 0.375, 0.5));
    let cart = body(3.0, Vec3::new(0.125, 0.25, 0.5), Vec3::new(0.375, 0.5, 0.625));
    [arm + bracket + tool, wheel, cart]
}

#[test]
fn declaration_order_does_not_break_topology_or_joint_limits() {
    let robot = RobotModel::<f64>::try_from_urdf(BRANCH).unwrap();
    assert_eq!(robot.name(), "arm & slide");
    assert_eq!(robot.links().len(), 7);
    assert_eq!(robot.tree().len(), 3);
    assert_eq!(robot.joint("bolt"), None);
    assert_eq!(robot.link("missing"), None);
    let tree = robot.tree();
    let reference = reference_tree();
    for (id, name) in tree.joints().zip(["hinge", "spin", "slide"]) {
        assert_eq!(robot.joint_name(id), name);
        assert_eq!(robot.joint(name), Some(id));
        assert_eq!(tree.parent(id), reference.parent(id));
        assert_eq!(tree.limits(id), reference.limits(id));
    }
    let hinge = robot.limits(robot.joint("hinge").unwrap());
    assert_eq!(hinge.velocity(), Some(2.5));
    assert_eq!(hinge.effort(), Some(30.0));
    assert_eq!(hinge.acceleration(), Some(5.0));
    assert_eq!(hinge.deceleration(), Some(8.0));
    let slide = robot.limits(robot.joint("slide").unwrap());
    assert_eq!(slide.effort(), None);
    assert_eq!(slide.deceleration(), Some(4.0));
    assert_eq!(slide.jerk(), Some(20.0));
}

#[test]
fn compound_fixed_tool_tracks_the_nearest_moving_link() {
    let robot = RobotModel::<f64>::try_from_urdf(BRANCH).unwrap();
    let tool = robot.link("tool").unwrap();
    assert_eq!(tool.joint(), robot.joint("hinge"));
    let offset = Se3::from_translation(Vec3::new(0.5, 1.0, 0.0));
    // Four quarter turns and offsets of a few metres.
    let tolerance = 24.0 * f64::EPSILON;
    assert_close!(tool.offset().to_matrix(), offset.to_matrix(), tolerance);
    let q = [-0.4, 0.2, 0.7];
    let actual = tool.pose(&robot.tree().forward(&q));
    let expected = reference_tree().forward(&q)[0] * offset;
    assert_close!(actual.to_matrix(), expected.to_matrix(), tolerance);
    let mount = robot.link("mount").unwrap();
    assert_eq!(mount.joint(), None);
    let gap = mount.pose(&[]).translation() - Vec3::new(1.0, 2.0, 0.0);
    assert_close!(gap.norm(), 0.0, tolerance);
}

#[test]
fn a_fixed_mount_preserves_a_slider_lever_arm_smaller_than_one_world_ulp() {
    fn check<S: Scalar>(origin: &str) {
        let xml = format!(
            r#"<robot name="slide" version="1.2">
              <link name="base"/><link name="arm"/><link name="mount"/>
              <link name="cart"><inertial><mass value="1"/>
                <inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/>
              </inertial></link>
              <joint name="pivot" type="continuous">
                <parent link="base"/><child link="arm"/>
                <origin xyz="{origin} 0 0"/><axis xyz="0 0 1"/>
              </joint>
              <joint name="bolt" type="fixed">
                <parent link="arm"/><child link="mount"/><origin xyz=".0625 0 0"/>
              </joint>
              <joint name="feed" type="prismatic">
                <parent link="mount"/><child link="cart"/><origin xyz=".0625 0 0"/>
                <limit lower="0" upper="1"/>
              </joint>
            </robot>"#
        );
        let robot = RobotModel::<S>::try_from_urdf(&xml).unwrap();
        let dynamics = Multibody::new(robot.tree(), robot.inertias(), -Vec3::unit(1));
        // Axis-aligned offsets and loads are binary fractions. With mass,
        // axial inertia and gravity all one, M₀₀ = 1 + r² and τ₀ = r.
        for slide in [S::ZERO, S::lit(0.25)] {
            let q = [S::ZERO, slide];
            let r = S::lit(0.125) + slide;
            assert_eq!(dynamics.gravity_torques(&q), [r, S::ZERO]);
            assert_eq!(dynamics.mass_matrix(&q), [S::ONE + r * r, S::ZERO, S::ZERO, S::ONE]);
        }
    }
    check::<f32>("16777216"); // 2²⁴
    check::<f64>("9007199254740992"); // 2⁵³
}

#[test]
fn opposite_fixed_and_center_offsets_preserve_inertia_about_the_base() {
    let source = |offset, moment| {
        format!(
            r#"<robot name="mount"><link name="base"/>
              <link name="tool"><inertial>
                <origin xyz="-{offset} 0 0"/><mass value="1"/>
                <inertia ixx="{moment}" iyy="{moment}" izz="{moment}" ixy="0" ixz="0" iyz="0"/>
              </inertial></link>
              <joint name="bolt" type="fixed"><parent link="base"/><child link="tool"/>
                <origin xyz="{offset} 0 0"/>
              </joint>
            </robot>"#
        )
    };
    // The parallel-axis correction is exactly zero, even if each separate
    // shift would be too large to add to the moment without losing it.
    let double = RobotModel::<f64>::try_from_urdf(&source("1e8", "1")).unwrap();
    assert_eq!(double.base_inertia().inertia_about_origin(), Mat3::identity());
    let single = RobotModel::<f32>::try_from_urdf(&source("1", "1e-8")).unwrap();
    assert_eq!(single.base_inertia().inertia_about_origin(), Mat3::identity() * 1e-8);
}

#[test]
fn rotational_and_parallel_axis_terms_include_fixed_attachments_only_once() {
    let robot = RobotModel::<f64>::try_from_urdf(BRANCH).unwrap();
    let base = body(8.0, Vec3::zeros(), Vec3::new(3.0, 4.0, 5.0));
    let mount = body(4.0, Vec3::new(1.0, 2.5, 0.0), Vec3::new(1.5, 1.0, 1.75));
    let expected = [base + mount].into_iter().chain(reference_inertias());
    let actual = [robot.base_inertia()].into_iter().chain(robot.inertias().iter().copied());
    for (a, b) in actual.zip(expected) {
        assert_eq!(a.mass(), b.mass());
        // Two tensor rotations and parallel-axis shifts in each sum.
        let tolerance = 24.0 * f64::EPSILON * b.to_matrix().max_abs();
        assert_close!(a.to_matrix(), b.to_matrix(), tolerance);
    }
}

proptest! {
    #[test]
    fn forward_poses_agree_with_hand_written_space_screws(
        hinge in -1.0..1.5_f64, spin in -20.0..20.0_f64, slide in -0.3..0.8_f64,
    ) {
        let robot = RobotModel::<f64>::try_from_urdf(BRANCH).unwrap();
        let q = [hinge, spin, slide];
        let expected = reference_tree().forward(&q);
        let actual = robot.tree().forward(&q);
        // Each home pose chains up to five transforms. Rotational-axis
        // roundoff is amplified by spin and by the 4 m lever arm.
        let tolerance = 48.0 * f64::EPSILON * (4.0 + spin.abs());
        for (a, b) in actual.iter().zip(expected) {
            assert_close!(a.to_matrix(), b.to_matrix(), tolerance);
        }
    }
}

#[test]
fn mass_matrix_and_torques_match_hand_written_multibody() {
    let robot = RobotModel::<f64>::try_from_urdf(BRANCH).unwrap();
    let model = robot.multibody(GRAVITY);
    let reference = Multibody::new(&reference_tree(), &reference_inertias(), GRAVITY);
    let q = [0.65, -1.0, 0.45];
    let velocity = [-1.2, 0.7, 0.5];
    let acceleration = [2.5, -3.5, 1.25];
    let torque = reference.inverse_dynamics(&q, &velocity, &acceleration);
    let actual = model.inverse_dynamics(&q, &velocity, &acceleration);
    // A few hundred operations per branch. Compare in units of the
    // reference 1-norm to cover cancellations at the shoulder.
    let check = |computed: &[f64], expected: &[f64]| {
        let scale: f64 = expected.iter().map(|x| x.abs()).sum();
        assert_close!(computed, expected, 96.0 * f64::EPSILON * scale);
    };
    check(&actual, &torque);
    check(&model.mass_matrix(&q), &reference.mass_matrix(&q));
    check(&model.forward_dynamics(&q, &velocity, &torque), &acceleration);
}

#[test]
fn gravity_is_the_gradient_of_all_unmerged_links_potential() {
    let robot = RobotModel::<f64>::try_from_urdf(BRANCH).unwrap();
    let gravity = robot.multibody(GRAVITY);
    let q = Vector([-0.45, 0.35, 0.2]);
    let potential = |delta: Vector<f64, 3>| {
        let poses = robot.tree().forward(&(q + delta).0);
        let center = |name, xyz| robot.link(name).unwrap().pose(&poses) * xyz;
        let moment = center("arm", Vec3::new(0.1, -0.2, 0.3)) * 2.0
            + center("bracket", Vec3::new(0.25, 0.0, 0.25)) * 0.5
            + center("tool", Vec3::new(0.0, 0.0, 0.125)) * 1.5
            + center("wheel", Vec3::new(0.25, -0.5, 0.0)) * 2.0
            + center("cart", Vec3::new(0.125, 0.25, 0.5)) * 3.0;
        Vector([-GRAVITY.dot(&moment)])
    };
    // Central differences balance O(h²) against O(ε/h) at h = ε^(1/3).
    let h = f64::EPSILON.cbrt();
    let derivative = central_difference(potential, h);
    // Sum five link contributions on the scale of the gravitational potential.
    let torque = gravity.gravity_torques(&q.0);
    assert_close!(&torque[..], &derivative[0][..], 192.0 * f64::EPSILON / h);
}

#[test]
fn fixed_axis_rpy_order_and_quaternion_components_are_unambiguous() {
    let xml = r#"<robot name="turn" version="1.1">
        <link name="a"/><link name="b"/><link name="c"/>
        <joint name="rpy" type="fixed"><parent link="a"/><child link="b"/>
          <origin rpy="0.3 -0.5 0.7"/>
        </joint>
        <joint name="q" type="fixed"><parent link="a"/><child link="c"/>
          <origin quat_xyzw="1 2 3 4"/>
        </joint>
    </robot>"#;
    let robot = RobotModel::<f32>::try_from_urdf(xml).unwrap();
    assert!(robot.tree().is_empty());
    let (sr, cr) = 0.3_f32.sin_cos();
    let (sp, cp) = (-0.5_f32).sin_cos();
    let (sy, cy) = 0.7_f32.sin_cos();
    let r = Matrix([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]);
    // Three rotations and the quaternion-to-matrix conversion.
    let pose = robot.link("b").unwrap().pose(&[]);
    assert_close!(pose.rotation().to_matrix(), r, 12.0 * f32::EPSILON);
    let rotation = robot.link("c").unwrap().offset().rotation();
    let expected = So3::from_quaternion([4.0, 1.0, 2.0, 3.0]);
    // Quaternion normalization and one relative rotation.
    assert_close!((rotation.inverse() * expected).log().norm(), 0.0, 6.0 * f32::EPSILON);
}

fn pair(version: &str, kind: &str, fields: &str) -> String {
    format!(
        r#"<robot name="pair" version="{version}">
          <link name="base"/><link name="tip"/>
          <joint name="joint" type="{kind}">
            <parent link="base"/><child link="tip"/>{fields}
          </joint>
        </robot>"#
    )
}

fn rejects(xml: &str, reason: &str) {
    let error = RobotModel::<f64>::try_from_urdf(xml).unwrap_err();
    assert!(error.to_string().contains(reason), "expected '{reason}' in '{error}'");
}

#[test]
fn legacy_bounds_default_to_zero_and_continuous_position_stays_unbounded() {
    let limit = r#"<limit velocity="2" effort="4"/>"#;
    let legacy = pair("1.0", "revolute", limit).replace(r#" version="1.0""#, "");
    let robot = RobotModel::<f64>::try_from_urdf(&legacy).unwrap();
    let id = robot.joint("joint").unwrap();
    assert_eq!(robot.tree().limits(id), (0.0, 0.0));
    assert_eq!(robot.limits(id).velocity(), Some(2.0));
    assert_eq!(robot.limits(id).effort(), Some(4.0));
    assert_eq!(robot.inertias(), &[SpatialInertia::ZERO]);
    for fields in [limit, ""] {
        let xml = pair("1.1", "continuous", fields);
        let robot = RobotModel::<f64>::try_from_urdf(&xml).unwrap();
        let id = robot.joint("joint").unwrap();
        assert_eq!(robot.tree().limits(id), (f64::NEG_INFINITY, f64::INFINITY));
        assert_eq!(robot.tree().screw(id).omega(), Vec3::unit(0));
    }
}

#[test]
fn extreme_finite_axis_scales_preserve_direction() {
    for scale in ["1e-320", "1e300"] {
        let xml = pair("1.2", "continuous", &format!(r#"<axis xyz="0 -{scale} 0"/>"#));
        let robot = RobotModel::<f64>::try_from_urdf(&xml).unwrap();
        assert_eq!(robot.tree().screw(robot.joint("joint").unwrap()).omega(), -Vec3::unit(1));
    }
}

#[test]
fn malformed_xml_and_unsupported_urdf_versions_are_reported() {
    rejects("<robot>", "invalid XML");
    rejects(r#"<!DOCTYPE robot [<!ENTITY name "a">]><robot name="&name;"/>"#, "invalid XML");
    rejects("<model/>", "<robot>");
    rejects(r#"<robot name="n" xmlns="urn:other"><link name="a"/></robot>"#, "namespace");
    rejects(r#"<robot name="n">extra<link name="a"/></robot>"#, "unexpected text");
    rejects(r#"<robot name=" "><link name="a"/></robot>"#, "missing 'name'");
    rejects(&pair("2.0", "fixed", ""), "unsupported URDF version");
    rejects(&pair("1.0", "fixed", r#"<origin quat_xyzw="0 0 0 1"/>"#), "quat_xyzw");
    rejects(&pair("1.1", "fixed", r#"<origin quat_xyzw="1 0 0 0" rpy="0 1 0"/>"#), "excludes");
    rejects(&pair("1.1", "fixed", r#"<origin quat_xyzw="0 0 0 0"/>"#), "quaternion");
}

#[test]
fn non_tree_topologies_and_unknown_references_are_rejected() {
    let pair = pair("1.0", "fixed", "");
    rejects(&pair.replace(r#"link="base""#, r#"link="unknown""#), "unknown parent");
    rejects(&pair.replace(r#"link="tip""#, r#"link="unknown""#), "unknown child");
    rejects(&pair.replace(r#"name="tip""#, r#"name="base""#), "duplicate link");
    rejects(&pair.replace(r#"<child link="tip"/>"#, ""), "missing <child>");
    rejects(&pair.replace(r#"<parent link="base"/>"#, ""), "missing <parent>");
    rejects(&pair.replace("</robot>", r#"<link name="other"/></robot>"#), "multiple roots");
    let extra = |joint| pair.replace("</robot>", &format!("{joint}</robot>"));
    rejects(&extra(r#"<joint name="joint" type="fixed"/>"#), "duplicate joint");
    rejects(
        &extra(
            r#"<joint name="two" type="fixed"><parent link="base"/><child link="tip"/></joint>"#,
        ),
        "multiple parents",
    );
    let cycle =
        extra(r#"<joint name="two" type="fixed"><parent link="tip"/><child link="base"/></joint>"#);
    rejects(&cycle, "no root");
    rejects(&cycle.replace("</robot>", r#"<link name="root"/></robot>"#), "disconnected cycle");
}

#[test]
fn unsupported_joint_semantics_are_never_silently_dropped() {
    for kind in ["floating", "planar", "spherical"] {
        rejects(&pair("1.2", kind, ""), "unsupported joint type");
    }
    for tag in ["mimic", "safety_controller", "calibration"] {
        rejects(&pair("1.2", "continuous", &format!("<{tag}/>")), tag);
    }
    rejects(&pair("1.2", "continuous", r#"<dynamics damping="1"/>"#), "damping");
    rejects(&pair("1.2", "continuous", r#"<dynamics friction="1"/>"#), "friction");
}

#[test]
fn malformed_or_nonfinite_numbers_fail_before_any_motion_is_evaluated() {
    for (fields, reason) in [
        (r#"<origin xyz="1 2"/>"#, "3 finite"),
        (r#"<origin xyz="0 0 0 0"/>"#, "3 finite"),
        (r#"<axis xyz="0 0 0"/>"#, "zero axis"),
        (r#"<axis xyz="0 NaN 0"/>"#, "3 finite"),
        (r#"<axis xyz="0 0 inf"/>"#, "3 finite"),
        (r#"<origin rpy="0 NaN 0"/>"#, "3 finite"),
        (r#"<origin ypr="0 0 1"/>"#, "unsupported attribute"),
        (r#"<origin/><origin/>"#, "duplicate element"),
        (r#"<axis/>"#, "missing 'xyz'"),
    ] {
        rejects(&pair("1.2", "continuous", fields), reason);
    }
    let large = pair("1.2", "fixed", r#"<origin xyz="1e60 0 0"/>"#);
    let error = RobotModel::<f32>::try_from_urdf(&large).unwrap_err();
    assert!(error.to_string().contains("3 finite numbers"), "{error}");
}

#[test]
fn invalid_joint_ranges_and_missing_required_bounds_are_reported() {
    rejects(&pair("1.2", "revolute", ""), "missing <limit>");
    rejects(&pair("1.2", "prismatic", r#"<limit lower="0"/>"#), "missing 'upper'");
    rejects(&pair("1.1", "revolute", r#"<limit effort="1"/>"#), "missing 'velocity'");
    rejects(&pair("1.0", "prismatic", r#"<limit velocity="1"/>"#), "missing 'effort'");
    rejects(&pair("1.2", "revolute", r#"<limit lower="2" upper="1"/>"#), "exceeds");
    rejects(&pair("1.2", "prismatic", r#"<limit lower="NaN" upper="1"/>"#), "finite");
    for field in ["velocity", "effort", "acceleration", "deceleration", "jerk"] {
        let limit = format!(r#"<limit {field}="-1"/>"#);
        rejects(&pair("1.2", "continuous", &limit), "negative");
    }
}

#[test]
fn inertia_requires_positive_mass_and_physically_realizable_principal_moments() {
    let link = r#"<robot name="rig"><link name="base"><inertial>
        <mass value="1"/>
        <inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/>
    </inertial></link></robot>"#;
    rejects(&link.replace(r#"value="1""#, r#"value="-1""#), "positive mass");
    rejects(&link.replace(r#"value="1""#, r#"value="0""#), "positive mass");
    rejects(&link.replace(r#"iyz="0""#, ""), "missing 'iyz'");
    rejects(&link.replace(r#"ixy="0""#, r#"ixy="NaN""#), "finite");
    rejects(&link.replace(r#"ixy="0""#, r#"ixy="1""#), "positive definite");
    // All three diagonal entries satisfy the triangle inequality, but
    // eigenvalues 1.8, 1, 0.2 do not.
    rejects(&link.replace(r#"ixy="0""#, r#"ixy="0.8""#), "triangle inequality");
    rejects(&link.replace("<inertial>", r#"<inertial><origin xyz="1e300 0 0"/>"#), "overflows");
}

#[test]
fn a_rod_with_an_oblique_null_axis_has_singular_inertia() {
    // I = (uᵀu) Id − uuᵀ annihilates u = (1, 1, z) exactly. Scaling
    // by the largest entry can round the zero determinant upward.
    let rod = |z: i32| {
        let diagonal = 1 + z * z;
        format!(
            r#"<robot name="rod"><link name="base"><inertial>
              <mass value="1"/>
              <inertia ixx="{diagonal}" iyy="{diagonal}" izz="2" ixy="-1" ixz="-{z}" iyz="-{z}"/>
            </inertial></link></robot>"#
        )
    };
    let double = RobotModel::<f64>::try_from_urdf(&rod(3)).unwrap_err();
    let single = RobotModel::<f32>::try_from_urdf(&rod(6)).unwrap_err();
    for error in [double, single] {
        assert!(error.to_string().contains("positive definite"), "{error}");
    }
}

#[test]
fn the_smallest_resolvable_moment_scales_with_the_largest() {
    fn check<S: Scalar>() {
        for scale in [2_f64.powi(-64), 2_f64.powi(64)] {
            let rotor = |ulps: f64| {
                let axial = ulps * S::EPSILON.to_f64() * scale;
                format!(
                    r#"<robot name="rotor"><link name="base"><inertial>
                      <mass value="1"/>
                      <inertia ixx="{scale}" iyy="{scale}" izz="{axial}" ixy="0" ixz="0" iyz="0"/>
                    </inertial></link></robot>"#
                )
            };
            // Power-of-two scales place the axial moment exactly on the
            // 16ε resolution boundary or one ulp of the largest moment above it.
            let error = RobotModel::<S>::try_from_urdf(&rotor(16.0)).unwrap_err();
            assert!(error.to_string().contains("positive definite"), "{error}");
            assert!(RobotModel::<S>::try_from_urdf(&rotor(17.0)).is_ok());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn repeated_fixed_mounts_keep_a_unit_motor_in_single_precision() {
    use std::fmt::Write;

    let mut xml = String::from(r#"<robot name="mounts"><link name="l0"/>"#);
    for i in 1..=2048 {
        write!(
            xml,
            r#"<link name="l{i}"/><joint name="j{i}" type="fixed">
          <parent link="l{}"/><child link="l{i}"/><origin rpy="0 0 0.1"/></joint>"#,
            i - 1
        )
        .unwrap();
    }
    xml.push_str("</robot>");
    let robot = RobotModel::<f32>::try_from_urdf(&xml).unwrap();
    let tip = robot.link("l2048").unwrap().offset();
    assert!(Se3::try_from_motor(tip.motor()).is_some(), "{:?}", tip.motor().study_residuals());
}

#[test]
fn planar_inertia_is_valid_over_a_wide_range_of_scales() {
    // Principal moments 2s, s, s exactly saturate the triangle inequality.
    for scale in [1e-200_f64, 1e200] {
        let (diagonal, product) = (1.5 * scale, 0.5 * scale);
        let xml = format!(
            r#"<robot name="plate"><link name="base"><inertial>
            <mass value="1"/>
            <inertia ixx="{diagonal}" iyy="{diagonal}" izz="{scale}" ixy="{product}" ixz="0" iyz="0"/>
        </inertial></link></robot>"#
        );
        let robot = RobotModel::<f64>::try_from_urdf(&xml).unwrap();
        assert_eq!(robot.base_inertia().inertia_about_origin()[0][1], product);
    }
}

#[test]
fn fixed_joint_fields_cannot_hide_non_finite_numbers() {
    rejects(&pair("1.2", "fixed", r#"<axis xyz="0 NaN 0"/>"#), "finite");
    rejects(&pair("1.2", "fixed", r#"<limit effort="NaN"/>"#), "finite");
}
