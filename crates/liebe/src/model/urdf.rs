//! Import a URDF tree in parent-before-child order, independently of declaration order.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::vec::Vec;

use roxmltree::Node;

use super::xml::{self, check, child, error, number, numbers, required, required_child};
use super::{Joint, JointLimits, LinkInertia, ModelError, RobotModel};
use crate::kinematics::Screw;
use crate::{LieGroup, Matrix, Scalar, Se3, So3, Vec3};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Version {
    V1_0,
    V1_1,
    V1_2,
}

struct Link<'a, 'input> {
    node: Node<'a, 'input>,
    incoming: Option<Node<'a, 'input>>,
    children: Vec<&'a str>,
}

impl<S: Scalar> RobotModel<S> {
    /// Imports a fixed-base URDF tree from XML text.
    ///
    /// The root link defines the world frame. Revolute, continuous and prismatic
    /// joints receive coordinates in breadth-first order, visiting siblings in
    /// XML joint order. Fixed joints preserve frames without adding coordinates.
    /// Axes default to +x in the joint frame. Continuous joints have no position
    /// bounds. Fixed-joint axis and limit fields are checked for valid numbers
    /// but have no effect on the model. An absent `<inertial>` contributes zero mass and inertia.
    ///
    /// The [URDF version](https://github.com/ros/urdfdom/tree/rolling#urdf-versioning)
    /// defaults to 1.0. Version 1.1 adds `quat_xyzw` origins and 1.2 adds acceleration,
    /// deceleration and jerk limits. In 1.0 and 1.1, `<limit>` requires effort and
    /// velocity and omitted position bounds default to zero. In 1.2, effort and
    /// velocity are optional and revolute and prismatic joints require both bounds.
    ///
    /// Visuals, collision geometry, materials, transmissions and simulator or
    /// controller configuration (`gazebo`, `ros2_control`) are skipped. No meshes,
    /// external resources or files are loaded.
    ///
    /// # Errors
    ///
    /// Malformed XML, duplicate names, invalid topology, non-finite values, invalid
    /// axes, limits or inertias and unsupported semantics return [`ModelError`].
    /// Floating, planar and mimic joints, nonzero friction or damping, calibration
    /// and soft limits are unsupported. An explicit inertia needs positive mass,
    /// a positive-definite tensor and physically consistent principal moments.
    /// The smallest moment must exceed `16 ε` times the largest at the chosen precision.
    ///
    /// ```
    /// use liebe::{Vec3, model::{ModelError, RobotModel}};
    ///
    /// let xml = r#"<robot name="slide" version="1.2">
    ///   <link name="base"/>
    ///   <link name="cart"><inertial>
    ///     <mass value="2"/>
    ///     <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    ///   </inertial></link>
    ///   <joint name="x" type="prismatic">
    ///     <parent link="base"/><child link="cart"/>
    ///     <limit lower="0" upper="1"/>
    ///   </joint>
    /// </robot>"#;
    /// let robot = RobotModel::<f64>::try_from_urdf(xml)?;
    /// let poses = robot.tree().forward(&[0.5]);
    /// let cart = robot.link("cart").unwrap().pose(&poses);
    /// assert_eq!(cart.translation(), Vec3::new(0.5, 0.0, 0.0));
    /// let dynamics = robot.multibody(Vec3::zeros());
    /// assert_eq!(dynamics.mass_matrix(&[0.5]), [2.0]);
    /// # Ok::<(), ModelError>(())
    /// ```
    pub fn try_from_urdf(source: &str) -> Result<Self, ModelError> {
        let document = xml::parse(source)?;
        let robot = document.root_element();
        if !robot.has_tag_name("robot") {
            return Err(error(robot, "expected a URDF <robot>"));
        }
        check(
            robot,
            &["name", "version"],
            &["link", "joint", "material", "transmission", "gazebo", "ros2_control"],
        )?;
        let version = match robot.attribute("version") {
            None | Some("1.0") => Version::V1_0,
            Some("1.1") => Version::V1_1,
            Some("1.2") => Version::V1_2,
            Some(version) => {
                return Err(error(robot, format_args!("unsupported URDF version '{version}'")));
            }
        };
        let mut model = Self::new(required(robot, "name")?.into());
        let links = topology(robot)?;
        let mut roots = links.iter().filter(|(_, link)| link.incoming.is_none());
        let Some((&root, _)) = roots.next() else {
            return Err(error(robot, "no root link (empty tree or cycle)"));
        };
        if roots.next().is_some() {
            return Err(error(robot, "disconnected tree with multiple roots"));
        }

        // Every non-root has one incoming edge. A cycle therefore cannot be
        // reached from the root, and any unvisited component contains a cycle.
        let mut queue = VecDeque::from([(root, None)]);
        while let Some((name, parent)) = queue.pop_front() {
            let link = &links[name];
            let (parent_from_link, joint) = match link.incoming {
                Some(node) => (origin(node, version)?, joint(node, version)?),
                None => (Se3::IDENTITY, None),
            };
            let inertia = inertia(link.node, version)?;
            let frame = model.add_link(parent, name.into(), parent_from_link, joint, inertia)?;
            queue.extend(link.children.iter().map(|&child| (child, Some(frame))));
        }
        if model.links.len() != links.len() {
            return Err(error(robot, "disconnected cycle"));
        }
        model.finish()
    }
}

fn topology<'a, 'input>(
    robot: Node<'a, 'input>,
) -> Result<BTreeMap<&'a str, Link<'a, 'input>>, ModelError> {
    let mut links = BTreeMap::new();
    for node in robot.children().filter(|node| node.has_tag_name("link")) {
        check(node, &["name"], &["inertial", "visual", "collision"])?;
        let name = required(node, "name")?;
        let link = Link { node, incoming: None, children: Vec::new() };
        if links.insert(name, link).is_some() {
            return Err(error(node, format_args!("duplicate link '{name}'")));
        }
    }

    let mut names = BTreeSet::new();
    for node in robot.children().filter(|node| node.has_tag_name("joint")) {
        check(
            node,
            &["name", "type"],
            &["parent", "child", "origin", "axis", "limit", "dynamics"],
        )?;
        let name = required(node, "name")?;
        if !names.insert(name) {
            return Err(error(node, format_args!("duplicate joint '{name}'")));
        }
        let endpoint = |tag| {
            let end = required_child(node, tag)?;
            check(end, &["link"], &[])?;
            required(end, "link")
        };
        let (parent, child) = (endpoint("parent")?, endpoint("child")?);
        let target = links
            .get_mut(child)
            .ok_or_else(|| error(node, format_args!("unknown child '{child}'")))?;
        if target.incoming.replace(node).is_some() {
            return Err(error(node, format_args!("multiple parents for '{child}'")));
        }
        let source = links
            .get_mut(parent)
            .ok_or_else(|| error(node, format_args!("unknown parent '{parent}'")))?;
        source.children.push(child);
    }
    Ok(links)
}

/// `R = R_z(yaw) R_y(pitch) R_x(roll)` for URDF fixed-axis angles.
fn origin<S: Scalar>(node: Node<'_, '_>, version: Version) -> Result<Se3<S>, ModelError> {
    let Some(origin) = child(node, "origin")? else { return Ok(Se3::IDENTITY) };
    check(origin, &["xyz", "rpy", "quat_xyzw"], &[])?;
    let translation =
        if origin.has_attribute("xyz") { numbers(origin, "xyz")? } else { Vec3::zeros() };
    let rotation = if origin.has_attribute("quat_xyzw") {
        if version == Version::V1_0 || origin.has_attribute("rpy") {
            return Err(error(origin, "'quat_xyzw' requires URDF ≥ 1.1 and excludes 'rpy'"));
        }
        let [x, y, z, w] = numbers(origin, "quat_xyzw")?.0;
        So3::try_from_quaternion([w, x, y, z]).ok_or_else(|| error(origin, "invalid quaternion"))?
    } else if origin.has_attribute("rpy") {
        let [roll, pitch, yaw] = numbers::<S, 3>(origin, "rpy")?.0;
        So3::exp(Vec3::unit(2) * yaw)
            * So3::exp(Vec3::unit(1) * pitch)
            * So3::exp(Vec3::unit(0) * roll)
    } else {
        So3::IDENTITY
    };
    let pose = Se3::new(rotation, translation);
    if !pose.to_matrix().max_abs().is_finite() {
        return Err(error(origin, "invalid origin"));
    }
    Ok(pose)
}

fn inertia<S: Scalar>(
    link: Node<'_, '_>,
    version: Version,
) -> Result<Option<LinkInertia<S>>, ModelError> {
    let Some(inertial) = child(link, "inertial")? else { return Ok(None) };
    check(inertial, &[], &["origin", "mass", "inertia"])?;
    let mass = required_child(inertial, "mass")?;
    check(mass, &["value"], &[])?;
    let tensor = required_child(inertial, "inertia")?;
    check(tensor, &["ixx", "ixy", "ixz", "iyy", "iyz", "izz"], &[])?;
    let entry = |key| number(tensor, key);
    let (xx, xy, xz) = (entry("ixx")?, entry("ixy")?, entry("ixz")?);
    let (yy, yz, zz) = (entry("iyy")?, entry("iyz")?, entry("izz")?);
    let inertia = Matrix([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]);
    xml::inertia(inertial, number(mass, "value")?, origin(inertial, version)?, inertia).map(Some)
}

fn joint<S: Scalar>(node: Node<'_, '_>, version: Version) -> Result<Option<Joint<S>>, ModelError> {
    if let Some(dynamics) = child(node, "dynamics")? {
        check(dynamics, &["damping", "friction"], &[])?;
        for attr in dynamics.attributes() {
            if number::<f64>(dynamics, attr.name())? != 0.0 {
                return Err(error(dynamics, format_args!("unsupported nonzero '{}'", attr.name())));
            }
        }
    }
    let kind = required(node, "type")?;
    let axis = match child(node, "axis")? {
        Some(axis) => {
            check(axis, &["xyz"], &[])?;
            numbers(axis, "xyz")?
        }
        None => Vec3::unit(0),
    };
    let screw = match kind {
        "revolute" | "continuous" => Some(Screw::revolute(xml::axis(node, axis)?, Vec3::zeros())),
        "prismatic" => Some(Screw::prismatic(xml::axis(node, axis)?)),
        "fixed" => None,
        _ => return Err(error(node, format_args!("unsupported joint type '{kind}'"))),
    };
    let unbounded = matches!(kind, "fixed" | "continuous");
    let infinity = S::lit(f64::INFINITY);
    let (lower, upper, limits) = match child(node, "limit")? {
        Some(limit) => limits(limit, version, unbounded)?,
        None if unbounded => (-infinity, infinity, JointLimits::default()),
        None => return Err(error(node, "missing <limit>")),
    };
    let name = required(node, "name")?;
    Ok(screw.map(|screw| Joint { name: name.into(), screw, lower, upper, limits }))
}

fn limits<S: Scalar>(
    node: Node<'_, '_>,
    version: Version,
    unbounded: bool,
) -> Result<(S, S, JointLimits<S>), ModelError> {
    let extended = version == Version::V1_2;
    let fields = ["lower", "upper", "effort", "velocity", "acceleration", "deceleration", "jerk"];
    check(node, if extended { &fields } else { &fields[..4] }, &[])?;
    let position = |attr, fallback| {
        if node.has_attribute(attr) || (extended && !unbounded) {
            number(node, attr)
        } else if extended {
            Ok(fallback)
        } else {
            Ok(S::ZERO)
        }
    };
    let infinity = S::lit(f64::INFINITY);
    let lower = position("lower", -infinity)?;
    let upper = position("upper", infinity)?;
    if lower > upper {
        return Err(error(node, "lower bound exceeds upper bound"));
    }
    let magnitude = |attr| {
        if !node.has_attribute(attr) && (extended || !matches!(attr, "effort" | "velocity")) {
            return Ok(None);
        }
        let bound: S = number(node, attr)?;
        if bound < S::ZERO {
            return Err(error(node, format_args!("negative '{attr}'")));
        }
        Ok(Some(bound))
    };
    let acceleration = magnitude("acceleration")?;
    let limits = JointLimits {
        velocity: magnitude("velocity")?,
        effort: magnitude("effort")?,
        acceleration,
        deceleration: magnitude("deceleration")?.or(acceleration),
        jerk: magnitude("jerk")?,
    };
    Ok(if unbounded { (-infinity, infinity, limits) } else { (lower, upper, limits) })
}
