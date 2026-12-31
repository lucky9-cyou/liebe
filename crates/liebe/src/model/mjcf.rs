//! Fixed-base MJCF with local axes, anchors and inertial frames.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use roxmltree::Node;

use super::xml::{self, check, child, error, number, numbers, required, required_child};
use super::{Joint, JointLimits, LinkFrame, LinkInertia, ModelError, RobotModel};
use crate::kinematics::Screw;
use crate::{LieGroup, Mat3, Matrix, Scalar, Se3, So3, Vec3, Vector};

impl<S: Scalar> RobotModel<S> {
    /// Imports a fixed-base MJCF tree from self-contained XML text.
    ///
    /// Bodies without joints are welded to their parent. A body can have up to
    /// six hinge or slide joints, applied in XML order. Coordinates follow depth-first
    /// body order. Hinge coordinates are in radians, slide coordinates in model length
    /// units. The XML pose corresponds to `q = ref`. Position limits use absolute
    /// coordinates, honoring `limited`, `range` and the compiler's `autolimits`.
    ///
    /// Body and inertial poses use local coordinates. The
    /// [MJCF compiler](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler)
    /// defaults to degrees and intrinsic `xyz`. Supported orientations are `quat` (w first),
    /// `euler`, `axisangle`, `xyaxes` and `zaxis`. Supply explicit mass, center of mass
    /// and either principal moments (`diaginertia`) or a body-aligned `fullinertia`
    /// in `xx yy zz xy xz yz` order. Missing inertias contribute zero mass. If a
    /// body has geoms, supply `<inertial>` or disable inference with
    /// `<compiler inertiafromgeom="false"/>` for a massless frame.
    /// Ensure the mass matrix is nonsingular before using forward dynamics.
    ///
    /// The root frame is `world`. Anonymous bodies and joints get names `body[i]`
    /// (starting at 1) and `joint[i]` (starting at 0). For a body with several joints,
    /// each intermediate frame is called `intermediate[i]` for joint index `i`.
    /// The body name and inertia belong to the final joint.
    ///
    /// Assets, visual settings, geoms, sites, lights and cameras are skipped.
    /// No external files are read. Pass gravity to [`Self::multibody`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] for malformed XML, duplicate names, invalid axes,
    /// inertias or limits, and unsupported semantics. These include defaults and
    /// classes, includes, free and ball joints, geometry-derived inertia, passive
    /// forces, actuators, constraints and simulation options.
    /// The smallest principal moment must exceed `16 ε` times the largest, and
    /// the angle between the `xyaxes` vectors must satisfy `sin θ > √ε`.
    ///
    /// ```
    /// use liebe::{Vec3, model::{ModelError, RobotModel}};
    ///
    /// let model = RobotModel::<f64>::try_from_mjcf(r#"
    ///   <mujoco><worldbody>
    ///     <body name="cart">
    ///       <joint name="rail" type="slide" axis="1 0 0" range="0 2"/>
    ///       <inertial pos="0 0 0" mass="3" diaginertia="1 1 1"/>
    ///     </body>
    ///   </worldbody></mujoco>"#)?;
    /// let poses = model.tree().forward(&[0.5]);
    /// let cart = model.link("cart").unwrap().pose(&poses);
    /// assert_eq!(cart.translation(), Vec3::new(0.5, 0.0, 0.0));
    /// assert_eq!(model.multibody(Vec3::zeros()).mass_matrix(&[0.5]), [3.0]);
    /// # Ok::<(), ModelError>(())
    /// ```
    pub fn try_from_mjcf(source: &str) -> Result<Self, ModelError> {
        let document = xml::parse(source)?;
        let root = document.root_element();
        if !root.has_tag_name("mujoco") {
            return Err(error(root, "expected <mujoco>"));
        }
        check(root, &["model"], &["compiler", "worldbody", "asset", "visual", "statistic"])?;
        let compiler = Compiler::parse(root)?;
        let world = required_child(root, "worldbody")?;
        check(world, &[], &["body", "geom", "site", "camera", "light"])?;
        let mut model = Self::new(root.attribute("model").unwrap_or("MuJoCo Model").into());
        let base = model.add_link(None, "world".into(), Se3::IDENTITY, None, None)?;

        // Schedule children in reverse so a stack pop follows XML order, without recursion.
        let mut pending = Vec::from([(world, base)]);
        let mut index = 0;
        while let Some((node, parent)) = pending.pop() {
            let frame = if node == world {
                base
            } else {
                index += 1;
                compiler.add_body(&mut model, node, parent, index)?
            };
            let bodies = node.children().rev().filter(|child| child.has_tag_name("body"));
            pending.extend(bodies.map(|body| (body, frame)));
        }
        Ok(model)
    }
}

fn name(node: Node<'_, '_>, index: usize) -> Result<String, ModelError> {
    if node.has_attribute("name") {
        Ok(required(node, "name")?.into())
    } else {
        Ok(format!("{}[{index}]", node.tag_name().name()))
    }
}

fn position<S: Scalar>(node: Node<'_, '_>) -> Result<Vec3<S>, ModelError> {
    if node.has_attribute("pos") { numbers(node, "pos") } else { Ok(Vec3::zeros()) }
}

struct Compiler<S: Scalar> {
    radians_per_unit: S,
    eulerseq: [u8; 3],
    autolimits: bool,
    infer_missing_inertia: bool,
}

impl<S: Scalar> Compiler<S> {
    fn parse(root: Node<'_, '_>) -> Result<Self, ModelError> {
        let mut compiler = Self {
            radians_per_unit: S::PI / S::lit(180.0),
            eulerseq: *b"xyz",
            autolimits: true,
            infer_missing_inertia: true,
        };
        let Some(node) = child(root, "compiler")? else { return Ok(compiler) };
        check(node, &["angle", "coordinate", "eulerseq", "autolimits", "inertiafromgeom"], &[])?;
        if node.attribute("coordinate").is_some_and(|value| value != "local") {
            return Err(error(node, "only local MJCF coordinates are supported"));
        }
        match node.attribute("angle") {
            None | Some("degree") => {}
            Some("radian") => compiler.radians_per_unit = S::ONE,
            _ => return Err(error(node, "angle must be degree or radian")),
        }
        if let Some(sequence) = node.attribute("eulerseq") {
            let valid =
                sequence.bytes().all(|axis| matches!(axis.to_ascii_lowercase(), b'x'..=b'z'));
            if !valid || sequence.len() != 3 {
                return Err(error(node, "eulerseq must have three axes from xyzXYZ"));
            }
            compiler.eulerseq.copy_from_slice(sequence.as_bytes());
        }
        compiler.autolimits = match node.attribute("autolimits") {
            None | Some("true") => true,
            Some("false") => false,
            _ => return Err(error(node, "autolimits must be true or false")),
        };
        compiler.infer_missing_inertia = match node.attribute("inertiafromgeom") {
            None | Some("auto") => true,
            Some("false") => false,
            _ => return Err(error(node, "inertiafromgeom must be auto or false")),
        };
        Ok(compiler)
    }

    fn add_body(
        &self,
        model: &mut RobotModel<S>,
        body: Node<'_, '_>,
        mut parent: LinkFrame<S>,
        body_index: usize,
    ) -> Result<LinkFrame<S>, ModelError> {
        check(
            body,
            &["name", "pos", "quat", "axisangle", "euler", "xyaxes", "zaxis"],
            &["body", "inertial", "joint", "geom", "site", "camera", "light"],
        )?;
        let mut parent_from_body = Se3::new(self.orientation(body)?, position(body)?);
        let inertia = self.inertia(body)?;
        let mut joints =
            body.children().filter(|child| child.has_tag_name("joint")).enumerate().peekable();
        let last = loop {
            let Some((ordinal, node)) = joints.next() else { break None };
            if ordinal == 6 {
                return Err(error(node, "more than six joints in one body"));
            }
            let index = model.tree().len();
            let (joint, reference) = self.joint(node, index)?;
            // exp(S(q − ref)) = exp(−S ref) exp(Sq). The shift preserves S.
            parent_from_body = parent_from_body * joint.screw.motion(-reference);
            if joints.peek().is_none() {
                break Some(joint);
            }
            parent = model.add_link(
                Some(parent),
                format!("intermediate[{index}]"),
                parent_from_body,
                Some(joint),
                None,
            )?;
            parent_from_body = Se3::IDENTITY;
        };
        model.add_link(Some(parent), name(body, body_index)?, parent_from_body, last, inertia)
    }

    fn joint(&self, node: Node<'_, '_>, index: usize) -> Result<(Joint<S>, S), ModelError> {
        check(node, &["name", "type", "pos", "axis", "ref", "range", "limited"], &[])?;
        let axis = if node.has_attribute("axis") {
            xml::axis(node, numbers(node, "axis")?)?
        } else {
            Vec3::unit(2)
        };
        let anchor = position(node)?;
        let (screw, scale) = match node.attribute("type") {
            None | Some("hinge") => (Screw::revolute(axis, anchor), self.radians_per_unit),
            Some("slide") => (Screw::prismatic(axis), S::ONE),
            Some(kind) => return Err(error(node, format_args!("unsupported joint type '{kind}'"))),
        };
        let reference =
            if node.has_attribute("ref") { number::<S>(node, "ref")? * scale } else { S::ZERO };
        let (lower, upper) = self.limits(node, scale)?;
        let joint =
            Joint { name: name(node, index)?, screw, lower, upper, limits: JointLimits::default() };
        Ok((joint, reference))
    }

    fn limits(&self, node: Node<'_, '_>, scale: S) -> Result<(S, S), ModelError> {
        let range =
            node.has_attribute("range").then(|| numbers::<S, 2>(node, "range")).transpose()?;
        let limited = match node.attribute("limited") {
            Some("true") => true,
            Some("false") => false,
            None | Some("auto") => {
                if !self.autolimits && range.is_some() {
                    return Err(error(
                        node,
                        "range needs explicit limited when autolimits is false",
                    ));
                }
                range.is_some()
            }
            _ => return Err(error(node, "limited must be true, false or auto")),
        };
        if !limited {
            let infinity = S::lit(f64::INFINITY);
            return Ok((-infinity, infinity));
        }
        let Vector([lower, upper]) =
            range.ok_or_else(|| error(node, "missing joint range"))? * scale;
        if lower >= upper {
            return Err(error(node, "joint range must be strictly increasing"));
        }
        Ok((lower, upper))
    }

    fn inertia(&self, body: Node<'_, '_>) -> Result<Option<LinkInertia<S>>, ModelError> {
        let Some(node) = child(body, "inertial")? else {
            let has_geometry = body.children().any(|child| child.has_tag_name("geom"));
            if self.infer_missing_inertia && has_geometry {
                return Err(error(body, "cannot infer mass from geoms, supply <inertial>"));
            }
            return Ok(None);
        };
        check(
            node,
            &[
                "mass",
                "pos",
                "diaginertia",
                "fullinertia",
                "quat",
                "axisangle",
                "euler",
                "xyaxes",
                "zaxis",
            ],
            &[],
        )?;
        let mass = number(node, "mass")?;
        let center = numbers(node, "pos")?;
        let (attitude, tensor) =
            match (node.has_attribute("diaginertia"), node.has_attribute("fullinertia")) {
                (true, false) => {
                    (self.orientation(node)?, Mat3::diagonal(&numbers(node, "diaginertia")?))
                }
                (false, true) => {
                    if ORIENTATIONS.iter().any(|&attr| node.has_attribute(attr)) {
                        return Err(error(node, "fullinertia already uses body axes"));
                    }
                    let [xx, yy, zz, xy, xz, yz] = numbers(node, "fullinertia")?.0;
                    (So3::IDENTITY, Matrix([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]))
                }
                _ => return Err(error(node, "supply exactly one of diaginertia or fullinertia")),
            };
        xml::inertia(node, mass, Se3::new(attitude, center), tensor).map(Some)
    }

    fn orientation(&self, node: Node<'_, '_>) -> Result<So3<S>, ModelError> {
        let mut attrs = ORIENTATIONS.into_iter().filter(|&attr| node.has_attribute(attr));
        let Some(attr) = attrs.next() else { return Ok(So3::IDENTITY) };
        if attrs.next().is_some() {
            return Err(error(node, "conflicting orientations"));
        }
        let rotation = match attr {
            "quat" => So3::try_from_quaternion(numbers(node, attr)?.0)
                .ok_or_else(|| error(node, "invalid quaternion"))?,
            "axisangle" => {
                let [x, y, z, angle] = numbers::<S, 4>(node, attr)?.0;
                let axis = xml::axis(node, Vec3::new(x, y, z))?;
                So3::exp(axis * (angle * self.radians_per_unit))
            }
            "euler" => self.euler(numbers(node, attr)?),
            "xyaxes" => {
                let axes = numbers::<S, 6>(node, attr)?;
                let x = xml::axis(node, axes.segment(0))?;
                let y = xml::axis(node, axes.segment(3))?;
                let z = x.cross(&y);
                // The normal's direction error grows as ε / sin θ.
                if z.norm_squared() <= S::EPSILON {
                    return Err(error(node, "xyaxes must be linearly independent"));
                }
                let y = z.cross(&x).normalized();
                So3::from_matrix(&Mat3::from_columns(&x, &y, &x.cross(&y)))
            }
            "zaxis" => rotation_from_z(node, numbers(node, attr)?)?,
            _ => return Err(error(node, "unknown orientation")),
        };
        if !rotation.quaternion().into_iter().all(S::is_finite) {
            return Err(error(node, "orientation overflows"));
        }
        Ok(rotation)
    }

    /// Intrinsic axes rotate with the body, extrinsic axes stay in the parent.
    fn euler(&self, angles: Vec3<S>) -> So3<S> {
        let mut rotation = So3::IDENTITY;
        for (axis, angle) in self.eulerseq.into_iter().zip(angles.0) {
            let index = usize::from(axis.to_ascii_lowercase() - b'x');
            let step = So3::exp(Vec3::unit(index) * (angle * self.radians_per_unit));
            rotation = if axis.is_ascii_lowercase() { rotation * step } else { step * rotation };
        }
        rotation
    }
}

/// The shortest arc from +z to `(x, y, z)` has quaternion proportional to `(1+z, −y, x, 0)`.
fn rotation_from_z<S: Scalar>(
    node: Node<'_, '_>,
    direction: Vec3<S>,
) -> Result<So3<S>, ModelError> {
    let [x, y, z] = xml::axis(node, direction)?.0;
    if x == S::ZERO && y == S::ZERO && z < S::ZERO {
        // At the south pole the shortest arc is ambiguous. MJCF turns about +x.
        return Ok(So3::from_quaternion([S::ZERO, S::ONE, S::ZERO, S::ZERO]));
    }
    // Rationalize 1+z to avoid cancellation in the southern hemisphere.
    let w = if z < S::ZERO { (x * x + y * y) / (S::ONE - z) } else { S::ONE + z };
    So3::try_from_quaternion([w, -y, x, S::ZERO]).ok_or_else(|| error(node, "invalid zaxis"))
}

const ORIENTATIONS: [&str; 5] = ["quat", "axisangle", "euler", "xyaxes", "zaxis"];
