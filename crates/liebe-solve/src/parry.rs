//! [`parry3d-f64`](parry3d_f64) shapes behind liebe's [`DistanceQuery`], for separation goals
//! against any convex shape, compound or mesh parry supports.
//!
//! liebe never asks parry for derivatives: [`ParryPair`] only returns the signed distance and
//! world-frame witnesses, and
//! [`Contact::gradient`](liebe::kinematics::proximity::Contact::gradient) differentiates them.
//!
//! [`parry_pose`] and [`se3_from_parry`] reorder the quaternion components between
//! liebe's `[w, x, y, z]` and glam's `[x, y, z, w]`. [`vec3_from_parry`] preserves vector order.
//!
//! ```
//! use liebe::kinematics::{Chain, Screw};
//! use liebe::{Se3, So3, Vec3};
//! use liebe_solve::ik::{Anchor, Goal};
//! use liebe_solve::parry::ParryPair;
//! use parry3d_f64::math::Vector;
//! use parry3d_f64::shape::SharedShape;
//!
//! // The slider carries a 0.1 m ball and must stay 5 cm clear of a box.
//! let slider = Chain::new([Screw::prismatic(Vec3::new(0.0, 0.0, 1.0))], Se3::<f64>::IDENTITY);
//! let pair = ParryPair::new(SharedShape::ball(0.1), SharedShape::cuboid(0.2, 0.2, 0.2))
//!     .with_offsets(Se3::IDENTITY, Se3::new(So3::IDENTITY, Vec3::new(0.5, 0.0, 0.4)));
//! let clearance = Goal::separation(slider.end_effector(), Anchor::World, pair, 0.05);
//! ```

use liebe::kinematics::proximity::{Contact, DistanceQuery};
use liebe::{Se3, So3, Vec3};
use parry3d_f64::math::{Pose, Rotation, Vector};
use parry3d_f64::query;
use parry3d_f64::shape::SharedShape;

/// Two parry shapes, the first attached to body `a` and the second to body `b`, each at a
/// fixed offset in its body's frame.
#[must_use]
#[derive(Clone)]
pub struct ParryPair {
    shapes: [SharedShape; 2],
    offsets: [Se3<f64>; 2],
}

impl ParryPair {
    /// Shape `a` on the first body and shape `b` on the second, both at their body origins.
    ///
    /// # Panics
    /// If parry has no contact query for this pair of shape types; use
    /// [`try_new`](Self::try_new) to check instead.
    pub fn new(a: SharedShape, b: SharedShape) -> Self {
        Self::try_new(a, b).expect("parry has no contact query for this pair of shapes")
    }

    /// The pair, or `None` if parry has no contact query for these shape types.
    pub fn try_new(a: SharedShape, b: SharedShape) -> Option<Self> {
        let identity = Pose::IDENTITY;
        query::contact(&identity, &*a, &identity, &*b, 0.0).ok()?;
        Some(Self { shapes: [a, b], offsets: [Se3::IDENTITY; 2] })
    }

    /// The same pair with the shapes placed at `a` and `b` in their bodies' frames.
    pub fn with_offsets(self, a: Se3<f64>, b: Se3<f64>) -> Self {
        Self { offsets: [a, b], ..self }
    }
}

impl DistanceQuery<f64> for ParryPair {
    /// Contact within `max_distance` with world-frame witnesses, or `None` beyond it.
    /// Non-finite poses produce a contact with NaN components.
    ///
    /// # Panics
    ///
    /// Panics if parry reports an unsupported shape pair after accepting the same
    /// pair in [`ParryPair::try_new`].
    fn query(
        &self,
        pose_a: &Se3<f64>,
        pose_b: &Se3<f64>,
        max_distance: f64,
    ) -> Option<Contact<f64>> {
        // Parry rotates the contact normal into world coordinates assuming a unit quaternion.
        let [a, b] = [*pose_a * self.offsets[0], *pose_b * self.offsets[1]]
            .map(|g| parry_pose(&g.normalized()));
        if !a.is_finite() || !b.is_finite() || max_distance.is_nan() {
            // Don't hand NaN to parry, and don't let it pass for "far apart" either.
            return Some(Contact::nan());
        }
        let [shape_a, shape_b] = &self.shapes;
        let contact = query::contact(&a, &**shape_a, &b, &**shape_b, max_distance)
            .expect("the shape pair was checked when the ParryPair was built")?;
        let result = Contact::try_new(
            contact.dist,
            vec3_from_parry(contact.point1),
            vec3_from_parry(contact.point2),
            vec3_from_parry(contact.normal1),
        );
        Some(result.unwrap_or_else(Contact::nan))
    }
}

/// Convert a liebe pose to a parry pose, storing the quaternion as `[x, y, z, w]`.
pub fn parry_pose(g: &Se3<f64>) -> Pose {
    let [w, x, y, z] = g.rotation().quaternion();
    let [tx, ty, tz] = g.translation().0;
    Pose::from_parts(Vector::new(tx, ty, tz), Rotation::from_xyzw(x, y, z, w))
}

/// Convert a parry vector to a liebe vector in the same frame.
pub const fn vec3_from_parry(p: Vector) -> Vec3<f64> {
    Vec3::new(p.x, p.y, p.z)
}

/// Convert a parry pose to [`Se3`], normalizing the quaternion in `[w, x, y, z]` order.
///
/// # Panics
///
/// Debug builds panic if the squared quaternion norm is zero or NaN.
/// Release builds skip this check. See [`So3::from_quaternion`].
pub fn se3_from_parry(pose: &Pose) -> Se3<f64> {
    let q = pose.rotation;
    let rotation = So3::from_quaternion([q.w, q.x, q.y, q.z]);
    Se3::new(rotation, vec3_from_parry(pose.translation))
}
