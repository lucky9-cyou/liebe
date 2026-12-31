//! [`parry3d-f64`](parry3d_f64) shapes behind liebe's [`DistanceQuery`], for separation goals
//! against any convex shape, compound or mesh parry supports.
//!
//! liebe never asks parry for derivatives: [`ParryPair`] only returns the signed distance and
//! world-frame witnesses, and
//! [`Contact::gradient`](liebe::kinematics::proximity::Contact::gradient) differentiates them.
//!
//! Poses cross over by hand ([`to_parry`]): parry 0.31 uses glam, whose quaternions are stored
//! `[x, y, z, w]`, while liebe's are `[w, x, y, z]`.
//!
//! ```
//! use liebe::kinematics::{Chain, Screw};
//! use liebe_core::{Se3, So3, Vec3};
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
use liebe_core::{Se3, So3, Vec3};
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
    fn query(
        &self,
        pose_a: &Se3<f64>,
        pose_b: &Se3<f64>,
        max_distance: f64,
    ) -> Option<Contact<f64>> {
        let [a, b] = [*pose_a * self.offsets[0], *pose_b * self.offsets[1]].map(|g| to_parry(&g));
        if !a.is_finite() || !b.is_finite() {
            // Don't hand NaN to parry, and don't let it pass for "far apart" either.
            let nan = Vec3::new(f64::NAN, f64::NAN, f64::NAN);
            return Some(Contact { distance: f64::NAN, point_a: nan, point_b: nan, normal: nan });
        }
        let [shape_a, shape_b] = &self.shapes;
        let contact = query::contact(&a, &**shape_a, &b, &**shape_b, max_distance)
            .expect("the shape pair was checked when the ParryPair was built")?;
        Some(Contact {
            distance: contact.dist,
            point_a: from_parry(contact.point1),
            point_b: from_parry(contact.point2),
            normal: from_parry(contact.normal1),
        })
    }
}

/// liebe's `Se3` as parry's pose; the quaternion goes from `[w, x, y, z]` to glam's
/// `[x, y, z, w]`.
pub fn to_parry(g: &Se3<f64>) -> Pose {
    let [w, x, y, z] = g.rotation().quaternion();
    let [tx, ty, tz] = g.translation().0;
    Pose::from_parts(Vector::new(tx, ty, tz), Rotation::from_xyzw(x, y, z, w))
}

/// parry's vector as liebe's.
pub const fn from_parry(p: Vector) -> Vec3<f64> {
    Vec3::new(p.x, p.y, p.z)
}

/// parry's pose as liebe's `Se3`.
pub fn pose_from_parry(pose: &Pose) -> Se3<f64> {
    let q = pose.rotation;
    let rotation = So3::from_quaternion([q.w, q.x, q.y, q.z]);
    Se3::new(rotation, from_parry(pose.translation))
}
