//! Zero-cost compile-time coordinate frames (design doc §4).
//!
//! Frames are types. A [`Transform<Src, Dst>`](Transform) re-expresses `Src` quantities in
//! `Dst`, and an [`In<F, X>`](In) is a value `X` expressed in `F`. Both have the layout of
//! the value they wrap, so the frames cost nothing at runtime: they only stop wrong code
//! from compiling.
//!
//! ```
//! use liebe_core::{Se3, So3, Vec3};
//! use liebe_core::frames::{InFrame, Transform, frames};
//!
//! frames!(World, Camera, Hand);
//!
//! // The camera sits 2 m above the world origin; the hand is 0.5 m in front of the camera,
//! // turned a quarter turn about the camera's z axis.
//! let quarter_turn = So3::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f64::consts::FRAC_PI_2);
//! let world_from_camera: Transform<Camera, World> =
//!     Transform::new(Se3::from_rotation_translation(So3::IDENTITY, Vec3::new(0.0, 0.0, 2.0)));
//! let camera_from_hand: Transform<Hand, Camera> =
//!     Transform::new(Se3::from_rotation_translation(quarter_turn, Vec3::new(0.5, 0.0, 0.0)));
//!
//! let world_from_hand = world_from_camera * camera_from_hand;
//! let fingertip = Vec3::new(0.1, 0.0, 0.0).in_frame::<Hand>();
//! let in_world = (world_from_hand * fingertip).into_inner();
//! assert!((in_world - Vec3::new(0.5, 0.1, 2.0)).norm() < 1e-12);
//!
//! let back = world_from_hand.inverse() * (world_from_hand * fingertip);
//! assert!((back.into_inner() - fingertip.into_inner()).norm() < 1e-12);
//! ```
//!
//! Composing in the wrong order is a type error:
//!
//! ```compile_fail
//! # use liebe_core::{LieGroup, Se3};
//! # use liebe_core::frames::{frames, Transform};
//! # frames!(World, Camera, Hand);
//! let world_from_camera: Transform<Camera, World> = Transform::new(Se3::identity());
//! let camera_from_hand: Transform<Hand, Camera> = Transform::new(Se3::identity());
//! let wrong = camera_from_hand * world_from_camera;
//! ```
//!
//! So is applying a transform to a value in the wrong frame:
//!
//! ```compile_fail
//! # use liebe_core::{LieGroup, Se3};
//! # use liebe_core::frames::{frames, Point, Transform};
//! # frames!(World, Camera, Hand);
//! let world_from_camera: Transform<Camera, World> = Transform::new(Se3::identity());
//! let p_hand = Point::<Hand>::new(liebe_core::Point::new(0.0, 0.0, 0.1));
//! let wrong = world_from_camera * p_hand;
//! ```
//!
//! Values add only within one frame, and only when the value itself adds:
//!
//! ```
//! # use liebe_core::Vector;
//! # use liebe_core::frames::{frames, Vec3};
//! # frames!(World, Camera);
//! let a = Vec3::<World>::new(Vector([1.0, 0.0, 0.0]));
//! let b = Vec3::<World>::new(Vector([0.0, 1.0, 0.0]));
//! assert_eq!((a + b).into_inner(), Vector([1.0, 1.0, 0.0]));
//! ```
//!
//! ```compile_fail
//! # use liebe_core::Vector;
//! # use liebe_core::frames::{frames, Vec3};
//! # frames!(World, Camera);
//! let a = Vec3::<World>::new(Vector([1.0, 0.0, 0.0]));
//! let b = Vec3::<Camera>::new(Vector([0.0, 1.0, 0.0]));
//! let wrong = a + b;
//! ```
//!
//! With the `alloc` feature, [`FrameTree`] and [`DynTransform`] handle frames that are
//! only known at runtime, and `try_into_static` re-enters the typed world after one check.
mod frame;
mod in_frame;
mod transform;

#[cfg(feature = "alloc")]
mod dynamic;

#[cfg(feature = "alloc")]
pub use dynamic::{DynTransform, FrameError, FrameId, FrameTree, Framed};
pub use frame::Frame;
pub use in_frame::{In, InFrame, Line, Plane, Point, Twist, Vec3};
pub use transform::Transform;

/// Declares coordinate frames as uninhabited marker types; see [`Frame`].
pub use crate::__frames as frames;
