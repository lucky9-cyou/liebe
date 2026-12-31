//! Zero-cost compile-time coordinate frames (design doc §4).
//!
//! Frames are types. A [`Transform<Dst, Src>`](Transform) re-expresses `Src` quantities in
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
//! let world_from_camera: Transform<World, Camera> =
//!     Transform::new(Se3::new(So3::IDENTITY, Vec3::new(0.0, 0.0, 2.0)));
//! let camera_from_hand: Transform<Camera, Hand> =
//!     Transform::new(Se3::new(quarter_turn, Vec3::new(0.5, 0.0, 0.0)));
//!
//! let world_from_hand = world_from_camera * camera_from_hand;
//! let fingertip = Vec3::new(0.1, 0.0, 0.0).in_frame::<Hand>();
//! let in_world = (world_from_hand * fingertip).into_inner();
//! // Composition, action and inversion round at the two-unit camera height.
//! let tolerance = 32.0 * f64::EPSILON * 2.0;
//! assert!((in_world - Vec3::new(0.5, 0.1, 2.0)).norm() < tolerance);
//!
//! let back = world_from_hand.inverse() * (world_from_hand * fingertip);
//! assert!((back.into_inner() - fingertip.into_inner()).norm() < tolerance);
//! ```
//!
//! Composing in the wrong order is a type error:
//!
//! ```compile_fail
//! # use liebe_core::Se3;
//! # use liebe_core::frames::{frames, Transform};
//! # frames!(World, Camera, Hand);
//! let world_from_camera: Transform<World, Camera> = Transform::new(Se3::IDENTITY);
//! let camera_from_hand: Transform<Camera, Hand> = Transform::new(Se3::IDENTITY);
//! let wrong = camera_from_hand * world_from_camera;
//! ```
//!
//! So is applying a transform to a value in the wrong frame:
//!
//! ```compile_fail
//! # use liebe_core::Se3;
//! # use liebe_core::frames::{frames, In, Transform};
//! # frames!(World, Camera, Hand);
//! let world_from_camera: Transform<World, Camera> = Transform::new(Se3::IDENTITY);
//! let p_hand = In::<Hand, _>::new(liebe_core::Point::new(0.0, 0.0, 0.1));
//! let wrong = world_from_camera * p_hand;
//! ```
//!
//! Values add only within one frame, and only when the value itself adds:
//!
//! ```
//! # use liebe_core::Vector;
//! # use liebe_core::frames::{frames, In};
//! # frames!(World, Camera);
//! let a = In::<World, _>::new(Vector([1.0, 0.0, 0.0]));
//! let b = In::<World, _>::new(Vector([0.0, 1.0, 0.0]));
//! assert_eq!((a + b).into_inner(), Vector([1.0, 1.0, 0.0]));
//! ```
//!
//! ```compile_fail
//! # use liebe_core::Vector;
//! # use liebe_core::frames::{frames, In};
//! # frames!(World, Camera);
//! let a = In::<World, _>::new(Vector([1.0, 0.0, 0.0]));
//! let b = In::<Camera, _>::new(Vector([0.0, 1.0, 0.0]));
//! let wrong = a + b;
//! ```
//!
//! Spatial velocities [`Twist`] and forces [`Wrench`] transform by the adjoint and
//! its inverse transpose. Their pairing [`power`] is invariant under a change of frame.
//!
//! With the `alloc` feature, `FrameTree` and `DynTransform` handle frames that are
//! only known at runtime. `try_mul` checks the shared frame when composing transforms
//! or acting on a `Framed` value. `try_into_static` checks the IDs against static frames.
mod frame;
mod in_frame;
mod spatial;
mod transform;

#[cfg(feature = "alloc")]
mod dynamic;

#[cfg(feature = "alloc")]
pub use dynamic::{DynTransform, FrameError, FrameId, FrameTree, Framed};
pub use frame::Frame;
pub use in_frame::{In, InFrame};
pub use spatial::{Twist, Wrench, power};
pub use transform::Transform;

/// Declares coordinate frames as uninhabited marker types; see [`Frame`].
pub use crate::__frames as frames;
