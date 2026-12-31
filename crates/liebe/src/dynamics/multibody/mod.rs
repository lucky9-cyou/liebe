//! Articulated rigid-body dynamics on a product-of-exponentials [`Tree`](crate::kinematics::Tree)
//! (Featherstone's algorithms in the link-frame PoE form; design roadmap: multibody dynamics).
//!
//! A [`Multibody`] pairs a kinematic tree with one [`SpatialInertia`] per link and a gravity
//! vector. It computes inverse dynamics (RNEA) and its analytic derivatives, the mass matrix (CRBA), forward dynamics
//! (ABA), bias and gravity torques, and the centroidal momentum `h_G = A_G(q) q̇` with the
//! composite rigid-body inertia about the centre of mass. A [`FloatingBase`] adds a
//! six-degree-of-freedom rigid body carrying every root of the same tree.
//! [`GeneralizedAlpha`] integrates either model under time-dependent feedback loads.
//!
//! ```
//! use liebe::dynamics::multibody::{Multibody, SpatialInertia};
//! use liebe::kinematics::{Screw, Tree, TreeError};
//! use liebe::{Se3, Vec3, assert_close};
//!
//! // A pendulum: one revolute joint about z, a 2 kg point mass 0.5 m along x.
//! let mut tree = Tree::new();
//! let axis = Screw::revolute(Vec3::new(0.0, 0.0, 1.0), Vec3::zeros());
//! let _pivot = tree.add(None, axis, Se3::IDENTITY)?;
//! let bob = SpatialInertia::<f64>::point(2.0, Vec3::new(0.5, 0.0, 0.0));
//! let pendulum = Multibody::new(&tree, &[bob], Vec3::new(0.0, -9.81, 0.0));
//!
//! // Holding it horizontal takes m g l = 9.81 N·m.
//! let tau = pendulum.gravity_torques(&[0.0]);
//! // Gravity projection and one moment arm at the scale of the weight.
//! assert_close!(tau[0], 2.0 * 9.81 * 0.5, 8.0 * f64::EPSILON * 9.81);
//! // M = m l² = 0.5 kg·m².
//! assert_close!(pendulum.mass_matrix(&[0.3])[0], 0.5, 8.0 * f64::EPSILON);
//! # Ok::<(), TreeError>(())
//! ```
//!
//! A [`Twist`](crate::frames::Twist) stores `[v; ω]` and a [`Wrench`](crate::frames::Wrench)
//! stores `[f; τ]`. Link quantities use [`Link`], with the joint index identifying the link.
//! Centroidal quantities use [`CenterOfMass`], with world-aligned axes.
//!
//! ```compile_fail
//! use liebe::dynamics::multibody::{CenterOfMass, Link, bracket_dual};
//! use liebe::frames::{Twist, Wrench};
//!
//! let velocity = Twist::<Link>::ZERO;
//! let momentum = Wrench::<CenterOfMass>::ZERO;
//! let bias = bracket_dual(&velocity, &momentum);
//! ```

mod generalized_alpha;
mod inertia;
mod model;

pub use generalized_alpha::{AlphaError, AlphaReport, GeneralizedAlpha, MultibodyState};
pub use inertia::SpatialInertia;
pub use model::{
    Base, Centroidal, FloatingBase, InverseDynamicsDerivatives, Multibody, Workspace, World,
    bracket, bracket_dual,
};

use crate::frames::Frame;

/// A link's own coordinates, with the link selected by joint index at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Link {}

impl Frame for Link {
    const NAME: &'static str = "Link";
}

/// World-aligned axes with origin at the system's centre of mass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CenterOfMass {}

impl Frame for CenterOfMass {
    const NAME: &'static str = "CenterOfMass";
}
