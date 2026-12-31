//! Polynomial homotopy continuation: all isolated solutions of a square polynomial system.
//!
//! To solve `F(x) = 0`, deform a start system `G` whose solutions are known into `F` along a
//! homotopy `H(x, t)` and follow every solution path from `t = 0` to `t = 1`:
//!
//! - [`System`] / [`ParametricSystem`]: a system written once over any [`Ring`]; its Jacobian
//!   comes from evaluating it over [`Jet`]s (forward-mode differentiation).
//! - [`LinearProduct`]: start systems of random affine factors matching the target's degrees,
//!   total-degree or multihomogeneous, with all solutions by small linear solves.
//! - [`StraightLine`]: `(1 − t)·γ·G + t·F` with the gamma trick; [`ParameterPath`]:
//!   `F(x; (1 − t)p₀ + t p₁)`, which after one solve of a generic member `F(·; p₀)` tracks only
//!   the generic solution count for every later member.
//! - [`Tracker`]: Runge–Kutta predictor, Newton corrector, adaptive steps, and a Cauchy
//!   endgame for singular endpoints; [`Endpoint`] says how each path ended.
//!
//! [`ik::General6R`](crate::ik::General6R) is built on it: every inverse kinematics solution
//! of a general 6R arm.
//!
//! ```
//! use liebe_solve::homotopy::{Complex, Endpoint, LinearProduct, Ring, StraightLine, System, Tracker};
//!
//! /// x² + y² = 5, xy = 2: the four points (±1, ±2), (±2, ±1).
//! struct Circle;
//!
//! impl System<f64, 2> for Circle {
//!     fn evaluate<T: Ring<f64>>(&self, [x, y]: &[T; 2]) -> [T; 2] {
//!         [x.squared() + y.squared() - T::real(5.0), *x * *y - T::real(2.0)]
//!     }
//! }
//!
//! let start = LinearProduct::total_degree([2, 2], 7);
//! let homotopy = StraightLine::new(&start, &Circle);
//! let roots: Vec<_> = Tracker::default()
//!     .track_all(&homotopy, &start.solutions())
//!     .into_iter()
//!     .filter_map(|end| match end {
//!         Endpoint::Regular(x) => Some(x),
//!         _ => None,
//!     })
//!     .collect();
//! assert_eq!(roots.len(), 4);
//! assert!(roots.iter().all(|[x, y]| (*x * *y - Complex::real(2.0)).abs() < 1e-12));
//! ```

mod complex;
mod dense;
mod ring;
mod start;
mod system;
mod track;

pub use complex::Complex;
pub(crate) use dense::solve as solve_linear;
pub use ring::{Jet, Ring};
pub use start::LinearProduct;
#[cfg(test)]
pub(crate) use start::Rng;
pub use system::{
    Evaluation, Homotopy, Instance, ParameterPath, ParametricSystem, StraightLine, System,
};
pub use track::{Endpoint, Tracker, TrackerOptions};
#[cfg(test)]
pub(crate) use {complex::max_abs as complex_max_abs, system::linearize};
