//! Batched motors acting on Euclidean points.

use alloc::vec::Vec;

use super::so3::Transform;
use super::{BatchScalar, Columns, Kernel, Lanes, Vec3Batch, run};
use crate::linalg::Mat3;
use crate::pga::{Motor, Point};
use crate::{Vec3, Vector};

/// Motors, stored as columns `s, e23, e31, e12, e0123, e01, e02, e03` (`p1` then `p2`).
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct MotorBatch<S>(Columns<S, 8>);

impl<S: BatchScalar> MotorBatch<S> {
    /// Motors from interleaved `[s₀, e23₀, …, e03₀, s₁, …]` without normalization.
    ///
    /// # Panics
    ///
    /// If `aos.len()` is not a multiple of 8.
    pub fn from_aos(aos: &[S]) -> Self {
        Self(Columns::from_aos(aos))
    }

    /// Interleaved motors `[s₀, e23₀, …, e03₀, s₁, …]`.
    pub fn to_aos(&self) -> Vec<S> {
        self.0.to_aos()
    }

    /// Number of motors.
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` if there are no motors.
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `i`-th motor.
    ///
    /// # Panics
    ///
    /// If `i >= self.len()`.
    pub fn get(&self, i: usize) -> Motor<S> {
        Motor::from_array(self.0.row(i))
    }
}

impl<S: BatchScalar> FromIterator<Motor<S>> for MotorBatch<S> {
    fn from_iter<T: IntoIterator<Item = Motor<S>>>(iter: T) -> Self {
        let mut columns = Columns(core::array::from_fn(|_| Vec::new()));
        iter.into_iter().for_each(|m| columns.push(m.to_array()));
        Self(columns)
    }
}

impl<S: BatchScalar> Vec3Batch<S> {
    /// `pᵢ ← R pᵢ + t` for one unit motor, through its matrix (a few ulp from `m * pᵢ`).
    pub fn transform(&mut self, m: &Motor<S>) {
        let image = |p: Point<S>| (*m * p).parts().0;
        let [e0, e1, e2] = [0, 1, 2].map(|i| {
            let mut axis = [S::ZERO; 3];
            axis[i] = S::ONE;
            image(Point::ideal(axis[0], axis[1], axis[2]))
        });
        let t = image(Point::new(S::ZERO, S::ZERO, S::ZERO));
        run(&Transform(Mat3::from_columns(&e0, &e1, &e2), t.0), self.0.slices_mut(), []);
    }

    /// `pᵢ ← Mᵢ pᵢ M̃ᵢ` for unit motors, bit for bit the vector part of `mᵢ * Point::new(pᵢ)`.
    ///
    /// # Panics
    ///
    /// If the number of motors differs from the number of points.
    pub fn transform_each(&mut self, m: &MotorBatch<S>) {
        assert_eq!(self.len(), m.len(), "batch lengths differ");
        run(&TransformEach, self.0.slices_mut(), m.0.slices());
    }
}

/// `x ← R x + t` with `R x = n² x + 2 h(x × b)`, `t = −2 (h(m) + c b)`, `h(v) = s v + v × b`.
struct TransformEach;

impl<S: BatchScalar> Kernel<S, 3, 8> for TransformEach {
    const EXPLICIT_LANES: bool = true;

    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, x: [V; 3], motor: [V; 8]) -> [V; 3] {
        let [s, b1, b2, b3, c, m1, m2, m3] = motor;
        let (b, m, x) = (Vector([b1, b2, b3]), Vector([m1, m2, m3]), Vector(x));
        let h = |v: Vec3<V>| v * s + v.cross(&b);
        let n2 = s.squared() + b.dot(&b);
        let t = (h(m) + b * c) * V::splat(-S::TWO);
        (x * n2 + h(x.cross(&b)) * V::splat(S::TWO) + t).0
    }
}
