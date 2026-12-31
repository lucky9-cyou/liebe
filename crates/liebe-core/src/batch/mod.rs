//! Structure-of-arrays batches and their kernels.
//!
//! A batch stores each coordinate in its own column. Every kernel is generic
//! over [`Lanes`]. Most use the scalar loop so LLVM can choose the vector width.
//! With `simd`, [`So3Batch::exp`] and [`So3Batch::log`] process full chunks on
//! [`BatchScalar::Wide`] (256 bits with AVX, 128 bits otherwise) and the remaining
//! elements one by one. Both keep the scalar trigonometric calls for bitwise agreement.
//!
//! Results agree bit for bit with the scalar types ([`So3`], [`Motor`]) for the
//! element-wise kernels; transforming by a single rotation or motor goes through
//! its matrix instead and agrees to a few ulp.
//!
//! - [`Vec3Batch`]: points or tangent vectors, columns `x, y, z`.
//! - [`So3Batch`]: rotations, columns `w, x, y, z` of unit quaternions.
//! - [`MotorBatch`]: motors, columns `s, e23, e31, e12, e0123, e01, e02, e03`.
//!
//! Collect typed elements in order, or pass an interleaved slice to `from_aos`.
//! Use `to_aos` to export interleaved coordinates.
//!
//! ```
//! use liebe_core::batch::Vec3Batch;
//! use liebe_core::{Motor, So3, Vec3};
//!
//! let mut points: Vec3Batch<f64> = [Vec3::unit(0), Vec3::unit(1)].into_iter().collect();
//! let half_turn = So3::from_quaternion([0.0, 0.0, 0.0, 1.0]);
//! points.rotate(half_turn);
//! points.transform(Motor::new(So3::IDENTITY, Vec3::unit(2)));
//! assert_eq!(points.to_aos(), [-1.0, 0.0, 1.0, 0.0, -1.0, 1.0]);
//! ```
//!
//! [`So3`]: crate::So3
//! [`Motor`]: crate::Motor

mod motor;
mod so3;

use alloc::vec::Vec;

pub use motor::MotorBatch;
pub use so3::So3Batch;

pub use crate::lanes::{BatchScalar, Lanes};
use crate::linalg::{Mat3, Vec3, Vector};

/// `K` equal-length columns.
#[derive(Clone, Debug, PartialEq)]
struct Columns<S, const K: usize>([Vec<S>; K]);

impl<S, const K: usize> FromIterator<Vector<S, K>> for Columns<S, K> {
    fn from_iter<T: IntoIterator<Item = Vector<S, K>>>(iter: T) -> Self {
        let rows = iter.into_iter();
        let (capacity, _) = rows.size_hint();
        let mut columns = core::array::from_fn(|_| Vec::with_capacity(capacity));
        for Vector(row) in rows {
            for (column, x) in columns.iter_mut().zip(row) {
                column.push(x);
            }
        }
        Self(columns)
    }
}

impl<S: BatchScalar, const K: usize> Columns<S, K> {
    /// `n` elements, every column filled with `S::ZERO`.
    fn zeros(n: usize) -> Self {
        Self(core::array::from_fn(|_| alloc::vec![S::ZERO; n]))
    }

    /// Splits interleaved `[e₀₀, …, e₀ₖ, e₁₀, …]` into columns.
    fn from_aos(aos: &[S]) -> Self {
        let rows = rows::<S, K>(aos);
        Self(core::array::from_fn(|k| rows.iter().map(|row| row[k]).collect()))
    }

    /// Interleaves the columns back into `[e₀₀, …, e₀ₖ, e₁₀, …]`.
    fn to_aos(&self) -> Vec<S> {
        (0..self.len()).flat_map(|i| self.row(i)).collect()
    }

    const fn len(&self) -> usize {
        self.0[0].len()
    }

    fn row(&self, i: usize) -> [S; K] {
        self.0.each_ref().map(|column| column[i])
    }

    fn slices(&self) -> [&[S]; K] {
        self.0.each_ref().map(Vec::as_slice)
    }

    fn slices_mut(&mut self) -> [&mut [S]; K] {
        self.0.each_mut().map(Vec::as_mut_slice)
    }
}

/// Views interleaved data as rows of `K`; panics unless the length is a multiple of `K`.
fn rows<S, const K: usize>(aos: &[S]) -> &[[S; K]] {
    let (rows, rest) = aos.as_chunks::<K>();
    assert!(rest.is_empty(), "length {} is not a multiple of {K}", aos.len());
    rows
}

/// A lane-generic element-wise kernel: `K` state columns updated from `I` inputs.
trait Kernel<S: BatchScalar, const K: usize, const I: usize> {
    /// Run on explicit [`BatchScalar::Wide`] lanes rather than leaving the scalar loop to
    /// LLVM. Its autovectorizer chooses the width and unrolling for arithmetic kernels,
    /// but struggles with lane-wise selects around transcendental calls in `exp` and `log`.
    const EXPLICIT_LANES: bool = false;

    /// The new state of one register's worth of elements.
    fn eval<V: Lanes<Scalar = S>>(&self, state: [V; K], input: [V; I]) -> [V; K];
}

/// Runs `kernel` over every element: whole wide chunks first, then the scalar tail.
#[inline(always)]
fn run<S: BatchScalar, Kn: Kernel<S, K, I>, const K: usize, const I: usize>(
    kernel: &Kn,
    mut state: [&mut [S]; K],
    input: [&[S]; I],
) {
    let n = state[0].len();
    assert!(
        state.iter().all(|c| c.len() == n) && input.iter().all(|c| c.len() == n),
        "column lengths differ"
    );
    let wide = if Kn::EXPLICIT_LANES { n - n % S::Wide::WIDTH } else { 0 };
    sweep::<S, S::Wide, K, I>(
        kernel,
        state.each_mut().map(|c| &mut c[..wide]),
        input.map(|c| &c[..wide]),
    );
    sweep::<S, S, K, I>(
        kernel,
        state.each_mut().map(|c| &mut c[wide..]),
        input.map(|c| &c[wide..]),
    );
}

/// Applies `kernel` chunk by chunk to columns whose length is a multiple of `V::WIDTH`.
#[inline(always)]
fn sweep<S: BatchScalar, V: Lanes<Scalar = S>, const K: usize, const I: usize>(
    kernel: &impl Kernel<S, K, I>,
    state: [&mut [S]; K],
    input: [&[S]; I],
) {
    let mut state = state.map(|c| V::chunks_mut(c).0);
    let input = input.map(|c| V::chunks(c).0);
    let n = state[0].len();
    // Equal lengths, restated where the optimizer can see them, remove every bounds check.
    state.iter().for_each(|c| assert_eq!(c.len(), n));
    input.iter().for_each(|c| assert_eq!(c.len(), n));
    for j in 0..n {
        let new =
            kernel.eval(state.each_ref().map(|c| V::load(c[j])), input.map(|c| V::load(c[j])));
        for (column, lanes) in state.iter_mut().zip(new) {
            column[j] = lanes.store();
        }
    }
}

/// `v ← A v + t` for one affine map shared by all elements.
struct Affine<S> {
    linear: Mat3<S>,
    translation: Vec3<S>,
}

impl<S: BatchScalar> Kernel<S, 3, 0> for Affine<S> {
    #[inline(always)]
    fn eval<V: Lanes<Scalar = S>>(&self, v: [V; 3], _: [V; 0]) -> [V; 3] {
        let [x, y, z] = v;
        core::array::from_fn(|i| {
            let [a, b, c] = self.linear[i].map(V::splat);
            a.mul_add(x, b.mul_add(y, c.mul_add(z, V::splat(self.translation[i]))))
        })
    }
}

/// Points or tangent vectors, stored as columns `x, y, z`.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct Vec3Batch<S>(Columns<S, 3>);

impl<S: BatchScalar> Vec3Batch<S> {
    /// Vectors from interleaved `[x₀, y₀, z₀, x₁, …]`.
    ///
    /// # Panics
    ///
    /// If `aos.len()` is not a multiple of 3.
    pub fn from_aos(aos: &[S]) -> Self {
        Self(Columns::from_aos(aos))
    }

    /// Interleaved `[x₀, y₀, z₀, x₁, …]`.
    pub fn to_aos(&self) -> Vec<S> {
        self.0.to_aos()
    }

    /// Number of vectors.
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` if there are no vectors.
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `i`-th vector.
    ///
    /// # Panics
    ///
    /// If `i >= self.len()`.
    pub fn get(&self, i: usize) -> Vec3<S> {
        Vec3::from(self.0.row(i))
    }

    /// The columns `[x, y, z]`.
    pub fn columns(&self) -> [&[S]; 3] {
        self.0.slices()
    }
}

impl<S: BatchScalar> FromIterator<Vec3<S>> for Vec3Batch<S> {
    fn from_iter<T: IntoIterator<Item = Vec3<S>>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}
