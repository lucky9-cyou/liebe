//! Structure-of-arrays batches and their kernels.
//!
//! A batch stores each coordinate in its own column, so a kernel loads the same
//! coordinate of [`Lanes::WIDTH`] elements into one register and evaluates the
//! scalar formula on whole registers. Kernels are written once, generic over
//! [`Lanes`]: full chunks run on [`BatchScalar::Wide`], the tail on the scalar
//! itself. With the `simd` feature `Wide` is `Simd<f32, 8>` / `Simd<f64, 4>`;
//! without it `Wide` is the scalar, so the API and the results are the same.
//!
//! Results agree bit for bit with the scalar types ([`So3`], [`Motor`]) for the
//! element-wise kernels; transforming by a single rotation or motor goes through
//! its matrix instead and agrees to a few ulp.
//!
//! - [`Vec3Batch`]: points or tangent vectors, columns `x, y, z`.
//! - [`So3Batch`]: rotations, columns `w, x, y, z` of unit quaternions.
//! - [`MotorBatch`]: motors, columns `s, e23, e31, e12, e0123, e01, e02, e03`.
//!
//! Interleaved (array-of-structs) data enters and leaves through `from_aos` /
//! `to_aos`, which take plain `&[S]` slices with no alignment requirement.
//!
//! [`So3`]: crate::So3
//! [`Motor`]: crate::Motor

mod algebra;
mod lanes;
mod motor;
mod so3;

use alloc::vec::Vec;

pub use lanes::{BatchScalar, Lanes};
pub use motor::MotorBatch;
pub use so3::So3Batch;

use crate::linalg::Vec3;

/// `K` equal-length columns.
#[derive(Clone, Debug, PartialEq)]
struct Columns<S, const K: usize>([Vec<S>; K]);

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

    fn len(&self) -> usize {
        self.0[0].len()
    }

    fn row(&self, i: usize) -> [S; K] {
        self.0.each_ref().map(|column| column[i])
    }

    fn push(&mut self, row: [S; K]) {
        for (column, x) in self.0.iter_mut().zip(row) {
            column.push(x);
        }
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
    /// The new state of one register's worth of elements.
    fn eval<V: Lanes<Scalar = S>>(&self, state: [V; K], input: [V; I]) -> [V; K];
}

/// Runs `kernel` over every element: wide registers first, then the scalar tail.
#[inline(always)]
fn run<S: BatchScalar, const K: usize, const I: usize>(
    kernel: &impl Kernel<S, K, I>,
    mut state: [&mut [S]; K],
    input: [&[S]; I],
) {
    let n = state[0].len();
    debug_assert!(state.iter().all(|c| c.len() == n) && input.iter().all(|c| c.len() == n));
    let wide = n - n % S::Wide::WIDTH;
    for start in (0..wide).step_by(S::Wide::WIDTH) {
        step::<S, S::Wide, K, I>(kernel, &mut state, &input, start);
    }
    for start in wide..n {
        step::<S, S, K, I>(kernel, &mut state, &input, start);
    }
}

/// Loads `V::WIDTH` elements at `start`, applies `kernel`, stores the state back.
#[inline(always)]
fn step<S: BatchScalar, V: Lanes<Scalar = S>, const K: usize, const I: usize>(
    kernel: &impl Kernel<S, K, I>,
    state: &mut [&mut [S]; K],
    input: &[&[S]; I],
    start: usize,
) {
    let loaded = state.each_ref().map(|c| V::load(&c[start..]));
    let new = kernel.eval(loaded, input.map(|c| V::load(&c[start..])));
    for (column, lanes) in state.iter_mut().zip(new) {
        lanes.store(&mut column[start..]);
    }
}

/// Points or tangent vectors, stored as columns `x, y, z`.
#[derive(Clone, Debug, PartialEq)]
pub struct Vec3Batch<S>(Columns<S, 3>);

impl<S: BatchScalar> Vec3Batch<S> {
    /// From interleaved `[x₀, y₀, z₀, x₁, …]`; panics unless the length is a multiple of 3.
    pub fn from_aos(aos: &[S]) -> Self {
        Self(Columns::from_aos(aos))
    }

    /// Interleaved `[x₀, y₀, z₀, x₁, …]`.
    pub fn to_aos(&self) -> Vec<S> {
        self.0.to_aos()
    }

    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` if there are no vectors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `i`-th vector.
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
        let mut columns = Columns([Vec::new(), Vec::new(), Vec::new()]);
        iter.into_iter().for_each(|v| columns.push(v.0));
        Self(columns)
    }
}
