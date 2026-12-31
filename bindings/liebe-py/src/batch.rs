//! Batched kernels over the trailing dims of C-contiguous NumPy arrays.
//!
//! An array of shape `[..., *tail]` is read as a flat `&[S]` and split into
//! `[S; N]` blocks with `as_chunks`, which keeps the alignment of `S`: external
//! buffers are never reinterpreted as over-aligned liebe structs. Results are
//! written to a fresh array of shape `[..., *out_tail]`.

use numpy::{
    Element, IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Keep validation independent of Python while the GIL is released.
pub type InputResult<T> = Result<T, &'static str>;

/// Avoid Rayon scheduling for small jobs. The first parallel batch has
/// enough rows for two full column chunks (see docs/decisions.md).
pub(super) const PARALLEL_THRESHOLD: usize = 4096;

/// The trailing shape of one element.
pub type Tail = &'static [usize];

/// `[..., 3]`: rotation vectors, points.
pub const VEC3: Tail = &[3];
/// `[..., 4]`: unit quaternions `[w, x, y, z]`.
pub const QUAT: Tail = &[4];
/// `[..., 6]`: 6D rotations `[a₁; a₂]` and `se3` twists `[v; ω]`.
pub const VEC6: Tail = &[6];
/// `[..., 7]`: `sim3` tangents `[v; ω; σ]`.
pub const VEC7: Tail = &[7];
/// `[..., 7]`: rigid motions `[w, x, y, z, tx, ty, tz]`.
pub const SE3: Tail = &[7];
/// `[..., 8]`: similarities `[w, x, y, z, tx, ty, tz, s]`.
pub const SIM3: Tail = &[8];
/// `[..., 3, 3]`: row-major matrices.
pub const MAT3: Tail = &[3, 3];
/// `[..., 4, 4]`: row-major homogeneous matrices.
pub const MAT4: Tail = &[4, 4];
/// `[..., 6, 6]`: row-major adjoints and Jacobians on `[v; ω]`.
pub const MAT6: Tail = &[6, 6];
/// `[..., 4]`: PGA planes `[d, a, b, c]` and points `[x, y, z, w]`.
pub const PGA4: Tail = &[4];
/// `[..., 6]`: PGA lines `[d; m]` and twists `[v; ω]`.
pub const PGA6: Tail = &[6];
/// `[..., 8]`: motors `p1 ++ p2 = [s, e23, e31, e12, e0123, e01, e02, e03]`.
pub const MOTOR: Tail = &[8];

/// A float array of either supported precision.
#[derive(FromPyObject)]
pub enum Floats<'py> {
    /// `float64`.
    F64(PyReadonlyArrayDyn<'py, f64>),
    /// `float32`.
    F32(PyReadonlyArrayDyn<'py, f32>),
}

/// Runs `$body` once per precision, with `$x` (and `$y`) rebound to the typed array.
macro_rules! dispatch {
    ($x:ident => $body:expr) => {
        match $x {
            $crate::batch::Floats::F64($x) => $body.map(::pyo3::Bound::into_any),
            $crate::batch::Floats::F32($x) => $body.map(::pyo3::Bound::into_any),
        }
    };
    ($x:ident, $y:ident => $body:expr) => {
        match ($x, $y) {
            ($crate::batch::Floats::F64($x), $crate::batch::Floats::F64($y)) => {
                $body.map(::pyo3::Bound::into_any)
            }
            ($crate::batch::Floats::F32($x), $crate::batch::Floats::F32($y)) => {
                $body.map(::pyo3::Bound::into_any)
            }
            _ => Err(::pyo3::exceptions::PyTypeError::new_err(
                "both arrays must share one dtype, float32 or float64",
            )),
        }
    };
}
pub(crate) use dispatch;

/// Converts NumPy rows to columns in bounded chunks while the GIL is released.
/// The row index is shared across inputs, even when their element sizes differ.
pub fn columns<'py, S: Element + Send + Sync, const N: usize>(
    inputs: [(&PyReadonlyArrayDyn<'py, S>, Tail); N],
    out_tail: Tail,
    kernel: impl Fn([&[S]; N]) -> InputResult<Vec<S>> + Send + Sync,
) -> PyResult<Bound<'py, PyArrayDyn<S>>> {
    let (first, tail) = inputs[0];
    let batch = batch_shape(first, tail)?;
    let mut slices = [&[][..]; N];
    let mut widths = [0; N];
    for (i, (x, element)) in inputs.into_iter().enumerate() {
        if i > 0 {
            check_batch(first, &batch, x, element)?;
        }
        slices[i] = contiguous(x)?;
        widths[i] = element.iter().product::<usize>();
    }
    let len = batch.iter().product::<usize>();
    let out = first.py().detach(|| {
        if len < PARALLEL_THRESHOLD {
            return kernel(slices);
        }
        // Bound the transpose workspace. Eight f64 motor columns take 128 KiB per chunk.
        const CHUNK: usize = PARALLEL_THRESHOLD / 2;
        let chunks = (0..len)
            .into_par_iter()
            .step_by(CHUNK)
            .map(|start| {
                let end = (start + CHUNK).min(len);
                kernel(core::array::from_fn(|i| &slices[i][start * widths[i]..end * widths[i]]))
            })
            .collect::<InputResult<Vec<_>>>()?;
        Ok(chunks.into_iter().flatten().collect())
    });
    into_array(first.py(), out.map_err(PyValueError::new_err)?, &batch, out_tail)
}

/// Maps `f` over every `[S; N]` element of `x`, which has shape `[..., *tail]`.
pub fn unary<'py, S, const N: usize, const M: usize>(
    x: &PyReadonlyArrayDyn<'py, S>,
    (tail, out_tail): (Tail, Tail),
    f: impl Fn([S; N]) -> InputResult<[S; M]> + Send + Sync,
) -> PyResult<Bound<'py, PyArrayDyn<S>>>
where
    S: Element + Copy + Send + Sync,
{
    let batch = batch_shape(x, tail)?;
    let xs = blocks::<S, N>(x)?;
    let out = x.py().detach(|| tabulate(xs.len(), |i| f(xs[i])));
    into_array(x.py(), out.map_err(PyValueError::new_err)?, &batch, out_tail)
}

/// Maps `f` over paired elements of `x` (`[..., *tails.0]`) and `y` (`[..., *tails.1]`).
pub fn binary<'py, S, const N: usize, const K: usize, const M: usize>(
    x: &PyReadonlyArrayDyn<'py, S>,
    y: &PyReadonlyArrayDyn<'py, S>,
    (x_tail, y_tail, out_tail): (Tail, Tail, Tail),
    f: impl Fn([S; N], [S; K]) -> InputResult<[S; M]> + Send + Sync,
) -> PyResult<Bound<'py, PyArrayDyn<S>>>
where
    S: Element + Copy + Send + Sync,
{
    let batch = batch_shape(x, x_tail)?;
    check_batch(x, &batch, y, y_tail)?;
    let (xs, ys) = (blocks::<S, N>(x)?, blocks::<S, K>(y)?);
    let out = x.py().detach(|| tabulate(xs.len(), |i| f(xs[i], ys[i])));
    into_array(x.py(), out.map_err(PyValueError::new_err)?, &batch, out_tail)
}

/// `[f(0), f(1), …, f(len − 1)]` flattened, in parallel once the batch pays for it.
fn tabulate<S: Send, const M: usize>(
    len: usize,
    f: impl Fn(usize) -> InputResult<[S; M]> + Send + Sync,
) -> InputResult<Vec<S>> {
    map_rows(len, f).map(Vec::into_flattened)
}

/// Evaluate each row in input order, including rows with several output fields.
///
/// # Errors
///
/// Propagates a kernel error if any input row is invalid.
pub(super) fn map_rows<T: Send>(
    len: usize,
    f: impl Fn(usize) -> InputResult<T> + Send + Sync,
) -> InputResult<Vec<T>> {
    if len >= PARALLEL_THRESHOLD {
        (0..len).into_par_iter().map(f).collect()
    } else {
        (0..len).map(f).collect()
    }
}

/// The leading dims of `x` once `tail` is stripped.
fn batch_shape<S: Element>(x: &PyReadonlyArrayDyn<'_, S>, tail: Tail) -> PyResult<Vec<usize>> {
    let shape = x.shape();
    match shape.split_at_checked(shape.len().wrapping_sub(tail.len())) {
        Some((batch, rest)) if rest == tail => Ok(batch.to_vec()),
        _ => Err(PyValueError::new_err(format!(
            "expected an array of shape (..., {}), got {shape:?}",
            tail.iter().map(usize::to_string).collect::<Vec<_>>().join(", "),
        ))),
    }
}

/// The public wrappers broadcast first. Native kernels can then zip rows by index.
fn check_batch<S: Element>(
    x: &PyReadonlyArrayDyn<'_, S>,
    batch: &[usize],
    y: &PyReadonlyArrayDyn<'_, S>,
    y_tail: Tail,
) -> PyResult<()> {
    if batch_shape(y, y_tail)? != batch {
        return Err(PyValueError::new_err(format!(
            "batch shapes differ: {:?} and {:?} (broadcast them first)",
            x.shape(),
            y.shape(),
        )));
    }
    Ok(())
}

/// NumPy accepts both Fortran and C order in `as_slice`, but only C order groups components.
///
/// # Errors
///
/// Raises `TypeError` for non-C-contiguous or unaligned input.
pub(super) fn contiguous<'a, S: Element>(x: &'a PyReadonlyArrayDyn<'_, S>) -> PyResult<&'a [S]> {
    if !x.is_c_contiguous() {
        return Err(PyTypeError::new_err("expected a C-contiguous array"));
    }
    x.as_slice().map_err(|_| PyTypeError::new_err("expected a scalar-aligned array"))
}

/// The elements of a C-contiguous `x`, as `[S; N]` blocks.
///
/// # Errors
///
/// Propagates storage errors from [`contiguous`].
///
/// # Panics
///
/// If `N` is zero or, in debug builds, the element count is not a multiple of `N`.
pub(super) fn blocks<'a, S: Element, const N: usize>(
    x: &'a PyReadonlyArrayDyn<'_, S>,
) -> PyResult<&'a [[S; N]]> {
    let flat = contiguous(x)?;
    let (blocks, rest) = flat.as_chunks::<N>();
    debug_assert!(rest.is_empty(), "the shape check guarantees whole elements");
    Ok(blocks)
}

/// Wraps `data` as an array of shape `[*batch, *tail]`.
///
/// # Errors
///
/// Propagates NumPy errors if the requested shape is invalid.
pub(super) fn into_array<'py, S: Element>(
    py: Python<'py>,
    data: Vec<S>,
    batch: &[usize],
    tail: Tail,
) -> PyResult<Bound<'py, PyArrayDyn<S>>> {
    let shape: Vec<usize> = batch.iter().chain(tail).copied().collect();
    data.into_pyarray(py).reshape(shape)
}
