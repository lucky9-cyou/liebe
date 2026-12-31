//! Cached Lie-group cubic splines and batches of timestamp queries.

use liebe::spline::{self as rs, Knots};
use liebe::{LieGroup, Matrix, Scalar, Se3, So3, Vec3};
use numpy::{Element, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::batch::{Floats, InputResult, blocks, contiguous, into_array, map_rows};
use crate::knots::{distinct_times, knots};
use crate::{Real, from_se3, from_sim3, rigid_components, se3, sim3, so3};

/// Decode controls once, then let Rust cache the relative logarithms.
///
/// # Errors
///
/// Rejects invalid shapes, memory layouts, times and group elements before construction.
fn build<S, P, Path, const N: usize>(
    points: &PyReadonlyArrayDyn<'_, S>,
    start: f64,
    step: f64,
    decode: fn([S; N]) -> InputResult<P>,
    new: fn(Knots<S>, Vec<P>) -> Path,
) -> PyResult<Path>
where
    S: Element + Scalar,
    Path: Send,
{
    let count = match points.shape() {
        &[count, width] if width == N => count,
        shape => {
            return Err(PyValueError::new_err(format!(
                "expected points of shape (n, {N}), got {shape:?}"
            )));
        }
    };
    let rows = blocks(points)?;
    let knots = knots(start, step, count)?;
    distinct_times(knots)?;
    points
        .py()
        .detach(|| -> InputResult<Path> {
            let controls = rows.iter().copied().map(decode).collect::<InputResult<Vec<_>>>()?;
            Ok(new(knots, controls))
        })
        .map_err(PyValueError::new_err)
}

fn split<S: Scalar>(knots: Knots<S>, points: Vec<(So3<S>, Vec3<S>)>) -> rs::SplitSe3Spline<S> {
    let (rotations, positions) = points.into_iter().unzip();
    rs::SplitSe3Spline::new(knots, rotations, positions)
}

fn interval<S: Scalar>(knots: Knots<S>) -> (f64, f64, f64, usize) {
    (knots.start().to_f64(), knots.step().to_f64(), knots.end().to_f64(), knots.point_count())
}

/// The Python wrapper names the arrays and preserves the leading dimensions of `t`.
type Array<'py> = Bound<'py, PyAny>;
type Sample<'py> = (Array<'py>, Array<'py>, Array<'py>);
type Linearization<'py> = (Array<'py>, Array<'py>, Array<'py>);
type Motion<'py> = (Sample<'py>, Array<'py>, Array<'py>, Array<'py>);
type SplitSample<'py> = (Array<'py>, Array<'py>, Array<'py>, Array<'py>, Array<'py>);
type Weights<'py> = (Array<'py>, Array<'py>, Array<'py>);
type SplitLinearization<'py> =
    (SplitSample<'py>, Array<'py>, Array<'py>, Array<'py>, Array<'py>, Weights<'py>);

/// Evaluate once per time, then collect each field into its own contiguous array.
struct Batch<'a, 'py, T> {
    py: Python<'py>,
    shape: &'a [usize],
    rows: Vec<T>,
}

impl<'a, 'py, T: Send + Sync> Batch<'a, 'py, T> {
    fn query<S: Element + Scalar>(
        t: &'a PyReadonlyArrayDyn<'py, S>,
        knots: Knots<S>,
        evaluate: impl Fn(S) -> T + Send + Sync,
    ) -> PyResult<Self> {
        let times = contiguous(t)?;
        let rows = t.py().detach(|| {
            map_rows(times.len(), |i| {
                let time = times[i];
                if !knots.contains(time) {
                    return Err("time must be finite and inside the spline interval [start, end]");
                }
                Ok(evaluate(time))
            })
        });
        Ok(Self { py: t.py(), shape: t.shape(), rows: rows.map_err(PyValueError::new_err)? })
    }

    fn vectors<S: Element + Scalar, const N: usize>(
        &self,
        field: impl Fn(&T) -> [S; N] + Send,
    ) -> PyResult<Array<'py>> {
        let rows = &self.rows;
        let entries = self.py.detach(|| rows.iter().flat_map(field).collect());
        into_array(self.py, entries, self.shape, &[N]).map(Bound::into_any)
    }

    fn first(&self, field: impl Fn(&T) -> usize) -> PyResult<Array<'py>> {
        let indices = self.rows.iter().map(field).collect();
        into_array(self.py, indices, self.shape, &[]).map(Bound::into_any)
    }

    fn jacobians<S: Element + Scalar, const D: usize>(
        &self,
        field: impl Fn(&T) -> &[Matrix<S, D, D>; 4] + Sync,
    ) -> PyResult<Array<'py>> {
        let rows = &self.rows;
        let entries = self.py.detach(|| {
            let mut blocks = Vec::with_capacity(rows.len() * 4 * D * D);
            for row in rows {
                for matrix in field(row) {
                    blocks.extend_from_slice(matrix.0.as_flattened());
                }
            }
            blocks
        });
        into_array(self.py, entries, self.shape, &[4, D, D]).map(Bound::into_any)
    }

    fn sample<G: LieGroup<D>, const D: usize, const N: usize>(
        &self,
        sample: impl Fn(&T) -> &rs::Sample<G, D> + Sync,
        encode: fn(G) -> [G::Scalar; N],
    ) -> PyResult<Sample<'py>>
    where
        G::Scalar: Element,
    {
        Ok((
            self.vectors(|row| encode(sample(row).pose()))?,
            self.vectors(|row| sample(row).velocity().0)?,
            self.vectors(|row| sample(row).acceleration().0)?,
        ))
    }

    fn split_sample<S: Element + Scalar>(
        &self,
        sample: impl Fn(&T) -> &rs::SplitSample<S> + Sync,
    ) -> PyResult<SplitSample<'py>> {
        Ok((
            self.vectors(|row| from_se3(sample(row).pose()))?,
            self.vectors(|row| sample(row).angular_velocity().0)?,
            self.vectors(|row| sample(row).angular_acceleration().0)?,
            self.vectors(|row| sample(row).linear_velocity().0)?,
            self.vectors(|row| sample(row).linear_acceleration().0)?,
        ))
    }
}

fn linearization<'py, G: LieGroup<D> + Send + Sync, const D: usize, const N: usize>(
    rows: Batch<'_, 'py, rs::Linearization<G, D>>,
    encode: fn(G) -> [G::Scalar; N],
) -> PyResult<Linearization<'py>>
where
    G::Scalar: Element,
{
    Ok((
        rows.vectors(|row| encode(row.pose()))?,
        rows.first(rs::Linearization::first)?,
        rows.jacobians(rs::Linearization::pose_jacobians)?,
    ))
}

fn motion<'py, G: LieGroup<D> + Send + Sync, const D: usize, const N: usize>(
    rows: Batch<'_, 'py, rs::MotionLinearization<G, D>>,
    encode: fn(G) -> [G::Scalar; N],
) -> PyResult<Motion<'py>>
where
    G::Scalar: Element,
{
    Ok((
        rows.sample(rs::MotionLinearization::sample, encode)?,
        rows.first(rs::MotionLinearization::first)?,
        rows.jacobians(rs::MotionLinearization::velocity_jacobians)?,
        rows.jacobians(rs::MotionLinearization::acceleration_jacobians)?,
    ))
}

fn split_linearization<'py, S: Element + Scalar>(
    rows: Batch<'_, 'py, rs::SplitLinearization<S>>,
) -> PyResult<SplitLinearization<'py>> {
    Ok((
        rows.split_sample(rs::SplitLinearization::sample)?,
        rows.first(rs::SplitLinearization::first)?,
        rows.jacobians(rs::SplitLinearization::rotation_jacobians)?,
        rows.jacobians(|row| row.angular().velocity_jacobians())?,
        rows.jacobians(|row| row.angular().acceleration_jacobians())?,
        (
            rows.vectors(|row| row.weights().position())?,
            rows.vectors(|row| row.weights().velocity())?,
            rows.vectors(|row| row.weights().acceleration())?,
        ),
    ))
}

/// PyO3 classes cannot be generic. Each instance retains the controls' precision.
enum Precision<Single, Double> {
    F32(Single),
    F64(Double),
}

macro_rules! spline {
    ($name:ident, $decode:path, $new:path; $(
        $method:ident -> $output:ident = |$rows:ident| $result:expr;
    )+) => {
        #[pyclass(frozen, module = "liebe._liebe._spline")]
        struct $name(Precision<rs::$name<f32>, rs::$name<f64>>);

        #[pymethods]
        impl $name {
            #[new]
            fn new(points: Floats<'_>, start: Real, step: Real) -> PyResult<Self> {
                let (Real(start), Real(step)) = (start, step);
                Ok(Self(match points {
                    Floats::F32(p) => Precision::F32(build(&p, start, step, $decode, $new)?),
                    Floats::F64(p) => Precision::F64(build(&p, start, step, $decode, $new)?),
                }))
            }

            #[getter]
            fn knots(&self) -> (f64, f64, f64, usize) {
                match &self.0 {
                    Precision::F32(path) => interval(path.knots()),
                    Precision::F64(path) => interval(path.knots()),
                }
            }

            $(
                fn $method<'py>(&self, t: Floats<'py>) -> PyResult<$output<'py>> {
                    match (&self.0, t) {
                        (Precision::F32(path), Floats::F32(t)) => {
                            let $rows = Batch::query(&t, path.knots(), |time| path.$method(time))?;
                            $result
                        }
                        (Precision::F64(path), Floats::F64(t)) => {
                            let $rows = Batch::query(&t, path.knots(), |time| path.$method(time))?;
                            $result
                        }
                        _ => Err(PyTypeError::new_err("times and controls must share one dtype")),
                    }
                }
            )+
        }
    };
}

macro_rules! cubic {
    ($name:ident, $decode:path, $encode:expr) => {
        spline! {
            $name, $decode, rs::CubicSpline::new;
            evaluate -> Array = |rows| rows.vectors(|pose| ($encode)(*pose));
            sample -> Sample = |rows| rows.sample(|row| row, $encode);
            linearize -> Linearization = |rows| linearization(rows, $encode);
            linearize_motion -> Motion = |rows| motion(rows, $encode);
        }
    };
}

cubic!(So3Spline, so3, |q: So3<_>| q.quaternion());
cubic!(Se3Spline, se3, from_se3);
cubic!(Sim3Spline, sim3, from_sim3);
spline! {
    SplitSe3Spline, rigid_components, split;
    evaluate -> Array = |rows| rows.vectors(|pose: &Se3<_>| from_se3(*pose));
    sample -> SplitSample = |rows| rows.split_sample(|row| row);
    linearize -> SplitLinearization = |rows| split_linearization(rows);
}

/// Install the four trajectory classes in the private native module.
///
/// # Errors
///
/// Propagates Python errors while adding a class to the module.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<So3Spline>()?;
    module.add_class::<Se3Spline>()?;
    module.add_class::<Sim3Spline>()?;
    module.add_class::<SplitSe3Spline>()
}
