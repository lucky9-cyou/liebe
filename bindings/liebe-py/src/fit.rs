//! Fitting cumulative and split splines to asynchronous sensor batches.

use std::alloc::Layout;

use liebe::spline::Knots;
use liebe::{Matrix, Scalar, Se3, Sim3, So3, Vec3, Vector};
use liebe_solve::fit::{SplineFitter, SplineGroup, SplitSe3Fitter};
use liebe_solve::{LevenbergMarquardt, LmSummary, Loss, SparseLdlt};
use numpy::{Element, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::batch::{InputResult, contiguous, into_array};
use crate::knots::{distinct_times, knots};
use crate::{Real, from_se3, from_sim3, lm, se3, sim3, so3};

type Array<'py, S> = PyReadonlyArrayDyn<'py, S>;
type Input<'py, S> =
    (String, Array<'py, S>, Array<'py, S>, Array<'py, S>, Option<Array<'py, S>>, (String, Real));

#[derive(FromPyObject)]
enum Inputs<'py> {
    F64(Vec<Input<'py, f64>>),
    F32(Vec<Input<'py, f32>>),
}

/// Each call to add observations supplies its own timestamps, whitening and loss.
struct Batch<'a, S> {
    kind: &'a str,
    times: &'a [S],
    measured: &'a [S],
    matrices: &'a [S],
    width: usize,
    dimension: usize,
    gravity: Option<Vec3<S>>,
    loss: Loss<S>,
}

impl<'a, S: Scalar + Element> Batch<'a, S> {
    fn read(input: &'a Input<'_, S>, knots: Knots<S>) -> PyResult<Self> {
        let (kind, times, measured, matrices, gravity, (loss, Real(scale))) = input;
        let [count, width] = *measured.shape() else {
            return Err(PyValueError::new_err("expected an observation matrix"));
        };
        if times.shape() != [count] || count == 0 {
            return Err(PyValueError::new_err("expected one time per observation"));
        }
        let dimension = match *matrices.shape() {
            [d, columns] if d == columns => d,
            [n, d, columns] if n == count && d == columns => d,
            _ => return Err(PyValueError::new_err("invalid observation matrix shape")),
        };
        let times = contiguous(times)?;
        if !times.iter().all(|&t| knots.contains(t)) {
            return Err(PyValueError::new_err("observation time outside the knot domain"));
        }
        let gravity = match gravity {
            Some(g) if g.shape() == [3] && kind == "accelerometer" => {
                let g = contiguous(g)?;
                Some(Vec3::from_fn(|i| g[i]))
            }
            Some(_) => {
                return Err(PyValueError::new_err("expected a gravity vector of shape (3,)"));
            }
            None => None,
        };
        let measured = contiguous(measured)?;
        let matrices = contiguous(matrices)?;
        if !measured.iter().chain(matrices).all(|x| x.is_finite())
            || gravity.is_some_and(|g| !g.0.into_iter().all(S::is_finite))
        {
            return Err(PyValueError::new_err("observations, matrices and gravity must be finite"));
        }
        Ok(Self {
            kind,
            times,
            measured,
            matrices,
            width,
            dimension,
            gravity,
            loss: lm::loss(loss, *scale).map_err(PyValueError::new_err)?,
        })
    }

    /// Pair each row with its time and its square root information or velocity map.
    fn rows<const WIDTH: usize, const D: usize>(
        &self,
    ) -> InputResult<impl Iterator<Item = (S, [S; WIDTH], Matrix<S, D, D>)>> {
        if self.width != WIDTH || self.dimension != D {
            return Err("observation or matrix width does not match the model");
        }
        let measured = self.measured.as_chunks::<WIDTH>().0;
        // A sensor can share one whitening matrix across its entire stream.
        let matrices = self.matrices.chunks_exact(D * D).cycle();
        Ok(self.times.iter().zip(measured).zip(matrices).map(|((&time, &value), matrix)| {
            (time, value, Matrix::from_fn(|i, j| matrix[i * D + j]))
        }))
    }
}

struct Fit<'a, S> {
    knots: Knots<S>,
    batches: Vec<Batch<'a, S>>,
    smoothness: Vec<(S, usize)>,
    solver: LevenbergMarquardt<S, SparseLdlt<S>>,
}

impl<S: Scalar + Element> Fit<'_, S> {
    /// Pose residuals use the body logarithm. Velocity observations are already whitened.
    fn coupled<G: SplineGroup<D, Scalar = S>, const D: usize, const WIDTH: usize>(
        mut self,
        decode: impl Fn([S; WIDTH]) -> InputResult<G>,
        encode: impl Fn(G) -> [S; WIDTH],
    ) -> InputResult<(Vec<S>, LmSummary<S>)> {
        let mut fitter = SplineFitter::<G, D>::new(self.knots);
        for batch in self.batches {
            match batch.kind {
                "pose" => {
                    for (t, pose, w) in batch.rows::<WIDTH, D>()? {
                        fitter.add_pose(t, decode(pose)?, w, batch.loss);
                    }
                }
                "velocity" => {
                    for (t, z, h) in batch.rows::<D, D>()? {
                        fitter.add_velocity(t, h, Vector(z), batch.loss);
                    }
                }
                _ => return Err("expected a pose or body velocity observation"),
            }
        }
        for (weight, samples) in self.smoothness {
            fitter.add_smoothness(weight, samples);
        }
        let (spline, summary) = fitter.solve(&mut self.solver);
        let points = spline.points().iter().copied().flat_map(encode).collect();
        Ok((points, summary))
    }

    /// Split splines measure world position, body angular rate and body specific force.
    fn split(mut self) -> InputResult<(Vec<S>, LmSummary<S>)> {
        let mut fitter = SplitSe3Fitter::<S>::new(self.knots);
        for batch in self.batches {
            match batch.kind {
                "pose" => {
                    for (t, pose, w) in batch.rows::<7, 6>()? {
                        fitter.add_pose(t, se3(pose)?, w, batch.loss);
                    }
                }
                "gyroscope" => {
                    for (t, omega, w) in batch.rows::<3, 3>()? {
                        fitter.add_gyroscope(t, Vector(omega), w, batch.loss);
                    }
                }
                "accelerometer" => {
                    let gravity = batch.gravity.ok_or("accelerometer needs world gravity")?;
                    for (t, force, w) in batch.rows::<3, 3>()? {
                        fitter.add_accelerometer(t, Vector(force), gravity, w, batch.loss);
                    }
                }
                _ => return Err("expected a pose, gyroscope or accelerometer observation"),
            }
        }
        for (weight, samples) in self.smoothness {
            fitter.add_smoothness(weight, samples);
        }
        let (spline, summary) = fitter.solve(&mut self.solver);
        let mut points = Vec::with_capacity(7 * self.knots.point_count());
        for (rotation, position) in spline.attitude().points().iter().zip(spline.positions()) {
            points.extend(rotation.quaternion());
            points.extend(position.0);
        }
        Ok((points, summary))
    }
}

type Output<'py> = (Bound<'py, PyAny>, lm::Summary);

fn run<'py, S: Scalar + Element>(
    py: Python<'py>,
    model: &str,
    start: f64,
    step: f64,
    point_count: usize,
    inputs: &[Input<'py, S>],
    smoothness: Vec<(Real, usize)>,
    options: lm::Options,
) -> PyResult<Output<'py>> {
    let knots = knots::<S>(start, step, point_count)?;
    if inputs.is_empty() {
        return Err(PyValueError::new_err("at least one observation is required"));
    }
    // Beyond 2/ε consecutive integer indices can coincide even before we add the origin.
    // Each variable and each smoothness residual needs at least three scalars.
    let last_exact_index = (S::TWO / S::EPSILON).to_f64() as usize;
    if knots.segment_count() > last_exact_index || Layout::array::<Vec3<S>>(point_count).is_err() {
        return Err(PyValueError::new_err("control point count exceeds array capacity"));
    }
    distinct_times(knots)?;
    let batches = inputs.iter().map(|input| Batch::read(input, knots)).collect::<PyResult<_>>()?;
    let mut priors = Vec::with_capacity(smoothness.len());
    for (Real(weight), samples) in smoothness {
        let count = samples.saturating_mul(knots.segment_count());
        // The quadrature uses half-integer indices q + 1/2.
        if samples == 0
            || samples > last_exact_index / 2
            || Layout::array::<Vec3<S>>(count).is_err()
        {
            return Err(PyValueError::new_err("invalid smoothness sample count"));
        }
        let coefficient = S::lit(weight);
        if weight < 0.0 || !(coefficient * knots.step()).is_finite() {
            return Err(PyValueError::new_err("invalid smoothness weight"));
        }
        priors.push((coefficient, samples));
    }
    let options = lm::options(options).map_err(PyValueError::new_err)?;
    let solver = LevenbergMarquardt::with_solver(options, SparseLdlt::new());
    let fit = Fit { knots, batches, smoothness: priors, solver };
    let (points, report) = py
        .detach(|| match model {
            "so3" => fit.coupled::<So3<S>, 3, 4>(so3, |q| q.quaternion()),
            "se3" => fit.coupled::<Se3<S>, 6, 7>(se3, from_se3),
            "sim3" => fit.coupled::<Sim3<S>, 7, 8>(sim3, from_sim3),
            "split_se3" => fit.split(),
            _ => Err("unknown spline model"),
        })
        .map_err(PyValueError::new_err)?;
    let width = points.len() / point_count;
    let points = into_array(py, points, &[point_count, width], &[])?;
    Ok((points.into_any(), lm::summary(report)))
}

/// Fit one trajectory and return its control points and LM report.
#[pyfunction]
fn solve<'py>(
    py: Python<'py>,
    model: &str,
    start: Real,
    step: Real,
    point_count: usize,
    batches: Inputs<'py>,
    smoothness: Vec<(Real, usize)>,
    options: lm::Options,
) -> PyResult<Output<'py>> {
    let (Real(start), Real(step)) = (start, step);
    match batches {
        Inputs::F64(rows) => run(py, model, start, step, point_count, &rows, smoothness, options),
        Inputs::F32(rows) => run(py, model, start, step, point_count, &rows, smoothness, options),
    }
}

/// Register fitting on the private native submodule.
///
/// # Errors
/// Returns the Python exception if registration fails.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve, module)?)
}
