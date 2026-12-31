//! Python models for space-frame screw kinematics.

use liebe::kinematics::analytic::{self, Fit, SevenSrs, Solutions, SphericalWrist, ThreeParallel};
use liebe::kinematics::{Chain, IkOptions, JointId, Screw, Tree};
use liebe::{Se3, Vec3, Vector};
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{Real, Row, from_se3};

/// Register model types separately from the stateless NumPy kernels.
///
/// # Errors
/// Propagates Python errors raised during registration.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScrew>()?;
    module.add_class::<PyTree>()?;
    module.add_class::<PyThreeParallel>()?;
    module.add_class::<PySphericalWrist>()?;
    module.add_class::<PySevenSrs>()?;
    module.add_function(wrap_pyfunction!(solve_ik, module)?)?;
    module.add_function(wrap_pyfunction!(rotate_onto, module)?)?;
    module.add_function(wrap_pyfunction!(rotate_both_onto, module)?)?;
    module.add_function(wrap_pyfunction!(rotate_to_distance, module)?)?;
    module.add_function(wrap_pyfunction!(rotate_into_plane, module)?)?;
    module.add_function(wrap_pyfunction!(rotate_three_onto, module)?)?;
    module.add_function(wrap_pyfunction!(rotate_pairs_into_planes, module)?)?;
    Ok(())
}

/// Rescale before Rust normalizes the direction so even subnormal axes are valid.
fn direction(Row(axis): Row<3>) -> PyResult<Vec3<f64>> {
    if !axis.iter().all(|x| x.is_finite()) || axis == [0.0; 3] {
        return Err(PyValueError::new_err("axis must be finite and nonzero"));
    }
    let [x, y, z] = axis.map(f64::abs);
    let scale = x.max(y).max(z);
    Ok(Vector(axis.map(|a| a / scale)))
}

/// A one-degree-of-freedom screw in the space frame.
#[pyclass(name = "Screw", module = "liebe._liebe._kinematics", frozen)]
#[must_use]
struct PyScrew(Screw<f64>);

#[pymethods]
impl PyScrew {
    #[staticmethod]
    fn prismatic(axis: Row<3>) -> PyResult<Self> {
        Ok(Self(Screw::prismatic(direction(axis)?)))
    }

    #[staticmethod]
    fn helical(axis: Row<3>, point: Row<3>, pitch: Real) -> PyResult<Self> {
        let screw = Screw::helical(direction(axis)?, point.vector()?, pitch.0);
        if !screw.twist().iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("joint twist must be finite"));
        }
        Ok(Self(screw))
    }

    const fn twist(&self) -> [f64; 6] {
        self.0.twist().0
    }

    fn pitch(&self) -> f64 {
        self.0.pitch()
    }

    fn axis(&self) -> Option<[f64; 6]> {
        self.0.axis().map(|line| line.to_array())
    }

    fn revolute_axis(&self) -> Option<([f64; 3], [f64; 3])> {
        self.0.revolute_axis().map(|(axis, point)| (axis.0, point.0))
    }

    fn motion(&self, q: Real) -> PyResult<[f64; 7]> {
        if !q.0.is_finite() {
            return Err(PyValueError::new_err("q must be finite"));
        }
        Ok(from_se3(self.0.motion(q.0)))
    }
}

/// Tree shared by the Python kinematics and optimization interfaces.
#[pyclass(name = "Tree", module = "liebe._liebe._kinematics")]
#[must_use]
pub(crate) struct PyTree(Tree<f64>);

impl PyTree {
    /// The same model, including its joint limits, used for forward kinematics.
    pub(crate) const fn tree(&self) -> &Tree<f64> {
        &self.0
    }

    /// Recover a fixed-size serial chain for solvers with a const joint count.
    ///
    /// # Errors
    /// Reject trees that have the wrong number of joints or more than one path.
    pub(crate) fn try_to_chain<const N: usize>(&self) -> PyResult<Chain<f64, N>> {
        let tree = self.tree();
        if tree.len() != N {
            return Err(PyValueError::new_err(format!("expected {N} joints")));
        }
        let tip = self.joint(N - 1)?;
        let joints: [JointId; N] = tree
            .path(tip)
            .try_into()
            .map_err(|_| PyValueError::new_err("expected one serial chain"))?;
        Ok(Chain::new(joints.map(|id| tree.screw(id)), tree.home(tip)).with_limits(
            Vector(joints.map(|id| tree.limits(id).0)),
            Vector(joints.map(|id| tree.limits(id).1)),
        ))
    }

    /// Resolve a local index before calling an infallible tree method.
    ///
    /// # Errors
    /// Returns a Python value error for an unknown joint.
    pub(crate) fn joint(&self, index: usize) -> PyResult<JointId> {
        self.tree()
            .joint(index)
            .ok_or_else(|| PyValueError::new_err(format!("unknown joint {index}")))
    }
}

type Jacobian<'py> = Bound<'py, PyArray2<f64>>;
type Link<'py> = ([f64; 7], Vec<usize>, Jacobian<'py>, Jacobian<'py>);

#[pymethods]
impl PyTree {
    #[new]
    const fn new() -> Self {
        Self(Tree::new())
    }

    const fn __len__(&self) -> usize {
        self.tree().len()
    }

    fn copy(&self) -> Self {
        Self(self.tree().clone())
    }

    fn add(&mut self, parent: Option<usize>, screw: &PyScrew, home: Row<7>) -> PyResult<usize> {
        let parent = parent.map(|i| self.joint(i)).transpose()?;
        self.0
            .add(parent, screw.0, home.rigid_motion()?)
            .map(JointId::index)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn set_limits(&mut self, joint: usize, lower: Real, upper: Real) -> PyResult<()> {
        let id = self.joint(joint)?;
        validate_limits(lower.0, upper.0)?;
        self.0.set_limits(id, lower.0, upper.0).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn limits(&self, joint: usize) -> PyResult<(f64, f64)> {
        Ok(self.tree().limits(self.joint(joint)?))
    }

    fn parent(&self, joint: usize) -> PyResult<Option<usize>> {
        Ok(self.tree().parent(self.joint(joint)?).map(JointId::index))
    }

    fn path(&self, joint: usize) -> PyResult<Vec<usize>> {
        Ok(self.tree().path(self.joint(joint)?).into_iter().map(JointId::index).collect())
    }

    fn screw(&self, joint: usize) -> PyResult<PyScrew> {
        Ok(PyScrew(self.tree().screw(self.joint(joint)?)))
    }

    fn home(&self, joint: usize) -> PyResult<[f64; 7]> {
        Ok(from_se3(self.tree().home(self.joint(joint)?)))
    }

    /// `T_i(q)` in row order, reusing a single pose buffer across configurations.
    fn forward<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArray2<'py, f64>,
        link: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let tree = self.tree();
        let (rows, n) = (q.shape()[0], tree.len());
        let link = link.map(|i| self.joint(i)).transpose()?;
        if !q.is_c_contiguous() {
            return Err(PyValueError::new_err("q must be C-contiguous"));
        }
        if q.shape()[1] != n {
            return Err(PyValueError::new_err("expected one coordinate per joint"));
        }
        let q = q.as_slice()?;
        if !q.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("q must be finite"));
        }
        let links = if link.is_some() { 1 } else { n };
        let output = py.detach(|| {
            let mut output = Vec::with_capacity(rows * links * 7);
            if n > 0 {
                let mut poses = vec![Se3::IDENTITY; links];
                for row in q.chunks_exact(n) {
                    if let Some(id) = link {
                        poses[0] = tree.kinematics_with(id, |i, _| row[i.index()]);
                    } else {
                        tree.forward_into(row, &mut poses);
                    }
                    output.extend(poses.iter().copied().flat_map(from_se3));
                }
            }
            output
        });
        output.into_pyarray(py).reshape([rows, links, 7])
    }

    /// `T_i, path(i), J_s, J_b` with the root-to-link Jacobian columns in path order.
    fn kinematics<'py>(
        &self,
        py: Python<'py>,
        link: usize,
        q: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Link<'py>> {
        let state = self.tree().kinematics(self.joint(link)?, coordinates(&q, self.tree().len())?);
        let jacobian = |columns: &[Vector<f64, 6>]| {
            Array2::from_shape_fn((6, columns.len()), |(i, j)| columns[j][i]).into_pyarray(py)
        };
        Ok((
            from_se3(state.pose()),
            state.path().iter().map(|id| id.index()).collect(),
            jacobian(state.space_jacobian()),
            jacobian(state.body_jacobian()),
        ))
    }
}

/// One joint vector matching the model's coordinate count.
///
/// # Errors
/// Reject noncontiguous storage, a length mismatch or nonfinite values.
pub(crate) fn coordinates<'a>(q: &'a PyReadonlyArray1<'_, f64>, len: usize) -> PyResult<&'a [f64]> {
    let q = q.as_slice()?;
    if q.len() != len || !q.iter().all(|x| x.is_finite()) {
        return Err(PyValueError::new_err("expected one finite coordinate per joint"));
    }
    Ok(q)
}

/// Validate a closed joint interval with optional infinite ends.
///
/// # Errors
/// Reject empty intervals and bounds that exclude all finite coordinates.
pub(crate) fn validate_limits(lower: f64, upper: f64) -> PyResult<()> {
    if lower <= upper && lower < f64::INFINITY && upper > f64::NEG_INFINITY {
        Ok(())
    } else {
        Err(PyValueError::new_err("joint limits must contain a finite value"))
    }
}

/// Positional values of the typed Python IkOptions tuple, in Rust field order.
type Settings = (Real, Real, Real, Real, Real, Real, usize);
type Report = (Vec<f64>, bool, usize, f64, f64, f64);

/// Damped least squares at a single pose. The Python seed remains unchanged.
#[pyfunction]
fn solve_ik(
    py: Python<'_>,
    tree: &PyTree,
    target: Row<7>,
    q: PyReadonlyArray1<'_, f64>,
    options: Settings,
) -> PyResult<Report> {
    let target = target.rigid_motion()?;
    let q = coordinates(&q, tree.tree().len())?;
    let (
        Real(translation_damping),
        Real(rotation_damping),
        Real(translation_tolerance),
        Real(rotation_tolerance),
        Real(step_tolerance),
        Real(max_step),
        max_iterations,
    ) = options;
    let tolerances = [translation_tolerance, rotation_tolerance, step_tolerance];
    let damping = [translation_damping, rotation_damping];
    if !tolerances.iter().all(|&t| t.is_finite() && t >= 0.0)
        || !damping.iter().all(|&d| d.is_finite() && d >= 0.0)
        || !(max_step.is_finite() && max_step > 0.0)
    {
        return Err(PyValueError::new_err(
            "IK needs finite nonnegative tolerances and damping, and a positive finite max_step",
        ));
    }
    let options = IkOptions {
        translation_damping,
        rotation_damping,
        translation_tolerance,
        rotation_tolerance,
        step_tolerance,
        max_step,
        max_iterations,
    };
    // The fixed-size Rust solver needs a monomorphization per supported joint count.
    macro_rules! dispatch {
        ($($n:literal),+) => {
            match q.len() {
                $($n => solve_fixed::<$n>(py, tree, target, q, &options),)+
                _ => Err(PyValueError::new_err("solve_ik supports 1 to 40 joints")),
            }
        };
    }
    dispatch!(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40
    )
}

fn solve_fixed<const N: usize>(
    py: Python<'_>,
    tree: &PyTree,
    target: Se3<f64>,
    q: &[f64],
    options: &IkOptions<f64>,
) -> PyResult<Report> {
    let chain = tree.try_to_chain::<N>()?;
    let mut q = Vector::from_fn(|i| q[i]);
    let report = py.detach(|| chain.solve_ik(&target, &mut q, options));
    Ok((
        q.to_vec(),
        report.converged(),
        report.iterations(),
        report.translation_error(),
        report.rotation_error(),
        report.manipulability(),
    ))
}

type Angles<const D: usize> = (Vec<[f64; D]>, bool);

/// Preserve branch order and the exact vs least-squares distinction for every solver.
fn angles<T: Copy, const N: usize, const D: usize>(
    roots: Solutions<T, N>,
    row: impl Fn(T) -> [f64; D],
) -> Angles<D> {
    (roots.iter().map(row).collect(), roots.fit() == Fit::Exact)
}

macro_rules! arm_solver {
    ($name:ident, $solver:ident, $python:literal) => {
        #[pyclass(name = $python, module = "liebe._liebe._kinematics", frozen)]
        #[must_use]
        struct $name($solver<f64>);

        #[pymethods]
        impl $name {
            #[new]
            fn new(chain: &PyTree) -> PyResult<Self> {
                let solver = $solver::new(&chain.try_to_chain::<6>()?)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Ok(Self(solver))
            }

            fn solve(&self, target: Row<7>) -> PyResult<Angles<6>> {
                let target = target.rigid_motion()?;
                Ok(angles(self.0.solve(&target), |q| q.0))
            }
        }
    };
}

arm_solver!(PyThreeParallel, ThreeParallel, "ThreeParallel");
arm_solver!(PySphericalWrist, SphericalWrist, "SphericalWrist");

/// Spherical shoulder, single elbow, spherical wrist, with limits from the original model.
#[pyclass(name = "SevenSrs", module = "liebe._liebe._kinematics", frozen)]
#[must_use]
struct PySevenSrs {
    solver: SevenSrs<f64>,
    limits: (Vector<f64, 7>, Vector<f64, 7>),
}

#[pymethods]
impl PySevenSrs {
    #[new]
    fn new(chain: &PyTree) -> PyResult<Self> {
        let chain = chain.try_to_chain::<7>()?;
        let solver = SevenSrs::new(&chain).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { solver, limits: chain.limits() })
    }

    fn psi(&self, q: Row<7>) -> Option<f64> {
        self.solver.psi(&Vector(q.0))
    }

    fn solve(&self, target: Row<7>, psi: Real, limited: bool) -> PyResult<Angles<7>> {
        let target = target.rigid_motion()?;
        let Real(psi) = psi;
        if !psi.is_finite() {
            return Err(PyValueError::new_err("psi must be finite"));
        }
        let roots = if limited {
            self.solver.solve_with_limits(&target, psi, self.limits)
        } else {
            self.solver.solve(&target, psi)
        };
        Ok(angles(roots, |q| q.0))
    }

    fn feasible_psi(&self, target: Row<7>) -> PyResult<Vec<(f64, f64)>> {
        let target = target.rigid_motion()?;
        let intervals = self.solver.feasible_psi(&target, self.limits);
        Ok(intervals.iter().map(|interval| (interval.lo(), interval.hi())).collect())
    }
}

fn unit(k: Row<3>) -> PyResult<Vec3<f64>> {
    Ok(direction(k)?.normalized())
}

/// SP1 has a single angle even when an entire circle is feasible.
#[pyfunction]
fn rotate_onto(k: Row<3>, p1: Row<3>, p2: Row<3>) -> PyResult<Angles<1>> {
    let (theta, fit) = analytic::rotate_onto(unit(k)?, p1.vector()?, p2.vector()?);
    Ok((vec![[theta]], fit == Fit::Exact))
}

#[pyfunction]
fn rotate_both_onto(k1: Row<3>, p1: Row<3>, k2: Row<3>, p2: Row<3>) -> PyResult<Angles<2>> {
    let (k1, k2) = (unit(k1)?, unit(k2)?);
    // SP2's Rust precondition uses the IK-Geo parallelism test sin² θ ≤ ε.
    if k1.cross(&k2).norm_squared() <= f64::EPSILON {
        return Err(PyValueError::new_err("SP2 requires non-parallel axes"));
    }
    let (p1, p2) = (p1.vector()?, p2.vector()?);
    if p1 == Vec3::zeros() || p2 == Vec3::zeros() {
        return Err(PyValueError::new_err("SP2 requires two nonzero vectors"));
    }
    Ok(angles(analytic::rotate_both_onto(k1, p1, k2, p2), |(a, b)| [a, b]))
}

#[pyfunction]
fn rotate_to_distance(k: Row<3>, p1: Row<3>, p2: Row<3>, d: Real) -> PyResult<Angles<1>> {
    let Real(d) = d;
    if !d.is_finite() || d < 0.0 {
        return Err(PyValueError::new_err("distance must be finite and nonnegative"));
    }
    Ok(angles(analytic::rotate_to_distance(unit(k)?, p1.vector()?, p2.vector()?, d), |theta| {
        [theta]
    }))
}

#[pyfunction]
fn rotate_into_plane(h: Row<3>, k: Row<3>, p: Row<3>, d: Real) -> PyResult<Angles<1>> {
    let Real(d) = d;
    if !d.is_finite() || h.0 == [0.0; 3] {
        return Err(PyValueError::new_err("a plane needs a nonzero normal and finite offset"));
    }
    Ok(angles(analytic::rotate_into_plane(h.vector()?, unit(k)?, p.vector()?, d), |theta| [theta]))
}

#[pyfunction]
fn rotate_three_onto(
    p0: Row<3>,
    k1: Row<3>,
    p1: Row<3>,
    k2: Row<3>,
    p2: Row<3>,
    k3: Row<3>,
    p3: Row<3>,
) -> PyResult<Angles<3>> {
    let roots = analytic::rotate_three_onto(
        p0.vector()?,
        unit(k1)?,
        p1.vector()?,
        unit(k2)?,
        p2.vector()?,
        unit(k3)?,
        p3.vector()?,
    );
    Ok(angles(roots, |row| row))
}

#[pyfunction]
fn rotate_pairs_into_planes(
    h: [Row<3>; 4],
    k: [Row<3>; 4],
    p: [Row<3>; 4],
    d: Row<2>,
) -> PyResult<Angles<2>> {
    let (h, p, d) = (h.map(|row| row.0), p.map(|row| row.0), d.0);
    if !h.iter().chain(&p).flatten().chain(&d).all(|x| x.is_finite()) {
        return Err(PyValueError::new_err("SP6 requires finite vectors and offsets"));
    }
    let [u, v, w, z] = k.map(unit);
    let roots =
        analytic::rotate_pairs_into_planes(h.map(Vector), [u?, v?, w?, z?], p.map(Vector), d);
    Ok(angles(roots, |(a, b)| [a, b]))
}
