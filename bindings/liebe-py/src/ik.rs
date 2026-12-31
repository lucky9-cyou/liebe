//! Optimization-based inverse kinematics on the Python kinematic tree.

use std::sync::Arc;

use liebe::kinematics::JointId;
use liebe::kinematics::proximity::{Capsule, Shape, ShapePair, Sphere};
use liebe::{Line, Plane, Se3, So3, Vec3};
use liebe_solve::ik::{AnalyticSeeds, Anchor, General6R, Goal, IkProblem, IkSolution};
use liebe_solve::{
    AlmOptions, AlmSummary, AlmTermination, AugmentedLagrangian, LevenbergMarquardt, Loss,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::kinematics::{PyTree, coordinates, validate_limits};
use crate::{Real, Row, line, lm, so3};

/// Install the native IK types on the private Python submodule.
///
/// # Errors
/// Propagates Python errors while creating the classes.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAnalyticSeeds>()?;
    module.add_class::<PyGeneral6R>()?;
    module.add_class::<PyShape>()?;
    module.add_class::<PyGoal>()?;
    module.add_class::<PyProblem>()
}

fn direction(xyz: Row<3>) -> PyResult<Vec3<f64>> {
    if xyz.0 == [0.0; 3] {
        return Err(PyValueError::new_err("axis must be nonzero"));
    }
    xyz.vector()
}

/// A sphere or capsule in an anchor's coordinates.
#[pyclass(name = "Shape", module = "liebe._liebe._ik", frozen)]
#[must_use]
struct PyShape(Shape<f64>);

#[pymethods]
impl PyShape {
    #[staticmethod]
    fn sphere(center: Row<3>, radius: Real) -> PyResult<Self> {
        let sphere = Sphere::try_new(center.vector()?, radius.0)
            .ok_or_else(|| PyValueError::new_err("radius must be finite and nonnegative"))?;
        Ok(Self(sphere.into()))
    }

    #[staticmethod]
    fn capsule(a: Row<3>, b: Row<3>, radius: Real) -> PyResult<Self> {
        let capsule = Capsule::try_new(a.vector()?, b.vector()?, radius.0)
            .ok_or_else(|| PyValueError::new_err("radius must be finite and nonnegative"))?;
        Ok(Self(capsule.into()))
    }
}

/// Python link indices become opaque joint IDs only when a goal is attached to a model.
#[derive(Clone, Copy)]
#[must_use]
enum Target {
    Pose(usize, Se3<f64>),
    Position(usize, Vec3<f64>),
    Orientation(usize, So3<f64>),
    Axis(usize, Vec3<f64>, Vec3<f64>, Vec3<f64>),
    LookAt(usize, Vec3<f64>, Vec3<f64>),
    OnLine(usize, Vec3<f64>, Line<f64>),
    OnPlane(usize, Vec3<f64>, Plane<f64>),
    Relative(usize, usize, Se3<f64>),
    Separation(Option<usize>, Option<usize>, ShapePair<f64>, f64),
}

impl Target {
    fn bind(self, problem: &PyProblem) -> PyResult<Goal<f64>> {
        let joint = |i| problem.joint(i);
        let anchor =
            |index: Option<usize>| index.map_or(Ok(Anchor::World), |i| joint(i).map(Anchor::Link));
        Ok(match self {
            Self::Pose(i, pose) => Goal::pose(joint(i)?, pose),
            Self::Position(i, p) => Goal::position(joint(i)?, p),
            Self::Orientation(i, r) => Goal::orientation(joint(i)?, r),
            Self::Axis(i, local, p, axis) => Goal::axis_with(joint(i)?, local, p, axis),
            Self::LookAt(i, axis, target) => Goal::look_at(joint(i)?, axis, target),
            Self::OnLine(i, local, line) => Goal::on_line(joint(i)?, local, line),
            Self::OnPlane(i, local, plane) => Goal::on_plane(joint(i)?, local, plane),
            Self::Relative(a, b, a_from_b) => Goal::relative(joint(a)?, joint(b)?, a_from_b),
            Self::Separation(a, b, pair, margin) => {
                Goal::separation(anchor(a)?, anchor(b)?, pair, margin)
            }
        })
    }
}

/// Validated target geometry, independent of any particular tree.
#[pyclass(name = "Goal", module = "liebe._liebe._ik", frozen)]
#[must_use]
struct PyGoal(Target);

#[pymethods]
impl PyGoal {
    #[staticmethod]
    fn pose(link: usize, pose: Row<7>) -> PyResult<Self> {
        Ok(Self(Target::Pose(link, pose.rigid_motion()?)))
    }

    #[staticmethod]
    fn position(link: usize, position: Row<3>) -> PyResult<Self> {
        Ok(Self(Target::Position(link, position.vector()?)))
    }

    #[staticmethod]
    fn orientation(link: usize, orientation: Row<4>) -> PyResult<Self> {
        Ok(Self(Target::Orientation(link, so3(orientation.0).map_err(PyValueError::new_err)?)))
    }

    #[staticmethod]
    fn axis_with(link: usize, local_axis: Row<3>, point: Row<3>, axis: Row<3>) -> PyResult<Self> {
        Ok(Self(Target::Axis(link, direction(local_axis)?, point.vector()?, direction(axis)?)))
    }

    #[staticmethod]
    fn look_at(link: usize, axis: Row<3>, target: Row<3>) -> PyResult<Self> {
        Ok(Self(Target::LookAt(link, direction(axis)?, target.vector()?)))
    }

    #[staticmethod]
    fn on_line(link: usize, local_point: Row<3>, plucker: Row<6>) -> PyResult<Self> {
        let line = line(plucker.0).map_err(PyValueError::new_err)?;
        if line.direction() == Vec3::zeros() {
            return Err(PyValueError::new_err("line direction must be nonzero"));
        }
        Ok(Self(Target::OnLine(link, local_point.vector()?, line)))
    }

    #[staticmethod]
    fn on_plane(link: usize, local_point: Row<3>, plane: Row<4>) -> PyResult<Self> {
        let target = Plane::from_array(plane.0);
        if !plane.0.into_iter().all(f64::is_finite) || target.parts().0 == Vec3::zeros() {
            return Err(PyValueError::new_err("expected a finite plane with nonzero normal"));
        }
        Ok(Self(Target::OnPlane(link, local_point.vector()?, target)))
    }

    #[staticmethod]
    fn relative(link_a: usize, link_b: usize, a_from_b: Row<7>) -> PyResult<Self> {
        Ok(Self(Target::Relative(link_a, link_b, a_from_b.rigid_motion()?)))
    }

    #[staticmethod]
    fn separation(
        a: Option<usize>,
        b: Option<usize>,
        shape_a: &PyShape,
        shape_b: &PyShape,
        margin: Real,
    ) -> PyResult<Self> {
        if a.is_none() && b.is_none() {
            return Err(PyValueError::new_err("a separation needs at least one link"));
        }
        if !margin.0.is_finite() {
            return Err(PyValueError::new_err("separation margin must be finite"));
        }
        Ok(Self(Target::Separation(a, b, ShapePair::new(shape_a.0, shape_b.0), margin.0)))
    }
}

/// The exact model and limits at construction, independent of later edits to the Python tree.
#[pyclass(name = "IkProblem", module = "liebe._liebe._ik", frozen)]
#[must_use]
struct PyProblem {
    problem: IkProblem<f64>,
    joints: Arc<[JointId]>,
    constrained: bool,
}

impl PyProblem {
    fn joint(&self, index: usize) -> PyResult<JointId> {
        self.joints
            .get(index)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("unknown joint {index}")))
    }

    fn updated(&self, problem: IkProblem<f64>) -> Self {
        Self { problem, joints: Arc::clone(&self.joints), constrained: self.constrained }
    }

    fn check_soft_goals(&self) -> PyResult<()> {
        if self.constrained {
            return Err(PyValueError::new_err("use solve_constrained for hard constraints"));
        }
        Ok(())
    }
}

fn check_weight(weight: f64) -> PyResult<()> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(PyValueError::new_err("weight must be finite and nonnegative"));
    }
    Ok(())
}

#[pymethods]
impl PyProblem {
    #[new]
    fn new(model: &PyTree) -> Self {
        Self {
            problem: IkProblem::from(model.tree()),
            joints: model.tree().joints().collect(),
            constrained: false,
        }
    }

    fn __len__(&self) -> usize {
        self.joints.len()
    }

    fn limit(&self, joint: usize, lower: Real, upper: Real) -> PyResult<Self> {
        let joint = self.joint(joint)?;
        validate_limits(lower.0, upper.0)?;
        Ok(self.updated(self.problem.clone().limit(joint, lower.0, upper.0)))
    }

    fn prior(&self, rest: PyReadonlyArray1<'_, f64>, weight: Real) -> PyResult<Self> {
        let rest = coordinates(&rest, self.joints.len())?;
        check_weight(weight.0)?;
        Ok(self.updated(self.problem.clone().prior(rest, weight.0)))
    }

    fn goal(
        &self,
        goal: &PyGoal,
        translation: Real,
        rotation: Real,
        loss: (&str, Real),
        hard: bool,
    ) -> PyResult<Self> {
        let (Real(translation), Real(rotation)) = (translation, rotation);
        let (kind, Real(scale)) = loss;
        let loss = lm::loss(kind, scale).map_err(PyValueError::new_err)?;
        check_weight(translation)?;
        check_weight(rotation)?;
        let goal = goal.0.bind(self)?.weights(translation, rotation).loss(loss);
        if !hard {
            return Ok(self.updated(self.problem.clone().goal(goal)));
        }
        if loss != Loss::Squared || translation == 0.0 || rotation == 0.0 {
            return Err(PyValueError::new_err(
                "constraints require positive weights and squared loss",
            ));
        }
        let mut problem = self.updated(self.problem.clone().constraint(goal));
        problem.constrained = true;
        Ok(problem)
    }

    fn solve<'py>(
        &self,
        py: Python<'py>,
        q0: PyReadonlyArray1<'py, f64>,
        options: lm::Options,
    ) -> PyResult<Solution<'py, lm::Summary>> {
        self.check_soft_goals()?;
        let q0 = coordinates(&q0, self.joints.len())?;
        let options = lm::options(options).map_err(PyValueError::new_err)?;
        let solution = py.detach(|| self.problem.solve(q0, &options));
        Ok(report(py, solution, lm::summary))
    }

    fn solve_multistart<'py>(
        &self,
        py: Python<'py>,
        starts: PyReadonlyArray2<'py, f64>,
        options: lm::Options,
    ) -> PyResult<Solution<'py, lm::Summary>> {
        self.check_soft_goals()?;
        let (count, n) = (starts.shape()[0], self.joints.len());
        if count == 0 || starts.shape()[1] != n {
            return Err(PyValueError::new_err(format!("expected starts of shape (k, {n}), k > 0")));
        }
        if !starts.is_c_contiguous() {
            return Err(PyTypeError::new_err("expected C-contiguous starts"));
        }
        let starts = starts.as_slice()?;
        if !starts.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("starts must be finite"));
        }
        let options = lm::options(options).map_err(PyValueError::new_err)?;
        let solution = py.detach(|| {
            let rows = (0..count).map(|i| &starts[i * n..(i + 1) * n]);
            self.problem.solve_multistart(rows, &options)
        });
        Ok(report(py, solution, lm::summary))
    }

    fn solve_constrained<'py>(
        &self,
        py: Python<'py>,
        q0: PyReadonlyArray1<'py, f64>,
        options: lm::Options,
        outer: OuterOptions,
    ) -> PyResult<Solution<'py, OuterSummary>> {
        let q0 = coordinates(&q0, self.joints.len())?;
        let inner = LevenbergMarquardt::new(lm::options(options).map_err(PyValueError::new_err)?);
        let options = outer_options(outer)?;
        let mut solver = AugmentedLagrangian { inner, options };
        let solution = py.detach(|| self.problem.solve_constrained(q0, &mut solver));
        Ok(report(py, solution, outer_summary))
    }
}

type OuterOptions = (usize, Real, Real, Real, Real);

fn outer_options(options: OuterOptions) -> PyResult<AlmOptions<f64>> {
    let (
        max_iterations,
        Real(constraint_tolerance),
        Real(initial_penalty),
        Real(reduction_ratio),
        Real(penalty_growth),
    ) = options;
    if max_iterations == 0
        || !constraint_tolerance.is_finite()
        || constraint_tolerance <= 0.0
        || !initial_penalty.is_finite()
        || initial_penalty <= 0.0
        || !(0.0 < reduction_ratio && reduction_ratio < 1.0)
        || !penalty_growth.is_finite()
        || penalty_growth <= 1.0
    {
        return Err(PyValueError::new_err(
            "ALM needs positive iterations, finite positive tolerance and penalty, \
             0 < reduction_ratio < 1 and finite penalty_growth > 1",
        ));
    }
    Ok(AlmOptions {
        max_iterations,
        constraint_tolerance,
        initial_penalty,
        reduction_ratio,
        penalty_growth,
    })
}

type OuterSummary = (f64, f64, f64, usize, lm::Summary, &'static str);

fn outer_summary(summary: AlmSummary<f64>) -> OuterSummary {
    let termination = match summary.termination() {
        AlmTermination::Converged => "converged",
        AlmTermination::MaxIterations => "max_iterations",
        AlmTermination::InnerFailure => "inner_failure",
        AlmTermination::NonFinite => "non_finite",
    };
    (
        summary.initial_cost(),
        summary.final_cost(),
        summary.violation(),
        summary.iterations(),
        lm::summary(summary.inner()),
        termination,
    )
}

type GoalResidual = (Option<f64>, Option<f64>, Option<f64>);
type Solution<'py, Report> = (Bound<'py, PyArray1<f64>>, Report, Vec<GoalResidual>, (f64, f64));

fn report<'py, S: Copy, R>(
    py: Python<'py>,
    solution: IkSolution<f64, S>,
    convert_summary: impl FnOnce(S) -> R,
) -> Solution<'py, R> {
    let summary = convert_summary(*solution.summary());
    let worst = solution.worst_residual();
    let residuals = solution
        .residuals()
        .iter()
        .map(|r| (r.translation(), r.rotation(), r.distance()))
        .collect();
    (solution.into_q().into_pyarray(py), summary, residuals, worst)
}

/// Closed-form starts moved by whole turns into the chain's joint ranges when possible.
#[pyclass(name = "AnalyticSeeds", module = "liebe._liebe._ik", frozen)]
#[must_use]
struct PyAnalyticSeeds(AnalyticSeeds<f64>);

#[pymethods]
impl PyAnalyticSeeds {
    #[new]
    fn new(chain: &PyTree) -> PyResult<Self> {
        AnalyticSeeds::new(&chain.try_to_chain()?).map(Self).ok_or_else(|| {
            PyValueError::new_err("expected a six-axis spherical wrist or three-parallel arm")
        })
    }

    fn starts(&self, target: Row<7>) -> PyResult<Vec<[f64; 6]>> {
        let target = target.rigid_motion()?;
        Ok(self.0.starts(&target).collect())
    }
}

/// Verified solutions of a general six-revolute arm as alternative starting points.
#[pyclass(name = "General6R", module = "liebe._liebe._ik", frozen)]
#[must_use]
struct PyGeneral6R(General6R<f64>);

#[pymethods]
impl PyGeneral6R {
    #[new]
    fn new(py: Python<'_>, chain: &PyTree) -> PyResult<Self> {
        let chain = chain.try_to_chain()?;
        py.detach(|| General6R::new(&chain)).map(Self).ok_or_else(|| {
            PyValueError::new_err("expected six revolute joints with isolated solutions")
        })
    }

    const fn paths(&self) -> usize {
        self.0.paths()
    }

    fn solve(&self, py: Python<'_>, target: Row<7>) -> PyResult<Vec<[f64; 6]>> {
        let target = target.rigid_motion()?;
        Ok(py.detach(|| self.0.solve(&target).into_iter().map(|q| q.0).collect()))
    }
}
