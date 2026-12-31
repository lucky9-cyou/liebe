//! Python bindings for 3D geometry, trajectories and robot kinematics.
//!
//! The public Python modules `liebe.so3`, `liebe.se3`, `liebe.sim3`, `liebe.rot` and
//! `liebe.pga` broadcast batch dimensions, promote dtypes and copy to C order as needed.
//! `liebe.frames.FrameTree` stores relative rigid motions in double precision.
//! `liebe.spline` evaluates trajectories and differentiates them with respect to their controls.
//! `liebe.kinematics` exposes space-frame screw models, Jacobians and inverse kinematics.
//! `liebe.fit` fits trajectories to poses, velocities and inertial measurements.
//! `liebe.ik` solves weighted and constrained tasks on a `liebe.kinematics` model.
//! The [Python guide](https://github.com/lucky9-cyou/liebe/blob/main/bindings/liebe-py/README.md)
//! also covers automatic differentiation with `liebe.torch`.
//!
//! # Features
//!
//! | Build setting | Effect |
//! | --- | --- |
//! | `liebe-core/std` | Always on. Enables the Rust batch kernels. |
//! | `liebe/std` | Always on. Enables continuous-time splines and robot kinematics. |
//! | `liebe-solve` | The wheel uses sparse LDLᵀ for fitting, dense IK and serial multistart. |
//! | `pyo3/abi3-py310` | One extension for CPython 3.10 and later. |
//! | `pyo3/extension-module` | Enabled by maturin when building wheels. |
//!
//! # Native layout
//!
//! Kernels take C-contiguous `float32` or `float64` arrays with matching batch shapes.
//! For example, the exponential maps two rows of three coordinates to two quaternions.
//!
//! ```
//! use liebe_core::batch::{So3Batch, Vec3Batch};
//! let omega = Vec3Batch::from_aos(&[0.0_f64, 0.0, 0.0, 0.0, 0.0, 1.0]);
//! let rotations = So3Batch::exp(&omega);
//! assert_eq!(rotations.len(), 2);
//! assert_eq!(rotations.quaternion(0), [1.0, 0.0, 0.0, 0.0]);
//! assert!((rotations.log().get(1)[2] - 1.0).abs() < 1e-15);
//! ```
//!
//! ## Trailing dimensions
//!
//! - `SO(3)` uses unit quaternions `[w, x, y, z]`. Native kernels normalize them on input.
//! - `SE(3)` uses `[w, x, y, z, tx, ty, tz]` and acts as `p ↦ Rp + t`.
//! - `Sim(3)` adds a positive scale at the end and acts as `p ↦ sRp + t`.
//! - Tangents have order `ω`, `[v; ω]` and `[v; ω; σ]`, respectively.
//! - Matrices are row-major. `Rot6D` stacks the first two **columns** of the rotation.
//! - PGA uses `[d, a, b, c]` for a plane, `[x, y, z, w]` for a point and direction
//!   followed by moment for a line. A motor stores `[s, e23, e31, e12, e0123, e01, e02, e03]`.
//!   Use `pga.normalize` to normalize raw coefficients explicitly.
#![cfg_attr(docsrs, feature(doc_cfg))]

mod batch;
mod fit;
mod frames;
mod ik;
mod kinematics;
mod knots;
mod lm;
mod spline;

use batch::{
    Floats, InputResult, MAT3, MAT4, MAT6, MOTOR, PGA4, PGA6, QUAT, SE3, SIM3, VEC3, VEC6, VEC7,
    binary, columns, dispatch, unary,
};
use liebe_core::batch::{BatchScalar, MotorBatch, So3Batch, Vec3Batch};
use liebe_core::pga::{Bivector, Line, Motor, Plane, Point, Reflect};
use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{LieGroup, LieJacobian, Mat3, Matrix, Scalar, Se3, Sim3, So3, Vec3, Vector};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::Borrowed;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};

/// Generates a `#[pyfunction]` per kernel from a scalar formula or a columnar kernel.
macro_rules! kernels {
    ($(
        $(#[$doc:meta])*
        fn $name:ident($($arg:ident),+): ($($tail:expr),+) => $($mode:ident)? |$($el:pat_param),+| $body:expr;
    )*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            fn $name<'py>($($arg: Floats<'py>),+) -> PyResult<Bound<'py, PyAny>> {
                kernels!(@call ($($arg),+) ($($tail),+) $($mode)? |$($el),+| $body)
            }
        )*

        /// Registers every kernel on the module.
        fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
            $(module.add_function(wrap_pyfunction!($name, module)?)?;)*
            Ok(())
        }
    };
    (@call ($x:ident) ($tail:expr, $out:expr) batch |$a:pat_param| $body:expr) => {
        dispatch!($x => columns([(&$x, $tail)], $out, |[$a]| Ok($body)))
    };
    (@call ($x:ident, $y:ident) ($xt:expr, $yt:expr, $out:expr) batch |$a:pat_param, $b:pat_param| $body:expr) => {
        dispatch!($x, $y => columns([(&$x, $xt), (&$y, $yt)], $out, |[$a, $b]| Ok($body)))
    };
    (@call ($x:ident) ($tail:expr, $out:expr) |$a:pat_param| $body:expr) => {
        dispatch!($x => unary(&$x, ($tail, $out), |$a| Ok($body)))
    };
    (@call ($x:ident, $y:ident) ($xt:expr, $yt:expr, $out:expr) |$a:pat_param, $b:pat_param| $body:expr) => {
        dispatch!($x, $y => binary(&$x, &$y, ($xt, $yt, $out), |$a, $b| Ok($body)))
    };
}

kernels! {
    /// `[..., 3]` rotation vectors `ω` → `[..., 4]` quaternions `exp(ω)`.
    fn so3_exp(omega): (VEC3, QUAT) => batch |w| So3Batch::exp(&Vec3Batch::from_aos(w)).to_aos();
    /// `[..., 4]` quaternions → `[..., 3]` rotation vectors, angle in `[0, π]`.
    fn so3_log(q): (QUAT, VEC3) => batch |q| so3_batch(q)?.log().to_aos();
    /// `q / ‖q‖` for each finite nonzero `[..., 4]` quaternion.
    fn so3_normalize(q): (QUAT, QUAT) => |q| so3(q)?.quaternion();
    /// Hamilton product `a · b` of `[..., 4]` quaternions.
    fn so3_compose(a, b): (QUAT, QUAT, QUAT) => batch |a, b| {
        let mut rotations = so3_batch(a)?;
        rotations *= &so3_batch(b)?;
        rotations.to_aos()
    };
    /// Inverse (conjugate) of `[..., 4]` quaternions.
    fn so3_inverse(q): (QUAT, QUAT) => batch |q| so3_batch(q)?.inverse().to_aos();
    /// Rotates `[..., 3]` vectors by `[..., 4]` quaternions.
    fn so3_act(q, v): (QUAT, VEC3, VEC3) => batch |q, v| {
        let mut vectors = Vec3Batch::from_aos(v);
        vectors.rotate_each(&so3_batch(q)?);
        vectors.to_aos()
    };
    /// `[..., 3, 3]` rotation matrices → `[..., 4]` quaternions (Shepperd).
    fn so3_from_matrix(r): (MAT3, QUAT) => |r| So3::from_matrix(&mat3(r)).quaternion();
    /// `[..., 4]` quaternions → `[..., 3, 3]` rotation matrices.
    fn so3_to_matrix(q): (QUAT, MAT3) => |q| flat(so3(q)?.to_matrix());
    /// Left Jacobian `J_l(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_left_jacobian(omega): (VEC3, MAT3) => |w| flat(So3::left_jacobian(Vector(w)));
    /// Inverse left Jacobian `J_l⁻¹(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_left_jacobian_inv(omega): (VEC3, MAT3) => |w| flat(So3::left_jacobian_inv(Vector(w)));
    /// Right Jacobian `J_r(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_right_jacobian(omega): (VEC3, MAT3) => |w| flat(So3::right_jacobian(Vector(w)));
    /// Inverse right Jacobian `J_r⁻¹(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_right_jacobian_inv(omega): (VEC3, MAT3) => |w| flat(So3::right_jacobian_inv(Vector(w)));

    /// `[..., 6]` twists `[v; ω]` → `[..., 7]` rigid motions.
    fn se3_exp(xi): (VEC6, SE3) => |xi| from_se3(Se3::exp(Vector(xi)));
    /// `[..., 7]` rigid motions → `[..., 6]` twists `[v; ω]`, rotation angle in `[0, π]`.
    fn se3_log(g): (SE3, VEC6) => |g| se3(g)?.log().0;
    /// Composition `a · b` of `[..., 7]` rigid motions.
    fn se3_compose(a, b): (SE3, SE3, SE3) => |a, b| from_se3(se3(a)? * se3(b)?);
    /// Inverse of `[..., 7]` rigid motions.
    fn se3_inverse(g): (SE3, SE3) => |g| from_se3(se3(g)?.inverse());
    /// Applies `[..., 7]` rigid motions to `[..., 3]` points: `p ↦ Rp + t`.
    fn se3_act(g, p): (SE3, VEC3, VEC3) => batch |g, p| {
        let motors = g.as_chunks::<7>().0.iter()
            .map(|&row| se3(row).map(|motion| motion.motor()))
            .collect::<InputResult<MotorBatch<_>>>()?;
        let mut points = Vec3Batch::from_aos(p);
        points.transform_each(&motors);
        points.to_aos()
    };
    /// `[..., 7]` rigid motions → `[..., 4, 4]` homogeneous matrices `[[R, t], [0, 1]]`.
    fn se3_to_matrix(g): (SE3, MAT4) => |g| flat4(se3(g)?.to_matrix());
    /// `[..., 4, 4]` homogeneous matrices → `[..., 7]` rigid motions (the rotation block via Shepperd).
    fn se3_from_matrix(m): (MAT4, SE3) => |m| from_se3(Se3::from_matrix(&mat4(m)));
    /// `[..., 7]` rigid motions → `[..., 8]` unit motors.
    fn se3_to_motor(g): (SE3, MOTOR) => |g| se3(g)?.motor().to_array();
    /// `[..., 8]` motors → `[..., 7]` rigid motions, after the Study projection.
    fn se3_from_motor(m): (MOTOR, SE3) => |m| from_se3(Se3::from_motor(Motor::from_array(m)));
    /// Adjoint `Ad_g = [[R, [t]×R], [0, R]]` on `[v; ω]`, `[..., 7]` → `[..., 6, 6]`.
    fn se3_adjoint(g): (SE3, MAT6) => |g| flat6(se3(g)?.adjoint());
    /// Left Jacobian `J_l(ξ)`, `[..., 6]` → `[..., 6, 6]`.
    fn se3_left_jacobian(xi): (VEC6, MAT6) => |xi| flat6(Se3::left_jacobian(Vector(xi)));
    /// Inverse left Jacobian `J_l⁻¹(ξ)`, `[..., 6]` → `[..., 6, 6]`.
    fn se3_left_jacobian_inv(xi): (VEC6, MAT6) => |xi| flat6(Se3::left_jacobian_inv(Vector(xi)));
    /// Right Jacobian `J_r(ξ)`, `[..., 6]` → `[..., 6, 6]`.
    fn se3_right_jacobian(xi): (VEC6, MAT6) => |xi| flat6(Se3::right_jacobian(Vector(xi)));
    /// Inverse right Jacobian `J_r⁻¹(ξ)`, `[..., 6]` → `[..., 6, 6]`.
    fn se3_right_jacobian_inv(xi): (VEC6, MAT6) => |xi| flat6(Se3::right_jacobian_inv(Vector(xi)));

    /// `[..., 7]` tangents `[v; ω; σ]` → `[..., 8]` similarities.
    fn sim3_exp(zeta): (VEC7, SIM3) => |z| from_sim3(Sim3::exp(Vector(z)));
    /// `[..., 8]` similarities → `[..., 7]` tangents `[v; ω; σ]`.
    fn sim3_log(g): (SIM3, VEC7) => |g| sim3(g)?.log().0;
    /// `(q / ‖q‖, t, s)` for each `[..., 8]` similarity.
    fn sim3_normalize(g): (SIM3, SIM3) => |g| from_sim3(sim3(g)?);
    /// Composition `a · b` of `[..., 8]` similarities.
    fn sim3_compose(a, b): (SIM3, SIM3, SIM3) => |a, b| from_sim3(sim3(a)? * sim3(b)?);
    /// Inverse of `[..., 8]` similarities.
    fn sim3_inverse(g): (SIM3, SIM3) => |g| from_sim3(sim3(g)?.inverse());
    /// Applies `[..., 8]` similarities to `[..., 3]` points: `p ↦ sRp + t`.
    fn sim3_act(g, p): (SIM3, VEC3, VEC3) => |g, p| (sim3(g)? * Vector(p)).0;
    /// `[..., 8]` similarities → `[..., 4, 4]` homogeneous matrices `[[sR, t], [0, 1]]`.
    fn sim3_to_matrix(g): (SIM3, MAT4) => |g| flat4(sim3(g)?.to_matrix());

    /// Gram–Schmidt `[..., 6]` → `[..., 3, 3]` rotation matrices.
    fn rot6d_to_matrix(a): (VEC6, MAT3) => |a| flat(Rot6D::from_vector(Vector(a)).to_matrix());
    /// Backward pass of `rot6d_to_matrix`: `(a, ∂L/∂R)` → `∂L/∂a`.
    fn rot6d_vjp(a, grad): (VEC6, MAT3, VEC6) => |a, g| Rot6D::from_vector(Vector(a)).vjp(&mat3(g)).0;
    /// The first two columns of `[..., 3, 3]` rotation matrices, `[..., 6]`.
    fn rot6d_from_matrix(r): (MAT3, VEC6) => |r| Rot6D::from_matrix(&mat3(r)).input().0;
    /// SVD projection of `[..., 3, 3]` matrices onto `SO(3)`.
    fn rot9d_to_matrix(m): (MAT3, MAT3) => |m| flat(Rot9D::from_matrix(&mat3(m)).to_matrix());
    /// Backward pass of `rot9d_to_matrix`: `(M, ∂L/∂R)` → `∂L/∂M`.
    fn rot9d_vjp(m, grad): (MAT3, MAT3, MAT3) => |m, g| flat(Rot9D::from_matrix(&mat3(m)).vjp(&mat3(g)));

    /// Plücker lines `[u; p × u]` through points `p` along directions `u`.
    fn pga_line(through, direction): (VEC3, VEC3, PGA6) => |p, u| {
        Line::through(Vector(p), Vector(u)).to_array()
    };
    /// Geometric product `a b` of `[..., 8]` motors (apply `b` first).
    fn pga_compose(a, b): (MOTOR, MOTOR, MOTOR) => |a, b| {
        (Motor::from_array(a) * Motor::from_array(b)).to_array()
    };
    /// Reverse `M̃`, the inverse of a unit motor.
    fn pga_reverse(m): (MOTOR, MOTOR) => |m| Motor::from_array(m).reverse().to_array();
    /// Inverse `M⁻¹ = M̃ (M M̃)⁻¹` of an invertible motor.
    fn pga_inverse(m): (MOTOR, MOTOR) => |m| Motor::from_array(m).inverse().to_array();
    /// Study normalization `M (M M̃)^{−1/2}` for motors with a nonzero rotor.
    fn pga_normalize(m): (MOTOR, MOTOR) => |m| Motor::from_array(m).normalized().to_array();
    /// `[..., 6]` twists `[v; ω]` → `[..., 8]` unit motors.
    fn pga_exp(xi): (PGA6, MOTOR) => |xi| Motor::exp(Bivector::from_twist(Vector(xi))).to_array();
    /// `[..., 8]` unit motors → `[..., 6]` twists `[v; ω]`, rotation angle in `[0, π]`.
    fn pga_log(m): (MOTOR, PGA6) => |m| Motor::from_array(m).log().twist().0;
    /// The motor of `p ↦ R(q) p + t` from `[..., 4]` quaternions and `[..., 3]` translations.
    fn pga_motor_new(q, t): (QUAT, VEC3, MOTOR) => |q, t| {
        Motor::new(so3(q)?, Vector(t)).to_array()
    };
    /// Hamilton coefficients `[s, −e23, −e31, −e12]`, preserving motor sign and scale.
    fn pga_quaternion(m): (MOTOR, QUAT) => |m| Motor::from_array(m).quaternion();
    /// The translations `[..., 3]` of unit motors.
    fn pga_translation(m): (MOTOR, VEC3) => |m| Motor::from_array(m).translation().0;
    /// The sandwich `M X M̃` on `[..., 4]` points.
    fn pga_act_point(m, x): (MOTOR, PGA4, PGA4) => |m, x| {
        (Motor::from_array(m) * Point::from_array(x)).to_array()
    };
    /// The sandwich `M P M̃` on `[..., 4]` planes.
    fn pga_act_plane(m, p): (MOTOR, PGA4, PGA4) => |m, p| {
        (Motor::from_array(m) * Plane::from_array(p)).to_array()
    };
    /// The sandwich `M L M̃` on `[..., 6]` lines.
    fn pga_act_line(m, plucker): (MOTOR, PGA6, PGA6) => |m, plucker| {
        (Motor::from_array(m) * line(plucker)?).to_array()
    };
    /// Meet `P ∧ Q` of `[..., 4]` planes: their `[..., 6]` line of intersection.
    fn pga_meet_planes(p, q): (PGA4, PGA4, PGA6) => |p, q| {
        (Plane::from_array(p) ^ Plane::from_array(q)).to_array()
    };
    /// Meet `P ∧ L` of planes and lines: the `[..., 4]` point of intersection.
    fn pga_meet_plane_line(p, plucker): (PGA4, PGA6, PGA4) => |p, plucker| {
        (Plane::from_array(p) ^ line(plucker)?).to_array()
    };
    /// Join `X ∨ Y` of `[..., 4]` points: the `[..., 6]` line from `X` to `Y`.
    fn pga_join_points(x, y): (PGA4, PGA4, PGA6) => |x, y| {
        (Point::from_array(x) & Point::from_array(y)).to_array()
    };
    /// Join `X ∨ L` of points and lines: the `[..., 4]` plane containing both.
    fn pga_join_point_line(x, plucker): (PGA4, PGA6, PGA4) => |x, plucker| {
        (Point::from_array(x) & line(plucker)?).to_array()
    };
    /// Reflection of `[..., 4]` points in planes; the weight comes out as `−w`.
    fn pga_reflect_point(p, x): (PGA4, PGA4, PGA4) => |p, x| {
        Plane::from_array(p).reflect(Point::from_array(x)).to_array()
    };
    /// Reflection of `[..., 4]` planes in planes.
    fn pga_reflect_plane(p, q): (PGA4, PGA4, PGA4) => |p, q| {
        Plane::from_array(p).reflect(Plane::from_array(q)).to_array()
    };
    /// Reflection of `[..., 6]` lines in planes.
    fn pga_reflect_line(p, plucker): (PGA4, PGA6, PGA6) => |p, plucker| {
        Plane::from_array(p).reflect(line(plucker)?).to_array()
    };
}

/// The native half of the `liebe` Python package.
#[pymodule]
fn _liebe(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("_PARALLEL_THRESHOLD", batch::PARALLEL_THRESHOLD)?;
    register(module)?;
    submodule(module, "_fit", fit::register)?;
    submodule(module, "_frames", frames::register)?;
    submodule(module, "_kinematics", kinematics::register)?;
    submodule(module, "_ik", ik::register)?;
    submodule(module, "_spline", spline::register)
}

/// Populate a private module before exposing it to Python.
///
/// # Errors
/// Propagates Python errors while creating or registering the module.
fn submodule(
    module: &Bound<'_, PyModule>,
    name: &str,
    register: fn(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let child = PyModule::new(module.py(), &format!("{}.{name}", module.name()?))?;
    register(&child)?;
    // inspect.getmodule resolves __module__ through sys.modules.
    module.py().import("sys")?.getattr("modules")?.set_item(child.name()?, &child)?;
    module.add_submodule(&child)
}

/// Normalize each row with the same contract as the scalar kernels.
fn so3_batch<S: BatchScalar>(rows: &[S]) -> InputResult<So3Batch<S>> {
    rows.as_chunks::<4>().0.iter().copied().map(so3).collect()
}

/// A finite, nonzero quaternion as a rotation.
#[inline]
fn so3<S: Scalar>(q: [S; 4]) -> InputResult<So3<S>> {
    So3::try_from_quaternion(q).ok_or("quaternion must be finite and nonzero")
}

/// `[w, x, y, z, tx, ty, tz]` as a rigid motion; the quaternion is normalized.
#[inline]
fn se3<S: Scalar>(row: [S; 7]) -> InputResult<Se3<S>> {
    let (rotation, translation) = rigid_components(row)?;
    Ok(Se3::new(rotation, translation))
}

/// Keep a split spline's position in world coordinates without a round trip through a motor.
#[inline]
fn rigid_components<S: Scalar>(
    [w, x, y, z, tx, ty, tz]: [S; 7],
) -> InputResult<(So3<S>, Vector<S, 3>)> {
    let rotation = so3([w, x, y, z])?;
    let t = [tx, ty, tz];
    if !t.into_iter().all(S::is_finite) {
        return Err("translation must be finite");
    }
    Ok((rotation, Vector(t)))
}

/// A rigid motion as `[w, x, y, z, tx, ty, tz]`.
#[inline(always)]
fn from_se3<S: Scalar>(g: Se3<S>) -> [S; 7] {
    let [w, x, y, z] = g.rotation().quaternion();
    let [tx, ty, tz] = g.translation().0;
    [w, x, y, z, tx, ty, tz]
}

/// A real scalar prepared by the Python wrapper. Extracting `f64` directly
/// would also invoke `__float__` on complex NumPy scalars and drop their imaginary parts.
#[must_use]
struct Real(f64);

impl<'py> FromPyObject<'_, 'py> for Real {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if value.is_instance_of::<PyFloat>() || value.is_exact_instance_of::<PyInt>() {
            value.extract().map(Self)
        } else {
            Err(PyTypeError::new_err("expected a real scalar"))
        }
    }
}

/// A single row follows the same dtype and layout requirements as a batch.
/// Reading the typed buffer avoids per-component Python number conversions.
#[must_use]
struct Row<const N: usize>([f64; N]);

impl<'py, const N: usize> FromPyObject<'_, 'py> for Row<N> {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let array: PyReadonlyArray1<'_, f64> = value.extract()?;
        let row = array
            .as_slice()
            .map_err(|_| PyTypeError::new_err("expected a C-contiguous, scalar-aligned array"))?;
        row.try_into()
            .map(Self)
            .map_err(|_| PyValueError::new_err(format!("expected an array of shape ({N},)")))
    }
}

impl Row<3> {
    /// Reject nonfinite coordinates before any rank or reachability test.
    fn vector(self) -> PyResult<Vec3<f64>> {
        if !self.0.into_iter().all(f64::is_finite) {
            return Err(PyValueError::new_err("vector coordinates must be finite"));
        }
        Ok(Vector(self.0))
    }
}

impl Row<7> {
    /// Decode a rigid motion under the same input contract as the batch kernels.
    fn rigid_motion(self) -> PyResult<Se3<f64>> {
        se3(self.0).map_err(PyValueError::new_err)
    }
}

/// A fresh `float64` array in the `liebe.se3` layout.
fn write_se3(py: Python<'_>, pose: Se3<f64>) -> Bound<'_, PyArray1<f64>> {
    PyArray1::from_slice(py, &from_se3(pose))
}

/// `[w, x, y, z, tx, ty, tz, s]` as a similarity.
#[inline(always)]
fn sim3<S: Scalar>([w, x, y, z, tx, ty, tz, s]: [S; 8]) -> InputResult<Sim3<S>> {
    Sim3::try_new(so3([w, x, y, z])?, Vector([tx, ty, tz]), s)
        .ok_or("similarity requires a finite translation and a positive finite scale")
}

/// A similarity as `[w, x, y, z, tx, ty, tz, s]`.
#[inline(always)]
const fn from_sim3<S: Scalar>(g: Sim3<S>) -> [S; 8] {
    let [w, x, y, z] = g.rotation().quaternion();
    let [tx, ty, tz] = g.translation().0;
    [w, x, y, z, tx, ty, tz, g.scale()]
}

/// Python checks incidence before dtype promotion, so a valid f32 line can arrive as f64.
/// Allow for rounding at the input precision when rechecking the promoted coordinates.
#[inline]
fn line<S: Scalar>(coordinates: [S; 6]) -> InputResult<Line<S>> {
    let tolerance = S::TWO * S::lit(f64::from(f32::EPSILON)).sqrt();
    Line::try_from_array(coordinates, tolerance).ok_or("invalid Plücker coordinates")
}

/// A row-major block as a matrix.
#[inline(always)]
fn mat3<S: Scalar>(a: [S; 9]) -> Mat3<S> {
    Matrix::from_fn(|i, j| a[3 * i + j])
}

/// A row-major homogeneous matrix.
#[inline(always)]
fn mat4<S: Scalar>(a: [S; 16]) -> Matrix<S, 4, 4> {
    Matrix::from_fn(|i, j| a[4 * i + j])
}

/// A 3 × 3 matrix as a row-major block.
#[inline(always)]
fn flat<S: Scalar>(m: Mat3<S>) -> [S; 9] {
    row_major(m)
}

/// A 4 × 4 matrix as a row-major block.
#[inline(always)]
fn flat4<S: Scalar>(m: Matrix<S, 4, 4>) -> [S; 16] {
    row_major(m)
}

/// A 6 × 6 matrix as a row-major block.
#[inline(always)]
fn flat6<S: Scalar>(m: Matrix<S, 6, 6>) -> [S; 36] {
    row_major(m)
}

/// The entries of an `R × C` matrix in row-major order, `N = R·C`.
#[inline(always)]
fn row_major<S: Scalar, const R: usize, const C: usize, const N: usize>(
    m: Matrix<S, R, C>,
) -> [S; N] {
    const { assert!(N == R * C) };
    core::array::from_fn(|k| m[k / C][k % C])
}
