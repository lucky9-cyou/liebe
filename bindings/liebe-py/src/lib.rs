//! Python bindings for liebe: batched NumPy kernels over `[..., k]` arrays.
//!
//! The native module `liebe._liebe` is strict: each kernel takes C-contiguous
//! `float32` or `float64` arrays with matching batch shapes. The Python package
//! `liebe` promotes dtypes, broadcasts batch dims and copies to C order first.
//!
//! Element layouts (trailing dims):
//! - `SO(3)`: unit quaternion `[w, x, y, z]`, normalized on input.
//! - `Sim(3)`: `[w, x, y, z, tx, ty, tz, s]`, acting as `p ↦ sRp + t`.
//! - Tangents: `so3` `ω`, `sim3` `[v; ω; σ]`.
//! - Matrices: row-major `[..., 3, 3]`; `Rot6D` is `[a₁; a₂]`, the first two **columns**.

mod batch;

use batch::{Floats, MAT3, QUAT, SIM3, VEC3, VEC6, VEC7, binary, dispatch, unary};
use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{LieGroup, LieJacobian, Mat3, Matrix, Scalar, Sim3, So3, Vector};
use pyo3::prelude::*;

/// Generates a `#[pyfunction]` per kernel from its formula on single elements.
macro_rules! kernels {
    ($(
        $(#[$doc:meta])*
        fn $name:ident($($arg:ident),+): ($($tail:expr),+) => |$($el:pat_param),+| $body:expr;
    )*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            fn $name<'py>($($arg: Floats<'py>),+) -> PyResult<Bound<'py, PyAny>> {
                kernels!(@call ($($arg),+) ($($tail),+) |$($el),+| $body)
            }
        )*

        /// Registers every kernel on the module.
        fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
            $(module.add_function(wrap_pyfunction!($name, module)?)?;)*
            Ok(())
        }
    };
    (@call ($x:ident) ($tail:expr, $out:expr) |$a:pat_param| $body:expr) => {
        dispatch!($x => unary(&$x, ($tail, $out), |$a| $body))
    };
    (@call ($x:ident, $y:ident) ($xt:expr, $yt:expr, $out:expr) |$a:pat_param, $b:pat_param| $body:expr) => {
        dispatch!($x, $y => binary(&$x, &$y, ($xt, $yt, $out), |$a, $b| $body))
    };
}

kernels! {
    /// `[..., 3]` rotation vectors `ω` → `[..., 4]` quaternions `exp(ω)`.
    fn so3_exp(omega): (VEC3, QUAT) => |w| So3::exp(Vector(w)).quaternion();
    /// `[..., 4]` quaternions → `[..., 3]` rotation vectors, angle in `[0, π]`.
    fn so3_log(q): (QUAT, VEC3) => |q| so3(q).log().0;
    /// Hamilton product `a · b` of `[..., 4]` quaternions.
    fn so3_compose(a, b): (QUAT, QUAT, QUAT) => |a, b| (so3(a) * so3(b)).quaternion();
    /// Inverse (conjugate) of `[..., 4]` quaternions.
    fn so3_inverse(q): (QUAT, QUAT) => |q| so3(q).inverse().quaternion();
    /// Rotates `[..., 3]` vectors by `[..., 4]` quaternions.
    fn so3_act(q, v): (QUAT, VEC3, VEC3) => |q, v| (so3(q) * Vector(v)).0;
    /// `[..., 3, 3]` rotation matrices → `[..., 4]` quaternions (Shepperd).
    fn so3_from_matrix(r): (MAT3, QUAT) => |r| So3::from_matrix(&mat3(r)).quaternion();
    /// `[..., 4]` quaternions → `[..., 3, 3]` rotation matrices.
    fn so3_to_matrix(q): (QUAT, MAT3) => |q| flat(so3(q).matrix());
    /// Left Jacobian `J_l(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_left_jacobian(omega): (VEC3, MAT3) => |w| flat(So3::left_jacobian(Vector(w)));
    /// Inverse left Jacobian `J_l⁻¹(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_left_jacobian_inv(omega): (VEC3, MAT3) => |w| flat(So3::left_jacobian_inv(Vector(w)));
    /// Right Jacobian `J_r(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_right_jacobian(omega): (VEC3, MAT3) => |w| flat(So3::right_jacobian(Vector(w)));
    /// Inverse right Jacobian `J_r⁻¹(ω)`, `[..., 3]` → `[..., 3, 3]`.
    fn so3_right_jacobian_inv(omega): (VEC3, MAT3) => |w| flat(So3::right_jacobian_inv(Vector(w)));

    /// `[..., 7]` tangents `[v; ω; σ]` → `[..., 8]` similarities.
    fn sim3_exp(zeta): (VEC7, SIM3) => |z| from_sim3(Sim3::exp(Vector(z)));
    /// `[..., 8]` similarities → `[..., 7]` tangents `[v; ω; σ]`.
    fn sim3_log(g): (SIM3, VEC7) => |g| sim3(g).log().0;
    /// Composition `a · b` of `[..., 8]` similarities.
    fn sim3_compose(a, b): (SIM3, SIM3, SIM3) => |a, b| from_sim3(sim3(a) * sim3(b));
    /// Inverse of `[..., 8]` similarities.
    fn sim3_inverse(g): (SIM3, SIM3) => |g| from_sim3(sim3(g).inverse());
    /// Applies `[..., 8]` similarities to `[..., 3]` points: `p ↦ sRp + t`.
    fn sim3_act(g, p): (SIM3, VEC3, VEC3) => |g, p| (sim3(g) * Vector(p)).0;

    /// Gram–Schmidt `[..., 6]` → `[..., 3, 3]` rotation matrices.
    fn rot6d_to_matrix(a): (VEC6, MAT3) => |a| flat(Rot6D(Vector(a)).to_matrix());
    /// Backward pass of `rot6d_to_matrix`: `(a, ∂L/∂R)` → `∂L/∂a`.
    fn rot6d_vjp(a, grad): (VEC6, MAT3, VEC6) => |a, g| Rot6D(Vector(a)).vjp(&mat3(g)).0;
    /// The first two columns of `[..., 3, 3]` rotation matrices, `[..., 6]`.
    fn matrix_to_rot6d(r): (MAT3, VEC6) => |r| Rot6D::from_matrix(&mat3(r)).0.0;
    /// SVD projection of `[..., 3, 3]` matrices onto `SO(3)`.
    fn rot9d_to_matrix(m): (MAT3, MAT3) => |m| flat(Rot9D(mat3(m)).to_matrix());
    /// Backward pass of `rot9d_to_matrix`: `(M, ∂L/∂R)` → `∂L/∂M`.
    fn rot9d_vjp(m, grad): (MAT3, MAT3, MAT3) => |m, g| flat(Rot9D(mat3(m)).vjp(&mat3(g)));
}

/// The native half of the `liebe` Python package.
#[pymodule]
fn _liebe(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register(module)
}

/// A quaternion block as a rotation, normalized so unnormalized input is still valid.
#[inline(always)]
fn so3<S: Scalar>(q: [S; 4]) -> So3<S> {
    So3::from_quaternion(q)
}

/// `[w, x, y, z, tx, ty, tz, s]` as a similarity.
#[inline(always)]
fn sim3<S: Scalar>([w, x, y, z, tx, ty, tz, s]: [S; 8]) -> Sim3<S> {
    Sim3::new(so3([w, x, y, z]), Vector([tx, ty, tz]), s)
}

/// A similarity as `[w, x, y, z, tx, ty, tz, s]`.
#[inline(always)]
fn from_sim3<S: Scalar>(g: Sim3<S>) -> [S; 8] {
    let [w, x, y, z] = g.rotation().quaternion();
    let [tx, ty, tz] = g.translation().0;
    [w, x, y, z, tx, ty, tz, g.scale()]
}

/// A row-major block as a matrix.
#[inline(always)]
fn mat3<S: Scalar>(a: [S; 9]) -> Mat3<S> {
    Matrix::from_fn(|i, j| a[3 * i + j])
}

/// A matrix as a row-major block.
#[inline(always)]
fn flat<S: Scalar>(m: Mat3<S>) -> [S; 9] {
    core::array::from_fn(|k| m[k / 3][k % 3])
}
