//! Python bindings for liebe: batched NumPy kernels over `[..., k]` arrays.
//!
//! The native module `liebe._liebe` is strict: each kernel takes C-contiguous
//! `float32` or `float64` arrays with matching batch shapes. The Python package
//! `liebe` promotes dtypes, broadcasts batch dims and copies to C order first.
//!
//! Element layouts (trailing dims):
//! - `SO(3)`: unit quaternion `[w, x, y, z]`, normalized on input.
//! - `SE(3)`: `[w, x, y, z, tx, ty, tz]`, acting as `p ↦ Rp + t`; the rotation is normalized.
//! - `Sim(3)`: `[w, x, y, z, tx, ty, tz, s]`, acting as `p ↦ sRp + t`.
//! - Tangents: `so3` `ω`, `se3` `[v; ω]`, `sim3` `[v; ω; σ]`.
//! - Matrices: row-major `[..., 3, 3]`, homogeneous `[..., 4, 4]` and `[..., 6, 6]`; `Rot6D` is `[a₁; a₂]`, the first two **columns**.
//! - PGA: plane `[d, a, b, c]` (`ax + by + cz + d = 0`), point `[x, y, z, w]`,
//!   line `[d; m]` (direction `[e23, e31, e12]`, moment `[e01, e02, e03]`),
//!   motor `[s, e23, e31, e12, e0123, e01, e02, e03]`, twist `[v; ω]`. Motors are used
//!   as given: normalize them explicitly with `pga_normalize`.

mod batch;

use batch::{
    Floats, MAT3, MAT4, MAT6, MOTOR, PGA4, PGA6, QUAT, SE3, SIM3, VEC3, VEC6, VEC7, binary,
    dispatch, unary,
};
use liebe_core::pga::{Bivector, Line, Motor, Plane, Point, Reflect};
use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{LieGroup, LieJacobian, Mat3, Matrix, Scalar, Se3, Sim3, So3, Vector};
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

    /// `[..., 6]` twists `[v; ω]` → `[..., 7]` rigid motions.
    fn se3_exp(xi): (VEC6, SE3) => |xi| from_se3(Se3::exp(Vector(xi)));
    /// `[..., 7]` rigid motions → `[..., 6]` twists `[v; ω]`, rotation angle in `[0, π]`.
    fn se3_log(g): (SE3, VEC6) => |g| se3(g).log().0;
    /// Composition `a · b` of `[..., 7]` rigid motions.
    fn se3_compose(a, b): (SE3, SE3, SE3) => |a, b| from_se3(se3(a) * se3(b));
    /// Inverse of `[..., 7]` rigid motions.
    fn se3_inverse(g): (SE3, SE3) => |g| from_se3(se3(g).inverse());
    /// Applies `[..., 7]` rigid motions to `[..., 3]` points: `p ↦ Rp + t`.
    fn se3_act(g, p): (SE3, VEC3, VEC3) => |g, p| (se3(g) * Vector(p)).0;
    /// `[..., 7]` rigid motions → `[..., 4, 4]` homogeneous matrices `[[R, t], [0, 1]]`.
    fn se3_to_matrix(g): (SE3, MAT4) => |g| flat4(se3(g).matrix());
    /// `[..., 4, 4]` homogeneous matrices → `[..., 7]` rigid motions (the rotation block via Shepperd).
    fn se3_from_matrix(m): (MAT4, SE3) => |m| from_se3(se3_of_matrix(m));
    /// `[..., 7]` rigid motions → `[..., 8]` unit motors.
    fn se3_to_motor(g): (SE3, MOTOR) => |g| from_motor(se3(g).motor());
    /// `[..., 8]` motors → `[..., 7]` rigid motions, after the Study projection.
    fn se3_from_motor(m): (MOTOR, SE3) => |m| from_se3(Se3::from_motor(motor(m)));
    /// Adjoint `Ad_g = [[R, [t]×R], [0, R]]` on `[v; ω]`, `[..., 7]` → `[..., 6, 6]`.
    fn se3_adjoint(g): (SE3, MAT6) => |g| flat6(se3(g).adjoint());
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

    /// Geometric product `a b` of `[..., 8]` motors (apply `b` first).
    fn pga_compose(a, b): (MOTOR, MOTOR, MOTOR) => |a, b| from_motor(motor(a) * motor(b));
    /// Reverse `M̃`, the inverse of a unit motor.
    fn pga_reverse(m): (MOTOR, MOTOR) => |m| from_motor(motor(m).reverse());
    /// Inverse `M⁻¹ = M̃ (M M̃)⁻¹` of an invertible motor.
    fn pga_inverse(m): (MOTOR, MOTOR) => |m| from_motor(motor(m).inverse());
    /// The closest unit motor (Study normalization).
    fn pga_normalize(m): (MOTOR, MOTOR) => |m| from_motor(motor(m).normalized());
    /// `[..., 6]` twists `[v; ω]` → `[..., 8]` unit motors.
    fn pga_exp(xi): (PGA6, MOTOR) => |xi| from_motor(Motor::exp(Bivector::from_twist(xi)));
    /// `[..., 8]` unit motors → `[..., 6]` twists `[v; ω]`, rotation angle in `[0, π]`.
    fn pga_log(m): (MOTOR, PGA6) => |m| motor(m).log().twist();
    /// The motor of `p ↦ R(q) p + t` from `[..., 4]` quaternions and `[..., 3]` translations.
    fn pga_from_rotation_translation(q, t): (QUAT, VEC3, MOTOR) => |q, t| {
        from_motor(Motor::from_rotation_translation(so3(q).quaternion(), Vector(t)))
    };
    /// The rotation quaternions `[..., 4]` of motors.
    fn pga_rotation(m): (MOTOR, QUAT) => |m| motor(m).rotation();
    /// The translations `[..., 3]` of unit motors.
    fn pga_translation(m): (MOTOR, VEC3) => |m| motor(m).translation().0;
    /// The sandwich `M X M̃` on `[..., 4]` points.
    fn pga_transform_point(m, x): (MOTOR, PGA4, PGA4) => |m, x| (motor(m) * Point(x)).0;
    /// The sandwich `M P M̃` on `[..., 4]` planes.
    fn pga_transform_plane(m, p): (MOTOR, PGA4, PGA4) => |m, p| (motor(m) * Plane(p)).0;
    /// The sandwich `M L M̃` on `[..., 6]` lines.
    fn pga_transform_line(m, l): (MOTOR, PGA6, PGA6) => |m, l| from_line(motor(m) * line(l));
    /// Meet `P ∧ Q` of `[..., 4]` planes: their `[..., 6]` line of intersection.
    fn pga_meet_planes(p, q): (PGA4, PGA4, PGA6) => |p, q| from_line(Plane(p) ^ Plane(q));
    /// Meet `P ∧ L` of planes and lines: the `[..., 4]` point of intersection.
    fn pga_meet_plane_line(p, l): (PGA4, PGA6, PGA4) => |p, l| (Plane(p) ^ line(l)).0;
    /// Join `X ∨ Y` of `[..., 4]` points: the `[..., 6]` line from `X` to `Y`.
    fn pga_join_points(x, y): (PGA4, PGA4, PGA6) => |x, y| from_line(Point(x) & Point(y));
    /// Join `X ∨ L` of points and lines: the `[..., 4]` plane containing both.
    fn pga_join_point_line(x, l): (PGA4, PGA6, PGA4) => |x, l| (Point(x) & line(l)).0;
    /// Reflection of `[..., 4]` points in planes; the weight comes out as `−w`.
    fn pga_reflect_point(p, x): (PGA4, PGA4, PGA4) => |p, x| Plane(p).reflect(Point(x)).0;
    /// Reflection of `[..., 4]` planes in planes.
    fn pga_reflect_plane(p, q): (PGA4, PGA4, PGA4) => |p, q| Plane(p).reflect(Plane(q)).0;
    /// Reflection of `[..., 6]` lines in planes.
    fn pga_reflect_line(p, l): (PGA4, PGA6, PGA6) => |p, l| from_line(Plane(p).reflect(line(l)));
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

/// `[w, x, y, z, tx, ty, tz]` as a rigid motion; the quaternion is normalized.
#[inline(always)]
fn se3<S: Scalar>([w, x, y, z, tx, ty, tz]: [S; 7]) -> Se3<S> {
    Se3::from_rotation_translation(so3([w, x, y, z]), Vector([tx, ty, tz]))
}

/// A rigid motion as `[w, x, y, z, tx, ty, tz]`.
#[inline(always)]
fn from_se3<S: Scalar>(g: Se3<S>) -> [S; 7] {
    let [w, x, y, z] = g.rotation().quaternion();
    let [tx, ty, tz] = g.translation().0;
    [w, x, y, z, tx, ty, tz]
}

/// A row-major homogeneous `[[R, t], [0, 1]]` as a rigid motion; `R` must be a rotation.
#[inline(always)]
fn se3_of_matrix<S: Scalar>(m: [S; 16]) -> Se3<S> {
    let rotation = So3::from_matrix(&Matrix::from_fn(|i, j| m[4 * i + j]));
    Se3::from_rotation_translation(rotation, Vector([m[3], m[7], m[11]]))
}

/// `[w, x, y, z, tx, ty, tz, s]` as a similarity.
#[inline(always)]
fn sim3<S: Scalar>([w, x, y, z, tx, ty, tz, s]: [S; 8]) -> Sim3<S> {
    Sim3::new(so3([w, x, y, z]), Vector([tx, ty, tz]), s)
}

/// A similarity as `[w, x, y, z, tx, ty, tz, s]`.
#[inline(always)]
const fn from_sim3<S: Scalar>(g: Sim3<S>) -> [S; 8] {
    let [w, x, y, z] = g.rotation().quaternion();
    let [tx, ty, tz] = g.translation().0;
    [w, x, y, z, tx, ty, tz, g.scale()]
}

/// `[s, e23, e31, e12, e0123, e01, e02, e03]` as a motor.
#[inline(always)]
const fn motor<S: Scalar>([s, b1, b2, b3, c, m1, m2, m3]: [S; 8]) -> Motor<S> {
    Motor { p1: [s, b1, b2, b3], p2: [c, m1, m2, m3] }
}

/// A motor as `[s, e23, e31, e12, e0123, e01, e02, e03]`.
#[inline(always)]
const fn from_motor<S: Scalar>(
    Motor { p1: [s, b1, b2, b3], p2: [c, m1, m2, m3] }: Motor<S>,
) -> [S; 8] {
    [s, b1, b2, b3, c, m1, m2, m3]
}

/// `[d; m]` as a line. The Python layer has checked `d · m ≈ 0`; a tolerance of 2 exceeds
/// Cauchy–Schwarz, so only NaN input is refused, and it stays NaN.
#[inline(always)]
fn line<S: Scalar>([dx, dy, dz, mx, my, mz]: [S; 6]) -> Line<S> {
    let (d, m) = (Vector([dx, dy, dz]), Vector([mx, my, mz]));
    Line::from_plucker(d, m, S::TWO).unwrap_or_else(|| Line::through(d * S::lit(f64::NAN), d))
}

/// A line as `[d; m]`.
#[inline(always)]
const fn from_line<S: Scalar>(l: Line<S>) -> [S; 6] {
    let ([dx, dy, dz], [mx, my, mz]) = (l.direction().0, l.moment().0);
    [dx, dy, dz, mx, my, mz]
}

/// A row-major block as a matrix.
#[inline(always)]
fn mat3<S: Scalar>(a: [S; 9]) -> Mat3<S> {
    Matrix::from_fn(|i, j| a[3 * i + j])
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
