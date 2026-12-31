//! Geometric tasks shared by differential and optimization-based IK.
//!
//! Each task returns a residual `e` and a matrix `J` such that
//! `e(T exp(δ)) = e(T) + J δ + O(‖δ‖²)` in the link's body coordinates `δ = [v; ω]`.
//! Multiply by the chain's body Jacobian to get the derivative with respect to joints.
//! Points, axes and PGA objects are given in world coordinates unless named `local_*`.
//! Zero directions, ideal targets and coincident look-at points have undefined residuals
//! and return non-finite entries.
//!
//! ```
//! use liebe::{Se3, Vec3, kinematics::task};
//!
//! let pose = Se3::<f64>::IDENTITY;
//! let (e, j) = task::axis(&pose, Vec3::zeros(), Vec3::unit(2));
//! assert_eq!(e.norm(), 0.0);
//! assert_eq!(j.column(5).norm(), 0.0); // roll about +z stays free
//! ```

use liebe_core::{LieGroup, LieJacobian, Line, Mat3, Matrix, Plane, Scalar, Se3, Vec3, Vector};

/// Position error followed by the two angular components aligning the link's `+z` to `axis`.
#[inline]
pub fn axis<S: Scalar>(
    pose: &Se3<S>,
    point: Vec3<S>,
    axis: Vec3<S>,
) -> (Vector<S, 5>, Matrix<S, 5, 6>) {
    axis_with(pose, Vec3::unit(2), point, axis)
}

/// `[p − point; (θ/sin θ) Bᵀ(a × b)]` for the link origin `p` and unit directions
/// `a ∝ R local_axis`, `b ∝ axis`. The fixed columns of `B` span `b⊥`.
///
/// The two projected cross-product components are measured in radians. This keeps
/// `‖e_angle‖ = θ` through a quarter turn and prevents a reversed axis from satisfying
/// the goal. At an exact antipode the first basis vector selects a turn of `π`.
#[inline]
pub fn axis_with<S: Scalar>(
    pose: &Se3<S>,
    local_axis: Vec3<S>,
    point: Vec3<S>,
    axis: Vec3<S>,
) -> (Vector<S, 5>, Matrix<S, 5, 6>) {
    let rotation = pose.rotation().to_matrix();
    let local = direction(local_axis).0;
    let (angular, derivative) = alignment(direction(axis).0, rotation * local);
    let mut error = Vector::zeros();
    error.set_segment(0, &(pose.translation() - point));
    error.set_segment(3, &angular);
    let mut jacobian = Matrix::zeros();
    jacobian.set_block(0, 0, &rotation);
    jacobian.set_block(3, 3, &(-derivative * rotation * local.skew()));
    (error, jacobian)
}

/// `(θ/sin θ) Bᵀ(a × b)` for the local axis `a` and local bearing `b ∝ Rᵀ(target − p)`.
///
/// The projection plane is fixed to `a` in the body frame. Its basis is constant as
/// the target direction changes. A target at the link origin has no bearing.
#[inline]
pub fn look_at<S: Scalar>(
    pose: &Se3<S>,
    local_axis: Vec3<S>,
    target: Vec3<S>,
) -> (Vector<S, 2>, Matrix<S, 2, 6>) {
    let (ray, scale) = direction(target - pose.translation());
    let bearing = pose.rotation().to_matrix().transpose() * ray;
    let (angular, derivative) = alignment(direction(local_axis).0, bearing);
    // A right increment changes the unnormalized ray by −v + [Rᵀ(target − p)]× ω.
    let mut jacobian = Matrix::zeros();
    jacobian.set_block(
        0,
        0,
        &(derivative * (Mat3::identity() - bearing.outer(&bearing)) * scale(S::ONE)),
    );
    jacobian.set_block(0, 3, &(-derivative * bearing.skew()));
    (-angular, jacobian)
}

/// `Bᵀ (T local_point − d × m)` for normalized Plücker coordinates `(d, m)`.
///
/// `B` spans `d⊥`, so the two components have norm equal to the point-to-line distance.
#[inline]
pub fn on_line<S: Scalar>(
    pose: &Se3<S>,
    local_point: Vec3<S>,
    line: Line<S>,
) -> (Vector<S, 2>, Matrix<S, 2, 6>) {
    let (d, scale) = direction(line.direction());
    let closest = d.cross(&line.moment().map(scale));
    let projection = d.tangent_basis().transpose();
    (projection * (*pose * local_point - closest), projection * point_jacobian(pose, local_point))
}

/// `(n · (T local_point) + d)/‖n‖`, the signed point-to-plane distance.
#[inline]
pub fn on_plane<S: Scalar>(
    pose: &Se3<S>,
    local_point: Vec3<S>,
    plane: Plane<S>,
) -> (Vector<S, 1>, Matrix<S, 1, 6>) {
    let (normal, offset) = plane.parts();
    let (unit, scale) = direction(normal);
    let distance = unit.dot(&(*pose * local_point)) + scale(offset);
    (Vector([distance]), Matrix([unit.0]) * point_jacobian(pose, local_point))
}

/// `e = log((a_from_b)⁻¹ T_a⁻¹ T_b)` and its two body Jacobians `(J_a, J_b)`.
///
/// Writing `C = T_a⁻¹ T_b`, the perturbed relative pose is `exp(−δ_a) C exp(δ_b)`.
/// Moving both increments to the right gives `J_b = J_r⁻¹(e)` and `J_a = −J_b Ad_{C⁻¹}`.
#[inline]
pub fn relative<S: Scalar>(
    world_from_a: &Se3<S>,
    world_from_b: &Se3<S>,
    a_from_b: &Se3<S>,
) -> (Vector<S, 6>, Matrix<S, 6, 6>, Matrix<S, 6, 6>) {
    let current = world_from_a.inverse() * *world_from_b;
    let error = (a_from_b.inverse() * current).log();
    let j_b = Se3::right_jacobian_inv(error);
    let j_a = -j_b * current.inverse().adjoint();
    (error, j_a, j_b)
}

/// `∂(T x)/∂δ = [R, −R [x]×]` for a link-local point `x`.
#[inline]
pub fn point_jacobian<S: Scalar>(pose: &Se3<S>, x: Vec3<S>) -> Matrix<S, 3, 6> {
    let rotation = pose.rotation().to_matrix();
    let mut jacobian = Matrix::zeros();
    jacobian.set_block(0, 0, &rotation);
    jacobian.set_block(0, 3, &(-rotation * x.skew()));
    jacobian
}

/// `(v/‖v‖, x ↦ x/‖v‖)`. Scale before taking the norm, and apply the same scaling
/// to homogeneous line moments and plane offsets, even when `1/‖v‖` would overflow.
#[inline]
fn direction<S: Scalar, const D: usize>(v: Vector<S, D>) -> (Vector<S, D>, impl Fn(S) -> S) {
    let scale = Matrix([v.0]).max_abs();
    let scaled = v.map(|x| x / scale);
    let inverse = S::ONE / scaled.norm();
    (scaled * inverse, move |x| (x / scale) * inverse)
}

/// `θ u` and its derivative along the unit sphere, with `u ∝ Bᵀ(moving × fixed)`.
#[inline]
fn alignment<S: Scalar>(fixed: Vec3<S>, moving: Vec3<S>) -> (Vector<S, 2>, Matrix<S, 2, 3>) {
    let projection = fixed.tangent_basis().transpose();
    // A nearly cancelled cross product can have a large relative component along
    // the normal. Project it first so u stays unit even a single ulp from alignment.
    let cross = projection * moving.cross(&fixed);
    let cos = moving.dot(&fixed);
    let derivative = -projection * fixed.skew();
    if cross == Vector::zeros() {
        // At the cut locus there is no unique logarithm. Choose the first meridian
        // and supply its one-sided slope, so a solver can leave the antipode.
        return if cos < S::ZERO {
            (Vector([S::PI, S::ZERO]), -derivative)
        } else {
            (Vector::zeros(), derivative)
        };
    }
    let u = direction(cross).0;
    let sin = u.dot(&cross);
    let theta = sin.atan2(cos);
    let [x, y] = u.0;
    let tangent = Vector([-y, x]);
    // d(θu) = u dθ + (θ/sin θ) (I − uuᵀ) d(Bᵀ cross).
    let gradient = derivative.transpose() * u * cos - fixed * sin;
    let jacobian = u.outer(&gradient) + tangent.outer(&tangent) * derivative * (theta / sin);
    (u * theta, jacobian)
}
