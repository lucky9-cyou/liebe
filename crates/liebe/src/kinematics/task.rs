//! Geometric tasks shared by differential and optimization-based IK.
//!
//! Each task returns a residual `r` and a matrix `J` such that
//! `r(T exp(δ)) = r(T) + J δ + O(‖δ‖²)` in the link's body coordinates `δ = [v; ω]`.
//! Multiply by the chain's body Jacobian to get the derivative with respect to joints.
//! At a relative rotation of exactly `π`, [`pose`] and [`orientation`] use the canonical
//! logarithm and the Jacobian of that branch. The principal logarithm jumps across the cut.
//! Points, axes and PGA objects are given in world coordinates unless named `local_*`.
//! Zero or non-finite directions, ideal targets and coincident look-at points have
//! undefined residuals and return non-finite entries.
//!
//! ```
//! use liebe::{Se3, Vec3, kinematics::task};
//!
//! let pose = Se3::<f64>::IDENTITY;
//! let (r, j) = task::axis(&pose, Vec3::zeros(), Vec3::unit(2));
//! assert_eq!(r.norm(), 0.0);
//! assert_eq!(j.column(5).norm(), 0.0); // roll about +z stays free
//! ```

use liebe_core::{
    LieGroup, LieJacobian, Line, Manifold, Matrix, Plane, Scalar, Se3, So3, Vec3, Vector,
};

/// `r = log(T*⁻¹ T)`, `J = Jᵣ⁻¹(r)` for the current pose `T` and target `T*`.
#[inline]
pub fn pose<S: Scalar>(current: &Se3<S>, target: &Se3<S>) -> (Vector<S, 6>, Matrix<S, 6, 6>) {
    let r = current.boxminus(target);
    (r, Se3::right_jacobian_inv(r))
}

/// `r = p − p*`, `J = [R, 0]` for the link origin `p` and world point `p*`.
#[inline]
pub fn position<S: Scalar>(pose: &Se3<S>, target: Vec3<S>) -> (Vec3<S>, Matrix<S, 3, 6>) {
    let mut jacobian = Matrix::zeros();
    jacobian.set_block(0, 0, &pose.rotation().to_matrix());
    (pose.translation() - target, jacobian)
}

/// `r = log(R*⁻¹ R)`, `J = [0, Jᵣ⁻¹(r)]` for the link rotation `R` and target `R*`.
#[inline]
pub fn orientation<S: Scalar>(pose: &Se3<S>, target: &So3<S>) -> (Vec3<S>, Matrix<S, 3, 6>) {
    let r = pose.rotation().boxminus(target);
    let mut jacobian = Matrix::zeros();
    jacobian.set_block(0, 3, &So3::right_jacobian_inv(r));
    (r, jacobian)
}

/// Position residual followed by the two angular components aligning the link's `+z` to `axis`.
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
/// `‖r_angle‖ = θ` through a quarter turn and prevents a reversed axis from satisfying
/// the goal. At an exact antipode the first basis vector selects a turn of `π`.
#[inline]
pub fn axis_with<S: Scalar>(
    pose: &Se3<S>,
    local_axis: Vec3<S>,
    point: Vec3<S>,
    axis: Vec3<S>,
) -> (Vector<S, 5>, Matrix<S, 5, 6>) {
    let (offset, linear) = position(pose, point);
    let rotation = linear.block::<3, 3>(0, 0);
    let local = Direction::new(local_axis).unit;
    let (angular, derivative) = alignment(Direction::new(axis).unit, rotation * local);
    let r = Vector::concat(offset, angular);
    let mut jacobian = Matrix::zeros();
    jacobian.set_block(0, 0, &linear);
    jacobian.set_block(3, 3, &(-derivative * rotation * local.skew()));
    (r, jacobian)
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
    let ray = Direction::new(target - pose.translation());
    let bearing = pose.rotation().to_matrix().transpose() * ray.unit;
    let (angular, derivative) = alignment(Direction::new(local_axis).unit, bearing);
    // A right increment changes the unnormalized ray by −v + [Rᵀ(target − p)]× ω.
    let mut jacobian = Matrix::zeros();
    // The angular derivative kills the radial component. Applying I − bbᵀ again
    // cancels the small axial slope against terms of order θ near the antipode.
    jacobian.set_block(0, 0, &(derivative * ray.per_length(S::ONE)));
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
    let direction = Direction::new(line.direction());
    let d = direction.unit;
    if !d.is_finite() {
        return undefined_direction();
    }
    let closest = d.cross(&line.moment().map(|m| direction.per_length(m)));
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
    let direction = Direction::new(normal);
    let unit = direction.unit;
    let distance = unit.dot(&(*pose * local_point)) + direction.per_length(offset);
    (Vector([distance]), Matrix([unit.0]) * point_jacobian(pose, local_point))
}

/// `r = log((a_from_b)⁻¹ T_a⁻¹ T_b)` and its two body Jacobians `(J_a, J_b)`.
///
/// Writing `C = T_a⁻¹ T_b`, the perturbed relative pose is `exp(−δ_a) C exp(δ_b)`.
/// Moving both increments to the right gives `J_b = J_r⁻¹(r)` and `J_a = −J_b Ad_{C⁻¹}`.
#[inline]
pub fn relative<S: Scalar>(
    world_from_a: &Se3<S>,
    world_from_b: &Se3<S>,
    a_from_b: &Se3<S>,
) -> (Vector<S, 6>, Matrix<S, 6, 6>, Matrix<S, 6, 6>) {
    let current = world_from_a.inverse() * *world_from_b;
    let (r, j_b) = pose(&current, a_from_b);
    let j_a = -j_b * current.inverse().adjoint();
    (r, j_a, j_b)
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

/// `v/‖v‖` and the two factors needed to scale the other homogeneous coordinates.
#[must_use]
struct Direction<S, const D: usize> {
    unit: Vector<S, D>,
    scale: S,
    inverse_scaled_norm: S,
}

impl<S: Scalar, const D: usize> Direction<S, D> {
    /// Scale first so squaring a large or subnormal direction cannot lose its length.
    #[inline]
    fn new(v: Vector<S, D>) -> Self {
        let scale = v.max_abs();
        let scaled = v.map(|x| x / scale);
        let inverse_scaled_norm = S::ONE / scaled.norm();
        Self { unit: scaled * inverse_scaled_norm, scale, inverse_scaled_norm }
    }

    /// `x/‖v‖` even when `1/‖v‖` would overflow.
    #[inline]
    fn per_length(&self, x: S) -> S {
        let scaled = x / self.scale;
        if scaled.is_finite() {
            scaled * self.inverse_scaled_norm
        } else {
            // ‖v / scale‖ ≥ 1. Apply its reciprocal before the division
            // when the intermediate ratio is outside the scalar range.
            (x * self.inverse_scaled_norm) / self.scale
        }
    }
}

/// Preserve undefined residuals and derivatives so the solver can reject the trial.
#[inline]
fn undefined_direction<S: Scalar, const N: usize>() -> (Vector<S, 2>, Matrix<S, 2, N>) {
    let nan = S::lit(f64::NAN);
    (Vector([nan; 2]), Matrix([[nan; N]; 2]))
}

/// `θ u` and its derivative along the unit sphere, with `u ∝ Bᵀ(moving × fixed)`.
#[inline]
fn alignment<S: Scalar>(fixed: Vec3<S>, moving: Vec3<S>) -> (Vector<S, 2>, Matrix<S, 2, 3>) {
    if !fixed.is_finite() || !moving.is_finite() {
        return undefined_direction();
    }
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
    let u = Direction::new(cross).unit;
    let sin = u.dot(&cross);
    let theta = sin.atan2(cos);
    let [x, y] = u.0;
    let tangent = Vector([-y, x]);
    // d(θu) = u dθ + (θ/sin θ) (I − uuᵀ) d(Bᵀ cross).
    let gradient = derivative.transpose() * u * cos - fixed * sin;
    let jacobian = u.outer(&gradient) + tangent.outer(&tangent) * derivative * (theta / sin);
    (u * theta, jacobian)
}
