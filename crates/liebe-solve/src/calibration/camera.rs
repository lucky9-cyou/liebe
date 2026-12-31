//! Pinhole projection with Brown–Conrady distortion and pixel observations for LM.
//!
//! Camera coordinates point right, down and forward. A [`Reprojection`] factor
//! takes shared intrinsics, `camera_from_world` and the world point.
//! Use [`Problem::fix`](crate::Problem::fix) for known quantities. When jointly
//! estimating points and poses, anchor the world frame and the scale.
//!
//! # Triangulate a point from two known cameras
//!
//! ```
//! use liebe::{Se3, Vec3, Vector};
//! use liebe_solve::{LevenbergMarquardt, Problem};
//! use liebe_solve::calibration::camera::{CameraError, Pinhole, Reprojection};
//!
//! let mut problem = Problem::new();
//! let camera = problem.add_variable(Pinhole::try_new(600.0, 600.0, 320.0, 240.0)?);
//! problem.fix(camera);
//! let point = problem.add_variable(Vec3::new(0.1, -0.2, 2.5));
//! for (x, u) in [(0.0, 320.0), (0.2, 260.0)] {
//!     let pose = problem.add_variable(Se3::from_translation(Vec3::new(-x, 0.0, 0.0)));
//!     problem.fix(pose);
//!     problem.add_factor(Reprojection::try_new(camera, pose, point, Vector([u, 240.0]))?);
//! }
//! let report = LevenbergMarquardt::default().solve(&mut problem);
//! assert!(report.converged());
//! assert!((problem[point] - Vec3::new(0.0, 0.0, 2.0)).norm() < 1e-10);
//! # Ok::<(), CameraError>(())
//! ```

mod scaled;

use core::fmt;

use liebe::kinematics::task::point_jacobian;
use liebe::linalg::compensated_dot;
use liebe::spline::ControlPoint;
use liebe::{Manifold, Matrix, Scalar, Se3, Vec3, Vector};

use self::scaled::{Arithmetic, Scaled};
use crate::{Factor, Jacobians, Keys, PositiveScalar, Values, VarId};

/// Why a camera, an observation or a projection is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraError {
    /// A focal length lies outside the positive normal range of the scalar.
    InvalidFocalLength,
    /// The point is on or behind the camera plane.
    NonPositiveDepth,
    /// A coordinate, coefficient, measurement or computed result is non-finite.
    NonFinite,
}

impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidFocalLength => "focal lengths must be positive normal numbers",
            Self::NonPositiveDepth => "projection requires positive camera depth",
            Self::NonFinite => "non-finite camera input or result",
        })
    }
}

impl core::error::Error for CameraError {}

/// Zero-skew pinhole intrinsics with three radial and two tangential coefficients.
///
/// For `q = (X/Z, Y/Z)`, `s = q·q` and `d = (p₂, p₁)`, the distorted ray is
/// `q′ = (1 + k₁s + k₂s² + k₃s³ + 2d·q)q + sd`. Pixels are `diag(fₓ,fᵧ) q′ + c`.
/// The nine tangent coordinates are `[ln fₓ, ln fᵧ, cₓ, cᵧ, k₁, k₂, k₃, p₁, p₂]`.
/// Even a camera initialized without distortion can fit all nine parameters.
///
/// ```
/// use liebe::{Vec3, Vector};
/// use liebe_solve::calibration::camera::{CameraError, Pinhole};
///
/// let camera = Pinhole::try_new(640.0, 640.0, 320.0, 240.0)?
///     .try_with_distortion(Vec3::new(-0.1, 0.0, 0.0), Vector([0.0, 0.005]))?;
/// let projection = camera.linearize(Vec3::new(1.0, 0.0, 2.0))?;
/// assert!((projection.pixel() - Vector([634.4, 240.0])).norm() < 1e-12);
/// # Ok::<(), CameraError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Pinhole<S: Scalar> {
    fx: PositiveScalar<S>,
    fy: PositiveScalar<S>,
    principal_point: Vector<S, 2>,
    radial: Vec3<S>,
    tangential: Vector<S, 2>,
}

/// Terms shared by projection and differentiation.
struct Image<S, T> {
    ray: Vector<T, 2>,
    radius_squared: T,
    gain: T,
    offset: Vector<T, 2>,
    pixel: Vector<S, 2>,
}

impl<S: Scalar> Pinhole<S> {
    /// An undistorted camera with focal lengths and principal point in pixels.
    ///
    /// # Errors
    /// Returns [`CameraError::InvalidFocalLength`] unless both focal lengths are positive
    /// normal numbers, or [`CameraError::NonFinite`] for a non-finite principal point.
    #[inline]
    pub fn try_new(fx: S, fy: S, cx: S, cy: S) -> Result<Self, CameraError> {
        if fx < S::MIN_POSITIVE || fy < S::MIN_POSITIVE {
            return Err(CameraError::InvalidFocalLength);
        }
        Ok(Self {
            fx: PositiveScalar::try_new(fx).ok_or(CameraError::InvalidFocalLength)?,
            fy: PositiveScalar::try_new(fy).ok_or(CameraError::InvalidFocalLength)?,
            principal_point: finite(Vector([cx, cy]))?,
            radial: Vec3::zeros(),
            tangential: Vector::zeros(),
        })
    }

    /// Replaces the radial `[k₁, k₂, k₃]` and tangential `[p₁, p₂]` coefficients.
    ///
    /// # Errors
    /// Returns [`CameraError::NonFinite`] for a non-finite coefficient.
    #[inline]
    pub fn try_with_distortion(
        self,
        radial: Vec3<S>,
        tangential: Vector<S, 2>,
    ) -> Result<Self, CameraError> {
        Ok(Self { radial: finite(radial)?, tangential: finite(tangential)?, ..self })
    }

    /// Focal lengths `[fₓ, fᵧ]` in pixels.
    #[inline(always)]
    pub const fn focal_lengths(&self) -> Vector<S, 2> {
        Vector([self.fx.value(), self.fy.value()])
    }

    /// Principal point `[cₓ, cᵧ]` in pixels.
    #[inline(always)]
    pub const fn principal_point(&self) -> Vector<S, 2> {
        self.principal_point
    }

    /// Radial coefficients `[k₁, k₂, k₃]` for the second, fourth and sixth powers of radius.
    #[inline(always)]
    pub const fn radial(&self) -> Vec3<S> {
        self.radial
    }

    /// Tangential coefficients `[p₁, p₂]` in Brown–Conrady order.
    #[inline(always)]
    pub const fn tangential(&self) -> Vector<S, 2> {
        self.tangential
    }

    /// `π(X,Y,Z)` in pixels for a point expressed in the camera frame.
    ///
    /// # Errors
    /// Returns [`CameraError::NonPositiveDepth`] for `Z ≤ 0`, or [`CameraError::NonFinite`]
    /// for non-finite coordinates or an unrepresentable projection.
    #[inline]
    pub fn project(&self, point: Vec3<S>) -> Result<Vector<S, 2>, CameraError> {
        if self.within_scalar_range(point)? {
            Ok(self.image::<S>(point)?.pixel)
        } else {
            Ok(self.image::<Scaled<S>>(point)?.pixel)
        }
    }

    /// `π` and its derivatives with respect to the camera-frame point and intrinsic tangent.
    ///
    /// # Errors
    /// Returns the errors of [`Self::project`] or [`CameraError::NonFinite`] if a derivative
    /// overflows even though the pixel is representable.
    #[inline]
    pub fn linearize(&self, point: Vec3<S>) -> Result<Projection<S>, CameraError> {
        let projection = self.projection(point)?;
        if !projection.point_jacobian.iter().flatten().all(|x| x.is_finite())
            || !projection.intrinsics_jacobian.iter().flatten().all(|x| x.is_finite())
        {
            return Err(CameraError::NonFinite);
        }
        Ok(projection)
    }

    /// A degree-seven ray term times `f k / Z` is the largest product. Reserve
    /// eight factors for ray and depth, four for coefficients and the rest for sums.
    #[inline]
    fn within_scalar_range(&self, point: Vec3<S>) -> Result<bool, CameraError> {
        let [x, y, z] = finite(point)?.0;
        if z <= S::ZERO {
            return Err(CameraError::NonPositiveDepth);
        }
        let lower = S::MIN_POSITIVE.sqrt().sqrt().sqrt().sqrt();
        let upper = S::ONE / lower;
        let coefficient = (S::TWO * lower).squared();
        // A nonzero coordinate can already round to zero in the division.
        let ray = |a: S| a == S::ZERO || (lower..=upper).contains(&(a / z).abs());
        let bounded =
            |a: S| a == S::ZERO || (coefficient..=S::ONE / coefficient).contains(&a.abs());
        let coefficients = self.focal_lengths().0.into_iter().all(bounded)
            && self.radial.0.into_iter().all(bounded)
            && self.tangential.0.into_iter().all(bounded);
        Ok(coefficients && (lower..=upper).contains(&z) && ray(x) && ray(y))
    }

    #[inline]
    fn projection(&self, point: Vec3<S>) -> Result<Projection<S>, CameraError> {
        if self.within_scalar_range(point)? {
            self.derivatives::<S>(point)
        } else {
            self.derivatives::<Scaled<S>>(point)
        }
    }

    /// `∂π/∂P = diag(f) Dq′ [I | −q] / Z`. Keep the two derivative blocks
    /// independent so LM can discard either block when its variables are fixed.
    #[inline]
    fn derivatives<T: Arithmetic<S>>(&self, point: Vec3<S>) -> Result<Projection<S>, CameraError> {
        let Image { ray, radius_squared: s, gain, offset, pixel } = self.image::<T>(point)?;
        let [x, y] = ray.0;
        let depth = T::from(point[2]);
        let [fx, fy] = self.focal_lengths().0.map(T::from);
        let [k1, k2, k3] = self.radial.0.map(T::from);
        let [p1, p2] = self.tangential.0.map(T::from);
        let two = T::from(S::TWO);
        let slope = k1 + s * (two * k2 + s * T::from(S::lit(3.0)) * k3);
        // Dq′ is symmetric, with d = (p₂, p₁).
        let xx = gain + two * x * (x * slope + two * p2);
        let xy = two * (x * y * slope + x * p1 + y * p2);
        let yy = gain + two * y * (y * slope + two * p1);
        let row = |f: T, a, b| {
            let scale = f / depth;
            [(scale * a).value(), (scale * b).value(), -(scale * (x * a + y * b)).value()]
        };
        let point_jacobian = Matrix([row(fx, xx, xy), row(fy, xy, yy)]);

        let radial = |a: T| [(a * s).value(), (a * s * s).value(), (a * s * s * s).value()];
        let tangential = Matrix([
            [(fx * two * x * y).value(), (fx * (s + two * x * x)).value()],
            [(fy * (s + two * y * y)).value(), (fy * two * x * y).value()],
        ]);
        let mut intrinsics_jacobian = Matrix::zeros();
        let focal = Vector(offset.0.map(T::value));
        intrinsics_jacobian.set_block(0, 0, &Matrix::diagonal(&focal));
        intrinsics_jacobian.set_block(0, 2, &Matrix::<S, 2, 2>::identity());
        intrinsics_jacobian.set_block(0, 4, &Matrix([radial(fx * x), radial(fy * y)]));
        intrinsics_jacobian.set_block(0, 7, &tangential);
        Ok(Projection { pixel, point_jacobian, intrinsics_jacobian })
    }

    /// `π = c + diag(f) (gain · q + s d)`.
    #[inline]
    fn image<T: Arithmetic<S>>(&self, point: Vec3<S>) -> Result<Image<S, T>, CameraError> {
        let [x, y, z] = point.0;
        let depth = T::from(z);
        let x = T::from(x) / depth;
        let y = T::from(y) / depth;
        let [fx, fy] = self.focal_lengths().0.map(T::from);
        let [cx, cy] = self.principal_point.0.map(T::from);
        let [k1, k2, k3] = self.radial.0.map(T::from);
        let [p1, p2] = self.tangential.0.map(T::from);
        let s = x * x + y * y;
        let gain =
            T::from(S::ONE) + s * (k1 + s * (k2 + s * k3)) + T::from(S::TWO) * (p2 * x + p1 * y);
        let u = fx * (x * gain + s * p2);
        let v = fy * (y * gain + s * p1);
        let offset = Vector([u, v]);
        let pixel = finite(Vector([(u + cx).value(), (v + cy).value()]))?;
        Ok(Image { ray: Vector([x, y]), radius_squared: s, gain, offset, pixel })
    }
}

impl<S: Scalar, T: Arithmetic<S>> Image<S, T> {
    #[inline]
    fn residual(self, principal_point: Vector<S, 2>, measured: Vector<S, 2>) -> Vector<S, 2> {
        let Image { pixel, offset, .. } = self;
        Vector::from_fn(|i| {
            let center = principal_point[i];
            let u = offset[i];
            // FastTwoSum starts with the larger addend. The offset itself
            // can exceed MAX before cancellation with the principal point.
            let error = if u.value().abs() < center.abs() {
                (center - pixel[i]) + u.value()
            } else {
                (u + T::from(-pixel[i])).value() + center
            };
            (pixel[i] - measured[i]) + error
        })
    }
}

/// The focal lengths use the multiplicative chart of [`PositiveScalar`].
impl<S: Scalar> Manifold for Pinhole<S> {
    type Scalar = S;
    type Tangent = Vector<S, 9>;

    #[inline]
    fn boxplus(&self, delta: Self::Tangent) -> Self {
        Self {
            fx: self.fx.boxplus(delta.segment(0)),
            fy: self.fy.boxplus(delta.segment(1)),
            principal_point: self.principal_point + delta.segment(2),
            radial: self.radial + delta.segment(4),
            tangential: self.tangential + delta.segment(7),
        }
    }

    #[inline]
    fn boxminus(&self, other: &Self) -> Self::Tangent {
        let mut delta = Vector::zeros();
        delta.set_segment(0, &self.fx.boxminus(&other.fx));
        delta.set_segment(1, &self.fy.boxminus(&other.fy));
        delta.set_segment(2, &(self.principal_point - other.principal_point));
        delta.set_segment(4, &(self.radial - other.radial));
        delta.set_segment(7, &(self.tangential - other.tangential));
        delta
    }
}

/// Pixel and local derivatives computed by [`Pinhole::linearize`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Projection<S> {
    pixel: Vector<S, 2>,
    point_jacobian: Matrix<S, 2, 3>,
    intrinsics_jacobian: Matrix<S, 2, 9>,
}

impl<S: Scalar> Projection<S> {
    /// Predicted pixel `[u,v]` including distortion.
    #[inline(always)]
    pub const fn pixel(&self) -> Vector<S, 2> {
        self.pixel
    }

    /// `∂π/∂(X,Y,Z)` in camera coordinates.
    #[inline(always)]
    pub const fn point_jacobian(&self) -> Matrix<S, 2, 3> {
        self.point_jacobian
    }

    /// `∂π/∂δ` in [`Pinhole`] tangent order, including the log focal lengths.
    #[inline(always)]
    pub const fn intrinsics_jacobian(&self) -> Matrix<S, 2, 9> {
        self.intrinsics_jacobian
    }
}

/// `W(π(camera_from_world · point) − measured)`, one two-dimensional pixel observation.
///
/// The pose may also be a [`Transform<Camera, World>`](liebe::frames::Transform).
/// The three variables can be shared freely between observations. A projection
/// error yields NaN residuals, causing LM to reject the trial or report
/// [`NonFinite`](crate::LmTermination::NonFinite) for an invalid starting point.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct Reprojection<S: Scalar, P = Se3<S>> {
    camera: VarId<Pinhole<S>>,
    camera_from_world: VarId<P>,
    point: VarId<Vec3<S>>,
    measured: Vector<S, 2>,
    sqrt_information: Matrix<S, 2, 2>,
}

impl<S: Scalar, P: ControlPoint<Se3<S>, 6>> Reprojection<S, P> {
    /// An observation with unit pixel variance and zero correlation.
    ///
    /// # Errors
    /// Returns [`CameraError::NonFinite`] if a measured pixel coordinate is non-finite.
    #[inline]
    pub fn try_new(
        camera: VarId<Pinhole<S>>,
        camera_from_world: VarId<P>,
        point: VarId<Vec3<S>>,
        measured: Vector<S, 2>,
    ) -> Result<Self, CameraError> {
        Ok(Self {
            camera,
            camera_from_world,
            point,
            measured: finite(measured)?,
            sqrt_information: Matrix::identity(),
        })
    }

    /// Applies `W` to the residual and all derivatives, with information matrix `Wᵀ W`.
    ///
    /// # Errors
    /// Returns [`CameraError::NonFinite`] if any entry is non-finite.
    #[inline]
    pub fn try_with_sqrt_information(
        self,
        sqrt_information: Matrix<S, 2, 2>,
    ) -> Result<Self, CameraError> {
        if !sqrt_information.max_abs().is_finite() {
            return Err(CameraError::NonFinite);
        }
        Ok(Self { sqrt_information, ..self })
    }

    /// The whitened residual, retaining the rounding error of the principal point
    /// addition even if the projected pixel rounds to the measurement.
    ///
    /// # Errors
    /// Returns the errors of [`Pinhole::project`] or [`CameraError::NonFinite`] for
    /// overflow in the residual.
    ///
    /// # Panics
    /// If a variable belongs to a different problem.
    #[inline]
    pub fn try_residual(&self, x: &Values<S>) -> Result<Vector<S, 2>, CameraError> {
        let point = camera_point(x[self.camera_from_world].group(), x[self.point]);
        let camera = x[self.camera];
        let residual = if camera.within_scalar_range(point)? {
            camera.image::<S>(point)?.residual(camera.principal_point, self.measured)
        } else {
            camera.image::<Scaled<S>>(point)?.residual(camera.principal_point, self.measured)
        };
        finite(self.sqrt_information * residual)
    }
}

impl<S: Scalar, P: ControlPoint<Se3<S>, 6>> Factor<S, 2> for Reprojection<S, P> {
    fn keys(&self) -> impl Keys {
        (self.camera, self.camera_from_world, self.point)
    }

    #[inline]
    fn residual(&self, x: &Values<S>) -> Vector<S, 2> {
        match self.try_residual(x) {
            Ok(residual) => residual,
            Err(_) => Vector([S::lit(f64::NAN); 2]),
        }
    }

    /// `J_pose = W Dπ [R, −R[P]×]`. The first three columns also give `J_point`.
    #[inline]
    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 2>) {
        let pose = x[self.camera_from_world].group();
        let point = x[self.point];
        let Ok(projection) = x[self.camera].projection(camera_point(pose, point)) else {
            let nan = S::lit(f64::NAN);
            j.set(self.camera, Matrix([[nan; 9]; 2]));
            j.set(self.camera_from_world, Matrix([[nan; 6]; 2]));
            j.set(self.point, Matrix([[nan; 3]; 2]));
            return;
        };
        let pose_jacobian =
            self.sqrt_information * projection.point_jacobian * point_jacobian(&pose, point);
        j.set(self.camera, self.sqrt_information * projection.intrinsics_jacobian);
        j.set(self.camera_from_world, pose_jacobian);
        j.set(self.point, pose_jacobian.block(0, 0));
    }
}

/// `RP + t` in camera coordinates. Form each component in a single compensated
/// dot product so a large rotation term can also cancel against the translation.
#[inline]
fn camera_point<S: Scalar>(camera_from_world: Se3<S>, point: Vec3<S>) -> Vec3<S> {
    let transform = camera_from_world.to_matrix();
    let [x, y, z] = point.0;
    let homogeneous = Vector([x, y, z, S::ONE]);
    Vec3::from_fn(|i| compensated_dot(Vector(transform[i]), homogeneous))
}

#[inline]
fn finite<S: Scalar, const N: usize>(v: Vector<S, N>) -> Result<Vector<S, N>, CameraError> {
    if v.is_finite() { Ok(v) } else { Err(CameraError::NonFinite) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_scaled_projection_agree_at_the_range_limits() {
        fn check<S: Scalar>() {
            let lower = S::MIN_POSITIVE.sqrt().sqrt().sqrt().sqrt();
            let upper = S::ONE / lower;
            let coefficient = (S::TWO * lower).squared();
            let large = S::ONE / coefficient;
            let camera = Pinhole::try_new(large, coefficient, S::HALF, S::ONE / S::EPSILON)
                .unwrap()
                .try_with_distortion(
                    Vec3::new(-coefficient, S::ONE, large),
                    Vector([-large, coefficient]),
                )
                .unwrap();
            for point in [
                Vec3::new(upper, -upper, S::ONE),
                Vec3::new(lower, -lower, S::ONE),
                Vec3::new(lower, S::ZERO, lower),
                Vec3::new(S::ZERO, -upper, upper),
            ] {
                assert!(camera.within_scalar_range(point).unwrap());
                let scaled = camera.derivatives::<Scaled<S>>(point).unwrap();
                assert_eq!(camera.linearize(point).unwrap(), scaled);
                let center = camera.principal_point();
                let pixel = camera.project(point).unwrap();
                assert_eq!(pixel, scaled.pixel());
                assert_eq!(
                    camera.image::<S>(point).unwrap().residual(center, pixel),
                    camera.image::<Scaled<S>>(point).unwrap().residual(center, pixel),
                );
            }
        }
        check::<f32>();
        check::<f64>();
    }
}
