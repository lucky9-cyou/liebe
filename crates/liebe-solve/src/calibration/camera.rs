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

use core::fmt;

use liebe::kinematics::task::point_jacobian;
use liebe::spline::ControlPoint;
use liebe::{Manifold, Matrix, Scalar, Se3, Vec3, Vector};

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
struct Image<S> {
    ray: Vector<S, 2>,
    gain: S,
    offset: Vector<S, 2>,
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
        // PositiveScalar updates stay in the normal range. Require a zero step to be identity.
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
        Ok(self.image(point)?.pixel)
    }

    /// `π` and its derivatives with respect to the camera-frame point and intrinsic tangent.
    ///
    /// # Errors
    /// Returns the errors of [`Self::project`] or [`CameraError::NonFinite`] if a derivative
    /// overflows even though the pixel is representable.
    #[inline]
    pub fn linearize(&self, point: Vec3<S>) -> Result<Projection<S>, CameraError> {
        let Image { ray, gain, offset, pixel } = self.image(point)?;
        let [x, y] = ray.0;
        let [_, _, depth] = point.0;
        let [k1, k2, k3] = self.radial.0;
        let s = ray.norm_squared();
        let slope = k1 + s * (S::TWO * k2 + s * S::lit(3.0) * k3);
        let d = self.decentering();
        let distortion = Matrix::identity() * gain
            + (ray.outer(&ray) * slope + ray.outer(&d) + d.outer(&ray)) * S::TWO;

        let focal = Matrix::diagonal(&self.focal_lengths());
        let perspective = Matrix([[S::ONE, S::ZERO, -x], [S::ZERO, S::ONE, -y]]);
        let point_jacobian = (focal * distortion * perspective).map(|entry| entry / depth);

        let radial = ray.outer(&Vec3::new(s, s * s, s * s * s));
        let xy = S::TWO * x * y;
        let tangential = Matrix([[xy, s + S::TWO * x * x], [s + S::TWO * y * y, xy]]);
        let mut intrinsics_jacobian = Matrix::zeros();
        intrinsics_jacobian.set_block(0, 0, &Matrix::diagonal(&offset));
        intrinsics_jacobian.set_block(0, 2, &Matrix::<S, 2, 2>::identity());
        intrinsics_jacobian.set_block(0, 4, &(focal * radial));
        intrinsics_jacobian.set_block(0, 7, &(focal * tangential));
        if !point_jacobian.max_abs().is_finite() || !intrinsics_jacobian.max_abs().is_finite() {
            return Err(CameraError::NonFinite);
        }
        Ok(Projection { pixel, point_jacobian, intrinsics_jacobian })
    }

    /// `d = (p₂,p₁)` puts the decentering coefficients in image-axis order.
    #[inline(always)]
    const fn decentering(&self) -> Vector<S, 2> {
        let [p1, p2] = self.tangential.0;
        Vector([p2, p1])
    }

    /// `π = c + diag(f) (gain · q + s d)`.
    #[inline]
    fn image(&self, point: Vec3<S>) -> Result<Image<S>, CameraError> {
        let [x, y, z] = finite(point)?.0;
        if z <= S::ZERO {
            return Err(CameraError::NonPositiveDepth);
        }
        // Direct division keeps finite ratios even when 1/Z overflows.
        let ray = Vector([x / z, y / z]);
        let (distorted, gain) =
            if self.radial == Vec3::zeros() && self.tangential == Vector::zeros() {
                // Very wide rays need not have a representable squared radius.
                (ray, S::ONE)
            } else {
                let [k1, k2, k3] = self.radial.0;
                let s = ray.norm_squared();
                let d = self.decentering();
                let gain = S::ONE + s * (k1 + s * (k2 + s * k3)) + S::TWO * d.dot(&ray);
                (ray * gain + d * s, gain)
            };
        let offset = self.focal_lengths().zip_map(distorted, |f, q| f * q);
        let pixel = finite(self.principal_point + offset)?;
        Ok(Image { ray, gain, offset, pixel })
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

    /// The whitened residual at the supplied values, with projection diagnostics.
    ///
    /// # Errors
    /// Returns the errors of [`Pinhole::project`] or [`CameraError::NonFinite`] for
    /// overflow in the residual.
    ///
    /// # Panics
    /// If a variable belongs to a different problem.
    #[inline]
    pub fn try_residual(&self, x: &Values<S>) -> Result<Vector<S, 2>, CameraError> {
        let point = x[self.camera_from_world].group() * x[self.point];
        let pixel = x[self.camera].project(point)?;
        finite(self.sqrt_information * (pixel - self.measured))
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
        let Ok(projection) = x[self.camera].linearize(pose * point) else {
            // Even a finite pixel may have an unrepresentable derivative at tiny depth.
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

#[inline]
fn finite<S: Scalar, const N: usize>(v: Vector<S, N>) -> Result<Vector<S, N>, CameraError> {
    if v.iter().all(|x| x.is_finite()) { Ok(v) } else { Err(CameraError::NonFinite) }
}
