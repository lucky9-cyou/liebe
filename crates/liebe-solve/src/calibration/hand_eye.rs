//! Hand–eye and robot–world calibration on SE(3).

use core::fmt;

use liebe::linalg::compensated_dot;
use liebe::{LieGroup, LieJacobian, Manifold, Mat3, Matrix, Scalar, Se3, So3, Vec3, Vector};

use crate::global::{binary_scale, symmetric_eigen};
use crate::{
    Factor, Jacobians, Key, Keys, LevenbergMarquardt, LmOptions, LmSummary, Problem, Values, VarId,
};

/// Why the hand–eye initializer could not estimate a rigid transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandEyeError {
    /// Fewer than two motion pairs or three pose pairs.
    TooFewPairs,
    /// A measurement or part of the estimate is not finite.
    NonFinite,
    /// The rotational relaxation or translation solve is numerically ambiguous.
    Degenerate,
}

impl fmt::Display for HandEyeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooFewPairs => "hand–eye calibration needs two motion pairs or three pose pairs",
            Self::NonFinite => "non-finite hand–eye measurement or estimate",
            Self::Degenerate => "motions do not determine a reliable hand–eye estimate",
        })
    }
}

impl core::error::Error for HandEyeError {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Equation {
    AxXb,
    AxYb,
}

/// A closed-form estimate of `X` in `AX = XB` or `(X, Y)` in `AX = YB`.
///
/// Each observation is a synchronized pair `(A, B)`. Rotation matrices avoid
/// the quaternion sign ambiguity at half turns. The initializer computes the
/// small eigensystem and translation least squares in `f64`, then returns to
/// the input precision for [`refine`](Self::refine).
///
/// Both initializers determine rotations before translations. The rotation
/// measurements alone must select a unique solution to the linear relaxation.
/// The rank checks detect numerical degeneracy. They cannot distinguish small
/// physical motions from measurement noise. For angular excitation `α` and
/// translation scale `L` of `B` (centered for absolute poses), roundoff can
/// perturb the estimated translation by `O(ε L / α²)`.
///
/// With `A = base_from_hand` and `B = world_from_camera`, the unknowns are
/// `X = hand_from_camera` and `Y = base_from_world`.
///
/// ```
/// use liebe::{LieGroup, Se3, So3, Vec3};
/// use liebe_solve::{calibration::HandEye, LmOptions};
///
/// let hand_from_camera = Se3::from_translation(Vec3::new(0.1, 0.0, -0.2));
/// let base_from_world = Se3::from_rotation(So3::exp(Vec3::new(0.4, -0.6, 0.2)));
/// let poses = [Vec3::zeros(), Vec3::unit(0), Vec3::unit(1)].map(|omega| {
///     let base_from_hand = Se3::from_rotation(So3::exp(omega));
///     let world_from_camera = base_from_world.inverse() * base_from_hand * hand_from_camera;
///     (base_from_hand, world_from_camera)
/// });
/// let mut fit = HandEye::ax_yb(&poses)?;
/// let summary = fit.refine(&LmOptions::default());
/// assert!(summary.converged());
/// assert!((hand_from_camera.inverse() * fit.x()).log().norm() < 1e-12);
/// assert!((base_from_world.inverse() * fit.y().unwrap()).log().norm() < 1e-12);
/// # Ok::<(), liebe_solve::calibration::HandEyeError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct HandEye<'a, S: Scalar> {
    pairs: &'a [(Se3<S>, Se3<S>)],
    x: Se3<S>,
    y: Option<Se3<S>>,
}

impl<'a, S: Scalar> HandEye<'a, S> {
    /// Solves `Aᵢ X = X Bᵢ` from pairs of **relative motions**.
    ///
    /// Starting with absolute poses `(Aᵢ, Bᵢ)` in [`Self::ax_yb`], supply
    /// `(Aᵢ⁻¹ Aⱼ, Bᵢ⁻¹ Bⱼ)` for the same ordered pairs of instants.
    ///
    /// ```
    /// use liebe::{LieGroup, Se3, So3, Vec3};
    /// use liebe_solve::calibration::HandEye;
    ///
    /// let hand_from_camera = Se3::from_translation(Vec3::new(0.1, -0.2, 0.3));
    /// let motions = [Vec3::unit(0), Vec3::unit(1)].map(|axis| {
    ///     let hand_motion = Se3::from_rotation(So3::exp(axis));
    ///     let camera_motion = hand_from_camera.inverse() * hand_motion * hand_from_camera;
    ///     (hand_motion, camera_motion)
    /// });
    /// let fit = HandEye::ax_xb(&motions)?;
    /// assert!((hand_from_camera.inverse() * fit.x()).log().norm() < 1e-12);
    /// assert!(fit.y().is_none());
    /// # Ok::<(), liebe_solve::calibration::HandEyeError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`HandEyeError`] for fewer than two pairs, non-finite values,
    /// or insufficient excitation, e.g. rotations about parallel axes.
    pub fn ax_xb(motions: &'a [(Se3<S>, Se3<S>)]) -> Result<Self, HandEyeError> {
        Self::initialize(motions, Equation::AxXb)
    }

    /// Solves `Aᵢ X = Y Bᵢ` from pairs of **absolute poses**.
    ///
    /// Centering eliminates `Y` in both least-squares problems. All poses
    /// have equal weight, with no need to choose a reference observation.
    ///
    /// # Errors
    ///
    /// Returns [`HandEyeError`] for fewer than three pairs, non-finite values,
    /// or ambiguous relative rotations or translations.
    pub fn ax_yb(poses: &'a [(Se3<S>, Se3<S>)]) -> Result<Self, HandEyeError> {
        Self::initialize(poses, Equation::AxYb)
    }

    /// The current estimate of `X`.
    pub const fn x(&self) -> Se3<S> {
        self.x
    }

    /// The current estimate of `Y` for `AX = YB`, or `None` for `AX = XB`.
    pub const fn y(&self) -> Option<Se3<S>> {
        self.y
    }

    /// Minimizes `½ Σ ‖log((Y Bᵢ)⁻¹ Aᵢ X)‖²` from the current estimate.
    ///
    /// For [`Self::ax_xb`], `Y` is the same variable as `X`. Translation uses
    /// the input length unit and rotation uses radians. The best iterate is
    /// retained even when [`LmSummary::converged`] is false. Convergence only
    /// tests the stopping criteria, so weak excitation may still limit accuracy.
    pub fn refine(&mut self, options: &LmOptions<S>) -> LmSummary<S> {
        let mut problem = Problem::new();
        let x = problem.add_variable(self.x);
        let y = self.y.map_or(x, |pose| problem.add_variable(pose));
        for &(a, b) in self.pairs {
            problem.add_factor(HandEyeFactor::new(x, y, a, b));
        }
        let summary = LevenbergMarquardt::new(*options).solve(&mut problem);
        self.x = problem[x];
        self.y = self.y.map(|_| problem[y]);
        summary
    }

    fn initialize(pairs: &'a [(Se3<S>, Se3<S>)], equation: Equation) -> Result<Self, HandEyeError> {
        let minimum = if equation == Equation::AxXb { 2 } else { 3 };
        if pairs.len() < minimum {
            return Err(HandEyeError::TooFewPairs);
        }
        for &(a, b) in pairs {
            if !finite(a) || !finite(b) {
                return Err(HandEyeError::NonFinite);
            }
        }
        let (rx, ry) = rotations(pairs, equation)?;
        let (tx, ty) = translations(pairs, equation, ry)?;
        let pose = |r: Mat3<f64>, t: Vec3<f64>| {
            let r = Matrix(r.0.map(|row| row.map(S::lit)));
            let motion = Se3::new(So3::from_matrix(&r), Vector(t.0.map(S::lit)));
            finite(motion).then_some(motion).ok_or(HandEyeError::NonFinite)
        };
        let x = pose(rx, tx)?;
        let y = if equation == Equation::AxYb { Some(pose(ry, ty)?) } else { None };
        Ok(Self { pairs, x, y })
    }
}

fn finite<S: Scalar>(pose: Se3<S>) -> bool {
    pose.to_matrix().max_abs().is_finite()
}

fn rotation<S: Scalar>(pose: &Se3<S>) -> Mat3<f64> {
    Matrix(pose.rotation().to_matrix().0.map(|row| row.map(S::to_f64)))
}

/// Allow a few dozen ulp per reading for rotation products and centering.
const ROTATION_ROUNDOFF_ULPS: f64 = 64.0;

/// A relative rank test plus the rounding energy when measurements nearly coincide.
fn rank_threshold<S: Scalar>(n: usize, largest: f64) -> f64 {
    let epsilon = S::EPSILON.to_f64();
    epsilon.sqrt() * largest + n as f64 * (ROTATION_ROUNDOFF_ULPS * epsilon).powi(2)
}

/// `K vec(Z) = vec(R_A Z R_Bᵀ)` with row-major vectorization.
fn kronecker<S: Scalar>((a, b): &(Se3<S>, Se3<S>)) -> Matrix<f64, 9, 9> {
    let (a, b) = (rotation(a), rotation(b));
    Matrix::from_fn(|i, j| a[i / 3][j / 3] * b[i % 3][j % 3])
}

/// `min Σ ‖(Kᵢ − P)z‖²` subject to `‖z‖ = 1`. In the two-pose problem,
/// eliminating the right-hand matrix gives `vec(Y) = mean(Kᵢ) z`.
fn rotations<S: Scalar>(
    pairs: &[(Se3<S>, Se3<S>)],
    equation: Equation,
) -> Result<(Mat3<f64>, Mat3<f64>), HandEyeError> {
    let projection = match equation {
        Equation::AxXb => Matrix::identity(),
        Equation::AxYb => {
            // A running mean preserves a constant sequence exactly. Summing repeated
            // poses before dividing can create an artificial spectral gap.
            let mut mean = Matrix::zeros();
            for (i, k) in pairs.iter().map(kronecker).enumerate() {
                mean += (k - mean) * (1.0 / (i + 1) as f64);
            }
            mean
        }
    };
    let mut normal = Matrix::zeros();
    for k in pairs.iter().map(kronecker) {
        let d = k - projection;
        normal += d.transpose() * d;
    }
    let (values, vectors) = symmetric_eigen(normal.as_flattened(), 9);
    if values[1] - values[0] <= rank_threshold::<S>(pairs.len(), values[8]) {
        return Err(HandEyeError::Degenerate);
    }
    // Both signs minimize the quadratic. Only one can represent a proper rotation.
    let x = Mat3::from_fn(|i, j| vectors[(3 * i + j) * 9]);
    let rx = project::<S>(x * 1.0_f64.copysign(x.determinant()))?;
    let ry = match equation {
        Equation::AxXb => rx,
        Equation::AxYb => {
            let y = projection * Vector::from_fn(|i| rx[i / 3][i % 3]);
            project::<S>(Mat3::from_fn(|i, j| y[3 * i + j]))?
        }
    };
    Ok((rx, ry))
}

/// `UVᵀ` from a nonsingular, positively oriented `UΣVᵀ`.
fn project<S: Scalar>(matrix: Mat3<f64>) -> Result<Mat3<f64>, HandEyeError> {
    let svd = matrix.svd();
    let rotation = svd.u() * svd.v().transpose();
    let sigma = svd.sigma();
    // A vanishing singular direction makes the sign of the relaxed solution unreliable.
    if sigma[2] <= S::EPSILON.to_f64().sqrt() * sigma[0] || rotation.determinant() < 0.0 {
        return Err(HandEyeError::Degenerate);
    }
    Ok(rotation)
}

fn translation<S: Scalar>(pose: &Se3<S>) -> Vec3<f64> {
    Vector(pose.translation().0.map(S::to_f64))
}

/// Local origins and one length unit for both streams. Taking differences
/// first keeps a large, constant world offset out of the choice of unit.
fn translation_frame<S: Scalar>(
    pairs: &[(Se3<S>, Se3<S>)],
    equation: Equation,
    ry: Mat3<f64>,
) -> (Vec3<f64>, Vec3<f64>, f64) {
    let (a0, b0) = match equation {
        Equation::AxXb => (Vec3::zeros(), Vec3::zeros()),
        Equation::AxYb => (translation(&pairs[0].0), translation(&pairs[0].1)),
    };
    let offsets = pairs.iter().flat_map(|(a, b)| [translation(a) - a0, translation(b) - b0]);
    let unit = binary_scale(offsets.flat_map(|t| t.0));
    if unit.is_finite() && (a0 - ry * b0).is_finite() {
        (a0, b0, unit)
    } else {
        // Opposite finite readings can differ by more than f64::MAX.
        // Use the unshifted readings in units of 2¹⁰²², each component below 4.
        (Vec3::zeros(), Vec3::zeros(), f64::MIN_POSITIVE.recip())
    }
}

/// `(R_Aᵢ − I)t_X = dᵢ` or `R_Aᵢ t_X − t_Y = dᵢ`, with `dᵢ = R_Y t_Bᵢ − t_Aᵢ`.
fn translations<S: Scalar>(
    pairs: &[(Se3<S>, Se3<S>)],
    equation: Equation,
    ry: Mat3<f64>,
) -> Result<(Vec3<f64>, Vec3<f64>), HandEyeError> {
    let (a0, b0, unit) = translation_frame(pairs, equation, ry);
    let rows = pairs.iter().map(|(a, b)| {
        let ta = (translation(a) - a0) * unit.recip();
        let tb = (translation(b) - b0) * unit.recip();
        (rotation(a), ry * tb - ta, tb)
    });
    let mut center = Mat3::identity();
    let mut offset = Vec3::zeros();
    let mut mean_b = Vec3::zeros();
    if equation == Equation::AxYb {
        center = Mat3::zeros();
        for (i, (r, d, tb)) in rows.clone().enumerate() {
            let weight = 1.0 / (i + 1) as f64;
            center += (r - center) * weight;
            offset += (d - offset) * weight;
            mean_b += (tb - mean_b) * weight;
        }
    }
    let mut normal = Mat3::zeros();
    let mut rhs = Vec3::zeros();
    let mut energy_b = 0.0;
    for (r, d, tb) in rows {
        energy_b += (tb - mean_b).norm_squared();
        let design = r - center;
        normal += design.transpose() * design;
        rhs += design.transpose() * (d - offset);
    }
    let svd = normal.svd();
    let sigma = svd.sigma();
    if sigma[2] <= rank_threshold::<S>(pairs.len(), sigma[0]) {
        return Err(HandEyeError::Degenerate);
    }
    let tx = svd.v() * (svd.u().transpose() * rhs).zip_map(sigma, |c, s| c / s);
    // Rotation and translation each amplify roundoff by about 1/α.
    // Below α² = ε even a unit-scale reading can mask the entire lever arm.
    let n = pairs.len() as f64;
    let alpha_sq = sigma[2] / n;
    let epsilon = S::EPSILON.to_f64();
    if alpha_sq <= epsilon
        && alpha_sq * tx.norm() < ROTATION_ROUNDOFF_ULPS * epsilon * (energy_b / n).sqrt()
    {
        return Err(HandEyeError::Degenerate);
    }
    // A fused multiply-add restores the units and origins in one rounding,
    // even when the unshifted result alone would overflow.
    let ty = (center * tx - offset).zip_map(a0 - ry * b0, |t, origin| t.mul_add(unit, origin));
    Ok((tx * unit, ty))
}

/// `r = log((Y B)⁻¹ A X)`, one hand–eye measurement for a [`Problem`].
///
/// If the two sides nearly cancel, a compensated translation difference
/// preserves small offsets still present in the input poses.
///
/// Use [`Problem::add_robust_factor`] to fit observations with outliers.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct HandEyeFactor<S: Scalar> {
    x: VarId<Se3<S>>,
    y: VarId<Se3<S>>,
    a: Se3<S>,
    b: Se3<S>,
}

impl<S: Scalar> HandEyeFactor<S> {
    /// The measurement `AX ≈ YB` on two pose variables. Pass `x` twice for `AX ≈ XB`.
    pub const fn new(x: VarId<Se3<S>>, y: VarId<Se3<S>>, a: Se3<S>, b: Se3<S>) -> Self {
        Self { x, y, a, b }
    }
}

/// `t_A + R_A t_X − t_Y − R_Y t_B` when cancellation threatens half the
/// significant digits. Keep the rotation products inside each dot product.
fn compensated_difference<S: Scalar>(
    a: Se3<S>,
    x: Se3<S>,
    y: Se3<S>,
    b: Se3<S>,
) -> Option<Vec3<S>> {
    let (ta, ty) = (a.translation(), y.translation());
    let (ra, ry) = (a.rotation().to_matrix(), y.rotation().to_matrix());
    let [xx, xy, xz] = x.translation().0;
    let [bx, by, bz] = b.translation().0;
    let t = Vector([S::ONE, S::ONE, xx, xy, xz, bx, by, bz]);
    let row = |i: usize| {
        let [ax, ay, az] = ra[i];
        let [yx, yy, yz] = ry[i];
        Vector([ta[i], -ty[i], ax, ay, az, -yx, -yy, -yz])
    };
    let cancellation = (0..3).any(|i| {
        let r = row(i);
        let bound = r.map(S::abs).dot(&t.map(S::abs));
        !bound.is_finite() || r.dot(&t).abs() < S::EPSILON.sqrt() * bound
    });
    cancellation.then(|| {
        Vec3::from_fn(|i| {
            let r = row(i);
            let d = compensated_dot(r, t);
            if d.is_finite() {
                return d;
            }
            // Allow for eight terms and rounding in the rotation entries.
            let unit = S::lit(16.0);
            compensated_dot(r, t * (S::ONE / unit)) * unit
        })
    })
}

struct PoseKeys(Key, Key);

impl Keys for PoseKeys {
    fn for_each_key(self, mut f: impl FnMut(Key)) {
        f(self.0);
        if self.1 != self.0 {
            f(self.1);
        }
    }
}

impl<S: Scalar> Factor<S, 6> for HandEyeFactor<S> {
    fn keys(&self) -> impl Keys {
        PoseKeys(self.x.key(), self.y.key())
    }

    fn residual(&self, values: &Values<S>) -> Vector<S, 6> {
        let (x, y) = (values[self.x], values[self.y]);
        if let Some(d) = compensated_difference(self.a, x, y, self.b) {
            let inverse = (y.rotation() * self.b.rotation()).inverse();
            let rotation = inverse * (self.a.rotation() * x.rotation());
            // The quaternion action can double a component before cancellation.
            return Se3::new(rotation, inverse.to_matrix() * d).log();
        }
        (self.a * x).boxminus(&(y * self.b))
    }

    /// `J_X = J_r⁻¹(r)`, `J_Y = −J_l⁻¹(r) Ad_{B⁻¹}`. Shared keys accumulate both paths.
    fn jacobians(&self, values: &Values<S>, j: &mut Jacobians<'_, S, 6>) {
        let r = self.residual(values);
        j.set(self.x, Se3::right_jacobian_inv(r));
        j.add(self.y, -Se3::left_jacobian_inv(r) * self.b.inverse().adjoint());
    }
}
