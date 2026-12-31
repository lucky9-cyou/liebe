//! Spline factors: residuals of observations at one instant, as functions of
//! the four control points of the segment holding that instant.
//!
//! Every factor stores its normalized time `u` and knot spacing, so building
//! the segment from the current control points is all evaluation needs.

use liebe::spline::{Segment, Weights};
use liebe_core::{LieGroup, Matrix, Scalar, So3, Vec3, Vector};

use super::group::{Real, SplineGroup};
use crate::factor::{Factor, Jacobians, Keys};
use crate::values::{Values, VarId};

/// The four control points of one segment.
pub(crate) type Window<M> = [VarId<M>; 4];

/// The current values of a window.
#[inline(always)]
fn read<M: crate::Manifold>(x: &Values<M::Scalar>, window: &Window<M>) -> [M; 4] {
    window.map(|id| x[id])
}

/// `W log(T̄⁻¹ T(t))`: a pose observation with the right-invariant residual.
pub(crate) struct Pose<G: SplineGroup<DOF>, const DOF: usize> {
    pub window: Window<G>,
    pub u: Real<G, DOF>,
    pub measured_inverse: G,
    pub sqrt_information: Matrix<Real<G, DOF>, DOF, DOF>,
}

impl<G: SplineGroup<DOF>, const DOF: usize> Pose<G, DOF> {
    #[inline]
    fn error(&self, pose: G) -> Vector<Real<G, DOF>, DOF> {
        (self.measured_inverse * pose).log()
    }
}

impl<G: SplineGroup<DOF>, const DOF: usize> Factor<Real<G, DOF>, DOF> for Pose<G, DOF> {
    fn keys(&self) -> impl Keys {
        self.window
    }

    fn residual(&self, x: &Values<Real<G, DOF>>) -> Vector<Real<G, DOF>, DOF> {
        self.sqrt_information
            * self.error(Segment::from_points(read(x, &self.window)).evaluate(self.u))
    }

    /// `∂r/∂δₖ = W J_r⁻¹(e) ∂T/∂δₖ`.
    fn jacobians(&self, x: &Values<Real<G, DOF>>, j: &mut Jacobians<'_, Real<G, DOF>, DOF>) {
        let linear = G::linearize(read(x, &self.window), self.u);
        let chain = self.sqrt_information * G::right_jacobian_inv(self.error(linear.pose));
        for (id, block) in self.window.iter().zip(linear.jacobians) {
            j.set(*id, chain * block);
        }
    }
}

/// Which time derivative of the trajectory a [`Motion`] factor observes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Derivative {
    /// The body velocity `ξ_b`.
    Velocity,
    /// The body acceleration `ξ̇_b`.
    Acceleration,
}

/// `H ξ − z` for the body velocity or acceleration `ξ` at one instant: a linear,
/// already whitened observation such as a gyroscope (`H` picks the angular rows)
/// or a smoothness prior (`H = √w I`, `z = 0`).
pub(crate) struct Motion<G: SplineGroup<DOF>, const DOF: usize, const R: usize> {
    pub window: Window<G>,
    pub u: Real<G, DOF>,
    pub step: Real<G, DOF>,
    pub derivative: Derivative,
    pub h: Matrix<Real<G, DOF>, R, DOF>,
    pub z: Vector<Real<G, DOF>, R>,
}

impl<G: SplineGroup<DOF>, const DOF: usize, const R: usize> Factor<Real<G, DOF>, R>
    for Motion<G, DOF, R>
{
    fn keys(&self) -> impl Keys {
        self.window
    }

    fn residual(&self, x: &Values<Real<G, DOF>>) -> Vector<Real<G, DOF>, R> {
        let sample = Segment::from_points(read(x, &self.window)).sample(self.u, self.step);
        let observed = match self.derivative {
            Derivative::Velocity => sample.velocity,
            Derivative::Acceleration => sample.acceleration,
        };
        self.h * observed - self.z
    }

    fn jacobians(&self, x: &Values<Real<G, DOF>>, j: &mut Jacobians<'_, Real<G, DOF>, R>) {
        let linear = G::linearize_motion(read(x, &self.window), self.u, self.step);
        let blocks = match self.derivative {
            Derivative::Velocity => linear.velocity,
            Derivative::Acceleration => linear.acceleration,
        };
        for (id, block) in self.window.iter().zip(blocks) {
            j.set(*id, self.h * block);
        }
    }
}

/// The attitude and position windows of one segment of a split spline.
#[derive(Clone, Copy)]
pub(crate) struct SplitWindow<S: Scalar> {
    pub rotations: Window<So3<S>>,
    pub positions: Window<Vec3<S>>,
    pub u: S,
    pub step: S,
}

impl<S: Scalar> SplitWindow<S> {
    #[inline(always)]
    fn keys(&self) -> impl Keys {
        (self.rotations, self.positions)
    }

    #[inline(always)]
    fn segment(&self, x: &Values<S>) -> Segment<So3<S>, 3> {
        Segment::from_points(read(x, &self.rotations))
    }

    #[inline(always)]
    fn weights(&self) -> Weights<S> {
        Weights::at(self.u, self.step)
    }

    /// `Σₖ wₖ pₖ`.
    #[inline(always)]
    fn combine(&self, x: &Values<S>, w: [S; 4]) -> Vec3<S> {
        (0..4).fold(Vec3::zeros(), |sum, k| sum + x[self.positions[k]] * w[k])
    }
}

/// `W [p(t) − p̄; log(R̄⁻¹ R(t))]` on a split spline, tangent order `[v; ω]`.
pub(crate) struct SplitPose<S: Scalar> {
    pub window: SplitWindow<S>,
    pub rotation_inverse: So3<S>,
    pub translation: Vec3<S>,
    pub sqrt_information: Matrix<S, 6, 6>,
}

impl<S: Scalar> Factor<S, 6> for SplitPose<S> {
    fn keys(&self) -> impl Keys {
        self.window.keys()
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 6> {
        let w = &self.window;
        let position = w.combine(x, w.weights().position) - self.translation;
        let attitude = (self.rotation_inverse * w.segment(x).evaluate(w.u)).log();
        self.sqrt_information * stack(position, attitude)
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 6>) {
        let w = &self.window;
        let linear = w.segment(x).linearize(w.u);
        let attitude = So3::right_jacobian_inv((self.rotation_inverse * linear.pose).log());
        let weights = w.weights().position;
        for k in 0..4 {
            j.set(w.rotations[k], self.sqrt_information * below(attitude * linear.jacobians[k]));
            j.set(w.positions[k], self.sqrt_information * above(Matrix::identity() * weights[k]));
        }
    }
}

/// `W (ω_b(t) − ω̄)`: a gyroscope reading.
pub(crate) struct Gyroscope<S: Scalar> {
    pub window: SplitWindow<S>,
    pub measured: Vec3<S>,
    pub sqrt_information: Matrix<S, 3, 3>,
}

impl<S: Scalar> Factor<S, 3> for Gyroscope<S> {
    fn keys(&self) -> impl Keys {
        self.window.rotations
    }

    fn residual(&self, x: &Values<S>) -> Vec3<S> {
        let w = &self.window;
        self.sqrt_information * (w.segment(x).sample(w.u, w.step).velocity - self.measured)
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 3>) {
        let w = &self.window;
        let linear = w.segment(x).linearize_motion(w.u, w.step);
        for k in 0..4 {
            j.set(w.rotations[k], self.sqrt_information * linear.velocity[k]);
        }
    }
}

/// `W (Rᵀ(p̈ − g) − f̄)`: an accelerometer reading of the specific force.
pub(crate) struct Accelerometer<S: Scalar> {
    pub window: SplitWindow<S>,
    pub measured: Vec3<S>,
    pub gravity: Vec3<S>,
    pub sqrt_information: Matrix<S, 3, 3>,
}

impl<S: Scalar> Factor<S, 3> for Accelerometer<S> {
    fn keys(&self) -> impl Keys {
        self.window.keys()
    }

    fn residual(&self, x: &Values<S>) -> Vec3<S> {
        let w = &self.window;
        let attitude = w.segment(x).evaluate(w.u);
        let force = attitude.inverse() * (w.combine(x, w.weights().acceleration) - self.gravity);
        self.sqrt_information * (force - self.measured)
    }

    /// Under `R ↦ R exp(Jδ)`, `Rᵀ ↦ exp(−Jδ) Rᵀ`, so `∂f/∂δ = [f]× J`; and `∂f/∂pₖ = Rᵀ wₖ''`.
    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 3>) {
        let w = &self.window;
        let linear = w.segment(x).linearize(w.u);
        let to_body = linear.pose.inverse();
        let weights = w.weights().acceleration;
        let force = to_body * (w.combine(x, weights) - self.gravity);
        let to_body = to_body.matrix();
        for k in 0..4 {
            j.set(w.rotations[k], self.sqrt_information * force.skew() * linear.jacobians[k]);
            j.set(w.positions[k], self.sqrt_information * to_body * weights[k]);
        }
    }
}

/// `√w [p̈(t); ω̇_b(t)]`: the integrand of the acceleration prior of a split spline.
pub(crate) struct SplitSmoothness<S: Scalar> {
    pub window: SplitWindow<S>,
    pub scale: S,
}

impl<S: Scalar> Factor<S, 6> for SplitSmoothness<S> {
    fn keys(&self) -> impl Keys {
        self.window.keys()
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, 6> {
        let w = &self.window;
        let linear = w.combine(x, w.weights().acceleration);
        let angular = w.segment(x).sample(w.u, w.step).acceleration;
        stack(linear, angular) * self.scale
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, 6>) {
        let w = &self.window;
        let linear = w.segment(x).linearize_motion(w.u, w.step);
        let weights = w.weights().acceleration;
        for k in 0..4 {
            j.set(w.rotations[k], below(linear.acceleration[k] * self.scale));
            j.set(w.positions[k], above(Matrix::identity() * (weights[k] * self.scale)));
        }
    }
}

/// `[a; b]`.
#[inline(always)]
fn stack<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> Vector<S, 6> {
    Vector([a[0], a[1], a[2], b[0], b[1], b[2]])
}

/// `[m; 0]`: a block acting on the translational rows.
#[inline(always)]
fn above<S: Scalar>(m: Matrix<S, 3, 3>) -> Matrix<S, 6, 3> {
    Matrix::from_fn(|r, c| if r < 3 { m[r][c] } else { S::ZERO })
}

/// `[0; m]`: a block acting on the rotational rows.
#[inline(always)]
fn below<S: Scalar>(m: Matrix<S, 3, 3>) -> Matrix<S, 6, 3> {
    Matrix::from_fn(|r, c| if r < 3 { S::ZERO } else { m[r - 3][c] })
}
