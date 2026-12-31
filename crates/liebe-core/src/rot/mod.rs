//! Continuous rotation representations for learning, with analytic VJPs (§3.5).
//!
//! `SO(3)` has no continuous embedding in `ℝ⁴` or below, so networks should regress one of:
//! - [`Rot6D`]: the first two columns `[a₁; a₂]` of `R`, orthonormalized by Gram–Schmidt;
//! - [`Rot9D`]: a full 3 × 3 matrix `M`, projected to the closest rotation through the SVD.
//!
//! Both expose `to_matrix` for the forward map and `vjp` for the backward map
//! `∂L/∂R ↦ ∂L/∂input`. For [`Rot6D`], scaling either column by a positive factor leaves
//! the rotation unchanged and scales the corresponding gradient by the reciprocal.
//! The fallback for a zero first column or a parallel second column has zero derivative.
//! [`Rot9D`] limits gradient amplification near non-unique projections, including rank-one
//! matrices and `σ₂ = σ₃` with `det M < 0`. At a discontinuity the VJP has no derivative
//! interpretation. As usual, components outside the scalar's range can overflow.

mod svd;

use core::ops::{Add, Mul};

pub use svd::Svd3;
use svd::orthonormal_to;

use crate::Scalar;
use crate::linalg::{Mat3, Vec3, Vector};

/// The 6D representation stores two unnormalized columns `[a₁; a₂]` of a rotation matrix.
///
/// ```
/// use liebe_core::{Rot6D, Vec3};
///
/// let columns = Rot6D::new(Vec3::new(0.0, 2.0, 0.0), Vec3::new(-1.0, 1.0, 0.0));
/// let rotation = columns.to_matrix();
/// assert_eq!(rotation.column(0), Vec3::new(0.0, 1.0, 0.0));
/// assert_eq!(rotation.column(1), Vec3::new(-1.0, 0.0, 0.0));
/// assert_eq!(rotation.determinant(), 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[repr(transparent)]
pub struct Rot6D<S: Scalar>(Vector<S, 6>);

/// The 9D representation projects an arbitrary 3 × 3 matrix onto `SO(3)`.
///
/// ```
/// use liebe_core::{Mat3, Rot9D, Vec3};
///
/// let scaled = Mat3::diagonal(&Vec3::new(3.0, 2.0, -1.0));
/// let projection = Rot9D::from_matrix(&scaled).project();
/// assert_eq!(projection.rotation(), Mat3::identity());
///
/// // Reuse the same SVD to differentiate the projected trace.
/// assert_eq!(projection.vjp(&Mat3::identity()), Mat3::zeros());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[repr(transparent)]
pub struct Rot9D<S: Scalar>(Mat3<S>);

/// The result of [`Rot9D::project`], kept so the backward pass reuses the forward SVD.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Projection<S: Scalar> {
    rotation: Mat3<S>,
    v: Mat3<S>,
    /// Signed singular values of `input_scale · M`.
    sigma: Vec3<S>,
    input_scale: S,
}

/// Intermediate Gram–Schmidt quantities shared by the forward and backward passes.
struct GramSchmidt<S: Scalar> {
    /// Column multipliers. All lengths and projections below use the scaled columns.
    scale1: S,
    scale2: S,
    a2: Vec3<S>,
    b1: Vec3<S>,
    b2: Vec3<S>,
    /// `1/‖a₁‖`, or `0` where `b₁` came from the degenerate fallback.
    inv_n1: S,
    /// `1/‖a₂ − ⟨b₁, a₂⟩ b₁‖`, or `0` where `b₂` came from the degenerate fallback.
    inv_n2: S,
}

impl<S: Scalar> Rot6D<S> {
    /// `[a₁; a₂]` from two columns.
    #[inline]
    pub const fn new(a1: Vec3<S>, a2: Vec3<S>) -> Self {
        Self(Vector::concat(a1, a2))
    }

    /// Stores the two columns stacked as `[a₁; a₂]` without normalization.
    #[inline]
    pub const fn from_vector(columns: Vector<S, 6>) -> Self {
        Self(columns)
    }

    /// The original `[a₁; a₂]` before Gram–Schmidt orthonormalization.
    #[inline]
    pub const fn input(&self) -> Vector<S, 6> {
        self.0
    }

    /// The first two columns of the rotation `r`.
    #[inline]
    pub fn from_matrix(r: &Mat3<S>) -> Self {
        Self::new(r.column(0), r.column(1))
    }

    /// `R = [b₁, b₂, b₁ × b₂]` with `b₁ = a₁/‖a₁‖` and `b₂ ∝ a₂ − ⟨b₁, a₂⟩ b₁`.
    #[inline]
    pub fn to_matrix(&self) -> Mat3<S> {
        let GramSchmidt { b1, b2, .. } = self.gram_schmidt();
        Mat3::from_columns(&b1, &b2, &b1.cross(&b2))
    }

    /// The vector–Jacobian product `∂L/∂[a₁; a₂]` given `G = ∂L/∂R`.
    ///
    /// Back-propagates `b₃ = b₁ × b₂`, then the two normalizations and the projection.
    pub fn vjp(&self, grad: &Mat3<S>) -> Vector<S, 6> {
        let GramSchmidt { scale1, scale2, a2, b1, b2, inv_n1, inv_n2 } = self.gram_schmidt();
        with_scaled_gradient(grad, |grad, grad_scale| {
            let [g1, g2, g3] = [0, 1, 2].map(|j| grad.column(j));

            let g_b2 = g2 + g3.cross(&b1);
            let g_u2 = normalize_vjp(&b2, inv_n2, &g_b2);
            let along = b1.dot(&g_u2);
            let g_a2 = g_u2 - b1 * along;
            let g_b1 = g1 + b2.cross(&g3) - a2 * along - g_u2 * b1.dot(&a2);
            let g_a1 = normalize_vjp(&b1, inv_n1, &g_b1);

            Self::new(restore_vjp(g_a1, scale1, grad_scale), restore_vjp(g_a2, scale2, grad_scale))
                .input()
        })
    }

    /// Gram–Schmidt with the degeneracy guards: `b₁ = e₁` when `a₁ = 0`, and `b₂` from the
    /// axis least parallel to `b₁` when `a₂ ∥ a₁` to within `ε‖a₂‖`.
    ///
    /// Both guards are invariant under positive rescaling of either column. NaN inputs
    /// fall through the guards and propagate.
    #[inline]
    fn gram_schmidt(&self) -> GramSchmidt<S> {
        let (a1, a2) = (self.0.segment::<3>(0), self.0.segment::<3>(3));

        // Scale before projecting: even a unit b₁ can overflow ⟨b₁, a₂⟩ or round
        // a subnormal projection away. The two columns can differ by the full range.
        let (scale1, scale2) = (a1.inverse_binary_scale(), a2.inverse_binary_scale());
        let (a1, a2) = (a1 * scale1, a2 * scale2);
        let (b1, inv_n1) = direction(a1, S::ZERO, || Vec3::unit(0));

        // Project twice: one pass leaves `~ε‖a₂‖/‖u₂‖` of `b₁` behind when `a₂ ∥ a₁`.
        let u2 = a2 - b1 * b1.dot(&a2);
        let u2 = u2 - b1 * b1.dot(&u2);
        let (b2, inv_n2) = direction(u2, S::EPSILON * a2.norm(), || orthonormal_to(&b1));

        GramSchmidt { scale1, scale2, a2, b1, b2, inv_n1, inv_n2 }
    }
}

/// `(v/‖v‖, 1/‖v‖)` for a scaled column, with zero derivative on the fallback branch.
#[inline(always)]
fn direction<S: Scalar>(v: Vec3<S>, cutoff: S, fallback: impl FnOnce() -> Vec3<S>) -> (Vec3<S>, S) {
    let norm = v.norm();
    if norm <= cutoff {
        return (fallback(), S::ZERO);
    }
    let inv_norm = S::ONE / norm;
    (v * inv_norm, inv_norm)
}

/// `Jᵀ(G₁ + G₂) = JᵀG₁ + JᵀG₂`. Scale the upstream gradient to keep intermediate
/// products in range, splitting off entries that would underflow at that scale.
#[inline]
fn with_scaled_gradient<S: Scalar, T: Add<Output = T>>(
    grad: &Mat3<S>,
    pullback: impl Fn(Mat3<S>, S) -> T,
) -> T {
    let scale = Vector([grad.max_abs()]).inverse_binary_scale();
    if scale < S::ONE {
        let cutoff = S::MIN_POSITIVE / scale;
        let small = grad.map(|x| if x.abs() < cutoff { x } else { S::ZERO });
        let magnitude = small.max_abs();
        if magnitude > S::ZERO {
            let t = Vector([magnitude]).inverse_binary_scale();
            return pullback((*grad - small) * scale, scale) + pullback(small * t, t);
        }
    }
    pullback(*grad * scale, scale)
}

/// `D f(x)ᵀ G = (s/t) D f(sx)ᵀ (tG)` for a scale-invariant map.
#[inline]
fn restore_vjp<S: Scalar, T: Mul<S, Output = T>>(vjp: T, input_scale: S, grad_scale: S) -> T {
    let ratio = input_scale / grad_scale;
    if ratio.is_finite() && ratio != S::ZERO {
        vjp * ratio
    } else {
        // The powers of two both move in the same direction here. Applying them
        // separately preserves representable derivatives, including exact zeros.
        vjp * input_scale * (S::ONE / grad_scale)
    }
}

/// Backward pass of `b = u / ‖u‖`: `∂L/∂u = (g − b⟨b, g⟩) / ‖u‖`.
///
/// `inv_norm` is `0` where the forward pass used a fallback direction, which does not depend on
/// `u`, so the gradient there is exactly zero rather than an artificially clamped one.
#[inline(always)]
fn normalize_vjp<S: Scalar>(b: &Vec3<S>, inv_norm: S, g: &Vec3<S>) -> Vec3<S> {
    (*g - *b * b.dot(g)) * inv_norm
}

impl<S: Scalar> Rot9D<S> {
    /// Stores an arbitrary `3 × 3` matrix `M` without projection.
    #[inline]
    pub const fn from_matrix(m: &Mat3<S>) -> Self {
        Self(*m)
    }

    /// The original matrix `M` before projection onto `SO(3)`.
    #[inline]
    pub const fn input(&self) -> Mat3<S> {
        self.0
    }

    /// The closest rotation `R = U diag(1, 1, d) Vᵀ`, `d = sgn det(U Vᵀ)`.
    #[inline]
    pub fn to_matrix(&self) -> Mat3<S> {
        self.project().rotation
    }

    /// The vector–Jacobian product `∂L/∂M` given `G = ∂L/∂R`.
    ///
    /// Recomputes the SVD; use [`project`](Self::project) to share it with the forward pass.
    #[inline]
    pub fn vjp(&self, grad: &Mat3<S>) -> Mat3<S> {
        self.project().vjp(grad)
    }

    /// Projects onto `SO(3)`, keeping what the backward pass needs.
    pub fn project(&self) -> Projection<S> {
        let (svd, scale) = self.0.scaled_svd();
        let (u, sigma, v) = (svd.u(), svd.sigma(), svd.v());
        // Retain the scale for large inputs so even sums of singular values fit.
        // For small inputs restore the original units of the absolute VJP floor.
        let (sigma, input_scale) =
            if scale > S::ONE { (sigma, S::ONE / scale) } else { (sigma * scale, S::ONE) };
        let d = S::ONE.copysign(u.determinant() * v.determinant());
        let flip = Mat3::diagonal(&Vector([S::ONE, S::ONE, d]));
        Projection {
            rotation: u * flip * v.transpose(),
            v,
            sigma: Vector([sigma[0], sigma[1], d * sigma[2]]),
            input_scale,
        }
    }
}

impl<S: Scalar> Projection<S> {
    /// The projected rotation `R`.
    #[inline]
    pub const fn rotation(&self) -> Mat3<S> {
        self.rotation
    }

    /// `∂L/∂M = R V Ω Vᵀ`, where `Ω` solves `Σ̃Ω + ΩΣ̃ = 2 Vᵀ K V` for the skew part
    /// `K = ½(RᵀG − GᵀR)` of the upstream gradient:
    /// `Ωᵢⱼ = 2 (VᵀKV)ᵢⱼ / max(σ̃ᵢ + σ̃ⱼ, ε)`, `Ωᵢᵢ = 0`.
    ///
    /// The clamp `ε = √ε_mach · max(σ₁, 1)` bounds the gradient at the cut locus.
    pub fn vjp(&self, grad: &Mat3<S>) -> Mat3<S> {
        let Self { rotation: r, v, sigma, input_scale } = *self;
        with_scaled_gradient(grad, |grad, grad_scale| {
            let rt_g = r.transpose() * grad;
            let k = v.transpose() * ((rt_g - rt_g.transpose()) * S::HALF) * v;
            let floor = S::EPSILON.sqrt() * Vector([sigma[0], input_scale]).max_abs();
            let omega = Mat3::from_fn(|i, j| {
                let sum = sigma[i] + sigma[j];
                let denominator = if sum < floor || floor.is_nan() { floor } else { sum };
                if i == j { S::ZERO } else { S::TWO * k[i][j] / denominator }
            });
            restore_vjp(r * v * omega * v.transpose(), input_scale, grad_scale)
        })
    }
}
