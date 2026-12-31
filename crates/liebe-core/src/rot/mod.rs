//! Continuous rotation representations for learning, with analytic VJPs (§3.5).
//!
//! `SO(3)` has no continuous embedding in `ℝ⁴` or below, so networks should regress one of:
//! - [`Rot6D`]: the first two columns `[a₁; a₂]` of `R`, orthonormalized by Gram–Schmidt;
//! - [`Rot9D`]: a full 3 × 3 matrix `M`, projected to the closest rotation through the SVD.
//!
//! Both expose `to_matrix` for the forward map and `vjp` for the backward map
//! `∂L/∂R ↦ ∂L/∂input`. `Rot6D` is scale-invariant (`[k a₁; k a₂]` maps like `[a₁; a₂]`
//! for every `k > 0`, from subnormal to near-overflow magnitudes), and its gradient is exact
//! wherever the map is smooth. At the genuinely discontinuous inputs (`a₁ = 0`, `a₂ ∥ a₁`,
//! `M = 0`, or `σ₂ = σ₃` with `det M < 0`) gradients stay finite but carry no meaning; for
//! `Rot6D` the fallback branch has gradient zero.

mod svd;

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
    /// Signed singular values `σ̃ = (σ₁, σ₂, d σ₃)`, with `d = sgn det(U Vᵀ)`.
    sigma: Vec3<S>,
}

/// Intermediate Gram–Schmidt quantities shared by the forward and backward passes.
struct GramSchmidt<S: Scalar> {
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
        let GramSchmidt { a2, b1, b2, inv_n1, inv_n2 } = self.gram_schmidt();
        let [g1, g2, g3] = [0, 1, 2].map(|j| grad.column(j));

        let g_b2 = g2 + g3.cross(&b1);
        let g_u2 = normalize_vjp(&b2, inv_n2, &g_b2);
        let along = b1.dot(&g_u2);
        let g_a2 = g_u2 - b1 * along;
        let g_b1 = g1 + b2.cross(&g3) - a2 * along - g_u2 * b1.dot(&a2);
        let g_a1 = normalize_vjp(&b1, inv_n1, &g_b1);

        Self::new(g_a1, g_a2).input()
    }

    /// Gram–Schmidt with the degeneracy guards: `b₁ = e₁` when `a₁ = 0`, and `b₂` from the
    /// axis least parallel to `b₁` when `a₂ ∥ a₁` to within `ε‖a₂‖`.
    ///
    /// Both guards are scale-invariant, so `[a₁; a₂]` and `[k a₁; k a₂]` give the same `R` for
    /// any `k > 0`; NaN inputs fall through the guards and propagate.
    #[inline]
    fn gram_schmidt(&self) -> GramSchmidt<S> {
        let (a1, a2) = (self.0.segment::<3>(0), self.0.segment::<3>(3));

        let (b1, n1) = direction(&a1);
        let (b1, inv_n1) = if n1 == S::ZERO { (Vec3::unit(0), S::ZERO) } else { (b1, S::ONE / n1) };

        // Project twice: one pass leaves `~ε‖a₂‖/‖u₂‖` of `b₁` behind when `a₂ ∥ a₁`.
        let u2 = a2 - b1 * b1.dot(&a2);
        let u2 = u2 - b1 * b1.dot(&u2);
        let (b2, n2) = direction(&u2);
        let (b2, inv_n2) = if n2 <= S::EPSILON * direction(&a2).1 {
            (orthonormal_to(&b1), S::ZERO)
        } else {
            (b2, S::ONE / n2)
        };

        GramSchmidt { a2, b1, b2, inv_n1, inv_n2 }
    }
}

/// `(v/‖v‖, ‖v‖)` without overflow or underflow; `‖v‖ = 0` (and a meaningless direction) for
/// `v = 0`.
///
/// Network outputs are unnormalized, so `‖v‖` may sit far outside `[√MIN, √MAX]`, where the
/// plain sum of squares flushes to `0` or `∞`. Dividing by `‖v‖₁` first keeps the squares in
/// range, and normalizing that well-scaled `w` keeps the direction exact even when `‖v‖` itself
/// is subnormal and only coarsely representable.
#[inline(always)]
fn direction<S: Scalar>(v: &Vec3<S>) -> (Vec3<S>, S) {
    let l1 = v.iter().fold(S::ZERO, |acc, x| acc + x.abs());
    if l1 == S::ZERO {
        return (*v, S::ZERO);
    }
    let w = v.map(|x| x / l1);
    let nw = w.norm();
    (w * (S::ONE / nw), l1 * nw)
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
        let Svd3 { u, sigma, v } = self.0.svd();
        let d = S::ONE.copysign(u.determinant() * v.determinant());
        let flip = Mat3::diagonal(&Vector([S::ONE, S::ONE, d]));
        Projection {
            rotation: u * flip * v.transpose(),
            v,
            sigma: Vector([sigma[0], sigma[1], d * sigma[2]]),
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
        let Self { rotation: r, v, sigma } = *self;
        let rt_g = r.transpose() * *grad;
        let k = v.transpose() * ((rt_g - rt_g.transpose()) * S::HALF) * v;
        let floor = S::EPSILON.sqrt() * Vector([sigma[0], S::ONE]).max_abs();
        let omega = Mat3::from_fn(|i, j| {
            let sum = sigma[i] + sigma[j];
            let denominator = if sum < floor || floor.is_nan() { floor } else { sum };
            if i == j { S::ZERO } else { S::TWO * k[i][j] / denominator }
        });
        r * v * omega * v.transpose()
    }
}
