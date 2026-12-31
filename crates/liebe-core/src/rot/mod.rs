//! Continuous rotation representations for learning, with analytic VJPs (§3.5).
//!
//! `SO(3)` has no continuous embedding in `ℝ⁴` or below, so networks should regress one of:
//! - [`Rot6D`]: the first two columns `[a₁; a₂]` of `R`, orthonormalized by Gram–Schmidt;
//! - [`Rot9D`]: a full 3 × 3 matrix `M`, projected to the closest rotation through the SVD.
//!
//! Both expose `to_matrix` for the forward map and `vjp` for the backward map
//! `∂L/∂R ↦ ∂L/∂input`. Gradients stay finite everywhere; at the genuinely discontinuous
//! inputs (`a₁ = 0`, `a₂ ∥ a₁`, `M = 0`, or `σ₂ = σ₃` with `det M < 0`) they are bounded
//! but carry no meaning.

mod svd;

pub use svd::Svd3;
use svd::orthonormal_to;

use crate::Scalar;
use crate::linalg::{Mat3, Vec3, Vector};

/// The 6D representation `[a₁; a₂]`: two unnormalized columns of a rotation matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[repr(transparent)]
pub struct Rot6D<S: Scalar>(pub Vector<S, 6>);

/// The 9D representation: an arbitrary 3 × 3 matrix to be projected onto `SO(3)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[repr(transparent)]
pub struct Rot9D<S: Scalar>(pub Mat3<S>);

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
    /// `‖a₁‖`.
    n1: S,
    /// `‖a₂ − ⟨b₁, a₂⟩ b₁‖`.
    n2: S,
}

impl<S: Scalar> Rot6D<S> {
    /// `[a₁; a₂]` from two columns.
    #[inline]
    pub fn new(a1: Vec3<S>, a2: Vec3<S>) -> Self {
        let mut a = Vector::zeros();
        a.set_segment(0, &a1);
        a.set_segment(3, &a2);
        Self(a)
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
        let GramSchmidt { a2, b1, b2, n1, n2 } = self.gram_schmidt();
        let [g1, g2, g3] = [0, 1, 2].map(|j| grad.column(j));

        let g_b2 = g2 + g3.cross(&b1);
        let g_u2 = normalize_vjp(&b2, n2, &g_b2);
        let along = b1.dot(&g_u2);
        let g_a2 = g_u2 - b1 * along;
        let g_b1 = g1 + b2.cross(&g3) - a2 * along - g_u2 * b1.dot(&a2);
        let g_a1 = normalize_vjp(&b1, n1, &g_b1);

        Self::new(g_a1, g_a2).0
    }

    /// Gram–Schmidt with the degeneracy guards: `b₁ = e₁` when `a₁ ≈ 0`, and `b₂` from the
    /// axis least parallel to `b₁` when `a₂ ∥ a₁`.
    #[inline]
    fn gram_schmidt(&self) -> GramSchmidt<S> {
        let (a1, a2) = (self.0.segment::<3>(0), self.0.segment::<3>(3));

        let n1 = a1.norm();
        let b1 = if n1 > S::EPSILON { a1 * (S::ONE / n1) } else { Vec3::unit(0) };

        // Project twice: one pass leaves `~ε‖a₂‖/‖u₂‖` of `b₁` behind when `a₂ ∥ a₁`.
        let u2 = a2 - b1 * b1.dot(&a2);
        let u2 = u2 - b1 * b1.dot(&u2);
        let n2 = u2.norm();
        let b2 = if n2 > S::EPSILON * a2.norm() { u2 * (S::ONE / n2) } else { orthonormal_to(&b1) };

        GramSchmidt { a2, b1, b2, n1, n2 }
    }
}

/// Backward pass of `b = u / ‖u‖`: `∂L/∂u = (g − b⟨b, g⟩) / ‖u‖`, denominator clamped at `ε`.
#[inline(always)]
fn normalize_vjp<S: Scalar>(b: &Vec3<S>, norm: S, g: &Vec3<S>) -> Vec3<S> {
    (*g - *b * b.dot(g)) * (S::ONE / norm.max(S::EPSILON))
}

impl<S: Scalar> Rot9D<S> {
    /// The rotation itself, as a 9D representation.
    #[inline]
    pub const fn from_matrix(r: &Mat3<S>) -> Self {
        Self(*r)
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
        let floor = S::EPSILON.sqrt() * sigma[0].max(S::ONE);
        let omega = Mat3::from_fn(|i, j| {
            if i == j { S::ZERO } else { S::TWO * k[i][j] / (sigma[i] + sigma[j]).max(floor) }
        });
        r * v * omega * v.transpose()
    }
}
