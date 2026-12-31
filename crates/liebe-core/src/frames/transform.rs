//! Frame-typed group elements.

use core::fmt;
use core::marker::PhantomData;
use core::ops::Mul;

use super::{Frame, In};
use crate::{LieGroup, Manifold, Scalar, Se3, Vector};

/// A group element that re-expresses `Src` quantities in `Dst`: `x_Dst = T * x_Src`.
///
/// This is `ᴰˢᵗT_Src` in the usual notation. It has the same layout as `G`, and the frames
/// only exist for the type checker:
///
/// - `Transform<B, C> * Transform<A, B>` is a `Transform<A, C>`;
/// - `t_ab.then(t_bc)` is the same product in reading order;
/// - `Transform<A, B> * In<A, X>` is an `In<B, X>` for every `X` the group acts on;
/// - `.inverse()` swaps the frames.
#[must_use]
#[repr(transparent)]
pub struct Transform<Src: Frame, Dst: Frame, G = Se3<f64>> {
    group: G,
    frames: PhantomData<fn() -> (Src, Dst)>,
}

impl<Src: Frame, Dst: Frame, G> Transform<Src, Dst, G> {
    /// Tags `group` as mapping `Src` to `Dst`.
    #[inline(always)]
    pub const fn new(group: G) -> Self {
        Self { group, frames: PhantomData }
    }

    /// The untagged group element.
    #[inline(always)]
    pub const fn get(&self) -> &G {
        &self.group
    }

    /// Drops the frame tags.
    #[inline(always)]
    pub fn into_inner(self) -> G {
        self.group
    }

    /// `next * self`: first `Src → Dst`, then `Dst → Next`.
    #[inline(always)]
    pub fn then<Next: Frame>(self, next: Transform<Dst, Next, G>) -> Transform<Src, Next, G>
    where
        G: Mul<Output = G>,
    {
        next * self
    }

    /// `ᴰˢᵗT_Src⁻¹ = ˢʳᶜT_Dst`.
    #[inline(always)]
    pub fn inverse<const D: usize>(&self) -> Transform<Dst, Src, G>
    where
        G: LieGroup<D>,
    {
        Transform::new(self.group.inverse())
    }

    /// `Ad_T ξ`: re-expresses a twist given in `Src` in `Dst`, so that
    /// `T · exp(ξ_Src) · T⁻¹ = exp(ξ_Dst)`.
    #[inline(always)]
    pub fn ad<const D: usize>(
        &self,
        xi: In<Src, Vector<G::Scalar, D>>,
    ) -> In<Dst, Vector<G::Scalar, D>>
    where
        G: LieGroup<D>,
    {
        In::new(self.group.adjoint() * xi.into_inner())
    }

    /// Right perturbation `T · exp(δ)`, with `δ` expressed in `Src` (the body frame).
    #[inline(always)]
    pub fn boxplus<const D: usize>(&self, delta: In<Src, Vector<G::Scalar, D>>) -> Self
    where
        G: LieGroup<D>,
    {
        Transform::new(self.group.boxplus(delta.into_inner()))
    }

    /// `log(other⁻¹ · self)`, expressed in `Src`, so that `other ⊞ (self ⊟ other) = self`.
    #[inline(always)]
    pub fn boxminus<const D: usize>(&self, other: &Self) -> In<Src, Vector<G::Scalar, D>>
    where
        G: LieGroup<D>,
    {
        In::new(self.group.boxminus(&other.group))
    }
}

impl<F: Frame, S: Scalar, G, const D: usize> Transform<F, F, G>
where
    G: Manifold<Scalar = S, Tangent = Vector<S, D>> + LieGroup<D>,
{
    /// The identity transform of `F`.
    pub const IDENTITY: Self = Self::new(G::IDENTITY);
}

/// `ᶜT_B * ᴮT_A = ᶜT_A`.
impl<A: Frame, B: Frame, C: Frame, G: Mul<Output = G>> Mul<Transform<A, B, G>>
    for Transform<B, C, G>
{
    type Output = Transform<A, C, G>;

    #[inline(always)]
    fn mul(self, rhs: Transform<A, B, G>) -> Transform<A, C, G> {
        Transform::new(self.group * rhs.group)
    }
}

/// `ᴮT_A * x_A = x_B`.
impl<A: Frame, B: Frame, G: Mul<X, Output = X>, X> Mul<In<A, X>> for Transform<A, B, G> {
    type Output = In<B, X>;

    #[inline(always)]
    fn mul(self, x: In<A, X>) -> In<B, X> {
        In::new(self.group * x.into_inner())
    }
}

impl<Src: Frame, Dst: Frame, G: Clone> Clone for Transform<Src, Dst, G> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Transform::new(self.group.clone())
    }
}

impl<Src: Frame, Dst: Frame, G: Copy> Copy for Transform<Src, Dst, G> {}

impl<Src: Frame, Dst: Frame, G: PartialEq> PartialEq for Transform<Src, Dst, G> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.group == other.group
    }
}

impl<Src: Frame, Dst: Frame, G: fmt::Debug> fmt::Debug for Transform<Src, Dst, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} → {}: {:?}", Src::NAME, Dst::NAME, self.group)
    }
}
