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
/// - `Transform<C, B> * Transform<B, A>` is a `Transform<C, A>`;
/// - `b_from_a.then(c_from_b)` is the same product in reading order;
/// - `Transform<B, A> * In<A, X>` is an `In<B, X>` for every `X` the group acts on;
/// - `.inverse()` swaps the frames.
///
/// The right increment of a transform lives in its source frame.
///
/// ```compile_fail
/// use liebe_core::frames::{In, Transform, frames};
/// use liebe_core::{Manifold, Se3, Vector};
/// frames!(World, Tool);
/// let world_from_tool = Transform::<World, Tool>::new(Se3::IDENTITY);
/// let delta = In::<World, _>::new(Vector::<f64, 6>::zeros());
/// let moved = world_from_tool.boxplus(delta);
/// ```
#[must_use]
#[repr(transparent)]
pub struct Transform<Dst: Frame, Src: Frame, G = Se3<f64>> {
    group: G,
    frames: PhantomData<fn() -> (Dst, Src)>,
}

impl<Dst: Frame, Src: Frame, G> Transform<Dst, Src, G> {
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
    pub fn then<Next: Frame>(self, next: Transform<Next, Dst, G>) -> Transform<Next, Src, G>
    where
        G: Mul<Output = G>,
    {
        next * self
    }

    /// `ᴰˢᵗT_Src⁻¹ = ˢʳᶜT_Dst`.
    #[inline(always)]
    pub fn inverse<const D: usize>(&self) -> Transform<Src, Dst, G>
    where
        G: LieGroup<D>,
    {
        Transform::new(self.group.inverse())
    }

    /// `Ad_T ξ`: re-expresses a twist given in `Src` in `Dst`, so that
    /// `T · exp(ξ_Src) · T⁻¹ = exp(ξ_Dst)`.
    #[inline(always)]
    pub fn transport<const D: usize>(
        &self,
        xi: In<Src, Vector<G::Scalar, D>>,
    ) -> In<Dst, Vector<G::Scalar, D>>
    where
        G: LieGroup<D>,
    {
        In::new(self.group.adjoint() * xi.into_inner())
    }
}

/// Body-frame increments are expressed in `Src`, the source of the transform.
impl<Dst: Frame, Src: Frame, G: Manifold> Manifold for Transform<Dst, Src, G> {
    type Scalar = G::Scalar;
    type Tangent = In<Src, G::Tangent>;

    #[inline(always)]
    fn boxplus(&self, delta: Self::Tangent) -> Self {
        Self::new(self.group.boxplus(delta.into_inner()))
    }

    #[inline(always)]
    fn boxminus(&self, other: &Self) -> Self::Tangent {
        In::new(self.group.boxminus(&other.group))
    }
}

// LieGroup<D> alone leaves D unconstrained (E0207). The associated type
// equalities let Rust infer both S and D from G.
impl<F: Frame, S: Scalar, G, const D: usize> Transform<F, F, G>
where
    G: Manifold<Scalar = S, Tangent = Vector<S, D>> + LieGroup<D>,
{
    /// The identity transform of `F`.
    pub const IDENTITY: Self = Self::new(G::IDENTITY);
}

/// `ᶜT_B * ᴮT_A = ᶜT_A`.
impl<A: Frame, B: Frame, C: Frame, G: Mul<Output = G>> Mul<Transform<B, A, G>>
    for Transform<C, B, G>
{
    type Output = Transform<C, A, G>;

    #[inline(always)]
    fn mul(self, rhs: Transform<B, A, G>) -> Transform<C, A, G> {
        Transform::new(self.group * rhs.group)
    }
}

/// `ᴮT_A * x_A = x_B`.
impl<A: Frame, B: Frame, G: Mul<X, Output = X>, X> Mul<In<A, X>> for Transform<B, A, G> {
    type Output = In<B, X>;

    #[inline(always)]
    fn mul(self, x: In<A, X>) -> In<B, X> {
        In::new(self.group * x.into_inner())
    }
}

impl<Dst: Frame, Src: Frame, G: Clone> Clone for Transform<Dst, Src, G> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Transform::new(self.group.clone())
    }
}

impl<Dst: Frame, Src: Frame, G: Copy> Copy for Transform<Dst, Src, G> {}

impl<Dst: Frame, Src: Frame, G: PartialEq> PartialEq for Transform<Dst, Src, G> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.group == other.group
    }
}

impl<Dst: Frame, Src: Frame, G: fmt::Debug> fmt::Debug for Transform<Dst, Src, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} → {}: {:?}", Src::NAME, Dst::NAME, self.group)
    }
}
