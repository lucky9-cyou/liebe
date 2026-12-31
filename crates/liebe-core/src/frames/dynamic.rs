//! Runtime-checked frames for URDF/TF trees and other frames only known at runtime.
//!
//! Static and dynamic frames convert losslessly: `into_dyn` tags a value with a
//! [`FrameId`], and `try_into_static` checks the id once and restores compile-time safety.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Mul;

use super::{Frame, In, Transform};
use crate::LieGroup;

/// Frame index local to one [`FrameTree`].
///
/// Keep operands in the same tree. Different trees can issue the same index.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameId(usize);

impl FrameId {
    /// The zero-based index in insertion order.
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// A value `X` tagged with a runtime frame.
///
/// Tag a measurement with [`FrameTree::tag`] or convert a static value with [`In::into_dyn`].
/// Use [`DynTransform::try_mul`] to change coordinates. The frame cannot be reassigned.
///
/// ```compile_fail,E0616
/// use liebe_core::frames::{FrameId, Framed};
/// fn relabel<X>(point: &mut Framed<X>, frame: FrameId) {
///     point.frame = frame;
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Framed<X> {
    frame: FrameId,
    value: X,
}

/// A group element mapping `src` quantities to `dst`, frames checked at runtime.
///
/// Query [`FrameTree::transform`] or convert a static transform with [`Transform::into_dyn`].
/// Composition and inversion determine both frame IDs. Neither can be reassigned.
///
/// ```compile_fail,E0616
/// use liebe_core::frames::{DynTransform, FrameId};
/// fn change_destination<G>(transform: &mut DynTransform<G>, dst: FrameId) {
///     transform.dst = dst;
/// }
/// ```
///
/// ```compile_fail,E0616
/// use liebe_core::frames::{DynTransform, FrameId};
/// fn change_source<G>(transform: &mut DynTransform<G>, src: FrameId) {
///     transform.src = src;
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct DynTransform<G> {
    dst: FrameId,
    src: FrameId,
    value: G,
}

/// Why a runtime frame operation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    /// An operand is expressed in `found` where `expected` was required.
    Mismatch {
        /// The frame the operation needed.
        expected: FrameId,
        /// The frame it got.
        found: FrameId,
    },
    /// The id is not part of the tree.
    Unknown(FrameId),
    /// The two frames lie in different trees of the forest.
    Disconnected {
        /// Destination frame.
        dst: FrameId,
        /// Source frame.
        src: FrameId,
    },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mismatch { expected, found } => {
                write!(f, "expected frame {}, found frame {}", expected.0, found.0)
            }
            Self::Unknown(id) => write!(f, "unknown frame {}", id.0),
            Self::Disconnected { dst, src } => {
                write!(f, "frames {} and {} are not connected", dst.0, src.0)
            }
        }
    }
}

impl core::error::Error for FrameError {}

/// `Ok(())` when `found == expected`.
#[inline(always)]
fn check(expected: FrameId, found: FrameId) -> Result<(), FrameError> {
    if expected == found { Ok(()) } else { Err(FrameError::Mismatch { expected, found }) }
}

impl<X> Framed<X> {
    /// The frame in which the value is expressed.
    #[inline(always)]
    pub const fn frame(&self) -> FrameId {
        self.frame
    }

    /// The untagged value.
    #[inline(always)]
    pub const fn get(&self) -> &X {
        &self.value
    }

    /// Drops the frame tag.
    #[inline(always)]
    pub fn into_inner(self) -> X {
        self.value
    }

    /// Checks that `self` is expressed in `expected` and tags it with the static frame `F`.
    ///
    /// # Errors
    /// Returns [`FrameError::Mismatch`] if the frame differs from `expected`.
    #[inline]
    pub fn try_into_static<F: Frame>(self, expected: FrameId) -> Result<In<F, X>, FrameError> {
        check(expected, self.frame).map(|()| In::new(self.value))
    }
}

impl<F: Frame, X> In<F, X> {
    /// Replaces `F` with its caller-supplied runtime ID `frame`.
    #[inline(always)]
    pub fn into_dyn(self, frame: FrameId) -> Framed<X> {
        Framed { frame, value: self.into_inner() }
    }
}

impl<Dst: Frame, Src: Frame, G> Transform<Dst, Src, G> {
    /// Replaces `Dst` and `Src` with their caller-supplied IDs from the same tree.
    #[inline(always)]
    pub fn into_dyn(self, dst: FrameId, src: FrameId) -> DynTransform<G> {
        DynTransform { dst, src, value: self.into_inner() }
    }
}

impl<G> DynTransform<G> {
    /// The destination frame.
    #[inline(always)]
    pub const fn dst(&self) -> FrameId {
        self.dst
    }

    /// The source frame.
    #[inline(always)]
    pub const fn src(&self) -> FrameId {
        self.src
    }

    /// The untagged group element.
    #[inline(always)]
    pub const fn get(&self) -> &G {
        &self.value
    }

    /// Drops both frame tags.
    #[inline(always)]
    pub fn into_inner(self) -> G {
        self.value
    }

    /// Checks both ids and tags `self` as a transform from `Src` into `Dst`.
    ///
    /// # Errors
    /// Returns [`FrameError::Mismatch`] if either id differs from the given one.
    #[inline]
    pub fn try_into_static<Dst: Frame, Src: Frame>(
        self,
        dst: FrameId,
        src: FrameId,
    ) -> Result<Transform<Dst, Src, G>, FrameError> {
        check(dst, self.dst)?;
        check(src, self.src)?;
        Ok(Transform::new(self.value))
    }

    /// `self * rhs` composes two transforms or moves a value to the destination frame.
    ///
    /// For a [`DynTransform`], the product keeps the source of `rhs`. For a [`Framed`]
    /// value, the group must act on its underlying type by multiplication.
    ///
    /// # Errors
    /// Returns [`FrameError::Mismatch`] if the destination of the right transform or
    /// the frame of the right value differs from the source of `self`.
    #[inline]
    pub fn try_mul<Rhs: Operand<G>>(self, rhs: Rhs) -> Result<Rhs, FrameError> {
        Rhs::product(self, rhs)
    }

    /// The inverse, mapping `dst` to `src`.
    #[inline]
    pub fn inverse<const D: usize>(&self) -> Self
    where
        G: LieGroup<D>,
    {
        DynTransform { dst: self.src, src: self.dst, value: self.value.inverse() }
    }
}

/// The right operands of [`DynTransform::try_mul`], sealed by the private dynamic module.
pub trait Operand<G>: Sized {
    /// `lhs * rhs` with the shared frame checked before multiplication.
    ///
    /// # Errors
    /// Returns [`FrameError::Mismatch`] when the shared frame differs.
    fn product(lhs: DynTransform<G>, rhs: Self) -> Result<Self, FrameError>;
}

impl<G: Mul<Output = G>> Operand<G> for DynTransform<G> {
    #[inline]
    fn product(lhs: Self, rhs: Self) -> Result<Self, FrameError> {
        check(lhs.src, rhs.dst)?;
        Ok(Self { dst: lhs.dst, src: rhs.src, value: lhs.value * rhs.value })
    }
}

impl<G: Mul<X, Output = X>, X> Operand<G> for Framed<X> {
    #[inline]
    fn product(lhs: DynTransform<G>, rhs: Self) -> Result<Self, FrameError> {
        check(lhs.src, rhs.frame)?;
        Ok(Self { frame: lhs.dst, value: lhs.value * rhs.value })
    }
}

/// A forest of frames, each stored relative to its parent.
///
/// `transform(dst, src)` walks up to the lowest common ancestor in `O(depth)`.
/// Frame ids are local to this tree. Their order matches the type parameters of [`Transform`].
///
/// ```
/// use liebe_core::frames::{FrameError, FrameTree, frames};
/// use liebe_core::{LieGroup, Se3, Vector};
/// frames!(World, Tool);
/// let mut tree = FrameTree::<Se3<f64>>::new();
/// let world = tree.add_root("world");
/// let lift = Se3::exp(Vector([0., 0., 2., 0., 0., 0.]));
/// let tool = tree.add("tool", world, lift)?;
/// let world_from_tool = tree.transform(world, tool)?
///     .try_into_static::<World, Tool>(world, tool)?;
/// assert_eq!(world_from_tool.get(), &lift);
/// # Ok::<_, FrameError>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct FrameTree<G> {
    nodes: Vec<Node<G>>,
}

#[derive(Clone, Debug)]
struct Node<G> {
    name: String,
    parent: Option<FrameId>,
    depth: usize,
    /// `ᵖᵃʳᵉⁿᵗT_child`, unused for roots.
    parent_from_child: G,
}

impl<G: Copy + Mul<Output = G>> FrameTree<G> {
    /// An empty forest.
    #[inline]
    pub const fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Adds a root frame.
    pub fn add_root<const D: usize>(&mut self, name: impl Into<String>) -> FrameId
    where
        G: LieGroup<D>,
    {
        self.push(Node {
            name: name.into(),
            parent: None,
            depth: 0,
            parent_from_child: G::IDENTITY,
        })
    }

    /// Adds a child of `parent`, placed by `ᵖᵃʳᵉⁿᵗT_child`.
    ///
    /// # Errors
    /// Returns [`FrameError::Unknown`] if `parent` lies outside the tree.
    pub fn add(
        &mut self,
        name: impl Into<String>,
        parent: FrameId,
        parent_from_child: G,
    ) -> Result<FrameId, FrameError> {
        let depth = self.node(parent)?.depth + 1;
        let node = Node { name: name.into(), parent: Some(parent), depth, parent_from_child };
        Ok(self.push(node))
    }

    /// Moves `child` relative to its parent.
    ///
    /// # Errors
    /// Returns [`FrameError::Unknown`] if `child` lies outside the tree.
    pub fn set(&mut self, child: FrameId, parent_from_child: G) -> Result<(), FrameError> {
        let node = self.nodes.get_mut(child.index()).ok_or(FrameError::Unknown(child))?;
        node.parent_from_child = parent_from_child;
        Ok(())
    }

    /// The parent of `frame`, `None` for roots.
    ///
    /// # Errors
    /// Returns [`FrameError::Unknown`] if `frame` lies outside the tree.
    pub fn parent(&self, frame: FrameId) -> Result<Option<FrameId>, FrameError> {
        Ok(self.node(frame)?.parent)
    }

    /// The name `frame` was added with.
    ///
    /// # Errors
    /// Returns [`FrameError::Unknown`] if `frame` lies outside the tree.
    pub fn name(&self, frame: FrameId) -> Result<&str, FrameError> {
        Ok(&self.node(frame)?.name)
    }

    /// The first frame called `name`.
    pub fn find(&self, name: &str) -> Option<FrameId> {
        self.nodes.iter().position(|node| node.name == name).map(FrameId)
    }

    /// Tags a value expressed in `frame` after checking its index in this tree.
    ///
    /// # Errors
    /// Returns [`FrameError::Unknown`] if `frame` lies outside the tree.
    #[inline]
    pub fn tag<X>(&self, frame: FrameId, value: X) -> Result<Framed<X>, FrameError> {
        self.node(frame)?;
        Ok(Framed { frame, value })
    }

    /// `ᵈˢᵗT_src`, composed through the lowest common ancestor.
    ///
    /// # Errors
    /// Returns [`FrameError::Unknown`] for an out-of-range id and
    /// [`FrameError::Disconnected`] when the frames have no common ancestor.
    pub fn transform<const D: usize>(
        &self,
        dst: FrameId,
        src: FrameId,
    ) -> Result<DynTransform<G>, FrameError>
    where
        G: LieGroup<D>,
    {
        // Climb the deeper side until both meet at the lowest common ancestor.
        let (mut from_src, mut from_dst) = (self.climber(src)?, self.climber(dst)?);
        while from_src.frame != from_dst.frame {
            let deeper =
                if from_src.depth >= from_dst.depth { &mut from_src } else { &mut from_dst };
            deeper.step(self).ok_or(FrameError::Disconnected { dst, src })?;
        }
        // ᵈˢᵗT_src = (ᵃⁿᶜT_dst)⁻¹ · ᵃⁿᶜT_src
        Ok(DynTransform {
            dst,
            src,
            value: from_dst.ancestor_from_start.inverse() * from_src.ancestor_from_start,
        })
    }

    fn climber<const D: usize>(&self, frame: FrameId) -> Result<Climber<G>, FrameError>
    where
        G: LieGroup<D>,
    {
        let depth = self.node(frame)?.depth;
        Ok(Climber { frame, depth, ancestor_from_start: G::IDENTITY })
    }

    fn node(&self, frame: FrameId) -> Result<&Node<G>, FrameError> {
        self.nodes.get(frame.index()).ok_or(FrameError::Unknown(frame))
    }

    fn push(&mut self, node: Node<G>) -> FrameId {
        self.nodes.push(node);
        FrameId(self.nodes.len() - 1)
    }
}

/// A walk from a starting frame towards the root, tracking `ᶠʳᵃᵐᵉT_start`.
struct Climber<G> {
    frame: FrameId,
    depth: usize,
    ancestor_from_start: G,
}

impl<G: Copy + Mul<Output = G>> Climber<G> {
    /// Moves one level up; `None` at a root.
    fn step(&mut self, tree: &FrameTree<G>) -> Option<()> {
        let node = &tree.nodes[self.frame.index()];
        self.frame = node.parent?;
        self.depth -= 1;
        self.ancestor_from_start = node.parent_from_child * self.ancestor_from_start;
        Some(())
    }
}
