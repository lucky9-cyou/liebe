//! Runtime-checked frames for URDF/TF trees and other frames only known at runtime.
//!
//! Static and dynamic frames convert losslessly: `into_dyn` tags a value with a
//! [`FrameId`], and `try_into_static` checks the id once and restores compile-time safety.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Mul;

use liebe_core::LieGroup;

use crate::{Frame, In, Transform};

/// Runtime handle of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameId(pub u32);

/// A value `X` tagged with a runtime frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Framed<X> {
    /// The frame `value` is expressed in.
    pub frame: FrameId,
    /// The untagged value.
    pub value: X,
}

/// A group element mapping `src` quantities to `dst`, frames checked at runtime.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynTransform<G> {
    /// Source frame.
    pub src: FrameId,
    /// Destination frame.
    pub dst: FrameId,
    /// The untagged group element.
    pub value: G,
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
        /// Source frame.
        src: FrameId,
        /// Destination frame.
        dst: FrameId,
    },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mismatch { expected, found } => {
                write!(f, "expected frame {}, found frame {}", expected.0, found.0)
            }
            Self::Unknown(id) => write!(f, "unknown frame {}", id.0),
            Self::Disconnected { src, dst } => {
                write!(f, "frames {} and {} are not connected", src.0, dst.0)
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
    /// Checks that `self` is expressed in `expected` and tags it with the static frame `F`.
    #[inline]
    pub fn try_into_static<F: Frame>(self, expected: FrameId) -> Result<In<F, X>, FrameError> {
        check(expected, self.frame).map(|()| In::new(self.value))
    }
}

impl<F: Frame, X> In<F, X> {
    /// Replaces the static frame with the runtime id `frame`.
    #[inline(always)]
    pub fn into_dyn(self, frame: FrameId) -> Framed<X> {
        Framed { frame, value: self.into_inner() }
    }
}

impl<Src: Frame, Dst: Frame, G> Transform<Src, Dst, G> {
    /// Replaces the static frames with the runtime ids `src` and `dst`.
    #[inline(always)]
    pub fn into_dyn(self, src: FrameId, dst: FrameId) -> DynTransform<G> {
        DynTransform { src, dst, value: self.into_inner() }
    }
}

impl<G> DynTransform<G> {
    /// Checks both frames and tags `self` with the static frames `Src` and `Dst`.
    #[inline]
    pub fn try_into_static<Src: Frame, Dst: Frame>(
        self,
        src: FrameId,
        dst: FrameId,
    ) -> Result<Transform<Src, Dst, G>, FrameError> {
        check(src, self.src)?;
        check(dst, self.dst)?;
        Ok(Transform::new(self.value))
    }

    /// `self * rhs`, requiring `rhs.dst == self.src`.
    #[inline]
    pub fn try_mul(self, rhs: Self) -> Result<Self, FrameError>
    where
        G: Mul<Output = G>,
    {
        check(self.src, rhs.dst)?;
        Ok(DynTransform { src: rhs.src, dst: self.dst, value: self.value * rhs.value })
    }

    /// `next * self` in reading order, requiring `next.src == self.dst`.
    #[inline]
    pub fn try_then(self, next: Self) -> Result<Self, FrameError>
    where
        G: Mul<Output = G>,
    {
        next.try_mul(self)
    }

    /// `self * x`, requiring `x` to be expressed in `self.src`.
    #[inline]
    pub fn try_apply<X>(&self, x: Framed<X>) -> Result<Framed<X>, FrameError>
    where
        G: Mul<X, Output = X> + Copy,
    {
        check(self.src, x.frame)?;
        Ok(Framed { frame: self.dst, value: self.value * x.value })
    }

    /// The inverse, mapping `dst` to `src`.
    #[inline]
    pub fn inverse<const D: usize>(&self) -> Self
    where
        G: LieGroup<D>,
    {
        DynTransform { src: self.dst, dst: self.src, value: self.value.inverse() }
    }
}

/// A forest of frames, each stored relative to its parent.
///
/// `transform(src, dst)` walks up to the lowest common ancestor in `O(depth)`.
#[derive(Clone, Debug, Default)]
pub struct FrameTree<G> {
    nodes: Vec<Node<G>>,
}

#[derive(Clone, Debug)]
struct Node<G> {
    name: String,
    parent: Option<FrameId>,
    depth: u32,
    /// `ᵖᵃʳᵉⁿᵗT_self`; unused for roots.
    to_parent: G,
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
        self.push(Node { name: name.into(), parent: None, depth: 0, to_parent: G::identity() })
    }

    /// Adds a child of `parent`, placed by `ᵖᵃʳᵉⁿᵗT_child`.
    pub fn add(
        &mut self,
        name: impl Into<String>,
        parent: FrameId,
        parent_from_child: G,
    ) -> Result<FrameId, FrameError> {
        let depth = self.node(parent)?.depth + 1;
        let node =
            Node { name: name.into(), parent: Some(parent), depth, to_parent: parent_from_child };
        Ok(self.push(node))
    }

    /// Moves `child` relative to its parent.
    pub fn set(&mut self, child: FrameId, parent_from_child: G) -> Result<(), FrameError> {
        let node = self.nodes.get_mut(child.0 as usize).ok_or(FrameError::Unknown(child))?;
        node.to_parent = parent_from_child;
        Ok(())
    }

    /// The parent of `frame`, `None` for roots.
    pub fn parent(&self, frame: FrameId) -> Result<Option<FrameId>, FrameError> {
        Ok(self.node(frame)?.parent)
    }

    /// The name `frame` was added with.
    pub fn name(&self, frame: FrameId) -> Result<&str, FrameError> {
        Ok(&self.node(frame)?.name)
    }

    /// The first frame called `name`.
    pub fn find(&self, name: &str) -> Option<FrameId> {
        self.nodes.iter().position(|node| node.name == name).map(Self::id)
    }

    /// `ᵈˢᵗT_src`, composed through the lowest common ancestor.
    pub fn transform<const D: usize>(
        &self,
        src: FrameId,
        dst: FrameId,
    ) -> Result<DynTransform<G>, FrameError>
    where
        G: LieGroup<D>,
    {
        // Climb both sides to their common ancestor, accumulating `ᵃⁿᶜᵉˢᵗᵒʳT_side`.
        let (mut a, mut up_a) = (src, G::identity());
        let (mut b, mut up_b) = (dst, G::identity());
        let (mut depth_a, mut depth_b) = (self.node(a)?.depth, self.node(b)?.depth);
        while a != b {
            let climb_a = depth_a >= depth_b;
            let (frame, up, depth) = if climb_a {
                (&mut a, &mut up_a, &mut depth_a)
            } else {
                (&mut b, &mut up_b, &mut depth_b)
            };
            let node = self.node(*frame)?;
            let parent = node.parent.ok_or(FrameError::Disconnected { src, dst })?;
            *up = node.to_parent * *up;
            *frame = parent;
            *depth -= 1;
        }
        Ok(DynTransform { src, dst, value: up_b.inverse() * up_a })
    }

    fn node(&self, frame: FrameId) -> Result<&Node<G>, FrameError> {
        self.nodes.get(frame.0 as usize).ok_or(FrameError::Unknown(frame))
    }

    fn push(&mut self, node: Node<G>) -> FrameId {
        self.nodes.push(node);
        Self::id(self.nodes.len() - 1)
    }

    fn id(index: usize) -> FrameId {
        FrameId(u32::try_from(index).expect("more than u32::MAX frames"))
    }
}
