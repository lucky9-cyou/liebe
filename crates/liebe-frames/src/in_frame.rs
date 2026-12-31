//! Values tagged with the frame they are expressed in.

use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::ops::{Add, Neg, Sub};

use liebe_core::Vector;

use crate::Frame;

/// A value `X` expressed in frame `F`, with the same layout as `X`.
///
/// One generic wrapper instead of separate `Point<F>`, `Line<F>`, `Plane<F>` types: every
/// object a group acts on (and every one added later) gets frame safety from the same few
/// impls, and the algebra of `X` carries over untouched. `In<F, Vec3>` can be added to
/// another `In<F, Vec3>` because `Vec3: Add`; homogeneous points cannot, because they don't
/// implement `Add`. Mixing frames never type-checks.
#[must_use]
#[repr(transparent)]
pub struct In<F: Frame, X> {
    value: X,
    frame: PhantomData<fn() -> F>,
}

/// A homogeneous PGA point in frame `F`.
pub type Point<F, S = f64> = In<F, liebe_core::Point<S>>;
/// A PGA plane in frame `F`.
pub type Plane<F, S = f64> = In<F, liebe_core::Plane<S>>;
/// A PGA line in frame `F`.
pub type Line<F, S = f64> = In<F, liebe_core::Line<S>>;
/// A Euclidean 3-vector in frame `F`.
pub type Vec3<F, S = f64> = In<F, liebe_core::Vec3<S>>;
/// A tangent vector (twist) of a `D`-dimensional group, expressed in frame `F`.
pub type Twist<F, const D: usize, S = f64> = In<F, Vector<S, D>>;

impl<F: Frame, X> In<F, X> {
    /// Tags `value` as expressed in `F`.
    #[inline(always)]
    pub const fn new(value: X) -> Self {
        Self { value, frame: PhantomData }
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
}

/// Tags any value with a frame: `p.in_frame::<Camera>()`.
pub trait InFrame: Sized {
    /// `In::<F, Self>::new(self)`.
    #[inline(always)]
    fn in_frame<F: Frame>(self) -> In<F, Self> {
        In::new(self)
    }
}

impl<X> InFrame for X {}

impl<F: Frame, X: Add<Output = X>> Add for In<F, X> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        In::new(self.value + rhs.value)
    }
}

impl<F: Frame, X: Sub<Output = X>> Sub for In<F, X> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        In::new(self.value - rhs.value)
    }
}

impl<F: Frame, X: Neg<Output = X>> Neg for In<F, X> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        In::new(-self.value)
    }
}

// Manual impls: derives would demand `F: Clone`, `F: PartialEq`, … of the marker type.

impl<F: Frame, X: Clone> Clone for In<F, X> {
    #[inline(always)]
    fn clone(&self) -> Self {
        In::new(self.value.clone())
    }
}

impl<F: Frame, X: Copy> Copy for In<F, X> {}

impl<F: Frame, X: PartialEq> PartialEq for In<F, X> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<F: Frame, X: Eq> Eq for In<F, X> {}

impl<F: Frame, X: Hash> Hash for In<F, X> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.value.hash(state);
    }
}

impl<F: Frame, X: Default> Default for In<F, X> {
    #[inline(always)]
    fn default() -> Self {
        In::new(X::default())
    }
}

impl<F: Frame, X: fmt::Debug> fmt::Debug for In<F, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} in {}", self.value, F::NAME)
    }
}
