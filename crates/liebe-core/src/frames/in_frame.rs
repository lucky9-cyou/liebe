//! Values tagged with the frame they are expressed in.

use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::ops::{Add, Neg, Sub};

use super::Frame;
use crate::Tangent;

/// A value `X` expressed in frame `F`, with the same layout as `X`.
///
/// `In<F, X>` inherits addition from `X` and requires both operands to share a frame.
/// This works for `In<F, Vec3<f64>>`. Homogeneous points do not implement addition.
#[must_use]
#[repr(transparent)]
pub struct In<F: Frame, X> {
    value: X,
    frame: PhantomData<fn() -> F>,
}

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

impl<F: Frame, T: Tangent> Tangent for In<F, T> {
    type Scalar = T::Scalar;
    type Coordinates = T::Coordinates;
    const DIM: usize = T::DIM;

    #[inline(always)]
    fn coordinates(&self) -> Self::Coordinates {
        self.value.coordinates()
    }

    #[inline(always)]
    fn from_coordinates(coordinates: Self::Coordinates) -> Self {
        Self::new(T::from_coordinates(coordinates))
    }

    #[inline(always)]
    fn from_slice(slice: &[Self::Scalar]) -> Self {
        Self::new(T::from_slice(slice))
    }

    #[inline(always)]
    fn as_slice(&self) -> &[Self::Scalar] {
        self.value.as_slice()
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
