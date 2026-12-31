//! Verify frame names at the boundary without constructing or allocating a marker.

use core::fmt;
use core::marker::PhantomData;

use serde::de::{Error, Unexpected, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::Scalar;
use crate::frames::{Frame, In, Transform, Twist, Wrench};

struct Tag<F>(PhantomData<F>);

impl<'de, F: Frame> Visitor<'de> for Tag<F> {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "frame {:?}", F::NAME)
    }

    fn visit_str<E: Error>(self, name: &str) -> Result<Self, E> {
        if name == F::NAME { Ok(self) } else { Err(E::invalid_value(Unexpected::Str(name), &self)) }
    }
}

impl<'de, F: Frame> Deserialize<'de> for Tag<F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_str(Self(PhantomData))
    }
}

impl<F: Frame, X: Serialize> Serialize for In<F, X> {
    fn serialize<T: Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        (F::NAME, self.get()).serialize(serializer)
    }
}

impl<'de, F: Frame, X: Deserialize<'de>> Deserialize<'de> for In<F, X> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (_, value) = <(Tag<F>, X)>::deserialize(deserializer)?;
        Ok(Self::new(value))
    }
}

impl<Dst: Frame, Src: Frame, G: Serialize> Serialize for Transform<Dst, Src, G> {
    fn serialize<T: Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        (Dst::NAME, Src::NAME, self.get()).serialize(serializer)
    }
}

impl<'de, Dst: Frame, Src: Frame, G: Deserialize<'de>> Deserialize<'de> for Transform<Dst, Src, G> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (_, _, group) = <(Tag<Dst>, Tag<Src>, G)>::deserialize(deserializer)?;
        Ok(Self::new(group))
    }
}

macro_rules! spatial_vector {
    ($($ty:ident),*) => {$(
        impl<F: Frame, S: Scalar + Serialize> Serialize for $ty<F, S> {
            fn serialize<T: Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
                In::<F, _>::new(self.get()).serialize(serializer)
            }
        }

        impl<'de, F: Frame, S: Scalar + Deserialize<'de>> Deserialize<'de> for $ty<F, S> {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let coordinates = In::<F, _>::deserialize(deserializer)?;
                Ok(Self::new(coordinates.into_inner()))
            }
        }
    )*};
}

spatial_vector!(Twist, Wrench);
