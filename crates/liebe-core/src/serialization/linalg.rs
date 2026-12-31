//! Serde's built-in array implementations stop at length 32.

use core::fmt;

use serde::de::{Error, IgnoredAny, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{Matrix, Scalar, Vector};

/// A tuple of exactly `N` scalars or rows, filled directly into stack storage.
struct Entries<T, const N: usize>([T; N]);

impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for Entries<T, N> {
    type Value = [T; N];

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a tuple of {N} entries")
    }

    fn visit_seq<A: SeqAccess<'de>>(mut self, mut entries: A) -> Result<Self::Value, A::Error> {
        for i in 0..N {
            self.0[i] =
                entries.next_element()?.ok_or_else(|| A::Error::invalid_length(i, &self))?;
        }
        if entries.next_element::<IgnoredAny>()?.is_some() {
            return Err(A::Error::invalid_length(N + 1, &self));
        }
        Ok(self.0)
    }
}

impl<S: Scalar + Serialize, const N: usize> Serialize for Vector<S, N> {
    fn serialize<T: Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        let mut entries = serializer.serialize_tuple(N)?;
        for x in &self.0 {
            // Some text codecs silently encode non-finite numbers as null.
            if !x.is_finite() {
                return Err(serde::ser::Error::custom("expected finite coordinates"));
            }
            entries.serialize_element(x)?;
        }
        entries.end()
    }
}

impl<'de, S: Scalar + Deserialize<'de>, const N: usize> Deserialize<'de> for Vector<S, N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let entries = deserializer.deserialize_tuple(N, Entries([S::ZERO; N]))?;
        if !entries.into_iter().all(S::is_finite) {
            return Err(D::Error::custom("expected finite coordinates"));
        }
        Ok(Self(entries))
    }
}

impl<S: Scalar + Serialize, const R: usize, const C: usize> Serialize for Matrix<S, R, C> {
    fn serialize<T: Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        let mut rows = serializer.serialize_tuple(R)?;
        for row in &self.0 {
            rows.serialize_element(&Vector(*row))?;
        }
        rows.end()
    }
}

impl<'de, S: Scalar + Deserialize<'de>, const R: usize, const C: usize> Deserialize<'de>
    for Matrix<S, R, C>
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let rows = deserializer.deserialize_tuple(R, Entries([Vector::<S, C>::zeros(); R]))?;
        Ok(Self(rows.map(|row| row.0)))
    }
}
