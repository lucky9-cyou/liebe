//! Fixed-length tuples keep the same shapes in text and binary formats.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{Mat3, Motor, Rot6D, Rot9D, Scalar, Se3, Se23, Sim3, So3, Vec3, Vector};

mod frames;
mod linalg;

// Constructors can accumulate rounding error or accept trusted inputs. Use the
// same checked constructor on both paths so the reader accepts the writer's output.
macro_rules! coefficients {
    ($($ty:ident => |$coordinates:ident| $read:expr;)+) => {
        $crate::serialization::coefficients! {
            $($ty as Vector<S, _> =>
                |object| Vector(object.to_array()), |Vector($coordinates)| $read;)+
        }
    };
    ($($ty:ident as $wire:ty => |$object:ident| $write:expr, |$value:pat_param| $read:expr;)+) => {$(
        impl<S: Scalar + Serialize> Serialize for $ty<S> {
            fn serialize<T: Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
                let $object = self;
                let wire: $wire = $write;
                let $value = wire;
                if ($read).is_none() {
                    let message = concat!("invalid ", stringify!($ty), " coefficients");
                    return Err(serde::ser::Error::custom(message));
                }
                wire.serialize(serializer)
            }
        }

        impl<'de, S: Scalar + Deserialize<'de>> Deserialize<'de> for $ty<S> {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let $value = <$wire>::deserialize(deserializer)?;
                ($read).ok_or_else(|| {
                    serde::de::Error::custom(concat!("invalid ", stringify!($ty), " coefficients"))
                })
            }
        }
    )*};
}

pub(crate) use coefficients;

pub(crate) fn nonzero<S: Scalar>(coordinates: &[S]) -> bool {
    coordinates.iter().any(|&x| x != S::ZERO)
}

coefficients! {
    // Projection belongs to the forward map, so preserve the unnormalized input.
    Rot6D as Vector<S, 6> => |rotation| rotation.input(), |columns| Some(Self::from_vector(columns));
    Rot9D as Mat3<S> => |rotation| rotation.input(), |matrix| Some(Self::from_matrix(&matrix));

    Se3 as Motor<S> => |pose| pose.motor(), |motor| Self::try_from_motor(motor);
    Sim3 as (So3<S>, Vec3<S>, S) =>
        |g| (g.rotation(), g.translation(), g.scale()), |(r, t, s)| Self::try_new(r, t, s);
    Se23 as (So3<S>, Vec3<S>, Vec3<S>) =>
        |g| (g.rotation(), g.velocity(), g.position()), |(r, v, p)| Some(Self::new(r, v, p));
}
