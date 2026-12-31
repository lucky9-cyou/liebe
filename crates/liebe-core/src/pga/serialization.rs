//! Preserve homogeneous weights, including ideal points and planes at infinity.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{Bivector, Line, Motor, Plane, Point};
use crate::serialization::{coefficients, nonzero};
use crate::{Scalar, Vector};

coefficients! {
    Point => |x| nonzero(&x).then_some(Self::from_array(x));
    Plane => |plane| nonzero(&plane).then_some(Self::from_array(plane));
    Bivector => |b| Some(Self::from_array(b));
    Line => |line| Self::try_from_array(line, S::EPSILON.sqrt()).filter(|_| nonzero(&line));
    Motor => |motor| nonzero(&motor).then_some(Self::from_array(motor));
}
