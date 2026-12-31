//! nalgebra's fixed-size matrices, quaternions and transforms.

use ::nalgebra as na;

use super::{ConversionError, rigid, rotation, similarity};
use crate::{Matrix, Motor, Scalar, Se3, Se23, Sim3, So3, Vec3, Vector};

impl<S: Scalar, const N: usize> From<Vector<S, N>> for na::SVector<S, N> {
    /// Copies the column vector in coordinate order.
    #[inline]
    fn from(v: Vector<S, N>) -> Self {
        v.0.into()
    }
}

impl<S: Scalar, const N: usize> From<na::SVector<S, N>> for Vector<S, N> {
    /// Keeps the order of the `N` coordinates.
    #[inline]
    fn from(v: na::SVector<S, N>) -> Self {
        Self(v.into())
    }
}

impl<S: Scalar, const R: usize, const C: usize> From<Matrix<S, R, C>> for na::SMatrix<S, R, C> {
    /// Stores each `m[i][j]` at nalgebra index `(i, j)`.
    #[inline]
    fn from(m: Matrix<S, R, C>) -> Self {
        Self::from_fn(|i, j| m[i][j])
    }
}

impl<S: Scalar, const R: usize, const C: usize> From<na::SMatrix<S, R, C>> for Matrix<S, R, C> {
    /// Stores each nalgebra entry `(i, j)` at `m[i][j]`.
    #[inline]
    fn from(m: na::SMatrix<S, R, C>) -> Self {
        Self::from_fn(|i, j| m[(i, j)])
    }
}

impl<S: Scalar> From<So3<S>> for na::Quaternion<S> {
    /// Uses Hamilton constructor order `(w, x, y, z)`.
    #[inline]
    fn from(r: So3<S>) -> Self {
        let [w, x, y, z] = r.quaternion();
        Self::new(w, x, y, z)
    }
}

impl<S: Scalar> TryFrom<na::Quaternion<S>> for So3<S> {
    type Error = ConversionError;

    /// Normalizes the Hamilton quaternion without changing its sign.
    ///
    /// # Errors
    ///
    /// Returns [`ConversionError::Quaternion`] for a zero or non-finite quaternion.
    #[inline]
    fn try_from(q: na::Quaternion<S>) -> Result<Self, Self::Error> {
        let [x, y, z, w]: [S; 4] = q.coords.into();
        Self::try_from_quaternion([w, x, y, z]).ok_or(ConversionError::Quaternion)
    }
}

impl<S: Scalar> From<So3<S>> for na::UnitQuaternion<S> {
    /// Preserves the chosen unit representative, including its sign.
    #[inline]
    fn from(r: So3<S>) -> Self {
        Self::new_unchecked(r.into())
    }
}

impl<S: Scalar> TryFrom<na::UnitQuaternion<S>> for So3<S> {
    type Error = ConversionError;

    /// Normalizes even units constructed with `new_unchecked`.
    ///
    /// # Errors
    ///
    /// Returns [`ConversionError::Quaternion`] for a zero or non-finite quaternion.
    #[inline]
    fn try_from(q: na::UnitQuaternion<S>) -> Result<Self, Self::Error> {
        Self::try_from(q.into_inner())
    }
}

impl<S: Scalar> From<So3<S>> for na::Rotation3<S> {
    /// The active rotation `R` acting on column vectors.
    #[inline]
    fn from(r: So3<S>) -> Self {
        Self::from_matrix_unchecked(r.to_matrix().into())
    }
}

impl<S: Scalar> TryFrom<na::Rotation3<S>> for So3<S> {
    type Error = ConversionError;

    /// Reads an active rotation from its matrix.
    ///
    /// # Errors
    ///
    /// Returns [`ConversionError::Rotation`] if the matrix fails the proper rotation check.
    #[inline]
    fn try_from(r: na::Rotation3<S>) -> Result<Self, Self::Error> {
        rotation(r.into_inner().into())
    }
}

impl<S: Scalar, R> From<Se3<S>> for na::Isometry<S, R, 3>
where
    R: na::AbstractRotation<S, 3> + From<So3<S>>,
{
    /// Encodes `p ↦ Rp + t` with either a quaternion or a rotation matrix.
    #[inline]
    fn from(g: Se3<S>) -> Self {
        let t = na::Vector3::from(g.translation());
        Self::from_parts(t.into(), g.rotation().into())
    }
}

impl<S: Scalar, R> TryFrom<na::Isometry<S, R, 3>> for Se3<S>
where
    R: na::AbstractRotation<S, 3> + TryInto<So3<S>, Error = ConversionError>,
{
    type Error = ConversionError;

    /// Reads the rigid motion `p ↦ Rp + t`.
    ///
    /// # Errors
    ///
    /// Rejects an invalid rotation, an unrepresentable translation or a motor
    /// that fails the Study check.
    #[inline]
    fn try_from(g: na::Isometry<S, R, 3>) -> Result<Self, Self::Error> {
        rigid(g.rotation.try_into()?, g.translation.vector.into())
    }
}

impl<S: Scalar + na::RealField, R> From<Sim3<S>> for na::Similarity<S, R, 3>
where
    R: na::AbstractRotation<S, 3> + From<So3<S>>,
{
    /// `p ↦ sRp + t` with the same positive scale.
    ///
    /// # Panics
    ///
    /// nalgebra rejects a zero scale, which violates the `Sim3` invariant.
    #[inline]
    fn from(g: Sim3<S>) -> Self {
        let t = na::Vector3::from(g.translation());
        Self::from_parts(t.into(), g.rotation().into(), g.scale())
    }
}

impl<S: Scalar, R> TryFrom<na::Similarity<S, R, 3>> for Sim3<S>
where
    R: na::AbstractRotation<S, 3> + TryInto<So3<S>, Error = ConversionError>,
{
    type Error = ConversionError;

    /// Reads the similarity `p ↦ sRp + t`.
    ///
    /// # Errors
    ///
    /// Rejects an invalid rotation, non-finite translation or
    /// nonpositive or non-finite scale.
    #[inline]
    fn try_from(g: na::Similarity<S, R, 3>) -> Result<Self, Self::Error> {
        let s = g.scaling();
        let pose = g.isometry;
        similarity(pose.rotation.try_into()?, pose.translation.vector.into(), s)
    }
}

/// `q = (s, −b)` and `½(0, t) q = (−c, −m)` for a rigid motor.
impl<S: Scalar> From<Motor<S>> for na::DualQuaternion<S> {
    /// Preserves the raw motor coefficients under the dual quaternion sign convention.
    #[inline]
    fn from(motor: Motor<S>) -> Self {
        let (s, b, c, m) = motor.parts();
        let [x, y, z] = (-b).0;
        let [i, j, k] = (-m).0;
        Self::from_real_and_dual(na::Quaternion::new(s, x, y, z), na::Quaternion::new(-c, i, j, k))
    }
}

impl<S: Scalar> From<na::DualQuaternion<S>> for Motor<S> {
    /// Maps `(s, −b) + ε(−c, −m)` to a raw PGA motor `(s, b, c, m)`.
    #[inline]
    fn from(q: na::DualQuaternion<S>) -> Self {
        let [x, y, z, w]: [S; 4] = q.real.coords.into();
        let [i, j, k, d]: [S; 4] = q.dual.coords.into();
        Self::from_parts(w, -Vec3::new(x, y, z), -d, -Vec3::new(i, j, k))
    }
}

impl<S: Scalar> From<Se3<S>> for na::UnitDualQuaternion<S> {
    /// Preserves the real and dual parts of the unit motor.
    #[inline]
    fn from(g: Se3<S>) -> Self {
        Self::new_unchecked(g.motor().into())
    }
}

impl<S: Scalar> TryFrom<na::UnitDualQuaternion<S>> for Se3<S> {
    type Error = ConversionError;

    /// Preserves both quaternion parts, including the sign.
    ///
    /// # Errors
    ///
    /// Returns [`ConversionError::Study`] if [`Se3::try_from_motor`] rejects the motor.
    #[inline]
    fn try_from(q: na::UnitDualQuaternion<S>) -> Result<Self, Self::Error> {
        Self::try_from_motor(q.into_inner().into()).ok_or(ConversionError::Study)
    }
}

group_matrix!(<S> So3<S>, na::Matrix3<S>, rotation);
group_matrix!(<S> Se3<S>, na::Matrix4<S>, rigid_matrix);
group_matrix!(<S> Sim3<S>, na::Matrix4<S>, similarity_matrix);
group_matrix!(<S> Se23<S>, na::Matrix5<S>, extended_matrix);
