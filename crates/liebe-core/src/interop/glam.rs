//! glam has distinct concrete types for each precision and alignment.

use ::glam::{
    Affine3, Affine3A, DAffine3, DMat2, DMat3, DMat4, DQuat, DVec2, DVec3, DVec4, Mat2, Mat3,
    Mat3A, Mat4, Quat, Vec2, Vec3, Vec3A, Vec4,
};

use super::{ConversionError, extended, rigid, similarity};
use crate::{Matrix, Se3, Se23, Sim3, So3, Vector};

macro_rules! coordinates {
    ($s:ty, $n:literal, $vector:ty, $matrix:ty) => {
        impl From<Vector<$s, $n>> for $vector {
            /// Preserves coordinate order, including for aligned vectors.
            #[inline]
            fn from(v: Vector<$s, $n>) -> Self {
                Self::from_array(v.0)
            }
        }

        impl From<$vector> for Vector<$s, $n> {
            /// Reads only the mathematical coordinates, excluding any padding.
            #[inline]
            fn from(v: $vector) -> Self {
                Self(v.to_array())
            }
        }

        impl From<Matrix<$s, $n, $n>> for $matrix {
            /// Converts row storage to glam columns without changing the linear map.
            #[inline]
            fn from(m: Matrix<$s, $n, $n>) -> Self {
                Self::from_cols_array_2d(&m.transpose().0)
            }
        }

        impl From<$matrix> for Matrix<$s, $n, $n> {
            /// Converts glam columns to row storage without changing the linear map.
            #[inline]
            fn from(m: $matrix) -> Self {
                Self(m.to_cols_array_2d()).transpose()
            }
        }
    };
}

coordinates!(f32, 2, Vec2, Mat2);
coordinates!(f32, 3, Vec3, Mat3);
coordinates!(f32, 3, Vec3A, Mat3A);
coordinates!(f32, 4, Vec4, Mat4);
coordinates!(f64, 2, DVec2, DMat2);
coordinates!(f64, 3, DVec3, DMat3);
coordinates!(f64, 4, DVec4, DMat4);

macro_rules! quaternions {
    ($s:ty, $quat:ty, $vector:ty) => {
        impl From<So3<$s>> for $quat {
            /// Reorders `[w, x, y, z]` to `[x, y, z, w]` without changing the sign.
            #[inline]
            fn from(r: So3<$s>) -> Self {
                let [w, x, y, z] = r.quaternion();
                Self::from_xyzw(x, y, z, w)
            }
        }

        impl TryFrom<$quat> for So3<$s> {
            type Error = ConversionError;

            /// Reorders `[x, y, z, w]` to `[w, x, y, z]` and normalizes.
            ///
            /// # Errors
            ///
            /// Returns [`ConversionError::Quaternion`] for a zero or non-finite quaternion.
            #[inline]
            fn try_from(q: $quat) -> Result<Self, Self::Error> {
                let [x, y, z, w] = q.to_array();
                Self::try_from_quaternion([w, x, y, z]).ok_or(ConversionError::Quaternion)
            }
        }

        impl From<Se3<$s>> for ($quat, $vector) {
            /// The rotation and translation `(q, t)`.
            #[inline]
            fn from(g: Se3<$s>) -> Self {
                (g.rotation().into(), g.translation().into())
            }
        }

        impl TryFrom<($quat, $vector)> for Se3<$s> {
            type Error = ConversionError;

            /// Reads the rigid motion `p ↦ Rp + t`.
            ///
            /// # Errors
            ///
            /// Rejects a zero or non-finite quaternion, an unrepresentable translation
            /// or a motor that fails the Study check.
            #[inline]
            fn try_from((q, t): ($quat, $vector)) -> Result<Self, Self::Error> {
                rigid(q.try_into()?, t.into())
            }
        }

        impl From<Sim3<$s>> for ($quat, $vector, $s) {
            /// The components `(q, t, s)` with translation in destination units.
            #[inline]
            fn from(g: Sim3<$s>) -> Self {
                (g.rotation().into(), g.translation().into(), g.scale())
            }
        }

        impl TryFrom<($quat, $vector, $s)> for Sim3<$s> {
            type Error = ConversionError;

            /// Reads the similarity `p ↦ sRp + t`.
            ///
            /// # Errors
            ///
            /// Rejects a zero or non-finite quaternion, non-finite translation or
            /// nonpositive or non-finite scale.
            #[inline]
            fn try_from((q, t, s): ($quat, $vector, $s)) -> Result<Self, Self::Error> {
                similarity(q.try_into()?, t.into(), s)
            }
        }

        impl From<Se23<$s>> for ($quat, $vector, $vector) {
            /// The attitude, velocity and position `(q, v, p)`.
            #[inline]
            fn from(g: Se23<$s>) -> Self {
                (g.rotation().into(), g.velocity().into(), g.position().into())
            }
        }

        impl TryFrom<($quat, $vector, $vector)> for Se23<$s> {
            type Error = ConversionError;

            /// Reads attitude, velocity and position in that order.
            ///
            /// # Errors
            ///
            /// Rejects a zero or non-finite quaternion or non-finite vector.
            #[inline]
            fn try_from((q, v, p): ($quat, $vector, $vector)) -> Result<Self, Self::Error> {
                extended(q.try_into()?, v.into(), p.into())
            }
        }
    };
}

quaternions!(f32, Quat, Vec3);
quaternions!(f64, DQuat, DVec3);

group_matrix!(So3<f32>, Mat3, rotation);
group_matrix!(So3<f32>, Mat3A, rotation);
group_matrix!(So3<f64>, DMat3, rotation);
group_matrix!(Se3<f32>, Mat4, rigid_matrix);
group_matrix!(Se3<f64>, DMat4, rigid_matrix);
group_matrix!(Sim3<f32>, Mat4, similarity_matrix);
group_matrix!(Sim3<f64>, DMat4, similarity_matrix);

macro_rules! affine {
    ($group:ident<$s:ty>, $affine:ty, $matrix:ty) => {
        impl From<$group<$s>> for $affine {
            /// The affine map given by the top three rows of the homogeneous matrix.
            #[inline]
            fn from(g: $group<$s>) -> Self {
                Self::from_mat4(g.into())
            }
        }

        impl TryFrom<$affine> for $group<$s> {
            type Error = ConversionError;

            /// Checks whether the affine map belongs to the requested group.
            ///
            /// # Errors
            ///
            /// Rejects invalid rotations or scales, shear, unrepresentable translations
            /// and rigid motions that fail the Study check.
            #[inline]
            fn try_from(g: $affine) -> Result<Self, Self::Error> {
                Self::try_from(<$matrix>::from(g))
            }
        }
    };
}

affine!(Se3<f32>, Affine3, Mat4);
affine!(Se3<f32>, Affine3A, Mat4);
affine!(Se3<f64>, DAffine3, DMat4);
affine!(Sim3<f32>, Affine3, Mat4);
affine!(Sim3<f32>, Affine3A, Mat4);
affine!(Sim3<f64>, DAffine3, DMat4);
