//! Conversions between liebe, nalgebra and glam with fixed-size storage.
//!
//! Enable either or both of the `nalgebra` and `glam` features. They work with
//! `libm` without an allocator. All conversions preserve the scalar type.
//!
//! | liebe | nalgebra | glam (use the `D` prefix for `f64`) |
//! | --- | --- | --- |
//! | [`Vector`](crate::Vector) | `SVector` | `Vec2`, `Vec3`, `Vec3A`, `Vec4` |
//! | [`Matrix`] | `SMatrix` | `Mat2`, `Mat3`, `Mat3A`, `Mat4` |
//! | [`So3`] | `Quaternion`, `UnitQuaternion`, `Rotation3`, `Matrix3` | `Quat`, `Mat3`, `Mat3A` |
//! | [`Se3`] | `Isometry3`, `IsometryMatrix3`, `UnitDualQuaternion`, `Matrix4` | `(Quat, Vec3)`, `Affine3`, `Affine3A`, `Mat4` |
//! | [`Sim3`] | `Similarity3`, `SimilarityMatrix3`, `Matrix4` | `(Quat, Vec3, scale)`, `Affine3`, `Affine3A`, `Mat4` |
//! | [`Se23`] | `Matrix5` | `(Quat, Vec3, Vec3)` |
//! | [`Motor`] | `DualQuaternion` | |
//!
//! The aligned glam types ending in `A` are specific to `f32`. Use [`From`] for
//! vectors, matrices, raw motors and exports. Tuples follow the argument order
//! of each group's `new` constructor. Matrix entries keep their `(row, column)`
//! coordinates across the two storage orders. For example, the translation
//! in a homogeneous transform stays in the last column.
//!
//! Use [`TryFrom`] to import a group element. Both libraries store quaternions
//! as `[x, y, z, w]`. Import reorders and normalizes finite nonzero quaternions
//! using [`So3::try_from_quaternion`], preserving their sign. A round trip through
//! a matrix can return either sign. Positions, velocities and translations must
//! be finite. All rigid imports use [`Se3::try_from_motor`] to check the Study
//! condition without projection. Even a finite translation can cause the
//! absolute Study residual to exceed [`Scalar::STUDY_TOL`] after rounding.
//! A `DualQuaternion` converts to a raw motor without any validity check.
//!
//! Similarities require a positive, finite scale. Matrix imports check the
//! full rotation block after removing that scale. At the largest finite scale,
//! a rounded column length can overflow even when every entry is finite.
//! In this case the block divided by [`Scalar::MAX`] must pass the same check.
//!
//! ```
//! # #[cfg(feature = "glam")]
//! # {
//! use liebe_core::{Se3, So3, Vec3};
//!
//! let q = glam::Quat::from_xyzw(0.0, 0.0, -1.0, 0.0);
//! let rotation = So3::try_from(q)?;
//! assert_eq!(rotation.quaternion(), [0.0, 0.0, 0.0, -1.0]);
//! let pose = Se3::new(rotation, Vec3::new(2.0, 3.0, 4.0));
//! let affine = glam::Affine3A::from(pose);
//! assert_eq!(affine.transform_point3(glam::Vec3::X), glam::vec3(1.0, 3.0, 4.0));
//! assert_eq!(Se3::try_from(affine)?.to_matrix(), pose.to_matrix());
//! # }
//! # Ok::<(), liebe_core::interop::ConversionError>(())
//! ```
//!
//! ```
//! # #[cfg(feature = "nalgebra")]
//! # {
//! use liebe_core::{Sim3, Vec3};
//! use nalgebra::{Similarity3, Translation3, UnitQuaternion};
//!
//! let t = Translation3::new(1.0, 2.0, 3.0);
//! let map = Similarity3::from_parts(t, UnitQuaternion::identity(), 2.0);
//! let similarity = Sim3::try_from(map)?;
//! assert_eq!(similarity * Vec3::unit(0), Vec3::new(3.0, 2.0, 3.0));
//! assert_eq!(Similarity3::from(similarity), map);
//! # }
//! # Ok::<(), liebe_core::interop::ConversionError>(())
//! ```

use core::fmt;

use crate::{Mat3, Matrix, Motor, Scalar, Se3, Se23, Sim3, So3, Vec3};

/// An external transform cannot be represented by the requested Lie group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub enum ConversionError {
    /// The quaternion is zero or contains a non-finite component.
    Quaternion,
    /// The rotation block fails `det R > 0` or `max |RᵀR − I| ≤ 32ε`.
    Rotation,
    /// A vector is non-finite or a nonzero translation overflows or vanishes in motor form.
    Vector,
    /// The similarity scale is nonpositive or non-finite.
    Scale,
    /// A homogeneous matrix has a noncanonical bottom row or rows.
    Homogeneous,
    /// A rigid motion's motor fails [`Se3::try_from_motor`].
    Study,
}

impl fmt::Display for ConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Quaternion => "expected a finite nonzero quaternion",
            Self::Rotation => "expected a proper rotation matrix",
            Self::Vector => "expected a representable translation, velocity or position",
            Self::Scale => "expected a positive finite scale",
            Self::Homogeneous => "invalid bottom rows of a homogeneous transform",
            Self::Study => "expected a unit dual quaternion with finite translation",
        })
    }
}

impl core::error::Error for ConversionError {}

/// `RᵀR = I`, `det R > 0`. Check both before applying Shepperd's formula.
#[inline]
fn rotation<S: Scalar>(r: Mat3<S>) -> Result<So3<S>, ConversionError> {
    // Normalization, quaternion expansion, scale recovery and three-term dot products.
    let tolerance = S::lit(32.0) * S::EPSILON;
    if (r.transpose() * r - Mat3::identity()).max_abs() <= tolerance && r.determinant() > S::ZERO {
        Ok(So3::from_matrix(&r))
    } else {
        Err(ConversionError::Rotation)
    }
}

#[inline]
fn finite<S: Scalar>(v: Vec3<S>) -> Result<Vec3<S>, ConversionError> {
    if v.0.into_iter().all(S::is_finite) { Ok(v) } else { Err(ConversionError::Vector) }
}

#[inline]
fn rigid<S: Scalar>(r: So3<S>, t: Vec3<S>) -> Result<Se3<S>, ConversionError> {
    let motor = Motor::new(r, t);
    // Encoding ½t can erase the smallest translations. Decoding can overflow for large t.
    if finite(motor.translation())? == Vec3::zeros() && t != Vec3::zeros() {
        return Err(ConversionError::Vector);
    }
    Se3::try_from_motor(motor).ok_or(ConversionError::Study)
}

#[inline]
fn similarity<S: Scalar>(r: So3<S>, t: Vec3<S>, s: S) -> Result<Sim3<S>, ConversionError> {
    Sim3::try_new(r, finite(t)?, s).ok_or(ConversionError::Scale)
}

#[inline]
fn extended<S: Scalar>(r: So3<S>, v: Vec3<S>, p: Vec3<S>) -> Result<Se23<S>, ConversionError> {
    Ok(Se23::new(r, finite(v)?, finite(p)?))
}

/// `[[A, t], [0, 1]] ↦ (A, t)`.
#[inline]
fn affine<S: Scalar>(m: Matrix<S, 4, 4>) -> Result<(Mat3<S>, Vec3<S>), ConversionError> {
    if m[3] != [S::ZERO, S::ZERO, S::ZERO, S::ONE] {
        return Err(ConversionError::Homogeneous);
    }
    Ok((m.block(0, 0), m.column(3).segment(0)))
}

#[inline]
fn rigid_matrix<S: Scalar>(m: Matrix<S, 4, 4>) -> Result<Se3<S>, ConversionError> {
    let (r, t) = affine(m)?;
    rigid(rotation(r)?, t)
}

/// `A = sR` implies `s = ‖A e₁‖`. Test the whole block after removing the scale.
#[inline]
fn similarity_matrix<S: Scalar>(m: Matrix<S, 4, 4>) -> Result<Sim3<S>, ConversionError> {
    let (a, t) = affine(m)?;
    let pivot = a.max_abs();
    if !pivot.is_finite() || pivot == S::ZERO {
        return Err(ConversionError::Scale);
    }
    // Divide directly because the reciprocal of a subnormal pivot can overflow.
    let s = pivot * a.column(0).map(|x| x / pivot).norm();
    if s > S::MAX {
        // Rounding a column length at MAX can overflow. Reject genuinely larger scales.
        let r = rotation(a.map(|x| x / S::MAX)).map_err(|_| ConversionError::Scale)?;
        return similarity(r, t, S::MAX);
    }
    if !s.is_finite() || s == S::ZERO {
        return Err(ConversionError::Scale);
    }
    similarity(rotation(a.map(|x| x / s))?, t, s)
}

#[cfg(feature = "nalgebra")]
#[inline]
fn extended_matrix<S: Scalar>(m: Matrix<S, 5, 5>) -> Result<Se23<S>, ConversionError> {
    let (o, i) = (S::ZERO, S::ONE);
    if m[3] != [o, o, o, i, o] || m[4] != [o, o, o, o, i] {
        return Err(ConversionError::Homogeneous);
    }
    extended(rotation(m.block(0, 0))?, m.column(3).segment(0), m.column(4).segment(0))
}

macro_rules! group_matrix {
    ($(<$generic:ident>)? $group:ident<$s:ty>, $matrix:ty, $decode:ident) => {
        impl $(<$generic: Scalar>)? From<$group<$s>> for $matrix {
            /// The matrix of the group action in column-vector convention.
            #[inline]
            fn from(g: $group<$s>) -> Self {
                g.to_matrix().into()
            }
        }

        impl $(<$generic: Scalar>)? TryFrom<$matrix> for $group<$s> {
            type Error = ConversionError;

            /// Reads the group element from its matrix representation.
            ///
            /// # Errors
            ///
            /// Rejects malformed homogeneous rows, unrepresentable vectors, invalid
            /// rotations or scales and rigid motions that fail the Study check.
            #[inline]
            fn try_from(m: $matrix) -> Result<Self, Self::Error> {
                super::$decode(m.into())
            }
        }
    };
}

#[cfg(feature = "glam")]
mod glam;
#[cfg(feature = "nalgebra")]
mod nalgebra;
