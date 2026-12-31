// The same contracts hold in both precisions.

use liebe_core::interop::ConversionError;
use liebe_core::{LieGroup, Matrix, Scalar, Se3, Se23, Sim3, So3, Vec3, Vector};
use proptest::prelude::*;

use crate::common::{assert_close, rotation_vector, stress_angle};

/// A 120° cycle of the axes, with a negative scalar to reveal accidental sign flips.
fn cycle() -> So3<S> {
    So3::from_quaternion([-0.5, -0.5, -0.5, -0.5])
}

#[cfg(feature = "nalgebra")]
mod nalgebra {
    use ::nalgebra as na;

    use super::*;

    #[test]
    fn rectangular_matrices_keep_row_and_column_indices() {
        let m: Matrix<S, 2, 3> = Matrix([[1., 2., 3.], [4., 5., 6.]]);
        let a = na::SMatrix::from(m);
        assert_eq!(a.as_slice(), &[1., 4., 2., 5., 3., 6.]);
        assert_eq!(Matrix::from(a), m);
        let xi: Vector<S, 6> = Vector([1., 2., 3., -1., -2., -3.]);
        let v = na::SVector::from(xi);
        assert_eq!(v.as_slice(), &xi.0);
        assert_eq!(Vector::from(v), xi);
    }

    #[test]
    fn quaternion_coordinates_are_xyzw_and_keep_the_sign() {
        let q = na::Quaternion::<S>::new(-4., 1., 2., -3.);
        let r = So3::try_from(q).unwrap();
        let [w, x, y, z] = r.quaternion();
        assert_eq!(r, So3::from_quaternion([-4., 1., 2., -3.]));
        assert_eq!(na::Quaternion::from(r).coords.as_slice(), &[x, y, z, w]);
        let unit = na::UnitQuaternion::from(r);
        assert_eq!(unit.coords.as_slice(), &[x, y, z, w]);
        assert_eq!(So3::try_from(unit), So3::try_from(unit.into_inner()));
        assert_eq!(na::Rotation3::from(r).into_inner(), na::Matrix3::from(r));
        let matrix = na::Rotation3::from(cycle());
        assert_eq!(So3::try_from(matrix).unwrap().to_matrix(), cycle().to_matrix());
    }

    #[test]
    fn unchecked_nalgebra_values_are_validated() {
        let zero = na::UnitQuaternion::<S>::new_unchecked(na::Quaternion::new(0., 0., 0., 0.));
        assert_eq!(So3::try_from(zero), Err(ConversionError::Quaternion));
        let g = na::Isometry3::from_parts(na::Translation3::identity(), zero);
        assert_eq!(Se3::try_from(g), Err(ConversionError::Quaternion));
        let bad = na::Rotation3::<S>::from_matrix_unchecked(na::Matrix3::repeat(S::NAN));
        assert_eq!(So3::try_from(bad), Err(ConversionError::Rotation));
        for s in [-1.0, S::INFINITY, S::NAN] {
            let g = na::Similarity3::from_scaling(s);
            assert_eq!(Sim3::try_from(g), Err(ConversionError::Scale));
        }
        let g = na::Isometry3::translation(0., S::NAN, 1.);
        assert_eq!(Se3::try_from(g), Err(ConversionError::Vector));
        assert_eq!(
            Sim3::try_from(na::Similarity3::from_isometry(g, 1.)),
            Err(ConversionError::Vector)
        );
    }

    #[test]
    fn rigid_and_scaled_maps_match_nalgebra_point_actions() {
        let t = Vec3::new(3., 2., 1.);
        let rigid = Se3::new(cycle(), t);
        let scaled = Sim3::new(cycle(), t, 2.);
        let x = na::Point3::new(1., 0., 0.);
        let pose = na::Isometry3::from(rigid);
        let similarity = na::Similarity3::from(scaled);
        assert_eq!(pose * x, na::Point3::new(3., 3., 1.));
        assert_eq!(similarity * x, na::Point3::new(3., 4., 1.));
        assert_eq!(Se3::try_from(pose), Ok(rigid));
        assert_eq!(Sim3::try_from(similarity), Ok(scaled));
        assert_eq!(na::Matrix4::from(rigid), pose.to_homogeneous());
        assert_eq!(na::Matrix4::from(scaled), similarity.to_homogeneous());
        assert_eq!(Se3::try_from(similarity.to_homogeneous()), Err(ConversionError::Rotation));
    }

    #[test]
    fn matrix_backed_transforms_keep_the_same_action() {
        let t = Vec3::new(-3., 5., 9.);
        let rigid = Se3::new(cycle(), t);
        let scaled = Sim3::new(cycle(), t, 3.);
        let pose = na::IsometryMatrix3::from(rigid);
        let similarity = na::SimilarityMatrix3::from(scaled);
        let x = na::Point3::new(1., 0., 0.);
        assert_eq!(pose * x, na::Point3::new(-3., 6., 9.));
        assert_eq!(similarity * x, na::Point3::new(-3., 8., 9.));
        assert_eq!(Se3::try_from(pose).unwrap().to_matrix(), rigid.to_matrix());
        assert_eq!(Sim3::try_from(similarity).unwrap().to_matrix(), scaled.to_matrix());
    }

    #[test]
    fn dual_quaternion_signs_match_nalgebra_and_raw_coefficients_roundtrip() {
        use liebe_core::Motor;

        let raw = Motor::from_array([1., -2., 3., -4., 5., -6., 7., -8.]);
        let q = na::DualQuaternion::<S>::from(raw);
        assert_eq!(q.real, na::Quaternion::new(1., 2., -3., 4.));
        assert_eq!(q.dual, na::Quaternion::new(-5., 6., -7., 8.));
        assert_eq!(Motor::from(q), raw);
        let pose = Se3::new(cycle(), Vec3::new(-3., 2., -1.));
        let dual = na::UnitDualQuaternion::from(pose);
        let reference = na::UnitDualQuaternion::from_isometry(&na::Isometry3::from(pose));
        assert_eq!(dual.into_inner().real.coords, reference.into_inner().real.coords);
        assert_eq!(dual.into_inner().dual.coords, reference.into_inner().dual.coords);
        assert_eq!(Se3::try_from(dual), Ok(pose));
    }

    #[test]
    fn dual_quaternion_import_checks_the_study_condition() {
        let mut q = na::DualQuaternion::<S>::identity();
        q.dual = na::Quaternion::new(1., 0., 0., 0.);
        let invalid = na::UnitDualQuaternion::new_unchecked(q);
        assert_eq!(Se3::try_from(invalid), Err(ConversionError::Study));
    }

    #[test]
    fn extended_pose_orders_velocity_before_position_and_checks_both_bottom_rows() {
        let g = Se23::new(cycle(), Vec3::unit(1), Vec3::unit(2));
        let m = na::Matrix5::from(g);
        assert_eq!(m.column(3).as_slice(), &[0., 1., 0., 1., 0.]);
        assert_eq!(m.column(4).as_slice(), &[0., 0., 1., 0., 1.]);
        assert_eq!(Se23::try_from(m).unwrap().to_matrix(), g.to_matrix());
        for row in [3, 4] {
            let mut bad = m;
            bad[(row, 1)] = S::MIN_POSITIVE;
            assert_eq!(Se23::try_from(bad), Err(ConversionError::Homogeneous));
        }
        let mut bad = m;
        bad[(0, 4)] = S::INFINITY;
        assert_eq!(Se23::try_from(bad), Err(ConversionError::Vector));
    }
}

#[cfg(feature = "glam")]
mod glam {
    use super::*;

    #[test]
    fn matrix_columns_and_coordinate_order_match_glam() {
        let a = Mat2::from_cols(Vec2::X, Vec2::new(-2., 3.));
        let m = Matrix::from(a);
        assert_eq!(m, Matrix([[1., -2.], [0., 3.]]));
        assert_eq!(Mat2::from(m), a);
        assert_eq!(Vec2::from(Vector::from(a.y_axis)), a.y_axis);

        let p = Vec4::new(1., -2., 3., 1.);
        let m = Mat4::from_cols(Vec4::X, Vec4::Y, Vec4::Z, p);
        assert_eq!(Matrix::from(m).column(3), Vector([1., -2., 3., 1.]));
        assert_eq!(Mat4::from(Matrix::from(m)), m);
        assert_eq!(Vec4::from(Vector::from(p)), p);
        assert_eq!(Mat3::from(cycle()) * GVec3::Y, GVec3::Z);
    }

    #[test]
    fn quaternion_import_reorders_and_normalizes_any_finite_nonzero_scale() {
        let q = Quat::from_xyzw(1., 2., -3., -4.);
        let r = So3::try_from(q).unwrap();
        assert_eq!(r, So3::from_quaternion([-4., 1., 2., -3.]));
        let [w, x, y, z] = r.quaternion();
        assert_eq!(Quat::from(r).to_array(), [x, y, z, w]);
        for magnitude in [S::from_bits(1), S::MAX] {
            let q = Quat::from_xyzw(0., -magnitude, 0., 0.);
            let r = So3::try_from(q).unwrap();
            assert_eq!(r.quaternion(), [0., 0., -1., 0.]);
        }
        for w in [0., S::NAN, S::INFINITY] {
            assert_eq!(
                So3::try_from(Quat::from_xyzw(0., 0., 0., w)),
                Err(ConversionError::Quaternion)
            );
        }
    }

    #[test]
    fn affine_maps_preserve_the_translation_after_rotation_and_scale() {
        let t = GVec3::new(3., 2., 1.);
        let q = Quat::from(cycle());
        let pose = Affine3::from_rotation_translation(q, t);
        let similarity = Affine3::from_scale_rotation_translation(GVec3::splat(2.), q, t);
        let rigid = Se3::try_from(pose).unwrap();
        let scaled = Sim3::try_from(similarity).unwrap();
        assert_eq!(rigid * Vec3::unit(0), Vec3::new(3., 3., 1.));
        assert_eq!(scaled * Vec3::unit(0), Vec3::new(3., 4., 1.));
        assert_eq!(Affine3::from(rigid), pose);
        assert_eq!(Affine3::from(scaled), similarity);
        assert_eq!(Mat4::from(rigid), Mat4::from(pose));
        assert_eq!(Mat4::from(scaled), Mat4::from(similarity));
    }

    #[test]
    fn tuples_keep_the_quaternion_sign_and_the_unscaled_translation() {
        let t = GVec3::new(-3., 2., 1.);
        let q = Quat::from(cycle());
        let pose = Se3::try_from((q, t)).unwrap();
        let parts: (Quat, GVec3) = pose.into();
        assert_eq!(parts, (q, t));
        let similarity = Sim3::try_from((q, t, S::MAX)).unwrap();
        let parts: (Quat, GVec3, S) = similarity.into();
        assert_eq!(parts, (q, t, S::MAX));
        assert_eq!(Se3::try_from((q, GVec3::NAN)), Err(ConversionError::Vector));
        for s in [0., -1., S::NAN, S::INFINITY] {
            assert_eq!(Sim3::try_from((q, t, s)), Err(ConversionError::Scale));
        }
    }

    #[test]
    fn extended_pose_tuple_keeps_the_quaternion_sign_and_vector_order() {
        let g = Se23::new(cycle(), Vec3::unit(1), Vec3::unit(2));
        let parts: (Quat, GVec3, GVec3) = g.into();
        assert_eq!(parts, (Quat::from(cycle()), GVec3::Y, GVec3::Z));
        assert_eq!(Se23::try_from(parts), Ok(g));
        let bad = (Quat::IDENTITY, GVec3::NAN, GVec3::ZERO);
        assert_eq!(Se23::try_from(bad), Err(ConversionError::Vector));
    }
}

fn check_import_error(m: Matrix<S, 4, 4>, error: ConversionError) {
    #[cfg(feature = "nalgebra")]
    {
        let a = ::nalgebra::Matrix4::from(m);
        assert_eq!(Se3::try_from(a), Err(error));
        assert_eq!(Sim3::try_from(a), Err(error));
    }
    #[cfg(feature = "glam")]
    {
        let a = Mat4::from(m);
        assert_eq!(Se3::try_from(a), Err(error));
        assert_eq!(Sim3::try_from(a), Err(error));
    }
}

#[test]
fn homogeneous_import_rejects_reflections_shear_and_nonuniform_scale() {
    let mut reflection = Matrix::identity();
    reflection[2][2] = -1.;
    let mut shear = Matrix::identity();
    shear[0][1] = 0.5;
    let mut stretch = Matrix::identity();
    stretch[1][1] = 2.;
    for m in [reflection, shear, stretch] {
        check_import_error(m, ConversionError::Rotation);
    }
}

#[test]
fn rotation_validation_checks_the_gram_matrix_at_the_roundoff_boundary() {
    let mut m = Matrix::identity();
    m[0][1] = 32. * S::EPSILON;
    #[cfg(feature = "nalgebra")]
    assert!(Se3::try_from(::nalgebra::Matrix4::from(m)).is_ok());
    #[cfg(feature = "glam")]
    assert!(Se3::try_from(Mat4::from(m)).is_ok());
    m[0][1] = 33. * S::EPSILON;
    check_import_error(m, ConversionError::Rotation);
}

#[test]
fn matrix_scale_must_be_positive_and_finite() {
    for scale in [0., S::NAN, S::INFINITY] {
        let mut m = Matrix::identity();
        m.set_block(0, 0, &liebe_core::Mat3::diagonal(&Vector([scale; 3])));
        #[cfg(feature = "nalgebra")]
        assert_eq!(Sim3::try_from(::nalgebra::Matrix4::from(m)), Err(ConversionError::Scale));
        #[cfg(feature = "glam")]
        assert_eq!(Sim3::try_from(Mat4::from(m)), Err(ConversionError::Scale));
    }
}

#[test]
fn homogeneous_import_validates_translation_and_the_bottom_row() {
    let mut m = Matrix::identity();
    m[2][3] = S::NAN;
    check_import_error(m, ConversionError::Vector);
    for col in 0..4 {
        let mut m = Matrix::identity();
        m[3][col] = S::MIN_POSITIVE;
        check_import_error(m, ConversionError::Homogeneous);
    }
}

#[test]
fn rigid_import_rejects_finite_translations_that_break_the_study_condition() {
    // The dual residual exceeds STUDY_TOL in both precisions, with and without FMA.
    let x: S = 53e6;
    #[cfg(feature = "nalgebra")]
    {
        use ::nalgebra as na;

        let q = na::UnitQuaternion::new_unchecked(na::Quaternion::new(-4., 1., 2., -3.));
        let pose = na::Isometry3::from_parts(na::Translation3::new(x, 0., 0.), q);
        assert_eq!(Se3::try_from(pose), Err(ConversionError::Study));
    }
    #[cfg(feature = "glam")]
    {
        let q = Quat::from_xyzw(1., 2., -3., -4.);
        assert_eq!(Se3::try_from((q, GVec3::X * x)), Err(ConversionError::Study));
    }
}

#[test]
fn rigid_import_rejects_translations_that_underflow_to_zero_in_motor_form() {
    let mut m = Matrix::identity();
    m[0][3] = S::from_bits(1);
    #[cfg(feature = "nalgebra")]
    assert_eq!(Se3::try_from(::nalgebra::Matrix4::from(m)), Err(ConversionError::Vector));
    #[cfg(feature = "glam")]
    assert_eq!(Se3::try_from(Mat4::from(m)), Err(ConversionError::Vector));
}

#[test]
fn scale_extraction_handles_overflow_underflow_and_subnormals() {
    for s in [S::from_bits(1), S::MIN_POSITIVE, S::MAX] {
        let g = Sim3::new(cycle(), Vec3::zeros(), s);
        #[cfg(feature = "nalgebra")]
        assert_eq!(
            Sim3::try_from(::nalgebra::Matrix4::from(g)).unwrap().to_matrix(),
            g.to_matrix()
        );
        #[cfg(feature = "glam")]
        assert_eq!(Sim3::try_from(Mat4::from(g)).unwrap().to_matrix(), g.to_matrix());
    }
}

fn check_maximum_scale_roundtrip(g: Sim3<S>) {
    let check = |recovered: Sim3<S>| {
        assert_eq!(recovered.scale(), S::MAX);
        assert_eq!(recovered.translation(), g.translation());
        // Shepperd normalization and expansion cost a few ulps per matrix entry.
        assert_close!(
            recovered.rotation().to_matrix(),
            g.rotation().to_matrix(),
            16. * S::EPSILON.to_f64()
        );
    };
    #[cfg(feature = "nalgebra")]
    check(Sim3::try_from(::nalgebra::Matrix4::from(g)).unwrap());
    #[cfg(feature = "glam")]
    check(Sim3::try_from(Mat4::from(g)).unwrap());
}

#[test]
fn rounded_column_norm_at_maximum_scale_preserves_the_rotation() {
    let r = So3::from_quaternion([2., 1., 2., 3.]);
    check_maximum_scale_roundtrip(Sim3::new(r, Vec3::zeros(), S::MAX));
}

#[test]
fn half_turn_at_maximum_scale_roundtrips_through_matrices() {
    // The exact rotation swaps x and y and negates z. Normalization rounds both
    // 2xy and 2(x² + y²) upwards in each precision.
    let r = So3::try_from_quaternion([0., 3., 3., 0.]).unwrap();
    let g = Sim3::try_new(r, Vec3::unit(0), S::MAX).unwrap();
    let m = g.to_matrix();
    assert_eq!(m[0][1], S::MAX);
    assert_eq!(m[2][2], -S::MAX);
    check_maximum_scale_roundtrip(g);
}

#[test]
fn finite_entries_cannot_hide_an_unrepresentable_scale() {
    // A half-turn about (1, 1, 1) scaled by 1.5 MAX has only finite entries.
    let mut m = Matrix::identity();
    let a = Matrix([[-0.5, 1., 1.], [1., -0.5, 1.], [1., 1., -0.5]]) * S::MAX;
    m.set_block(0, 0, &a);
    #[cfg(feature = "nalgebra")]
    assert_eq!(Sim3::try_from(::nalgebra::Matrix4::from(m)), Err(ConversionError::Scale));
    #[cfg(feature = "glam")]
    assert_eq!(Sim3::try_from(Mat4::from(m)), Err(ConversionError::Scale));
}

fn check_roundtrip(g: Sim3<S>, rotation: So3<S>, rigid: Se3<S>, similarity: Sim3<S>) {
    // Shepperd normalization plus matrix expansion cost a few ulps per component.
    // Scale recovery adds a three-entry norm. Translation entries start below 2.
    let eps = S::EPSILON.to_f64();
    assert_close!(rotation.to_matrix(), g.rotation().to_matrix(), 16. * eps);
    assert_close!(rigid.to_matrix(), g.rigid_part().to_matrix(), 16. * eps);
    assert_close!(similarity.rotation().to_matrix(), g.rotation().to_matrix(), 16. * eps);
    assert_close!(similarity.scale() / g.scale(), 1., 8. * eps);
    assert_eq!(similarity.translation(), g.translation());
}

proptest! {
    #[test]
    fn matrix_roundtrips_preserve_motion_near_half_turns_and_identity(
        omega in rotation_vector(stress_angle()),
        exponent in -30.0..30.0_f64,
    ) {
        let r = So3::exp(Vector(omega.0.map(S::lit)));
        let g = Sim3::new(r, Vec3::new(0.5, -1.5, 1.), S::lit(10_f64.powf(exponent)));
        #[cfg(feature = "nalgebra")]
        check_roundtrip(
            g,
            So3::try_from(::nalgebra::Matrix3::from(r)).unwrap(),
            Se3::try_from(::nalgebra::Matrix4::from(g.rigid_part())).unwrap(),
            Sim3::try_from(::nalgebra::Matrix4::from(g)).unwrap(),
        );
        #[cfg(feature = "glam")]
        check_roundtrip(
            g,
            So3::try_from(Mat3::from(r)).unwrap(),
            Se3::try_from(Mat4::from(g.rigid_part())).unwrap(),
            Sim3::try_from(Mat4::from(g)).unwrap(),
        );
    }
}
