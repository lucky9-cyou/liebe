//! Conversions must agree on component order and on the action of each transform.

#![cfg(any(feature = "nalgebra", feature = "glam"))]

mod common;

mod single {
    type S = f32;
    #[cfg(feature = "glam")]
    use ::glam::{Affine3, Mat2, Mat3, Mat4, Quat, Vec2, Vec3 as GVec3, Vec4};

    include!("interop/cases.rs");
}

mod double {
    type S = f64;
    #[cfg(feature = "glam")]
    use ::glam::{
        DAffine3 as Affine3, DMat2 as Mat2, DMat3 as Mat3, DMat4 as Mat4, DQuat as Quat,
        DVec2 as Vec2, DVec3 as GVec3, DVec4 as Vec4,
    };

    include!("interop/cases.rs");
}

#[cfg(feature = "glam")]
#[test]
fn aligned_glam_types_preserve_the_action_on_points() {
    use ::glam::{Affine3A, Mat3A, Vec3A};
    use liebe_core::interop::ConversionError;
    use liebe_core::{Mat3, Se3, Sim3, So3, Vec3};

    let rotation = So3::from_quaternion([0.5, 0.5, 0.5, 0.5]);
    let matrix = Mat3A::from(rotation);
    assert_eq!(matrix * Vec3A::X, Vec3A::Y);
    assert_eq!(Mat3::from(matrix), rotation.to_matrix());
    assert_eq!(So3::try_from(matrix), Ok(rotation));

    let t = Vec3::from(Vec3A::new(3.0, 2.0, 1.0));
    assert_eq!(Vec3A::from(t), Vec3A::new(3.0, 2.0, 1.0));
    let pose = Se3::new(rotation, t);
    let similarity = Sim3::new(rotation, t, 2.0);
    let rigid_map = Affine3A::from(pose);
    let scaled_map = Affine3A::from(similarity);
    assert_eq!(rigid_map.transform_point3a(Vec3A::X), Vec3A::new(3.0, 3.0, 1.0));
    assert_eq!(scaled_map.transform_point3a(Vec3A::X), Vec3A::new(3.0, 4.0, 1.0));
    assert_eq!(Se3::try_from(rigid_map), Ok(pose));
    assert_eq!(Sim3::try_from(scaled_map), Ok(similarity));
    assert_eq!(Se3::try_from(scaled_map), Err(ConversionError::Rotation));
}
