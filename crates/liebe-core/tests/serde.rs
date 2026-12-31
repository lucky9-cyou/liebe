//! Storage order and untrusted-input checks for the allocation-free Serde feature.
#![cfg(feature = "serde")]

mod common;

use core::fmt::Debug;

use common::{any_vector, rotation_vector, stress_angle};
use liebe_core::frames::{In, Transform, Twist, Wrench, frames};
use liebe_core::{
    Bivector, LieGroup, Line, Matrix, Motor, Plane, Point, Rot6D, Rot9D, Scalar, Se3, Se23, Sim3,
    So3, Vec3, Vector,
};
use proptest::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde::de::value::{Error, SeqDeserializer};
use serde_json::{from_str, to_string};

fn roundtrip<T: Serialize + DeserializeOwned + PartialEq + Debug>(value: T) {
    let encoded = to_string(&value).expect("valid geometry");
    let decoded: T = from_str(&encoded).expect("read own encoding");
    assert_eq!(decoded, value);
    // Equality alone cannot distinguish the signs of zero.
    assert_eq!(to_string(&decoded).unwrap(), encoded);
}

fn layout<T: Serialize + DeserializeOwned + PartialEq + Debug>(value: T, expected: impl Serialize) {
    assert_eq!(to_string(&value).unwrap(), to_string(&expected).unwrap());
    roundtrip(value);
}

fn reject<T: DeserializeOwned>(input: &str) {
    assert!(from_str::<T>(input).is_err(), "accepted {input} as {}", core::any::type_name::<T>());
}

fn group_roundtrips<S: Scalar + Serialize + DeserializeOwned>(omega: Vec3<f64>, t: Vec3<f64>) {
    let rotation = So3::exp(Vector(omega.0.map(S::lit)));
    let translation = Vector(t.0.map(S::lit));
    let pose = Se3::new(rotation, translation);
    let similarity = Sim3::new(rotation, translation, S::lit(1.25));
    roundtrip(rotation);
    roundtrip(pose);
    roundtrip(similarity);
    roundtrip(Se23::new(rotation, translation, -translation));
    #[cfg(feature = "cga")]
    {
        use liebe_core::cga;

        let point = cga::Point::new(translation);
        let transform = cga::Similarity::from(similarity);
        roundtrip(point);
        roundtrip(transform * point);
        roundtrip(cga::Motor::from(pose));
        roundtrip(transform);
    }
}

proptest! {
    #[test]
    fn group_coefficients_survive_both_precisions(
        omega in rotation_vector(stress_angle()),
        t in any_vector::<3>(4.0),
    ) {
        group_roundtrips::<f32>(omega, t);
        group_roundtrips::<f64>(omega, t);
    }
}

#[test]
fn quaternion_keeps_hamilton_order_and_exact_half_turn_sign() {
    let q = [-0.0, -1.0, 0.0, -0.0];
    layout(So3::from_quaternion(q), q);
}

#[test]
fn rigid_pose_stores_signed_motor_in_basis_order() {
    let rotation = So3::from_quaternion([-0.5, 0.5, -0.5, 0.5]);
    let pose = Se3::new(rotation, Vec3::new(2.0, 4.0, 6.0));
    let motor = [-0.5, -0.5, 0.5, -0.5, 1.0, -2.0, 0.0, 3.0];
    layout(pose, motor);
    layout(pose.motor(), motor);
}

#[test]
fn similarity_and_extended_pose_keep_xyz_blocks_in_constructor_order() {
    let q = [0.5_f32, -0.5, 0.5, -0.5];
    let rotation = So3::from_quaternion(q);
    let v = [1.0, 2.0, 3.0];
    let p = [4.0, 5.0, 6.0];
    layout(Se23::new(rotation, Vector(v), Vector(p)), (q, v, p));
    layout(Sim3::new(rotation, Vector(p), 1.5), (q, p, 1.5));
}

#[test]
fn raw_pga_coefficients_preserve_weights_ideal_elements_and_nonunit_motors() {
    layout(Plane::new(1.0, 2.0, 3.0, 4.0), [4.0, 1.0, 2.0, 3.0]);
    layout(Point::from_homogeneous(Vec3::new(1.0, 2.0, 3.0), -2.0), [1.0, 2.0, 3.0, -2.0]);
    layout(Point::ideal(1.0, 2.0, 3.0), [1.0, 2.0, 3.0, 0.0]);
    roundtrip(Plane::new(0.0, 0.0, 0.0, 1.0));
    let d = Vec3::new(1.0, 2.0, 3.0);
    layout(Line::through(Vec3::new(4.0, 5.0, 6.0), d), [1.0, 2.0, 3.0, 3.0, -6.0, 3.0]);
    layout(Bivector::new(d, d), [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    roundtrip(Bivector::<f32>::from_twist(Vector::zeros()));
    let raw = [2.0, 1.0, 0.0, 0.0, 4.0, 3.0, 2.0, 1.0];
    layout(Motor::from_array(raw), raw);
}

#[test]
fn vectors_and_row_major_matrices_allow_const_dimensions_beyond_32_and_zero() {
    layout(Vector([f32::MAX, f32::from_bits(1), -0.0]), [f32::MAX, f32::from_bits(1), -0.0]);
    roundtrip(Vector([f64::MAX, f64::from_bits(1), -0.0, f64::MIN_POSITIVE]));
    let rows = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    layout(Matrix(rows), rows);
    roundtrip(Vector::<f32, 65>::unit(64));
    roundtrip(Matrix::<f64, 40, 40>::identity());
    roundtrip(Vector::<f32, 0>::zeros());
    roundtrip(Matrix::<f64, 0, 2>::zeros());
    roundtrip(Matrix::<f64, 2, 0>::zeros());
}

#[test]
fn continuous_representations_preserve_inputs_before_projection() {
    let columns = Rot6D::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0));
    layout(columns, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let rows = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    layout(Rot9D::from_matrix(&Matrix(rows)), rows);
}

frames!(World, Tool);

#[test]
fn static_tags_use_names_without_requiring_serde_on_markers() {
    let q = [0.0, 0.0, 1.0, 0.0];
    let world_from_tool = Transform::<World, Tool, _>::new(So3::from_quaternion(q));
    layout(world_from_tool, ("World", "Tool", q));
    layout(In::<Tool, _>::new(Point::ideal(1.0, 0.0, 0.0)), ("Tool", [1.0, 0.0, 0.0, 0.0]));
    let linear = Vec3::new(1.0, 2.0, 3.0);
    let angular = Vec3::new(4.0, 5.0, 6.0);
    let coordinates = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    layout(Twist::<World>::from_velocity(linear, angular), ("World", coordinates));
    layout(Wrench::<Tool>::from_load(linear, angular), ("Tool", coordinates));
}

#[test]
fn wrong_frame_names_and_reversed_transforms_are_rejected() {
    reject::<In<Tool, Vec3<f64>>>(r#"["World",[1,2,3]]"#);
    reject::<Twist<World>>(r#"["Tool",[1,2,3,4,5,6]]"#);
    reject::<Wrench<Tool>>(r#"["World",[1,2,3,4,5,6]]"#);
    type Attitude = Transform<World, Tool, So3<f64>>;
    reject::<Attitude>(r#"["Tool","World",[1,0,0,0]]"#);
    reject::<Attitude>(r#"["World","Other",[1,0,0,0]]"#);
    reject::<Attitude>(r#"["World","Tool",[0,0,0,0]]"#);
}

#[test]
fn malformed_tuple_lengths_and_ragged_matrices_are_rejected() {
    reject::<Vector<f32, 3>>("[1,2]");
    reject::<Vector<f64, 3>>("[1,2,3,4]");
    reject::<Matrix<f64, 2, 2>>("[[1,2],[3]]");
    reject::<Matrix<f64, 2, 2>>("[[1,2],[3,4],[5,6]]");
    reject::<So3<f32>>("[1,0,0,0,0]");
    reject::<Se23<f64>>("[[1,0,0,0],[1,2,3]]");
}

#[test]
fn nonfinite_numbers_are_rejected_even_outside_json() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let input = SeqDeserializer::<_, Error>::new([1.0, x, 0.0, 0.0].into_iter());
        assert!(<So3<f64> as serde::Deserialize>::deserialize(input).is_err());
        assert!(to_string(&Vector([0.0, x])).is_err());
    }
    reject::<Se23<f32>>("[[1,0,0,0],[1e60,0,0],[0,0,0]]");
    reject::<Sim3<f32>>("[[1,0,0,0],[0,0,0],1e60]");
}

#[test]
fn rotor_and_motor_checks_use_the_scalar_study_tolerance() {
    fn check<S: Scalar + Serialize + DeserializeOwned>() {
        let tol = S::STUDY_TOL;
        let w = S::ONE + tol * S::HALF * S::HALF;
        let q = [w, S::ZERO, S::ZERO, S::ZERO];
        let rotation: So3<S> = from_str(&to_string(&q).unwrap()).unwrap();
        assert_eq!(rotation.quaternion(), q);
        reject::<So3<S>>(&to_string(&[S::ONE + tol, S::ZERO, S::ZERO, S::ZERO]).unwrap());

        let z = S::ZERO;
        let motor = |c| Motor::from_array([S::ONE, z, z, z, c, z, z, z]);
        let pose: Se3<S> = from_str(&to_string(&motor(tol)).unwrap()).unwrap();
        assert_eq!(pose.motor(), motor(tol));
        reject::<Se3<S>>(&to_string(&motor(S::TWO * tol)).unwrap());
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn rotation_and_motor_round_the_same_norm_at_the_study_boundary() {
    fn check<S: Scalar + Serialize + DeserializeOwned>(s: S, y: S) {
        let q = [s, s, y, s];
        let motor = Motor::from_array([s, -s, -y, -s, S::ZERO, S::ZERO, S::ZERO, S::ZERO]);
        let rotation = from_str::<So3<S>>(&to_string(&q).unwrap()).ok();
        let motion = from_str::<Se3<S>>(&to_string(&motor).unwrap()).ok();
        assert_eq!(motion.map(|g| g.rotation()), rotation);
    }
    // Grouping the vector part separately changes the sum by one ulp at the cutoff.
    check(0.12217005_f32, 0.9773604);
    check(0.16012895_f32, 0.9607737);
    check(0.05241424183635798_f64, 0.9958705948908017);
    check(0.05852057359835788_f64, 0.994849751172084);
}

#[test]
fn invalid_group_elements_are_rejected_without_projection() {
    reject::<So3<f64>>("[0,0,0,0]");
    reject::<So3<f32>>("[0,2,0,0]");
    reject::<So3<f64>>("[1e300,0,0,0]");
    reject::<Se3<f32>>("[2,0,0,0,0,0,0,0]");
    reject::<Se3<f64>>("[1,0,0,0,0.001,0,0,0]");
    reject::<Se3<f64>>("[1,0,0,0,0,1e308,0,0]");
    reject::<Sim3<f64>>("[[1,0,0,0],[0,0,0],0]");
    reject::<Sim3<f32>>("[[1,0,0,0],[0,0,0],-1]");
    reject::<Se23<f64>>("[[0,0,0,0],[0,0,0],[0,0,0]]");
}

#[test]
fn zero_homogeneous_objects_and_nonsimple_lines_are_rejected() {
    reject::<Point<f32>>("[0,0,0,0]");
    reject::<Plane<f64>>("[0,0,0,0]");
    reject::<Motor<f64>>("[0,0,0,0,0,0,0,0]");
    reject::<Line<f32>>("[0,0,0,0,0,0]");
    reject::<Line<f64>>("[1,0,0,1,0,0]");
    reject::<Line<f64>>("[1e300,0,0,1e300,0,0]");
}

#[test]
fn zero_homogeneous_objects_cannot_be_written() {
    assert!(to_string(&Point::ideal(0.0, 0.0, 0.0)).is_err());
    assert!(to_string(&Plane::from_array([0.0; 4])).is_err());
    assert!(to_string(&Line::through(Vec3::<f32>::zeros(), Vec3::zeros())).is_err());
    assert!(to_string(&Motor::from_array([0.0; 8])).is_err());
}

#[test]
fn rotation_drift_is_rejected_before_writing_even_in_nested_groups() {
    let rotation: So3<f32> = from_str("[1.000004,0,0,0]").unwrap();
    roundtrip(rotation);
    let drifted = rotation * rotation;
    assert!(to_string(&drifted).is_err());
    assert!(to_string(&Sim3::from_rotation(drifted)).is_err());
    assert!(to_string(&Se23::new(drifted, Vec3::zeros(), Vec3::zeros())).is_err());
}

#[test]
fn large_translations_obey_the_same_study_check_in_both_directions() {
    fn check<S: Scalar + Serialize + DeserializeOwned>(distance: S) {
        let rotation = So3::from_quaternion([-4.0, 1.0, 2.0, -3.0].map(S::lit));
        let translation = Vec3::unit(0) * distance;
        roundtrip(Se3::from_translation(translation));
        let pose = Se3::new(rotation, translation);
        let raw = pose.motor();
        // The rotated dual part loses more than the absolute Study budget.
        assert!(raw.study_residuals()[1].abs() > S::STUDY_TOL);
        roundtrip(raw);
        reject::<Se3<S>>(&to_string(&raw).unwrap());
        assert!(to_string(&pose).is_err());
        #[cfg(feature = "cga")]
        assert!(to_string(&liebe_core::cga::Motor::from(pose)).is_err());
    }
    check(1e6_f32);
    check(1e8_f64);
}

#[cfg(feature = "cga")]
mod conformal {
    use liebe_core::{Point, Scalar, Se3, Sim3, So3, Vec3, cga};
    use serde::Serialize;
    use serde::de::DeserializeOwned;
    use serde_json::to_string;

    use super::{layout, reject, roundtrip};

    #[test]
    fn points_flats_and_rounds_follow_the_null_basis() {
        let x = Vec3::new(1.0, 2.0, 3.0);
        layout(cga::Local::new(x), x);
        layout(cga::Point::new(x), [1.0, 2.0, 3.0, 1.0, 7.0]);
        let sphere = cga::Sphere::new(x, 2.0);
        layout(sphere, [1.0, 2.0, 3.0, 1.0, 5.0]);
        let plane = cga::Plane::new(x, 4.0);
        layout(plane, [1.0, 2.0, 3.0, 0.0, -4.0]);
        roundtrip(!sphere);
        let line = cga::Line::through(Vec3::new(4.0, 5.0, 6.0), x);
        layout(line, [1.0, 2.0, 3.0, 3.0, -6.0, 3.0, 0.0, 0.0, 0.0, 0.0]);
        let circle = sphere ^ plane;
        layout(circle, circle.to_array());
        let pair = circle ^ cga::Sphere::new(Vec3::zeros(), 3.0);
        layout(pair, pair.to_array());
    }

    #[test]
    fn versors_preserve_all_sixteen_coefficients() {
        let rotation = So3::from_quaternion([0.5_f32, -0.5, 0.5, -0.5]);
        let t = Vec3::new(1.0, 2.0, 3.0);
        let motor = cga::Motor::from(Se3::new(rotation, t));
        layout(motor, motor.versor().to_array());
        let similarity = cga::Similarity::from(Sim3::new(rotation, t, 2.0));
        layout(similarity, similarity.versor().to_array());
        roundtrip(similarity.versor());
    }

    #[test]
    fn invalid_weights_incidence_and_blade_grades_are_rejected() {
        reject::<cga::Point<f32>>("[1,0,0,1,0]");
        reject::<cga::Point<f64>>("[0,0,0,0,1]");
        reject::<cga::Sphere<f64>>("[1,0,0,0,1]");
        reject::<cga::Plane<f32>>("[1,0,0,1,0]");
        reject::<cga::Plane<f64>>("[0,0,0,0,0]");
        reject::<cga::DualSphere<f64>>("[0,0,0,0,0]");
        reject::<cga::Line<f64>>("[1,0,0,0,0,0,0,1,0,0]");
        reject::<cga::Line<f64>>("[1,0,0,1,0,0,0,0,0,0]");
        // e23 + e1i is not simple, nor is its dual.
        reject::<cga::Circle<f64>>("[1,0,0,1,0,0,0,0,0,0]");
        reject::<cga::PointPair<f64>>("[0,-1,0,0,0,0,0,1,0,0]");
    }

    #[test]
    fn null_check_cannot_be_bypassed_by_overflow_or_underflow() {
        reject::<cga::Point<f64>>("[1e300,0,0,1,0]");
        reject::<cga::Point<f64>>("[1e-300,0,0,1,0]");
    }

    #[test]
    fn null_points_keep_subnormal_and_large_homogeneous_weights() {
        fn check<S: Scalar + Serialize + DeserializeOwned>() {
            for w in [S::MIN_POSITIVE * S::EPSILON, S::MIN_POSITIVE, -S::MAX, S::MAX] {
                let point = [w, w, S::ZERO, w, w];
                layout(cga::Point::try_from_array(point).unwrap(), point);
                let pga_point = Point::from_homogeneous(Vec3::new(w, w, S::ZERO), w);
                layout(cga::Point::try_from(pga_point).unwrap(), point);
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn malformed_conformal_objects_cannot_be_written() {
        let axis = Vec3::<f32>::unit(0);
        assert!(to_string(&cga::Point::new(axis * f32::MIN_POSITIVE)).is_err());
        assert!(to_string(&cga::Plane::new(Vec3::zeros(), 0.0)).is_err());
        assert!(to_string(&cga::DualSphere::from_array([0.0; 5])).is_err());
        assert!(to_string(&cga::Line::from_plucker(axis, axis)).is_err());
        let circle = cga::Circle::from_array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let pair = cga::PointPair::from_array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert!(to_string(&circle).is_err());
        assert!(to_string(&pair).is_err());
    }

    #[test]
    fn dilations_outside_the_unit_versor_budget_fail_before_writing() {
        fn check<S: Scalar + Serialize + DeserializeOwned>(scale: S) {
            let dilation = cga::Similarity::dilator(scale);
            let raw = dilation.versor();
            roundtrip(raw);
            reject::<cga::Similarity<S>>(&to_string(&raw).unwrap());
            assert!(to_string(&dilation).is_err());
            roundtrip(Sim3::new(So3::IDENTITY, Vec3::zeros(), scale));
        }
        check(1000.0_f32);
        check(0.001_f32);
        check(1e8_f64);
        // Powers of four give dyadic half-sums and half-differences.
        roundtrip(cga::Similarity::dilator(1024.0_f32));
        roundtrip(cga::Similarity::dilator(1.0_f32 / 1024.0));
        roundtrip(cga::Similarity::dilator(4.0_f64.powi(12)));
    }

    #[test]
    fn rounded_difference_of_squares_cannot_fake_a_unit_dilator() {
        // In both precisions a² − d² rounds to exactly one, hiding the residual.
        fn check<S: Scalar + Serialize + DeserializeOwned>(d: S, a: S) {
            assert_eq!(a * a - d * d, S::ONE);
            assert!(((a - d) * (a + d) - S::ONE).abs() > S::STUDY_TOL);
            let mut coefficients = [S::ZERO; 16];
            coefficients[0] = a;
            coefficients[10] = d;
            reject::<cga::Similarity<S>>(&to_string(&coefficients).unwrap());
        }
        let d = 3000.0_f32;
        check(d, d.next_up());
        let d = 60_000_000.0_f64;
        check(d, d.next_up());
    }

    #[test]
    fn unit_scalar_alone_does_not_certify_the_rotation_of_a_similarity() {
        // The scalar product rounds to one, but the e230i term is about −1/8.
        reject::<cga::Similarity<f32>>("[1024.0001,1536.0002,0,0,0,0,0,0,0,0,1024,0,0,1536,0,0]");
    }

    #[test]
    fn cancellation_cannot_hide_the_translation_residual_of_a_similarity() {
        // The e123i term is 32 when the dilator terms are combined first.
        reject::<cga::Similarity<f32>>(
            "[2048,2048,0,0,393216,0,0,0,0,0,-2047.9999,0,524288,-2047.9999,0,0]",
        );
    }

    #[test]
    fn lost_middle_term_cannot_hide_a_study_violation_in_a_similarity() {
        // In b·m the first and last terms cancel, leaving exactly 1/2.
        reject::<cga::Similarity<f32>>("[0.5,0.5,0.5,0.5,1e8,1,-1e8,0,0,0,0,0,0,0,0,0]");
        reject::<cga::Similarity<f64>>("[0.5,0.5,0.5,0.5,1e20,1,-1e20,0,0,0,0,0,0,0,0,0]");
    }

    #[test]
    fn opposite_product_errors_cannot_hide_a_study_violation() {
        // The products ±0.6 × 10⁸⁰ round with errors larger than the residual.
        reject::<cga::Similarity<f64>>(
            "[0.6,0.2,0.6,0.4898979485566356,1,1e80,0,0,0,0,0,0,1e80,0,0,0]",
        );
    }

    #[test]
    fn rounding_the_dilator_into_the_rotor_cannot_hide_a_study_violation() {
        // s+d rounds to 1/2, but d c changes the e123i residual by 1/5.
        reject::<cga::Similarity<f32>>("[0.5,0.5,0.5,0.5,1e8,0,0,0,0,0,1e-9,0,1e8,0,0,0]");
        reject::<cga::Similarity<f64>>("[0.5,0.5,0.5,0.5,1e20,0,0,0,0,0,1e-21,0,1e20,0,0,0]");
    }

    #[test]
    fn rigid_and_similarity_subgroups_are_checked_separately() {
        let dilator = cga::Similarity::dilator(4.0);
        reject::<cga::Motor<f64>>(&serde_json::to_string(&dilator).unwrap());
        roundtrip(dilator);
        reject::<cga::Motor<f64>>("[2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]");
        reject::<cga::Motor<f64>>("[1,0,0,0,0,0,0,0,0,0,1e-30,0,0,0,0,0]");
        reject::<cga::Similarity<f32>>("[2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]");
        reject::<cga::Similarity<f64>>("[1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0]");
        reject::<cga::Similarity<f64>>("[1,0,0,0,0,0,0,0,0,0,0,1e-30,0,0,0,0]");
    }
}
