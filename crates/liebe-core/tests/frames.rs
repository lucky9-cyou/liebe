//! Compile-time frames: transform algebra and zero-cost layout.

mod se2;

use core::mem::{align_of, size_of};

use liebe_core::frames::{In, InFrame, Transform, frames};
use liebe_core::{LieGroup, Manifold, Tangent, Vector};
use proptest::prelude::*;
use se2::{Se2, any_se2, any_tangent, distance};

frames!(World, Camera, Hand);

type T<Dst, Src> = Transform<Dst, Src, Se2>;
type P<F> = In<F, Vector<f64, 2>>;

// Two transforms and an inverse each cost a few products and trig calls.
// In the adjoint test ‖v‖ + |ω| ‖t‖ ≤ √8 + 3√50 < 25.
const TOL: f64 = 32.0 * f64::EPSILON * 25.0;

fn close(a: Vector<f64, 2>, b: Vector<f64, 2>) -> bool {
    (a - b).norm() < TOL
}

#[test]
fn tiny_planar_turn_keeps_the_first_order_lateral_displacement() {
    // cos ω rounds to 1. The first omitted term in (1 − cos ω)/ω is ω³/24.
    let omega = 0.5 * f64::EPSILON.sqrt();
    let pose = Se2::exp(Vector([1.0, 0.0, omega]));
    assert!((pose.t[1] - 0.5 * omega).abs() <= f64::EPSILON * omega);
}

#[test]
fn tagged_identity_is_a_constant() {
    const IDENTITY: T<World, World> = T::IDENTITY;
    assert_eq!(IDENTITY.into_inner(), Se2::IDENTITY);
}

#[test]
fn wrappers_are_zero_cost() {
    assert_eq!(size_of::<T<World, Camera>>(), size_of::<Se2>());
    assert_eq!(align_of::<T<World, Camera>>(), align_of::<Se2>());
    assert_eq!(size_of::<P<World>>(), size_of::<Vector<f64, 2>>());
}

#[test]
fn debug_names_the_frames() {
    let t = T::<World, Camera>::new(Se2::IDENTITY);
    assert!(format!("{t:?}").starts_with("Camera → World: "));
    let p: P<Hand> = Vector([1.0, 2.0]).in_frame();
    assert!(format!("{p:?}").ends_with(" in Hand"));
}

proptest! {
    #[test]
    fn tangent_coordinates_round_trip_with_or_without_a_frame(xi in any_tangent()) {
        let tagged: In<Camera, Vector<f64, 3>> = In::from_coordinates(xi);
        prop_assert_eq!(tagged.into_inner(), xi);
        prop_assert_eq!(tagged.coordinates(), xi);
        prop_assert_eq!(Vector::from_coordinates(xi.coordinates()), xi);
    }

    #[test]
    fn composition_acts_like_sequential_application(
        a in any_se2(), b in any_se2(), x in -3.0..3.0f64, y in -3.0..3.0f64,
    ) {
        let world_from_camera = T::<World, Camera>::new(a);
        let camera_from_hand = T::<Camera, Hand>::new(b);
        let p_hand: P<Hand> = Vector([x, y]).in_frame();

        let composed = (world_from_camera * camera_from_hand) * p_hand;
        let sequential = world_from_camera * (camera_from_hand * p_hand);
        prop_assert!(close(composed.into_inner(), sequential.into_inner()));
    }

    #[test]
    fn then_is_multiplication_in_reading_order(a in any_se2(), b in any_se2()) {
        let camera_from_hand = T::<Camera, Hand>::new(a);
        let world_from_camera = T::<World, Camera>::new(b);
        let forward = camera_from_hand.then(world_from_camera);
        let product = world_from_camera * camera_from_hand;
        prop_assert!(distance(forward.into_inner(), product.into_inner()) < TOL);
    }

    #[test]
    fn inverse_swaps_frames_and_undoes_the_transform(
        a in any_se2(), x in -3.0..3.0f64, y in -3.0..3.0f64,
    ) {
        let world_from_camera = T::<World, Camera>::new(a);
        let camera_from_world: T<Camera, World> = world_from_camera.inverse();
        let p_camera: P<Camera> = Vector([x, y]).in_frame();
        let roundtrip = camera_from_world * (world_from_camera * p_camera);
        prop_assert!(close(roundtrip.into_inner(), p_camera.into_inner()));

        let identity = camera_from_world * world_from_camera;
        prop_assert!(distance(identity.into_inner(), Se2::IDENTITY) < TOL);
    }

    #[test]
    fn transport_conjugates_twists_into_the_destination_frame(a in any_se2(), xi in any_tangent()) {
        let world_from_camera = T::<World, Camera>::new(a);
        let xi_camera: In<Camera, Vector<f64, 3>> = xi.in_frame();
        let xi_world: In<World, Vector<f64, 3>> = world_from_camera.transport(xi_camera);

        let conjugated = a * Se2::exp(xi) * a.inverse();
        prop_assert!(distance(conjugated, Se2::exp(xi_world.into_inner())) < TOL);
    }

    #[test]
    fn boxminus_inverts_boxplus(a in any_se2(), xi in any_tangent()) {
        let world_from_camera = T::<World, Camera>::new(a);
        let delta: In<Camera, Vector<f64, 3>> = xi.in_frame();
        let perturbed = world_from_camera.boxplus(delta);
        let recovered = perturbed.boxminus(&world_from_camera);
        prop_assert!((recovered.into_inner() - xi).norm() < TOL);
    }

    #[test]
    fn same_frame_values_add_like_their_contents(
        x in -3.0..3.0f64, y in -3.0..3.0f64, u in -3.0..3.0f64, v in -3.0..3.0f64,
    ) {
        let a: P<World> = Vector([x, y]).in_frame();
        let b: P<World> = Vector([u, v]).in_frame();
        prop_assert_eq!((a + b).into_inner(), Vector([x + u, y + v]));
        prop_assert_eq!((a - b).into_inner(), Vector([x - u, y - v]));
        prop_assert_eq!((-a).into_inner(), Vector([-x, -y]));
    }
}

mod spatial {
    use core::mem::size_of;

    use liebe_core::frames::{In, Transform, Twist, Wrench, power};
    use liebe_core::{LieGroup, Matrix, Se3, So3, Vec3, Vector};
    use proptest::prelude::*;

    use super::{Hand, World};

    #[test]
    fn spatial_types_are_transparent() {
        assert_eq!(size_of::<Twist<Hand>>(), size_of::<Vector<f64, 6>>());
        assert_eq!(size_of::<Wrench<Hand, f32>>(), size_of::<Vector<f32, 6>>());
    }

    #[test]
    fn axial_motion_and_pure_torque_ignore_a_remote_origin() {
        let r = So3::from_quaternion([2.0, 0.0, 0.0, 1.0]);
        let d = 0.75 * f64::MAX;
        let world_from_hand = Transform::<World, Hand>::new(Se3::new(r, Vector([d, d, 0.0])));
        // The y column of [t]×R contains 7d/5. Neither vector uses it.
        let (zero, z) = (Vec3::zeros(), Vec3::unit(2));
        let load = Wrench::from_load(zero, z);
        let motion = Twist::from_velocity(z, zero);
        assert_eq!(
            (world_from_hand * load, world_from_hand * motion),
            (Wrench::from_load(zero, z), Twist::from_velocity(z, zero))
        );
    }

    #[test]
    fn a_half_turn_preserves_the_largest_finite_force_and_velocity() {
        let r = So3::from_quaternion([0.0, 0.0, 0.0, 1.0]);
        let world_from_hand = Transform::<World, Hand>::new(Se3::from_rotation(r));
        let (zero, x) = (Vec3::zeros(), Vec3::unit(0) * f64::MAX);
        assert_eq!(world_from_hand * Wrench::from_load(x, zero), Wrench::from_load(-x, zero));
        assert_eq!(world_from_hand * Twist::from_velocity(x, zero), Twist::from_velocity(-x, zero));
    }

    fn six_vector() -> impl Strategy<Value = Vector<f64, 6>> {
        proptest::array::uniform6(-1.0..=1.0f64).prop_map(Vector)
    }

    proptest! {
        #[test]
        fn spatial_transforms_match_the_velocity_and_moment_arm_formulas(
            xi in six_vector(), velocity in six_vector(), load in six_vector(),
        ) {
            let pose = Se3::exp(xi);
            let (r, t) = (pose.rotation(), pose.translation());
            let world_from_hand = Transform::<World, Hand>::new(pose);
            let v = Twist::<Hand>::new(velocity);
            let f = Wrench::<Hand>::new(load);
            let velocity_world = Twist::from_velocity(
                r * v.linear() + t.cross(&(r * v.angular())),
                r * v.angular(),
            );
            let load_world = Wrench::from_load(
                r * f.force(),
                r * f.torque() + t.cross(&(r * f.force())),
            );
            // An adjoint product combines six terms and two rotations of bounded vectors.
            prop_assert!(((world_from_hand * v - velocity_world).into_inner()).norm() < 32.0 * f64::EPSILON);
            prop_assert!(((world_from_hand * f - load_world).into_inner()).norm() < 32.0 * f64::EPSILON);
        }

        #[test]
        fn spatial_transforms_match_the_adjoint_and_its_dual(
            xi in six_vector(), velocity in six_vector(), load in six_vector(),
        ) {
            let pose = Se3::exp(xi);
            let world_from_hand = Transform::<World, Hand>::new(pose);
            let motion = world_from_hand * Twist::new(velocity);
            let wrench = world_from_hand * Wrench::new(load);
            let expected_motion = pose.adjoint() * velocity;
            let expected_wrench = pose.inverse().adjoint().transpose() * load;
            // Two rotations, a moment arm and six-term products, all at unit scale.
            let tolerance = 32.0 * f64::EPSILON;
            prop_assert!((motion.into_inner() - expected_motion).norm() < tolerance);
            prop_assert!((wrench.into_inner() - expected_wrench).norm() < tolerance);
        }

        #[test]
        fn changing_frames_preserves_power(
            xi in six_vector(), velocity in six_vector(), load in six_vector(),
        ) {
            let world_from_hand = Transform::<World, Hand>::new(Se3::exp(xi));
            let v = Twist::<Hand>::new(velocity);
            let f = Wrench::<Hand>::new(load);
            let in_world = power(world_from_hand * v, world_from_hand * f);
            let in_hand = power(v, f);
            // Two adjoint products and a six-term inner product with unit-scale inputs.
            prop_assert!((in_world - in_hand).abs() < 64.0 * f64::EPSILON);
        }

        #[test]
        fn jacobian_transpose_preserves_power(
            a in six_vector(), b in six_vector(), load in six_vector(),
            rates in proptest::array::uniform2(-1.0..=1.0f64),
        ) {
            let j = In::<Hand, Matrix<f64, 6, 2>>::new(Matrix::from_fn(|i, k| [a[i], b[i]][k]));
            let rates = Vector(rates);
            let f = Wrench::new(load);
            let torques = j.transpose() * f;
            // The two expressions group twelve unit-scale products differently.
            prop_assert!((rates.dot(&torques) - power(j * rates, f)).abs() < 16.0 * f64::EPSILON);
        }
    }
}
