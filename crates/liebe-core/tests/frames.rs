//! Compile-time frames: transform algebra and zero-cost layout.

mod se2;

use core::mem::{align_of, size_of};

use liebe_core::frames::{In, InFrame, Transform, Twist, frames};
use liebe_core::{LieGroup, Vector};
use proptest::prelude::*;
use se2::{Se2, any_se2, any_tangent, distance};

frames!(World, Camera, Hand);

type T<Src, Dst> = Transform<Src, Dst, Se2>;
type P<F> = In<F, Vector<f64, 2>>;

const TOL: f64 = 1e-9;

fn close(a: Vector<f64, 2>, b: Vector<f64, 2>) -> bool {
    (a - b).norm() < TOL
}

#[test]
fn tagged_identity_is_a_constant() {
    const IDENTITY: T<World, World> = T::IDENTITY;
    assert_eq!(IDENTITY.into_inner(), Se2::IDENTITY);
}

#[test]
fn wrappers_are_zero_cost() {
    assert_eq!(size_of::<T<Camera, World>>(), size_of::<Se2>());
    assert_eq!(align_of::<T<Camera, World>>(), align_of::<Se2>());
    assert_eq!(size_of::<P<World>>(), size_of::<Vector<f64, 2>>());
}

#[test]
fn debug_names_the_frames() {
    let t = T::<Camera, World>::new(Se2::IDENTITY);
    assert!(format!("{t:?}").starts_with("Camera → World: "));
    let p: P<Hand> = Vector([1.0, 2.0]).in_frame();
    assert!(format!("{p:?}").ends_with(" in Hand"));
}

proptest! {
    #[test]
    fn composition_acts_like_sequential_application(
        a in any_se2(), b in any_se2(), x in -3.0..3.0f64, y in -3.0..3.0f64,
    ) {
        let world_from_camera = T::<Camera, World>::new(a);
        let camera_from_hand = T::<Hand, Camera>::new(b);
        let p_hand: P<Hand> = Vector([x, y]).in_frame();

        let composed = (world_from_camera * camera_from_hand) * p_hand;
        let sequential = world_from_camera * (camera_from_hand * p_hand);
        prop_assert!(close(composed.into_inner(), sequential.into_inner()));
    }

    #[test]
    fn then_is_multiplication_in_reading_order(a in any_se2(), b in any_se2()) {
        let camera_from_hand = T::<Hand, Camera>::new(a);
        let world_from_camera = T::<Camera, World>::new(b);
        let forward = camera_from_hand.then(world_from_camera);
        let product = world_from_camera * camera_from_hand;
        prop_assert!(distance(forward.into_inner(), product.into_inner()) < TOL);
    }

    #[test]
    fn inverse_swaps_frames_and_undoes_the_transform(
        a in any_se2(), x in -3.0..3.0f64, y in -3.0..3.0f64,
    ) {
        let world_from_camera = T::<Camera, World>::new(a);
        let camera_from_world: T<World, Camera> = world_from_camera.inverse();
        let p_camera: P<Camera> = Vector([x, y]).in_frame();
        let roundtrip = camera_from_world * (world_from_camera * p_camera);
        prop_assert!(close(roundtrip.into_inner(), p_camera.into_inner()));

        let identity = camera_from_world * world_from_camera;
        prop_assert!(distance(identity.into_inner(), Se2::IDENTITY) < TOL);
    }

    #[test]
    fn ad_conjugates_twists_into_the_destination_frame(a in any_se2(), xi in any_tangent()) {
        let world_from_camera = T::<Camera, World>::new(a);
        let xi_camera: Twist<Camera, 3> = xi.in_frame();
        let xi_world: Twist<World, 3> = world_from_camera.ad(xi_camera);

        let conjugated = a * Se2::exp(xi) * a.inverse();
        prop_assert!(distance(conjugated, Se2::exp(xi_world.into_inner())) < TOL);
    }

    #[test]
    fn boxminus_inverts_boxplus(a in any_se2(), xi in any_tangent()) {
        let world_from_camera = T::<Camera, World>::new(a);
        let delta: Twist<Camera, 3> = xi.in_frame();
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
