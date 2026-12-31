//! A camera rig with typed frames: transforms only compose when their frames chain, and
//! points only move between the frames a transform connects.
//!
//! Run with `cargo run -p liebe --example frames`.
//!
//! Each transform here is a rigid `Sim3` with unit scale; any `liebe-core` group works.

use core::f64::consts::FRAC_PI_2;

use liebe::frames::{FrameTree, In, Transform, frames};
use liebe::{Sim3, So3, Vec3};

frames!(World, Rig, Camera, Marker);

fn main() {
    typed_transforms();
    runtime_frame_tree();
}

fn typed_transforms() {
    println!("typed transforms");

    // ᴰˢᵗT_Src, read "Dst from Src": it re-expresses Src quantities in Dst.
    let world_from_rig: Transform<World, Rig, Sim3<f64>> =
        Transform::new(rigid(So3::from_axis_angle(z(), FRAC_PI_2), Vec3::new(2.0, 0.0, 1.0)));
    let rig_from_camera: Transform<Rig, Camera, Sim3<f64>> =
        Transform::new(rigid(So3::from_axis_angle(x(), -FRAC_PI_2), Vec3::new(0.0, 0.1, 0.0)));

    // Frames cancel like units: World ← Rig ← Camera.
    let world_from_camera = world_from_rig * rig_from_camera;
    // Or in reading order, first Camera → Rig, then Rig → World.
    let same = rig_from_camera.then(world_from_rig);
    assert_eq!(world_from_camera, same);

    // A marker one metre in front of the camera (camera z looks forward).
    let p_camera = In::<Camera, _>::new(Vec3::new(0.0, 0.0, 1.0));
    let p_world: In<World, Vec3<f64>> = world_from_camera * p_camera;
    println!("  marker in camera {}  →  in world {}", vec3(*p_camera.get()), vec3(*p_world.get()));

    let camera_from_world = world_from_camera.inverse();
    let back = camera_from_world * p_world;
    println!("  and back to camera {}", vec3(*back.get()));

    // None of these compile — the frame types do not line up:
    //
    //     rig_from_camera * world_from_rig        // Camera ≠ World
    //     world_from_rig * p_camera               // Rig transform applied to a Camera point
    //     p_camera + p_world                      // adding points from different frames
    //     let t: Transform<Camera, World, _> = world_from_camera;   // direction reversed
    println!("  (misuse such as rig_from_camera * world_from_rig is a compile error)");
}

/// Frames known only at runtime — say, loaded from a robot description — live in a
/// `FrameTree`, and `try_into_static` re-enters the typed world after one check.
fn runtime_frame_tree() {
    println!("\nruntime frame tree");
    let mut tree = FrameTree::<Sim3<f64>>::new();
    let world = tree.add_root("world");
    let rig = tree.add("rig", world, rigid(So3::IDENTITY, Vec3::new(2.0, 0.0, 1.0))).unwrap();
    let camera = tree.add("camera", rig, rigid(So3::IDENTITY, Vec3::new(0.0, 0.1, 0.0))).unwrap();
    let marker = tree.add("marker", world, rigid(So3::IDENTITY, Vec3::new(3.0, 0.5, 1.0))).unwrap();

    let camera_from_world = tree.transform(camera, world).unwrap();
    let world_from_marker = tree.transform(world, marker).unwrap();
    let camera_from_marker = camera_from_world.try_mul(world_from_marker).unwrap();
    let origin = In::<Marker, _>::new(Vec3::zeros()).into_dyn(marker);
    let position = camera_from_marker.try_mul(origin).unwrap();
    let p_camera = position.try_into_static::<Camera>(camera).unwrap();
    println!(
        "  {} → {} through their common ancestor: marker origin at {}",
        tree.name(marker).unwrap(),
        tree.name(camera).unwrap(),
        vec3(*p_camera.get()),
    );

    let wrong = camera_from_marker.try_into_static::<Camera, Marker>(camera, rig);
    println!(
        "  claiming the wrong source frame: {}",
        wrong.err().map_or("ok".into(), |e| format!("{e}"))
    );
}

fn rigid(rotation: So3<f64>, translation: Vec3<f64>) -> Sim3<f64> {
    Sim3::new(rotation, translation, 1.0)
}

const fn x() -> Vec3<f64> {
    Vec3::new(1.0, 0.0, 0.0)
}

const fn z() -> Vec3<f64> {
    Vec3::new(0.0, 0.0, 1.0)
}

fn vec3(v: Vec3<f64>) -> String {
    format!("({:+.4}, {:+.4}, {:+.4})", v[0], v[1], v[2])
}
