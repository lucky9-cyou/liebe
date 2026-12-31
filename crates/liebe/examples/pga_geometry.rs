//! Planes, lines and points in one algebra: meet `^`, join `&`, reflections, and motors
//! acting on every kind of object.
//!
//! Run with `cargo run -p liebe --example pga_geometry`.

use core::f64::consts::FRAC_PI_2;

use liebe::core::{Line, Motor, Plane, Point, Reflect, So3, Vec3};

fn main() {
    meets_and_joins();
    reflections();
    motors();
}

/// Two planes meet in a line, a line meets a plane in a point; points join into lines and
/// planes. No special cases for parallel objects: they meet at infinity.
fn meets_and_joins() {
    println!("meet and join");
    let (x1, y2, z0) =
        (Plane::new(1.0, 0.0, 0.0, -1.0), Plane::new(0.0, 1.0, 0.0, -2.0), z_plane());

    let line = x1 ^ y2;
    println!("  x = 1  ^  y = 2            → line along {}", vec3(line.direction()));
    println!("  (x = 1 ^ y = 2)  ^  z = 0  → point {}", point(z0 ^ line));

    let parallel = x1 ^ Plane::new(1.0, 0.0, 0.0, 3.0);
    println!(
        "  x = 1  ^  x = −3           → direction {}, moment {}: the line at infinity",
        vec3(parallel.direction()),
        vec3(parallel.moment())
    );

    let (a, b, c) =
        (Point::new(1.0, 0.0, 0.0), Point::new(0.0, 1.0, 0.0), Point::new(0.0, 0.0, 1.0));
    let plane = a & (b & c);
    let (normal, offset) = plane.normalized().parts();
    println!("  a & b & c                  → plane {} · x {:+.4} = 0", vec3(normal), offset);
    println!("  incidence  plane ^ a       = {:+.1e}", plane ^ a);
}

/// Reflections preserve meets and negate joins; a reflected point carries weight `−w`.
fn reflections() {
    println!("\nreflections in z = 0");
    let mirror = z_plane();
    let p = Point::new(1.0, 2.0, 3.0);
    let reflected = mirror.reflect(p);
    let (_, w) = reflected.parts();
    println!("  point (1, 2, 3)  → {}  with weight {w:+}", point(reflected));

    let line = Line::through(Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 1.0));
    let image = mirror.reflect(line);
    println!(
        "  line along {}  → line along {}  (orientation flips)",
        vec3(line.direction()),
        vec3(image.direction())
    );

    // Reflecting in two planes is a rotation about their meet by twice their angle.
    let diagonal = Plane::new(-1.0, 1.0, 0.0, 0.0).normalized();
    let rotor = diagonal * Plane::new(1.0, 0.0, 0.0, 0.0);
    println!(
        "  reflect in x = 0, then y = x → −90° about z: (1, 0, 0) ↦ {}",
        point(rotor * Point::new(1.0, 0.0, 0.0))
    );
}

/// A motor moves planes, lines and points with the same sandwich `M X M̃`, and preserves
/// every incidence relation.
fn motors() {
    println!("\nmotors");
    let quarter_turn = So3::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), FRAC_PI_2);
    let motor =
        Motor::from_rotation_translation(quarter_turn.quaternion(), Vec3::new(1.0, 0.0, 0.0));
    println!("  M = quarter turn about z, then translate by (1, 0, 0)");

    let p = Point::new(1.0, 0.0, 0.0);
    println!("  M · point (1, 0, 0)        = {}", point(motor * p));

    let (normal, offset) = (motor * Plane::new(1.0, 0.0, 0.0, -1.0)).normalized().parts();
    println!("  M · plane x = 1            = {} · x {:+.4} = 0", vec3(normal), offset);

    let line = Line::through(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
    let moved = motor * line;
    println!(
        "  M · line through (1,0,0) ∥ z: direction {}, moment {}",
        vec3(moved.direction()),
        vec3(moved.moment())
    );

    let (a, b) = (Plane::new(1.0, 0.0, 0.0, -1.0), Plane::new(0.0, 1.0, 1.0, -2.0));
    let before = motor * (a ^ b);
    let after = (motor * a) ^ (motor * b);
    let gap =
        (before.direction() - after.direction()).norm() + (before.moment() - after.moment()).norm();
    println!("  ‖M(a ^ b) − (Ma) ^ (Mb)‖   = {gap:.1e}");

    let [defect, beta] = motor.study_residuals();
    println!("  Study residuals  n² − 1 = {defect:+.1e},  β = {beta:+.1e}");
}

const fn z_plane() -> Plane<f64> {
    Plane::new(0.0, 0.0, 1.0, 0.0)
}

fn point(p: Point<f64>) -> String {
    vec3(p.xyz())
}

fn vec3(v: Vec3<f64>) -> String {
    format!("({:+.4}, {:+.4}, {:+.4})", v[0], v[1], v[2])
}
