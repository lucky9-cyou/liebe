//! Aligning a trajectory that was reconstructed at the wrong scale — the classic monocular
//! problem — with a `Sim3`, estimated in closed form (Umeyama) and checked on the group.
//!
//! Run with `cargo run -p liebe --example similarity`.

use liebe::align::Alignment;
use liebe::{LieGroup, Manifold, Sim3, So3, Vec3, Vector};

fn main() {
    // Ground truth: a helix. The "reconstruction" lives in its own frame, at 1/2.5 the
    // true scale, with millimetre-level noise.
    let truth: Vec<Vec3<f64>> = (0..60)
        .map(|k| {
            let t = k as f64 * 0.1;
            Vec3::new(t.cos(), t.sin(), 0.15 * t)
        })
        .collect();
    let reconstruction_from_world = Sim3::new(
        So3::from_axis_angle(Vec3::new(0.2, -1.0, 0.4), 1.9),
        Vec3::new(-0.7, 0.3, 2.0),
        1.0 / 2.5,
    );
    let reconstruction: Vec<Vec3<f64>> = truth
        .iter()
        .enumerate()
        .map(|(k, &p)| reconstruction_from_world * p + noise(k) * 1e-3)
        .collect();

    let world_from_reconstruction = Alignment::new(&reconstruction, &truth, None)
        .and_then(|alignment| alignment.similarity())
        .expect("a helix is not degenerate");
    let expected = reconstruction_from_world.inverse();
    let error = world_from_reconstruction.boxminus(&expected);
    let rms = (reconstruction
        .iter()
        .zip(&truth)
        .map(|(&p, q)| (world_from_reconstruction * p - *q).norm_squared())
        .sum::<f64>()
        / truth.len() as f64)
        .sqrt();

    println!("Sim3 alignment of a 60-point helix reconstructed at 1/2.5 scale");
    println!("  recovered scale        {:.5}   (true 2.5)", world_from_reconstruction.scale());
    println!("  rotation error         {:.2e} rad", error.segment::<3>(3).norm());
    println!("  translation error      {:.2e}", error.segment::<3>(0).norm());
    println!("  log-scale error σ      {:+.2e}", error[6]);
    println!(
        "  alignment RMS          {:.2e}   (reconstruction noise 1e-3 per axis, ×2.5 in world units)",
        rms
    );

    // The same transform as a tangent vector ζ = [v; ω; σ], and back.
    let zeta = world_from_reconstruction.log();
    let roundtrip = Sim3::exp(zeta).boxminus(&world_from_reconstruction).norm();
    println!("\n  log → ζ = {}", vector(zeta));
    println!("  ‖exp(log g) ⊟ g‖       {roundtrip:.1e}");
}

/// Deterministic, roughly uniform noise in `[−1, 1]³`.
fn noise(k: usize) -> Vec3<f64> {
    let phase = k as f64 * 2.399_963;
    Vec3::new(phase.sin(), (1.7 * phase).cos(), (2.3 * phase + 1.0).sin())
}

fn vector<const N: usize>(v: Vector<f64, N>) -> String {
    let entries: Vec<String> = v.iter().map(|x| format!("{x:+.4}")).collect();
    format!("[{}]", entries.join(", "))
}
