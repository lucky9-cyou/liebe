//! Rotations through the half turn: `So3` exp/log, Jacobians, and the continuous
//! `Rot6D` / `Rot9D` representations used for learning.
//!
//! Run with `cargo run -p liebe --example rotations`.

use core::f64::consts::PI;

use liebe::rot::{Rot6D, Rot9D};
use liebe::{LieGroup, LieJacobian, Manifold, Mat3, So3, Vec3, Vector};

fn main() {
    exp_log_through_the_half_turn();
    jacobians();
    learning_representations();
}

/// `log` returns the principal angle in `[0, π]`, so rotating past `π` comes back as the
/// shorter rotation about the opposite axis — and `exp ∘ log` is still the identity.
fn exp_log_through_the_half_turn() {
    println!("exp/log about z, through the half turn");
    println!("  {:>14}  {:>14}  {:>26}  {:>9}", "angle in", "angle out", "axis out", "roundtrip");
    let z = Vec3::new(0.0, 0.0, 1.0);
    for angle in [0.0, 1e-9, PI / 2.0, PI - 1e-9, PI, PI + 0.25] {
        let r = So3::exp(z * angle);
        let omega = r.log();
        let theta = omega.norm();
        let axis = if theta > 0.0 { omega * (1.0 / theta) } else { omega };
        let roundtrip = (So3::exp(omega).to_matrix() - r.to_matrix()).max_abs();
        println!("  {angle:>14.10}  {theta:>14.10}  {}  {roundtrip:>9.1e}", vec3(axis));
    }
}

/// `J_l J_l⁻¹ = I` everywhere below `2π`, and `exp(ξ + δ) ≈ exp(ξ) · exp(J_r(ξ) δ)`.
fn jacobians() {
    println!("\nJacobians");
    let delta = Vec3::new(1e-6, -2e-6, 0.5e-6);
    for theta in [1e-8, 0.5, 3.0, PI] {
        let xi = Vec3::new(1.0, 2.0, 2.0) * (theta / 3.0);
        let inverse =
            (So3::left_jacobian(xi) * So3::left_jacobian_inv(xi) - Mat3::identity()).max_abs();
        let perturbed = So3::exp(xi + delta);
        let linearized = So3::exp(xi) * So3::exp(So3::right_jacobian(xi) * delta);
        let first_order = perturbed.boxminus(&linearized).norm() / delta.norm();
        println!(
            "  θ = {theta:<8.2e}  ‖J_l J_l⁻¹ − I‖ = {inverse:.1e}   ‖exp(ξ+δ) ⊟ exp(ξ)exp(J_r δ)‖/‖δ‖ = {first_order:.1e}"
        );
    }
}

/// Networks regress 6 or 9 unconstrained numbers; both project continuously onto `SO(3)`.
fn learning_representations() {
    println!("\nRot6D / Rot9D");
    let target = So3::from_axis_angle(Vec3::new(1.0, 1.0, 0.0), 2.5).to_matrix();

    let noisy =
        Rot6D::from_matrix(&target).input() + Vector([0.05, -0.02, 0.01, 0.03, 0.04, -0.06]);
    let r6 = Rot6D::from_vector(noisy).to_matrix();
    println!(
        "  Rot6D: ‖RᵀR − I‖ = {:.1e}, det R = {:.12}, distance to target = {:.4} rad",
        orthogonality(&r6),
        r6.determinant(),
        geodesic(&r6, &target),
    );

    let noise = Mat3::from_fn(|i, j| 0.05 * ((3 * i + j) as f64 - 4.0) / 4.0);
    let projection = Rot9D::from_matrix(&(target + noise)).project();
    let r9 = projection.rotation();
    let grad = projection.vjp(&(r9 - target));
    println!(
        "  Rot9D: ‖RᵀR − I‖ = {:.1e}, det R = {:.12}, distance to target = {:.4} rad",
        orthogonality(&r9),
        r9.determinant(),
        geodesic(&r9, &target),
    );
    println!("         VJP of ½‖R − target‖² w.r.t. M has max entry {:.4}", grad.max_abs());
}

fn orthogonality(r: &Mat3<f64>) -> f64 {
    (r.transpose() * *r - Mat3::identity()).max_abs()
}

fn geodesic(a: &Mat3<f64>, b: &Mat3<f64>) -> f64 {
    So3::from_matrix(&(a.transpose() * *b)).angle()
}

fn vec3(v: Vec3<f64>) -> String {
    format!("({:+.4}, {:+.4}, {:+.4})", v[0], v[1], v[2])
}
