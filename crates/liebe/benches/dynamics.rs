//! Rigid-body integrator throughput against a textbook Euler-angle RK4 baseline.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use liebe::dynamics::{CrouchGrossman3, Free, Integrator, Lgvi, RigidBody, RkMk4, State};
use liebe::{LieGroup, So3, Vec3};

const H: f64 = 0.01;
const MOMENTS: [f64; 3] = [1.0, 2.0, 3.0];

/// ZYX Euler angles `(ψ, θ, φ)` and body angular velocity `Ω`, integrated with classical RK4.
/// The kinematics `(ψ̇, θ̇, φ̇) = E(θ, φ)⁻¹ Ω` is singular at θ = ±π/2 (gimbal lock).
#[derive(Clone, Copy)]
struct EulerState {
    angles: [f64; 3],
    omega: [f64; 3],
}

fn euler_rate(s: &EulerState) -> EulerState {
    let [_, theta, phi] = s.angles;
    let [p, q, r] = s.omega;
    let (sin_phi, cos_phi) = phi.sin_cos();
    let (cos_theta, tan_theta) = (theta.cos(), theta.tan());
    let angles = [
        (q * sin_phi + r * cos_phi) / cos_theta,
        q * cos_phi - r * sin_phi,
        p + (q * sin_phi + r * cos_phi) * tan_theta,
    ];
    let [a, b, c] = MOMENTS;
    let omega = [(b - c) * q * r / a, (c - a) * r * p / b, (a - b) * p * q / c];
    EulerState { angles, omega }
}

fn euler_rk4(s: &EulerState, h: f64) -> EulerState {
    let shifted = |base: &EulerState, k: &EulerState, a: f64| EulerState {
        angles: core::array::from_fn(|i| base.angles[i] + a * k.angles[i]),
        omega: core::array::from_fn(|i| base.omega[i] + a * k.omega[i]),
    };
    let k1 = euler_rate(s);
    let k2 = euler_rate(&shifted(s, &k1, 0.5 * h));
    let k3 = euler_rate(&shifted(s, &k2, 0.5 * h));
    let k4 = euler_rate(&shifted(s, &k3, h));
    let combine = |x: [f64; 3], k: [[f64; 3]; 4]| {
        core::array::from_fn(|i| {
            x[i] + h / 6.0 * (k[0][i] + 2.0 * k[1][i] + 2.0 * k[2][i] + k[3][i])
        })
    };
    EulerState {
        angles: combine(s.angles, [k1.angles, k2.angles, k3.angles, k4.angles]),
        omega: combine(s.omega, [k1.omega, k2.omega, k3.omega, k4.omega]),
    }
}

fn integrators(c: &mut Criterion) {
    let body = RigidBody::principal(Vec3::from(MOMENTS), 1.0);
    let state = State::spinning(So3::exp(Vec3::new(0.3, -0.2, 0.1)), Vec3::new(0.2, 2.0, 0.3));
    let mut group = c.benchmark_group("rigid_body_step");

    let mut bench = |name: &str, integrator: &dyn Fn(&State<f64>) -> State<f64>| {
        group.bench_function(name, |b| b.iter(|| integrator(black_box(&state))));
    };
    bench("lgvi", &|s| Lgvi::default().step(&body, &Free, s, H).state());
    bench("rkmk4", &|s| RkMk4.step(&body, &Free, s, H).state());
    bench("crouch_grossman3", &|s| CrouchGrossman3.step(&body, &Free, s, H).state());

    let euler = EulerState { angles: [0.1, -0.2, 0.3], omega: [0.2, 1.0, 0.1] };
    group.bench_function("euler_angle_rk4", |b| b.iter(|| euler_rk4(black_box(&euler), H)));
    group.finish();
}

criterion_group!(benches, integrators);
criterion_main!(benches);
