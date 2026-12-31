//! One seven-joint control cycle with pose, pointing and posture feedback.

#[path = "../../robots.rs"]
pub mod robots;

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use liebe::kinematics::differential::DifferentialIk;
use liebe::kinematics::task;
use liebe::{Vec3, Vector};

fn differential(c: &mut Criterion) {
    let arm = robots::arm7().with_limits(Vector([-2.0; 7]), Vector([2.0; 7]));
    let q = Vector([0.2, 0.5, -0.3, 1.0, 0.4, -0.2, 0.3]);
    let target = arm.forward(&(q + Vector([0.1; 7])));
    let point = target * Vec3::unit(2);

    c.bench_function("differential_ik/arm7_three_tasks", |b| {
        b.iter(|| {
            let step = DifferentialIk::new(black_box(&arm), black_box(&q), 0.002)
                .velocity_limits(Vector([-1.0; 7]), Vector([1.0; 7]));
            let pose = step.linearize(black_box(&target));
            let gaze = step.at_tip(|t| task::look_at(t, Vec3::unit(2), black_box(point)));
            let rest = step.linearize(&Vector::zeros());
            step.solve(&[
                pose.objective().gain(20.0),
                gaze.objective().gain(10.0).weight(0.5),
                rest.objective().weight(0.01),
            ])
            .unwrap()
        });
    });
}

criterion_group!(benches, differential);
criterion_main!(benches);
