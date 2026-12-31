//! UR5 multistart with ±3 rad joint limits. Pass `--no-default-features` for serial IK.

#[path = "../tests/common/ik.rs"]
mod cases;
#[path = "../../robots.rs"]
pub mod robots;

use std::hint::black_box;

use cases::{SEED, STARTS, TARGETS, Trial, limited, options, trials};
use criterion::{Bencher, Criterion, Throughput, criterion_group, criterion_main};
use liebe_solve::ik::{AnalyticSeeds, IkSolution};

const MODE: &str = if cfg!(feature = "rayon") { "rayon" } else { "serial" };

/// Every iteration solves the same batch, regardless of the speed of each method.
fn batch(b: &mut Bencher, inputs: &[Trial<6>], solve: impl Fn(&Trial<6>) -> IkSolution<f64>) {
    b.iter(|| {
        for trial in inputs {
            let _ = black_box(solve(black_box(trial)));
        }
    });
}

fn random(trial: &Trial<6>) -> IkSolution<f64> {
    trial.problem.solve_multistart(&trial.starts, &options())
}

fn seeding(c: &mut Criterion) {
    let arm = limited(robots::ur5(), 3.0);
    let seeds = AnalyticSeeds::new(&arm).expect("UR5 has closed-form IK");
    let inputs: Vec<_> = trials(&arm, SEED, STARTS).take(TARGETS).collect();
    let mut group = c.benchmark_group(format!("ur5/seeding/{MODE}"));
    group.throughput(Throughput::Elements(TARGETS as u64)).sample_size(10);
    group.bench_function("random_16", |b| batch(b, &inputs, random));
    group.bench_function("analytic", |b| {
        batch(b, &inputs, |trial| {
            trial.problem.solve_multistart(seeds.starts(&trial.target), &options())
        });
    });
    group.bench_function("analytic_plus_4", |b| batch(b, &inputs, |trial| trial.mixed(&seeds)));
    group.finish();
}

fn multistart(c: &mut Criterion) {
    let arm = limited(robots::ur5(), 3.0);
    for count in [16, 64] {
        let inputs: Vec<_> = trials(&arm, SEED, count).take(16).collect();
        let mut group = c.benchmark_group(format!("ur5/{count}_starts"));
        group.throughput(Throughput::Elements(inputs.len() as u64)).sample_size(10);
        group.bench_function("serial_reference", |b| batch(b, &inputs, Trial::serial));
        group.bench_function(MODE, |b| batch(b, &inputs, random));
        group.finish();
    }
}

criterion_group!(benches, seeding, multistart);
criterion_main!(benches);
