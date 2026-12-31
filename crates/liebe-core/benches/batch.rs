//! Scalar loops over array-of-structs data versus structure-of-arrays batches.
//!
//! `cargo bench -p liebe-core --bench batch [--features simd]`, optionally with
//! `RUSTFLAGS="-C target-cpu=native"`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use liebe_core::batch::{BatchScalar, MotorBatch, So3Batch, Vec3Batch};
use liebe_core::{LieGroup, Motor, Point, So3, Vec3};

const SIZES: [usize; 2] = [1_000, 1_000_000];

/// Deterministic, well-spread inputs: a rotation vector and a point per index.
fn inputs<S: BatchScalar>(n: usize) -> (Vec<Vec3<S>>, Vec<Vec3<S>>) {
    let at = |i: usize, k: f64| S::lit(((i as f64 + 1.0) * k).sin() * 3.0);
    let omegas = (0..n).map(|i| Vec3::new(at(i, 0.7), at(i, 1.3), at(i, 2.9))).collect();
    let points =
        (0..n).map(|i| Vec3::new(at(i, 3.1), at(i, 0.5), at(i, 1.7)) * S::lit(4.0)).collect();
    (omegas, points)
}

fn rotations<S: BatchScalar>(omegas: &[Vec3<S>]) -> Vec<So3<S>> {
    omegas.iter().map(|&w| So3::exp(w)).collect()
}

/// Times `f` applied over and over to one working copy of `data`. Every in-place kernel
/// here keeps magnitudes bounded (rotations) or growing slowly (translations), so the
/// copy stays finite, and no allocation or setup lands inside the measurement.
fn in_place<T: Clone>(b: &mut criterion::Bencher, data: &T, mut f: impl FnMut(&mut T)) {
    let mut x = data.clone();
    b.iter(|| f(black_box(&mut x)));
}

fn bench_type<S: BatchScalar>(c: &mut Criterion, name: &str) {
    for n in SIZES {
        let (omegas, points) = inputs::<S>(n);
        let rs = rotations(&omegas);
        let motors: Vec<Motor<S>> = rs
            .iter()
            .zip(&points)
            .map(|(r, &t)| Motor::from_rotation_translation(r.quaternion(), t))
            .collect();
        let (r_batch, m_batch): (So3Batch<S>, MotorBatch<S>) =
            (rs.iter().copied().collect(), motors.iter().copied().collect());
        let (w_batch, p_batch): (Vec3Batch<S>, Vec3Batch<S>) =
            (omegas.iter().copied().collect(), points.iter().copied().collect());

        let mut group = c.benchmark_group(format!("{name}/n={n}"));
        group
            .throughput(Throughput::Elements(n as u64))
            .sample_size(20)
            .warm_up_time(Duration::from_millis(300))
            .measurement_time(Duration::from_secs(1));

        group.bench_function(BenchmarkId::new("rotate_each", "scalar"), |b| {
            in_place(b, &points, |ps| ps.iter_mut().zip(&rs).for_each(|(p, &r)| *p = r * *p))
        });
        group.bench_function(BenchmarkId::new("rotate_each", "batch"), |b| {
            in_place(b, &p_batch, |p| p.rotate_each(&r_batch))
        });

        let r = rs[n / 2];
        group.bench_function(BenchmarkId::new("rotate_one", "scalar"), |b| {
            in_place(b, &points, |ps| ps.iter_mut().for_each(|p| *p = black_box(r) * *p))
        });
        group.bench_function(BenchmarkId::new("rotate_one", "batch"), |b| {
            in_place(b, &p_batch, |p| p.rotate(black_box(&r)))
        });

        let reversed: Vec<So3<S>> = rs.iter().rev().copied().collect();
        let reversed_batch: So3Batch<S> = reversed.iter().copied().collect();
        group.bench_function(BenchmarkId::new("compose", "scalar"), |b| {
            in_place(b, &rs, |qs| qs.iter_mut().zip(&reversed).for_each(|(q, &r)| *q = *q * r))
        });
        group.bench_function(BenchmarkId::new("compose", "batch"), |b| {
            in_place(b, &r_batch, |qs| *qs *= &reversed_batch)
        });

        group.bench_function(BenchmarkId::new("exp", "scalar"), |b| {
            b.iter(|| omegas.iter().map(|&w| So3::exp(w)).collect::<Vec<_>>())
        });
        group.bench_function(BenchmarkId::new("exp", "batch"), |b| {
            b.iter(|| So3Batch::exp(black_box(&w_batch)))
        });

        group.bench_function(BenchmarkId::new("log", "scalar"), |b| {
            b.iter(|| rs.iter().map(|r| r.log()).collect::<Vec<_>>())
        });
        group.bench_function(BenchmarkId::new("log", "batch"), |b| {
            b.iter(|| black_box(&r_batch).log())
        });

        group.bench_function(BenchmarkId::new("transform_each", "scalar"), |b| {
            in_place(b, &points, |ps| {
                ps.iter_mut()
                    .zip(&motors)
                    .for_each(|(p, &m)| *p = (m * Point::new(p[0], p[1], p[2])).parts().0)
            })
        });
        group.bench_function(BenchmarkId::new("transform_each", "batch"), |b| {
            in_place(b, &p_batch, |p| p.transform_each(&m_batch))
        });
        group.finish();
    }
}

fn benches(c: &mut Criterion) {
    bench_type::<f32>(c, "f32");
    bench_type::<f64>(c, "f64");
}

criterion_group!(batch, benches);
criterion_main!(batch);
