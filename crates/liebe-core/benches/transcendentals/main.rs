//! Compare SIMD transcendentals inside SO(3) exp and log on the same nonsingular inputs.
//!
//! `cargo bench -p liebe-core --features simd --bench transcendentals`
#![feature(portable_simd)]

mod series;

use std::f64::consts::{PI, SQRT_2};
use std::hint::black_box;
use std::simd::StdFloat;
use std::time::Duration;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use liebe_core::batch::{BatchScalar, Lanes, So3Batch, Vec3Batch};
use liebe_core::{LieGroup, Scalar, So3, Vec3, Vector};

const COUNT: u32 = 65_536;

/// Half angles in [0.05, π − 0.05), interleaving quadrants with an irrational step.
fn rotation_vectors<S: BatchScalar>() -> Vec<Vec3<S>> {
    (0..COUNT)
        .map(|i| {
            let i = f64::from(i);
            let axis = Vec3::new(i.cos(), i.sin(), (i * 2.0).cos()).normalized();
            let half_angle = 0.05 + (PI - 0.1) * (i * SQRT_2).fract();
            Vector((axis * (2.0 * half_angle)).0.map(S::lit))
        })
        .collect()
}

/// exp(ω) on the closed-form branch shared by all candidates.
#[inline(always)]
fn exp<V: Lanes>(omega: Vec3<V>, sin_cos: impl Fn(V) -> (V, V)) -> Vector<V, 4> {
    let half = V::splat(Scalar::HALF);
    let t = half * omega.norm();
    let (sin, cos) = sin_cos(t);
    let [x, y, z] = (omega * (half * (sin / t))).0;
    Vector([cos, x, y, z])
}

/// log(q) for w ≠ 0 and ‖u‖ ≥ |w| · SMALL_EPS_LOW.
#[inline(always)]
fn log<V: Lanes>(q: Vector<V, 4>, atan2: impl Fn(V, V) -> V) -> Vec3<V> {
    let [w, x, y, z] = q.0;
    let flip = w.less_than(V::splat(Scalar::ZERO));
    let u = Vec3::new(x, y, z).map(|c| V::select(flip, -c, c));
    let norm = u.norm();
    u * (V::splat(Scalar::TWO) * (atan2(norm, w.abs()) / norm))
}

/// Transpose before timing so all kernels read the same columns.
fn columns<S: Scalar, const N: usize>(rows: &[Vector<S, N>]) -> [Vec<S>; N] {
    core::array::from_fn(|k| rows.iter().map(|row| row[k]).collect())
}

/// One allocation per output column as in the public kernels.
/// Keep the accuracy check and timing on the same compiled call sites for sin and cos.
#[inline(never)]
fn sweep<V: Lanes, const I: usize, const O: usize>(
    input: &[Vec<V::Scalar>; I],
    kernel: impl Fn(Vector<V, I>) -> Vector<V, O>,
) -> [Vec<V::Scalar>; O] {
    let n = input[0].len();
    let mut output = core::array::from_fn(|_| vec![V::Scalar::ZERO; n]);
    let input = input.each_ref().map(|column| V::chunks(column).0);
    let mut chunks = output.each_mut().map(|column| V::chunks_mut(column).0);
    let blocks = n / V::WIDTH;
    assert_eq!(blocks * V::WIDTH, n);
    input.iter().for_each(|column| assert_eq!(column.len(), blocks));
    chunks.iter().for_each(|column| assert_eq!(column.len(), blocks));
    for i in 0..blocks {
        let row = Vector(input.map(|column| V::load(column[i])));
        for (column, component) in chunks.iter_mut().zip(kernel(row).0) {
            column[i] = component.store();
        }
    }
    output
}

/// Count whole outputs with any differing component, including the sign of zero.
fn compare<S: Scalar, const N: usize>(
    name: &str,
    actual: &[Vec<S>; N],
    expected: &[Vector<S, N>],
) -> usize {
    let precision = core::any::type_name::<S>();
    let mut changed = 0;
    let mut worst = 0.0;
    for (i, reference) in expected.iter().enumerate() {
        let mut equal = true;
        for (column, component) in actual.iter().zip(reference.0) {
            // Widening is exact for all finite f32 values, including both zeros.
            let (a, b) = (column[i].to_f64(), component.to_f64());
            equal &= a.to_bits() == b.to_bits();
            let error = (a - b).abs();
            assert!(error.is_finite());
            if error > worst {
                worst = error;
            }
        }
        changed += usize::from(!equal);
    }
    eprintln!(
        "{precision}/{name}: {changed}/{} changed, max absolute component error {worst:e}",
        expected.len()
    );
    changed
}

fn bench_type<S: BatchScalar>(c: &mut Criterion)
where
    S::Wide: StdFloat,
{
    let precision = core::any::type_name::<S>();
    let omegas = rotation_vectors::<S>();
    let rotations: Vec<_> = omegas.iter().copied().map(So3::exp).collect();
    let quaternions: Vec<_> = rotations.iter().map(|r| Vector(r.quaternion())).collect();
    let logs: Vec<_> = rotations.iter().map(So3::log).collect();
    let vectors: Vec3Batch<_> = omegas.iter().copied().collect();
    let batch: So3Batch<_> = rotations.into_iter().collect();
    let batch_exp = So3Batch::exp(&vectors);
    let batch_log = batch.log();
    let bits = |x: S| x.to_f64().to_bits();
    for (i, (omega, q)) in omegas.iter().zip(&quaternions).enumerate() {
        assert_eq!(batch_exp.quaternion(i).map(bits), q.0.map(bits));
        assert_eq!(batch_log.get(i).0.map(bits), logs[i].0.map(bits));
        let [w, x, y, z] = q.0;
        assert!((S::SMALL_EPS_LOW..=S::PI).contains(&(S::HALF * omega.norm())));
        assert!(w != S::ZERO && Vec3::new(x, y, z).norm() >= S::SMALL_EPS_LOW * Scalar::abs(w));
    }

    let mut group = c.benchmark_group(format!("trig/{precision}"));
    group
        .throughput(Throughput::Elements(u64::from(COUNT)))
        .sample_size(20)
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_secs(1));
    group.bench_function("exp/batch", |b| b.iter(|| So3Batch::exp(black_box(&vectors))));
    group.bench_function("log/batch", |b| b.iter(|| black_box(&batch).log()));

    let omega = columns(&omegas);
    let q = columns(&quaternions);
    let paired = |v| exp::<S::Wide>(v, Lanes::sin_cos);
    let standard = |v| exp::<S::Wide>(v, |t| (t.sin(), t.cos()));
    let polynomial = |v| exp::<S::Wide>(v, series::sin_cos);
    let scalar_atan = |r| log::<S::Wide>(r, |y, x| y.zip_map(x, Scalar::atan2));
    let polynomial_atan = |r| log::<S::Wide>(r, series::atan2);

    assert_eq!(compare("exp/paired", &sweep(&omega, paired), &quaternions), 0);
    compare("exp/std", &sweep(&omega, standard), &quaternions);
    compare("exp/poly", &sweep(&omega, polynomial), &quaternions);
    assert_eq!(compare("log/scalar", &sweep(&q, scalar_atan), &logs), 0);
    compare("log/poly", &sweep(&q, polynomial_atan), &logs);

    group.bench_function("exp/paired", |b| b.iter(|| sweep(black_box(&omega), paired)));
    group.bench_function("exp/std", |b| b.iter(|| sweep(black_box(&omega), standard)));
    group.bench_function("exp/poly", |b| b.iter(|| sweep(black_box(&omega), polynomial)));
    group.bench_function("log/scalar", |b| b.iter(|| sweep(black_box(&q), scalar_atan)));
    group.bench_function("log/poly", |b| b.iter(|| sweep(black_box(&q), polynomial_atan)));
    group.finish();
}

fn benches(c: &mut Criterion) {
    bench_type::<f32>(c);
    bench_type::<f64>(c);
}

criterion_group!(trig, benches);
criterion_main!(trig);
