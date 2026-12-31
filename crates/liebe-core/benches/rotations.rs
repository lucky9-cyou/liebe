//! Rotation kernels against `nalgebra` and `glam`.
//!
//! Every benchmark maps a fixed batch of pseudo-random inputs through one operation, so
//! the reported time is per batch of [`BATCH`] calls. Inputs and outputs pass through
//! `black_box` per element, which keeps the compiler from folding or eliding the work
//! while still letting it inline the kernel. The `_ref` controls pass an input reference
//! through `black_box` before copying the vector to isolate the cost of a stack copy.

use core::hint::black_box;

use criterion::{BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main};
use liebe_core::rot::{Rot6D, Rot9D};
use liebe_core::{LieGroup, LieJacobian, Mat3, Se3, So3, Vec3, Vector};

/// Number of operations per measured iteration.
const BATCH: usize = 1024;

/// A deterministic stream of uniform samples in `[-1, 1)` (64-bit LCG, high bits).
struct Samples(u64);

impl Samples {
    fn next(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn array<const N: usize>(&mut self) -> [f64; N] {
        core::array::from_fn(|_| self.next())
    }

    /// A rotation vector with angle in `[0, π)`.
    fn rotation_vector(&mut self) -> [f64; 3] {
        let v = Vector(self.array::<3>());
        let angle = core::f64::consts::PI * (0.5 + 0.5 * self.next());
        (v.normalized() * angle).0
    }
}

/// Runs `op` over `inputs` as one measured iteration.
fn bench<M: criterion::measurement::Measurement, I: Copy, O>(
    group: &mut BenchmarkGroup<'_, M>,
    name: &str,
    inputs: &[I],
    op: impl Fn(I) -> O,
) {
    bench_input(group, name, inputs, |x| op(black_box(*x)));
}

/// The caller chooses whether to pass the input or its address through `black_box`.
/// Copying a three-vector first can produce a packed load spanning two stack stores.
fn bench_input<M: criterion::measurement::Measurement, I, O>(
    group: &mut BenchmarkGroup<'_, M>,
    name: &str,
    inputs: &[I],
    op: impl Fn(&I) -> O,
) {
    group.bench_function(name, |b| {
        b.iter(|| {
            for x in inputs {
                black_box(op(x));
            }
        });
    });
}

/// Each element paired with its mirror in the batch.
fn pairs<T: Copy>(v: &[T]) -> Vec<(T, T)> {
    v.iter().copied().zip(v.iter().rev().copied()).collect()
}

/// Elements of `a` and `b` side by side.
fn zip<A: Copy, B: Copy>(a: &[A], b: &[B]) -> Vec<(A, B)> {
    a.iter().copied().zip(b.iter().copied()).collect()
}

/// One set of benchmarks per scalar type; `glam` has separate `f32` / `f64` types.
macro_rules! rotation_benches {
    ($fn_name:ident, $s:ty, $quat:ty, $gvec:ty, $gmat:ty) => {
        fn $fn_name(c: &mut Criterion) {
            type Na = nalgebra::UnitQuaternion<$s>;
            let cast = |a: [f64; 3]| a.map(|x| x as $s);
            let mut samples = Samples(0x5eed);

            let omegas: Vec<[$s; 3]> =
                (0..BATCH).map(|_| cast(samples.rotation_vector())).collect();
            let vectors: Vec<[$s; 3]> = (0..BATCH).map(|_| cast(samples.array())).collect();
            let matrices: Vec<[[$s; 3]; 3]> =
                (0..BATCH).map(|_| [(); 3].map(|()| cast(samples.array()))).collect();
            let sixes: Vec<[$s; 6]> =
                (0..BATCH).map(|_| samples.array::<6>().map(|x| x as $s)).collect();

            let liebe: Vec<So3<$s>> = omegas.iter().map(|&w| So3::exp(Vector(w))).collect();
            let na: Vec<Na> = omegas.iter().map(|&w| Na::from_scaled_axis(w.into())).collect();
            let gl: Vec<$quat> =
                omegas.iter().map(|&w| <$quat>::from_scaled_axis(w.into())).collect();

            let mut group = c.benchmark_group(concat!("so3/", stringify!($s)));
            group.throughput(Throughput::Elements(BATCH as u64));

            bench(&mut group, "compose/liebe", &pairs(&liebe), |(a, b)| a * b);
            bench(&mut group, "compose/nalgebra", &pairs(&na), |(a, b)| a * b);
            bench(&mut group, "compose/glam", &pairs(&gl), |(a, b)| a * b);

            bench(&mut group, "rotate/liebe", &zip(&liebe, &vectors), |(q, v)| q * Vec3::from(v));
            bench(&mut group, "rotate/nalgebra", &zip(&na, &vectors), |(q, v)| {
                q * nalgebra::Vector3::from(v)
            });
            bench(&mut group, "rotate/glam", &zip(&gl, &vectors), |(q, v)| q * <$gvec>::from(v));

            bench(&mut group, "exp/liebe", &omegas, |w| So3::exp(Vector(w)));
            bench(&mut group, "exp/nalgebra", &omegas, |w| Na::from_scaled_axis(w.into()));
            bench(&mut group, "exp/glam", &omegas, |w| <$quat>::from_scaled_axis(w.into()));

            bench(&mut group, "log/liebe", &liebe, |q| q.log());
            bench(&mut group, "log/nalgebra", &na, |q| q.scaled_axis());
            bench(&mut group, "log/glam", &gl, |q| q.to_scaled_axis());

            bench(&mut group, "matrix/liebe", &liebe, |q| q.to_matrix());
            bench(&mut group, "matrix/nalgebra", &na, |q| q.to_rotation_matrix());
            bench(&mut group, "matrix/glam", &gl, |q| <$gmat>::from_quat(q));

            let twists: Vec<Vector<$s, 6>> = zip(&vectors, &omegas)
                .iter()
                .map(|&([a, b, c], [d, e, f])| Vector([a, b, c, d, e, f]))
                .collect();
            let poses: Vec<Se3<$s>> = twists.iter().map(|&xi| Se3::exp(xi)).collect();
            bench(&mut group, "se3_exp/liebe", &twists, |xi| Se3::exp(xi));
            bench(&mut group, "se3_log/liebe", &poses, |g| g.log());

            bench(&mut group, "left_jacobian/liebe", &omegas, |w| So3::left_jacobian(Vector(w)));
            bench(&mut group, "left_jacobian_inv/liebe", &omegas, |w| {
                So3::left_jacobian_inv(Vector(w))
            });
            bench_input(&mut group, "left_jacobian_ref/liebe", &omegas, |w| {
                So3::left_jacobian(Vector(*black_box(w)))
            });
            bench_input(&mut group, "left_jacobian_inv_ref/liebe", &omegas, |w| {
                So3::left_jacobian_inv(Vector(*black_box(w)))
            });
            group.finish();

            let mut group = c.benchmark_group(concat!("rot/", stringify!($s)));
            group.throughput(Throughput::Elements(BATCH as u64));
            let grads: Vec<Mat3<$s>> = matrices.iter().rev().map(|&m| Mat3::from(m)).collect();

            let six: Vec<Rot6D<$s>> =
                sixes.iter().map(|&a| Rot6D::from_vector(Vector(a))).collect();
            bench(&mut group, "rot6d/liebe", &six, |a| a.to_matrix());
            bench(&mut group, "rot6d_vjp/liebe", &zip(&six, &grads), |(a, g)| a.vjp(&g));

            let nine: Vec<Rot9D<$s>> =
                matrices.iter().map(|&m| Rot9D::from_matrix(&Mat3::from(m))).collect();
            let na_mats: Vec<nalgebra::Matrix3<$s>> =
                matrices.iter().map(|m| nalgebra::Matrix3::from_fn(|i, j| m[i][j])).collect();

            bench(&mut group, "svd/liebe", &nine, |m| m.input().svd());
            bench(&mut group, "svd/nalgebra", &na_mats, |m| m.svd(true, true));

            bench(&mut group, "rot9d/liebe", &nine, |m| m.to_matrix());
            bench(&mut group, "rot9d/nalgebra_svd", &na_mats, |m| {
                let svd = m.svd(true, true);
                let (u, v_t) = (svd.u.unwrap(), svd.v_t.unwrap());
                let d = (u * v_t).determinant().signum();
                u * nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(1.0, 1.0, d)) * v_t
            });
            bench(&mut group, "rot9d_vjp/liebe", &zip(&nine, &grads), |(m, g)| m.vjp(&g));
            let projections: Vec<_> = nine.iter().map(Rot9D::project).collect();
            bench(&mut group, "rot9d_vjp_reuse/liebe", &zip(&projections, &grads), |(p, g)| {
                p.vjp(&g)
            });
            group.finish();
        }
    };
}

rotation_benches!(f64_benches, f64, glam::DQuat, glam::DVec3, glam::DMat3);
rotation_benches!(f32_benches, f32, glam::Quat, glam::Vec3, glam::Mat3);

criterion_group!(benches, f64_benches, f32_benches);
criterion_main!(benches);
