//! RNEA and its derivatives, CRBA, ABA and centroidal momentum on a 7-DoF arm
//! and a 30-joint tree, all through the allocation-free `_into` entry points.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use liebe::dynamics::multibody::{Multibody, SpatialInertia};
use liebe::frames::Wrench;
use liebe::kinematics::{JointId, Screw, Tree};
use liebe::{LieGroup, Mat3, Se3, So3, Vec3};

/// Deterministic samples in `[-1, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn vec3(&mut self) -> Vec3<f64> {
        Vec3::new(self.next(), self.next(), self.next())
    }

    fn joints(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next()).collect()
    }

    fn link(&mut self) -> SpatialInertia<f64> {
        let d = Vec3::new(1.0, 1.5, 2.0) * 0.05;
        SpatialInertia::new(1.5 + self.next(), self.vec3() * 0.1, Mat3::diagonal(&d))
    }
}

/// A serial chain of `n` revolute joints, or with `branching` a trunk of `n / 5`
/// joints with four branches hanging off its last link.
fn model(n: usize, branching: bool) -> Multibody<f64> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut tree = Tree::new();
    let mut add = |tree: &mut Tree<f64>, parent: Option<JointId>| {
        let point = rng.vec3();
        let home = Se3::new(So3::exp(rng.vec3()), point);
        tree.add(parent, Screw::revolute(rng.vec3(), point), home).unwrap()
    };
    if branching {
        let trunk_len = n / 5;
        let mut trunk = None;
        for _ in 0..trunk_len {
            trunk = Some(add(&mut tree, trunk));
        }
        for _ in 0..4 {
            let mut parent = trunk;
            for _ in 0..(n - trunk_len) / 4 {
                parent = Some(add(&mut tree, parent));
            }
        }
    } else {
        let mut parent = None;
        for _ in 0..n {
            parent = Some(add(&mut tree, parent));
        }
    }
    let inertias: Vec<_> = (0..tree.len()).map(|_| rng.link()).collect();
    Multibody::new(&tree, &inertias, Vec3::new(0.0, 0.0, -9.81))
}

fn bench(c: &mut Criterion) {
    for (name, model) in [("7dof", model(7, false)), ("tree30", model(30, true))] {
        let n = model.len();
        let mut rng = Rng(42);
        let (q, qd, qdd) = (rng.joints(n), rng.joints(n), rng.joints(n));
        let mut ws = model.workspace();
        let mut out = vec![0.0; n];
        let mut mass = vec![0.0; n * n];
        let mut dq = vec![0.0; n * n];
        let mut dqd = vec![0.0; n * n];
        let mut columns = vec![Wrench::ZERO; n];

        c.bench_function(&format!("multibody/{name}/rnea"), |b| {
            b.iter(|| {
                model.inverse_dynamics_into(&mut ws, black_box(&q), &qd, &qdd, None, &mut out);
                black_box(&out);
            });
        });
        c.bench_function(&format!("multibody/{name}/rnea_derivatives"), |b| {
            b.iter(|| {
                model.inverse_dynamics_derivatives_into(
                    &mut ws,
                    black_box(&q),
                    &qd,
                    &qdd,
                    None,
                    &mut out,
                    &mut dq,
                    &mut dqd,
                    &mut mass,
                );
                black_box((&out, &dq, &dqd, &mass));
            });
        });
        c.bench_function(&format!("multibody/{name}/crba"), |b| {
            b.iter(|| {
                model.mass_matrix_into(&mut ws, black_box(&q), &mut mass);
                black_box(&mass);
            });
        });
        c.bench_function(&format!("multibody/{name}/aba"), |b| {
            b.iter(|| {
                model.forward_dynamics_into(&mut ws, black_box(&q), &qd, &qdd, None, &mut out);
                black_box(&out);
            });
        });
        c.bench_function(&format!("multibody/{name}/centroidal"), |b| {
            b.iter(|| black_box(model.centroidal_into(&mut ws, black_box(&q), &qd, &mut columns)));
        });
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
