//! Independent closed forms for the Schur product and dual shift.

use liebe::{Mat3, Se3, So3, Vec3};
use proptest::prelude::*;

use super::super::lifted::{Lifted, Quadratic};
use super::{Dual, PoseGraph, Reduced, SeSync, ShonanOptions};
use crate::{LinearSolver, SparseLdlt};

proptest! {
    #[test]
    fn a_single_cycle_distributes_the_closure_by_inverse_weight(
        p in 1usize..8,
        weights in prop::array::uniform3(0.1f64..10.0),
        columns in prop::collection::vec(-1.0f64..1.0, 9 * 7),
    ) {
        let offsets = [
            Vec3::new(1.0, 0.2, -0.5),
            Vec3::new(-0.7, 1.0, 2.0),
            Vec3::new(0.0, -0.3, 4.0),
        ];
        let mut graph = PoseGraph::new(3);
        for i in 0..3 {
            graph.add(i, (i + 1) % 3, Se3::from_translation(offsets[i]), 1.0, weights[i]);
        }
        let mut solver = SparseLdlt::new();
        let reduced = Reduced::new(&graph, &mut solver).unwrap();
        let x = Lifted { p, data: columns[..9 * p].to_vec() };
        let qx = reduced.apply(&x);
        let variance: f64 = weights.iter().map(|w| 1.0 / w).sum();
        for k in 0..p {
            let column = |i: usize| Vec3::from_fn(|row| x.block(i)[row * p + k]);
            let closure: f64 = (0..3).map(|i| offsets[i].dot(&column(i))).sum();
            for i in 0..3 {
                let laplacian = column(i) * 2.0 - column((i + 1) % 3) - column((i + 2) % 3);
                let expected = laplacian + offsets[i] * (closure / variance);
                let actual = Vec3::from_fn(|row| qx.block(i)[row * p + k]);
                // Two elimination steps, then an edge dot product and residual,
                // with cancellation bounded by the largest edge contribution.
                let scale = 1.0 + weights[i] * offsets[i].norm() * 12.0;
                prop_assert!((actual - expected).norm() <= 128.0 * f64::EPSILON * scale);
            }
        }
    }
}

#[test]
fn the_dual_shift_never_regularizes_translation_variables() {
    // A single edge is a tree, so every translation residual can be zero.
    // Shifting the translation block would penalize a constant x-direction
    // rotation column, hiding this negative eigenvalue.
    let mut graph = PoseGraph::new(2);
    graph.add(0, 1, Se3::from_translation(Vec3::unit(0) * 20.0), 1.0, 1.0);
    let mut solver = SparseLdlt::new();
    let mut dual = Dual::new(&graph, &mut solver);
    let lambda = [Mat3::diagonal(&Vec3::new(0.125, 0.0, 0.0)); 2];
    assert!(!dual.positive(&lambda, 0.1));
    assert!(dual.positive(&lambda, 0.2));
}

#[test]
fn every_staircase_rank_and_the_final_recovery_share_one_laplacian_factorization() {
    let mut graph = PoseGraph::new(2);
    let half_turn = So3::from_quaternion([0.0, 0.0, 0.0, 1.0]);
    graph.add(1, 0, Se3::new(half_turn, Vec3::unit(0)), 1.0, 1.0);
    let mut solver = SeSync::default();
    let result = solver.solve_from(&graph, &[So3::IDENTITY; 2]).unwrap();
    assert!(result.levels().len() > 1);
    assert_eq!(solver.translations.factorizations().numeric, 1);
    assert_eq!(solver.verification.factorizations().symbolic, 1);
    assert_eq!(solver.verification.factorizations().numeric, result.levels().len() + 1);
}

#[test]
fn interleaving_keeps_a_long_odometry_chain_banded() {
    let n = 4096;
    let mut graph = PoseGraph::new(n);
    for i in 1..n {
        graph.add(i - 1, i, Se3::from_translation(Vec3::unit(0)), 1.0, 1.0);
    }
    let mut solver = SeSync::new(ShonanOptions { lanczos_basis: 1, ..ShonanOptions::default() });
    let result = solver.solve_from(&graph, &vec![So3::IDENTITY; n]).unwrap();
    assert!(result.certified(), "{:?}", result.levels());
    assert!(solver.translations.factor_nnz() < n);
    // A 4×4 on-block triangle plus at most one full off-block rectangle.
    assert!(solver.verification.factor_nnz() <= (6 + 16) * n);
}
