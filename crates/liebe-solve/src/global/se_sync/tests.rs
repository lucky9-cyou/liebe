//! Independent closed forms for the Schur product and dual shift.

use liebe::{Mat3, Se3, So3, Vec3};
use proptest::prelude::*;

use super::super::lifted::{Lifted, Quadratic};
use super::{Centered, Dual, PoseGraph, Reduced, SeSync, ShonanOptions};
use crate::{LinearSolver, SparseLdlt};

proptest! {
    #[test]
    fn parallel_edges_bound_the_known_optimum_across_scales(
        exponents in prop::array::uniform5(-90i32..90)
    ) {
        let [baseline, half_gap, delta, kappa, tau] = exponents.map(|e| 2.0_f64.powi(e));
        let center = Vec3::unit(0) * baseline;
        let mut graph = PoseGraph::new(2);
        for y in [-half_gap, half_gap] {
            graph.add(0, 1, Se3::from_translation(center + Vec3::unit(1) * y), kappa, tau);
        }
        // The mean minimizes the two y residuals. The candidate adds only z error.
        let candidate = Se3::from_translation(center + Vec3::unit(2) * delta);
        let check = SeSync::default().certify(&graph, &[Se3::IDENTITY, candidate]).unwrap();
        prop_assert!(check.lower_bound() <= 2.0 * tau * half_gap * half_gap);
        if check.certified() {
            prop_assert!(2.0 * tau * delta * delta <= check.tolerance());
            prop_assert!(check.gap() <= check.tolerance());
        }
    }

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
        let centered = Centered::new(&graph);
        let reduced = Reduced::new(&centered, &mut solver).unwrap();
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
    // On either tree all translation residuals can be zero. On the chain,
    // the internal node still couples rotation and translation after centering.
    // Shifting the translation block would hide its negative eigenvalue.
    for n in [2, 3] {
        let mut graph = PoseGraph::new(n);
        if n == 3 {
            graph.add(0, 1, Se3::IDENTITY, 1.0, 1.0);
        }
        graph.add(n - 2, n - 1, Se3::from_translation(Vec3::unit(0) * 20.0), 1.0, 1.0);
        let mut solver = SparseLdlt::new();
        let centered = Centered::new(&graph);
        let mut dual = Dual::new(&centered, &mut solver);
        let lambda = vec![Mat3::diagonal(&Vec3::new(0.125, 0.0, 0.0)); n];
        assert!(!dual.positive(&lambda, 0.1));
        assert!(dual.positive(&lambda, 0.2));
    }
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

#[test]
fn an_overflowing_gradient_norm_stops_before_truncated_cg() {
    let mut graph = PoseGraph::new(2);
    for i in 0..2 {
        graph.add(i, 1 - i, Se3::from_translation(Vec3::unit(i)), 1.0, 1e300);
    }
    // At I the two closure terms yield a finite skew gradient of order τ.
    // Squaring that gradient overflows even though the objective fits.
    let centered = Centered::new(&graph);
    let mut solver = SparseLdlt::new();
    let reduced = Reduced::new(&centered, &mut solver).unwrap();
    let initial = Lifted::from_rotations(&[So3::IDENTITY; 2]);
    let options = ShonanOptions { iterations: 2, inner_iterations: 3, ..ShonanOptions::default() };
    let stop = options.stopping(graph.rotation_graph());
    let minimum = crate::global::trust_region::minimize(&reduced, initial, &stop);
    assert!(minimum.cost.is_finite());
    assert!(minimum.gradient_norm.is_infinite());
    assert_eq!(minimum.inner_iterations, 0);
}
