//! Reuse of the numerical factors across vectors and column-major batches.

use liebe::{Matrix, Scalar, Vector};
#[cfg(feature = "faer")]
use liebe_solve::FaerCholesky;
use liebe_solve::{
    Block, DenseLdlt, Factorization, Factorizations, LinearSolver, NormalMatrix,
    NotPositiveDefinite, Pattern, ReusableLinearSolver, SparseLdlt, SparseSymmetric,
    SymmetricMatrix,
};
use proptest::prelude::*;

fn check_columns<S: Scalar>(mut solver: impl ReusableLinearSolver<S>, columns: [[f64; 3]; 2]) {
    let mut h = solver.allocate(&Pattern::new([1; 3], [(0, 1), (1, 2)]));
    let symbolic = solver.factorizations().symbolic;
    for (row, col, entry) in [(0, 0, 2.0), (0, 1, 2.0), (1, 1, 4.0), (1, 2, -2.0), (2, 2, 2.0)] {
        h.add(Block { row, col, cols: 1, values: &[S::lit(entry)] });
    }
    let mut d = [2.0, 1.0, 3.0].map(S::lit);
    let mut factor = solver.factorize(&h, &d).unwrap();
    assert_eq!(factor.dim(), 3);
    // Both input buffers can be reused while the factor is still live.
    h.fill_zero();
    d.fill(S::ZERO);

    let b = columns.map(|column| column.map(S::lit));
    let mut x = [[S::ZERO; 3]; 2];
    factor.solve(b.as_flattened(), x.as_flattened_mut());
    factor.solve_in_place(&mut []);
    let mut in_place = b;
    factor.solve_in_place(in_place.as_flattened_mut());
    assert_eq!(x, in_place);

    let a = Matrix([[4.0, 2.0, 0.0], [2.0, 5.0, -2.0], [0.0, -2.0, 5.0]]);
    for (column, solution) in b.into_iter().zip(x) {
        let mut single = [S::ZERO; 3];
        factor.solve(&column, &mut single);
        assert_eq!(single, solution);
        let (x, b) = (Vector(solution.map(S::to_f64)), Vector(column.map(S::to_f64)));
        let residual = (a * x - b).norm();
        // Three-term dot products in the factorization, two substitutions and the residual.
        let scale = (a.map(f64::abs) * x.map(f64::abs)).norm() + b.norm();
        assert!(residual <= 16.0 * S::EPSILON.to_f64() * scale, "{residual} at {scale}");
    }
    drop(factor);
    assert_eq!(solver.factorizations(), Factorizations { symbolic, numeric: 1 });
}

proptest! {
    #[test]
    fn one_factor_solves_individual_and_batched_right_hand_sides(
        columns in prop::array::uniform2(prop::array::uniform3(-10.0..10.0_f64)),
    ) {
        check_columns(DenseLdlt::<f32>::new(), columns);
        check_columns(DenseLdlt::<f64>::new(), columns);
        check_columns(SparseLdlt::<f32>::new(), columns);
        check_columns(SparseLdlt::<f64>::new(), columns);
        #[cfg(feature = "faer")]
        {
            check_columns(FaerCholesky::<f32>::new(), columns);
            check_columns(FaerCholesky::<f64>::new(), columns);
        }
    }
}

#[test]
fn failed_refactorization_counts_once_and_allows_a_new_matrix() {
    fn check(mut solver: impl ReusableLinearSolver<f64>, symbolic: usize) {
        let mut h = solver.allocate(&Pattern::new([2], []));
        let mut x = [0.0; 2];
        solver.factorize(&h, &[1.0, 1.0]).unwrap().solve(&[4.0, 9.0], &mut x);
        assert_eq!(x, [4.0, 9.0]);

        h.add(Block { row: 0, col: 0, cols: 2, values: &[1.0, 2.0, 2.0, 1.0] });
        assert!(matches!(solver.factorize(&h, &[0.0; 2]), Err(NotPositiveDefinite)));
        assert_eq!(solver.factorizations(), Factorizations { symbolic, numeric: 2 });
        assert_eq!(solver.solve(&h, &[0.0; 2], &[1.0; 2], &mut x), Err(NotPositiveDefinite));
        assert_eq!(x, [4.0, 9.0]);

        h.fill_zero();
        h.add(Block { row: 0, col: 0, cols: 2, values: &[4.0, 0.0, 0.0, 9.0] });
        solver.factorize(&h, &[0.0; 2]).unwrap().solve_in_place(&mut x);
        assert_eq!(x, [1.0, 1.0]);
        assert_eq!(solver.factorizations(), Factorizations { symbolic, numeric: 4 });
    }
    check(DenseLdlt::new(), 0);
    check(SparseLdlt::new(), 1);
    #[cfg(feature = "faer")]
    check(FaerCholesky::new(), 1);
}

#[test]
fn one_shot_solves_through_a_trait_object_refactor_each_time() {
    let mut dense = DenseLdlt::new();
    let solver: &mut dyn LinearSolver<f64, Matrix = SymmetricMatrix<f64>> = &mut dense;
    let h = solver.allocate(&Pattern::new([1], []));
    let mut x = [0.0];
    solver.solve(&h, &[2.0], &[6.0], &mut x).unwrap();
    assert_eq!(x, [3.0]);
    solver.solve(&h, &[3.0], &[6.0], &mut x).unwrap();
    assert_eq!(x, [2.0]);
    assert_eq!(solver.factorizations().numeric, 2);
}

#[test]
fn empty_system_requires_no_substitution() {
    fn check(mut solver: impl ReusableLinearSolver<f64>) {
        let h = solver.allocate(&Pattern::default());
        let mut factor = solver.factorize(&h, &[]).unwrap();
        assert_eq!(factor.dim(), 0);
        factor.solve(&[], &mut []);
        factor.solve_in_place(&mut []);
    }
    check(DenseLdlt::new());
    check(SparseLdlt::new());
    #[cfg(feature = "faer")]
    check(FaerCholesky::new());
}

#[test]
#[should_panic(expected = "expected whole right-hand sides")]
fn partial_right_hand_side_is_rejected() {
    let mut solver = DenseLdlt::<f64>::new();
    let h = solver.allocate(&Pattern::new([2], []));
    solver.factorize(&h, &[1.0, 1.0]).unwrap().solve_in_place(&mut [0.0; 3]);
}

#[test]
fn symbolic_analysis_applies_to_an_equal_pattern() {
    fn check(mut solver: impl ReusableLinearSolver<f64, Matrix = SparseSymmetric<f64>>) {
        solver.allocate(&Pattern::new([1; 3], [(0, 2)]));
        let h = SparseSymmetric::new(&Pattern::new([1; 3], [(2, 0)]));
        let mut x = [4.0, 9.0, 16.0];
        solver.factorize(&h, &[4.0, 9.0, 16.0]).unwrap().solve_in_place(&mut x);
        assert_eq!(x, [1.0; 3]);
        assert_eq!(solver.factorizations(), Factorizations { symbolic: 1, numeric: 1 });
    }
    check(SparseLdlt::new());
    #[cfg(feature = "faer")]
    check(FaerCholesky::new());
}

fn factorize_after_pattern_change(mut solver: impl ReusableLinearSolver<f64>) {
    // Both matrices have the same dimension and number of nonzeros.
    let old = solver.allocate(&Pattern::new([1; 3], [(0, 2)]));
    solver.allocate(&Pattern::new([1; 3], [(1, 2)]));
    let _ = solver.factorize(&old, &[1.0; 3]);
}

#[test]
#[should_panic(expected = "matrix pattern mismatch")]
fn sparse_ldlt_rejects_a_stale_pattern() {
    factorize_after_pattern_change(SparseLdlt::new());
}

#[cfg(feature = "faer")]
#[test]
#[should_panic(expected = "matrix pattern mismatch")]
fn faer_cholesky_rejects_a_stale_pattern() {
    factorize_after_pattern_change(FaerCholesky::new());
}

#[test]
fn permuted_columns_do_not_leak_into_the_next_factorization() {
    // The first two leaves are eliminated before the centre. Assemble and solve in the
    // original order even when the second factorization reuses pivot storage.
    let mut solver = SparseLdlt::<f64>::new();
    let mut h = solver.allocate(&Pattern::new([1; 4], [(0, 1), (0, 2), (0, 3)]));
    for col in 1..4 {
        h.add(Block { row: 0, col, cols: 1, values: &[1.0] });
    }
    assert_eq!(solver.factor_nnz(), 3);
    for d in [4.0, 5.0, 4.0] {
        let mut rhs = [
            d + 9.0,
            2.0 * d + 1.0,
            3.0 * d + 1.0,
            4.0 * d + 1.0,
            d + 1.0,
            1.0,
            1.0 - d,
            2.0 * d + 1.0,
        ];
        solver.factorize(&h, &[d; 4]).expect("strict diagonal dominance").solve_in_place(&mut rhs);
        for (actual, expected) in rhs.into_iter().zip([1.0, 2.0, 3.0, 4.0, 1.0, 0.0, -1.0, 2.0]) {
            assert!((actual - expected).abs() <= 8.0 * f64::EPSILON);
        }
    }
    assert_eq!(solver.factorizations(), Factorizations { symbolic: 1, numeric: 3 });
}

#[test]
fn fill_entries_start_at_zero_after_a_permuted_batch_solve() {
    // The first pivot is 4. Eliminating 0 then creates the missing 1–2
    // coupling, which has no stored input entry to overwrite stale workspace.
    let edges = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 4)];
    let mut solver = SparseLdlt::<f64>::new();
    let mut h = solver.allocate(&Pattern::new([1; 5], edges));
    for (row, col) in edges {
        h.add(Block { row, col, cols: 1, values: &[1.0] });
    }
    assert_eq!(solver.factor_nnz(), 6);
    for d in [4.0, 5.0, 4.0] {
        let mut rhs = [
            d + 10.0,
            2.0 * d + 5.0,
            3.0 * d + 5.0,
            4.0 * d + 5.0,
            5.0 * d + 1.0,
            d + 2.0,
            3.0 - d,
            3.0,
            2.0 * d - 1.0,
            3.0 * d + 1.0,
        ];
        solver.factorize(&h, &[d; 5]).expect("strict diagonal dominance").solve_in_place(&mut rhs);
        for (actual, expected) in
            rhs.into_iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 1.0, -1.0, 0.0, 2.0, 3.0])
        {
            assert!((actual - expected).abs() <= 8.0 * f64::EPSILON);
        }
    }
}
