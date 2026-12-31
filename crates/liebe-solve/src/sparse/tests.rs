use liebe::Scalar;
use proptest::prelude::*;

use crate::{
    Block, LinearSolver, NormalMatrix, NotPositiveDefinite, Pattern, SparseLdlt, SymmetricMatrix,
};

/// Dense Boolean elimination, choosing one scalar column at a time.
fn scalar_elimination(pattern: &Pattern) -> (Vec<usize>, usize) {
    let n = pattern.dim();
    let mut adjacent = vec![vec![false; n]; n];
    for j in 0..n {
        let col = pattern.block_at(j);
        for i in 0..j {
            let row = pattern.block_at(i);
            if row == col || pattern.above(col).contains(&row) {
                adjacent[i][j] = true;
                adjacent[j][i] = true;
            }
        }
    }
    let mut active: Vec<_> = (0..n).collect();
    let mut order = Vec::new();
    let mut nnz = 0;
    while let Some(&pivot) =
        active.iter().min_by_key(|&&i| active.iter().filter(|&&j| adjacent[i][j]).count())
    {
        active.retain(|&i| i != pivot);
        order.push(pivot);
        for &i in &active {
            if adjacent[pivot][i] {
                nnz += 1;
                for &j in &active {
                    adjacent[i][j] |= i != j && adjacent[pivot][j];
                }
            }
        }
    }
    (order, nnz)
}

proptest! {
    #[test]
    fn block_order_and_fill_match_scalar_minimum_degree(
        widths in prop::collection::vec(0usize..=4, 0..=8),
        edges in any::<u64>(),
    ) {
        let couplings = (0..widths.len())
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .filter(|&(i, j)| edges & (1 << (8 * i + j)) != 0);
        let pattern = Pattern::new(widths, couplings);
        let mut solver = SparseLdlt::<f64>::default();
        solver.allocate(&pattern);
        let (order, nnz) = scalar_elimination(&pattern);
        prop_assert_eq!(&solver.order, &order);
        prop_assert_eq!(solver.factor_nnz(), nnz);
    }
}

#[test]
fn minimum_degree_factors_a_star_without_fill() {
    let star = Pattern::new([1; 65], (1..65).map(|i| (0, i)));
    let mut solver = SparseLdlt::<f64>::new();
    solver.allocate(&star);
    assert_eq!(solver.factor_nnz(), 64);

    let mut natural = SparseLdlt::<f64>::natural_order();
    natural.allocate(&star);
    assert_eq!(natural.factor_nnz(), 65 * 64 / 2);
}

fn check_refactorization<S: Scalar>(mut solver: SparseLdlt<S>) {
    // Minimum degree transposes one of the two 2 × 3 blocks and keeps the other.
    let pattern = Pattern::new([2, 3, 1, 3], [(0, 1), (0, 2), (0, 3)]);
    let mut h = solver.allocate(&pattern);
    let expected = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0].map(S::lit);
    let d = [12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0].map(S::lit);
    let mut x = [S::ZERO; 9];
    for s in [S::ONE, S::ZERO, -S::ONE] {
        let mut dense = SymmetricMatrix::zeros(9);
        h.fill_zero();
        for block in [
            Block { row: 0, col: 2, cols: 3, values: &[s, -s, s + s, -s, s + s, s] },
            Block { row: 0, col: 5, cols: 1, values: &[s, -s] },
            Block { row: 0, col: 6, cols: 3, values: &[-s, s, s, s + s, s, -s] },
        ] {
            dense.add(block);
            h.add(block);
        }
        let b: [S; 9] = core::array::from_fn(|i| {
            (0..9).fold(d[i] * expected[i], |sum, j| sum + dense[(i, j)] * expected[j])
        });
        let mut indefinite = d;
        indefinite[1] = -S::ONE;
        assert_eq!(solver.solve(&h, &indefinite, &b, &mut x), Err(NotPositiveDefinite));
        solver.solve(&h, &d, &b, &mut x).unwrap();
        // The integer RHS is exact. Allow one rounding per row in each triangular solve.
        for (xi, exact) in x.into_iter().zip(expected) {
            assert!((xi - exact).abs() <= S::lit(18.0) * S::EPSILON * exact.abs());
        }
    }
    let count = solver.factorizations();
    assert_eq!((count.symbolic, count.numeric), (1, 6));
}

#[test]
fn mixed_blocks_reuse_the_ordering_after_a_rejected_pivot() {
    check_refactorization(SparseLdlt::<f32>::new());
    check_refactorization(SparseLdlt::<f64>::new());
    check_refactorization(SparseLdlt::<f64>::natural_order());
}
