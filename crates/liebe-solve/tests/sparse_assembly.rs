//! Sparse assembly at scalar offsets, including blocks spanning several variables.

use liebe_solve::{Block, NormalMatrix, Pattern, SparseSymmetric, SymmetricMatrix};

#[test]
fn scalar_inside_a_diagonal_block_updates_its_own_diagonal() {
    let mut h = SparseSymmetric::new(&Pattern::new([2], []));
    h.add(Block { row: 1, col: 1, cols: 1, values: &[2.0] });
    assert_eq!(h.values(), &[0.0, 0.0, 2.0]);
}

#[test]
fn subblocks_within_and_across_variables_accumulate_like_dense() {
    // Variables 2, 3 and 4 span 3..5, 5..9 and 9..10. Row 2 is absent from all three.
    let pattern = Pattern::new([2, 1, 2, 4, 1], [(0, 2), (0, 3), (2, 3), (2, 4), (3, 4)]);
    let mut sparse = SparseSymmetric::new(&pattern);
    let mut dense = SymmetricMatrix::zeros(pattern.dim());
    for block in [
        Block { row: 1, col: 6, cols: 2, values: &[1.0, 2.0] },
        Block { row: 5, col: 7, cols: 2, values: &[1.0, 2.0, 3.0, 4.0] },
        Block { row: 6, col: 6, cols: 2, values: &[2.0, 3.0, 3.0, 4.0] },
        Block { row: 4, col: 7, cols: 3, values: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0] },
        Block { row: 4, col: 4, cols: 3, values: &[1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 5.0, 6.0] },
    ] {
        sparse.add(block);
        dense.add(block);
        for j in 0..pattern.dim() {
            for k in sparse.col_ptr()[j]..sparse.col_ptr()[j + 1] {
                let i = sparse.row_idx()[k];
                assert_eq!(sparse.values()[k], dense[(i, j)], "H[{i}, {j}] after {block:?}");
            }
        }
    }
}

#[test]
#[should_panic(expected = "block outside the pattern")]
fn a_missing_row_inside_a_block_is_rejected() {
    let pattern = Pattern::new([1, 1, 2, 1], [(0, 3), (2, 3)]);
    let mut h = SparseSymmetric::new(&pattern);
    h.add(Block { row: 0, col: 4, cols: 1, values: &[1.0, 2.0, 3.0] });
}

#[test]
#[should_panic(expected = "block outside the pattern")]
fn a_missing_coupling_in_a_later_column_is_rejected() {
    let pattern = Pattern::new([1, 1, 1], [(0, 1)]);
    let mut h = SparseSymmetric::new(&pattern);
    h.add(Block { row: 0, col: 1, cols: 2, values: &[1.0, 2.0] });
}

#[test]
#[should_panic(expected = "malformed block")]
fn a_partial_last_row_is_rejected() {
    let mut h = SparseSymmetric::new(&Pattern::new([1, 2], [(0, 1)]));
    h.add(Block { row: 0, col: 1, cols: 2, values: &[1.0, 2.0, 3.0] });
}

#[test]
#[should_panic(expected = "malformed block")]
fn a_rectangular_diagonal_block_is_rejected() {
    let mut h = SparseSymmetric::new(&Pattern::new([2], []));
    h.add(Block { row: 0, col: 0, cols: 1, values: &[1.0, 2.0] });
}

#[test]
#[should_panic(expected = "malformed block")]
fn a_lower_triangle_offset_inside_one_variable_is_rejected() {
    let mut h = SparseSymmetric::new(&Pattern::new([2], []));
    h.add(Block { row: 1, col: 0, cols: 1, values: &[1.0] });
}

#[test]
#[should_panic(expected = "block outside the pattern")]
fn an_overflowing_column_range_is_rejected() {
    let mut h = SparseSymmetric::new(&Pattern::new([2], []));
    h.add(Block { row: 0, col: usize::MAX, cols: 1, values: &[1.0] });
}
