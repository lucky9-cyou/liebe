//! Block-sparse normal equations: the pattern, sparse storage against dense,
//! the sparse solvers against the dense one, and SE(3) pose graphs at scale.

mod common;

use common::se3::{PoseGraph, Relative, grid_pose_graph};
use common::{Between, Rng, angle_between};
use liebe::{LieGroup, Matrix, Se3, So3, Vector};
#[cfg(feature = "faer")]
use liebe_solve::FaerCholesky;
use liebe_solve::check::max_jacobian_error;
use liebe_solve::{
    Block, DenseLdlt, Factor, Jacobians, Keys, LevenbergMarquardt, LinearSolver, LmOptions, Loss,
    NormalMatrix, NotPositiveDefinite, Pattern, Problem, SparseLdlt, SparseSymmetric,
    SymmetricMatrix, Values, VarId,
};

/// Reads `H[i, j]` from the upper-triangle CSC storage.
fn entry(h: &SparseSymmetric<f64>, i: usize, j: usize) -> f64 {
    let (i, j) = (i.min(j), i.max(j));
    let column = h.col_ptr()[j]..h.col_ptr()[j + 1];
    h.row_idx()[column.clone()].binary_search(&i).map_or(0.0, |k| h.values()[column.start + k])
}

/// Blocks of widths 3, 6, 3, 1, 6, with a few couplings.
fn mixed_pattern() -> Pattern {
    Pattern::new([3, 6, 3, 1, 6], [(0, 1), (4, 0), (2, 4), (3, 1), (1, 0), (2, 2)])
}

/// A random SPD `H = Σ JᵀJ + I` respecting `pattern`, added as blocks to both storages.
fn fill_random_spd(
    pattern: &Pattern,
    rng: &mut Rng,
    dense: &mut SymmetricMatrix<f64>,
    sparse: &mut SparseSymmetric<f64>,
) {
    let mut add = |block: Block<'_, f64>| {
        dense.add(block);
        sparse.add(block);
    };
    for c in 0..pattern.blocks() {
        let w = pattern.width(c);
        let mut diagonal = vec![0.0; w * w];
        for i in 0..w {
            diagonal[i * w + i] = 1.0;
        }
        for r in pattern.above(c).iter().copied().chain([c]) {
            let (wr, m) = (pattern.width(r), 4);
            let ja: Vec<f64> = (0..m * wr).map(|_| rng.normal()).collect();
            let jc: Vec<f64> = (0..m * w).map(|_| rng.normal()).collect();
            let gram = |a: &[f64], da: usize, b: &[f64], db: usize| -> Vec<f64> {
                (0..da * db)
                    .map(|k| (0..m).map(|row| a[row * da + k / db] * b[row * db + k % db]).sum())
                    .collect()
            };
            if r == c {
                let jj = gram(&jc, w, &jc, w);
                add(Block { row: pattern.start(c), col: pattern.start(c), cols: w, values: &jj });
            } else {
                // A full pair factor contributes JᵣᵀJᵣ, JᵣᵀJ꜀ and J꜀ᵀJ꜀: SPD by construction.
                let (rr, rc, cc) =
                    (gram(&ja, wr, &ja, wr), gram(&ja, wr, &jc, w), gram(&jc, w, &jc, w));
                let (sr, sc) = (pattern.start(r), pattern.start(c));
                add(Block { row: sr, col: sr, cols: wr, values: &rr });
                add(Block { row: sr, col: sc, cols: w, values: &rc });
                add(Block { row: sc, col: sc, cols: w, values: &cc });
            }
        }
        add(Block { row: pattern.start(c), col: pattern.start(c), cols: w, values: &diagonal });
    }
}

#[test]
fn pattern_counts_the_upper_triangle() {
    let pattern = mixed_pattern();
    assert_eq!((pattern.blocks(), pattern.dim()), (5, 19));
    assert_eq!(pattern.above(1), &[0]);
    assert_eq!(pattern.above(3), &[1]);
    assert_eq!(pattern.above(4), &[0, 2]);
    assert_eq!(pattern.above(2), &[] as &[usize]);
    assert_eq!((pattern.block_at(0), pattern.block_at(8), pattern.block_at(9)), (0, 1, 2));
    assert_eq!(pattern.block_at(18), 4);

    let diagonal: usize = [3, 6, 3, 1, 6].iter().map(|w| w * (w + 1) / 2).sum();
    // Block 1 (width 6) sees block 0, block 3 (width 1) sees 1, block 4 (width 6) sees 0 and 2.
    let coupled = 6 * 3 + 6 + 6 * (3 + 3);
    assert_eq!(pattern.nnz(), diagonal + coupled);

    let h = SparseSymmetric::<f64>::new(&pattern);
    assert_eq!(h.nnz(), pattern.nnz());
    for j in 0..h.dim() {
        let rows = &h.row_idx()[h.col_ptr()[j]..h.col_ptr()[j + 1]];
        assert!(rows.windows(2).all(|w| w[0] < w[1]), "rows of column {j} not sorted");
        assert_eq!(rows.last(), Some(&j), "column {j} must end on the diagonal");
    }
}

#[test]
fn sparse_storage_agrees_with_dense() {
    let pattern = mixed_pattern();
    let mut rng = Rng::new(3);
    let mut dense = SymmetricMatrix::zeros(pattern.dim());
    let mut sparse = SparseSymmetric::new(&pattern);
    fill_random_spd(&pattern, &mut rng, &mut dense, &mut sparse);

    for i in 0..pattern.dim() {
        assert_eq!(sparse.diagonal(i), dense.diagonal(i));
        for j in 0..pattern.dim() {
            assert!((entry(&sparse, i, j) - dense[(i, j)]).abs() < 1e-14, "H[{i}, {j}]");
        }
    }

    let nnz = sparse.nnz();
    sparse.fill_zero();
    assert_eq!(sparse.nnz(), nnz);
    assert!(sparse.values().iter().all(|&v| v == 0.0));
}

/// Solves the same damped system with `solver` and with the dense reference.
fn assert_solves_like_dense<L>(mut solver: L)
where
    L: LinearSolver<f64, Matrix = SparseSymmetric<f64>>,
{
    let pattern = mixed_pattern();
    let mut rng = Rng::new(5);
    let mut dense = SymmetricMatrix::zeros(pattern.dim());
    let mut sparse = solver.allocate(&pattern);
    fill_random_spd(&pattern, &mut rng, &mut dense, &mut sparse);

    let n = pattern.dim();
    let d: Vec<f64> = (0..n).map(|_| 0.1 * rng.uniform()).collect();
    let b: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let (mut expected, mut x) = (vec![0.0; n], vec![0.0; n]);
    DenseLdlt::new().solve(&dense, &d, &b, &mut expected).unwrap();
    for _ in 0..3 {
        solver.solve(&sparse, &d, &b, &mut x).unwrap();
        for (xi, ei) in x.iter().zip(&expected) {
            assert!((xi - ei).abs() < 1e-11, "{xi} vs {ei}");
        }
    }
}

#[test]
fn factorization_counts_include_rejected_pivots() {
    fn check(mut solver: impl LinearSolver<f64>, symbolic: usize) {
        let pattern = Pattern::new([1], []);
        assert_eq!(solver.factorizations(), Default::default());
        let h = solver.allocate(&pattern);
        let mut x = [0.0];
        assert_eq!(solver.solve(&h, &[-1.0], &[2.0], &mut x), Err(NotPositiveDefinite));
        assert_eq!(solver.factorizations().numeric, 1);
        solver.solve(&h, &[1.0], &[2.0], &mut x).unwrap();
        assert_eq!(x, [2.0]);
        let counts = solver.factorizations();
        assert_eq!((counts.symbolic, counts.numeric), (symbolic, 2));
    }

    check(DenseLdlt::new(), 0);
    check(SparseLdlt::new(), 1);
    #[cfg(feature = "faer")]
    check(FaerCholesky::new(), 1);
}

#[test]
fn sparse_ldlt_solves_like_dense_and_analyzes_once() {
    let mut solver = SparseLdlt::new();
    let pattern = mixed_pattern();
    let h = solver.allocate(&pattern);
    assert_eq!(solver.factorizations().symbolic, 1);
    let mut x = vec![0.0; h.dim()];
    // H = 0 with d = 1 is the identity.
    solver.solve(&h, &vec![1.0; h.dim()], &vec![2.0; h.dim()], &mut x).unwrap();
    assert!(x.iter().all(|&v: &f64| (v - 2.0).abs() < 1e-15));
    assert_eq!(solver.factorizations().numeric, 1);

    assert_solves_like_dense(SparseLdlt::new());
}

#[cfg(feature = "faer")]
#[test]
fn faer_cholesky_solves_like_dense() {
    assert_solves_like_dense(FaerCholesky::new());
}

#[test]
fn sparse_solvers_reject_indefinite_systems() {
    let pattern = Pattern::new([1, 1], [(0, 1)]);
    let mut solver = SparseLdlt::new();
    let mut h = solver.allocate(&pattern);
    h.add(Block { row: 0, col: 0, cols: 1, values: &[1.0] });
    h.add(Block { row: 1, col: 1, cols: 1, values: &[-1.0] });
    let result = solver.solve(&h, &[0.0; 2], &[1.0; 2], &mut [0.0; 2]);
    assert_eq!(result, Err(NotPositiveDefinite));
    // The failed attempt leaves the workspace clean for the next, damped one.
    solver.solve(&h, &[0.0, 2.0], &[1.0; 2], &mut [0.0; 2]).unwrap();

    #[cfg(feature = "faer")]
    {
        let mut solver = FaerCholesky::new();
        let mut h = solver.allocate(&pattern);
        h.add(Block { row: 0, col: 0, cols: 1, values: &[1.0] });
        h.add(Block { row: 1, col: 1, cols: 1, values: &[-1.0] });
        let result = solver.solve(&h, &[0.0; 2], &[1.0; 2], &mut [0.0; 2]);
        assert_eq!(result, Err(NotPositiveDefinite));
    }
}

#[test]
fn rotation_pose_graph_is_identical_dense_and_sparse() {
    let build = || {
        let mut rng = Rng::new(17);
        let truth: Vec<_> = (0..12).map(|_| rng.rotation()).collect();
        let mut problem = Problem::new();
        let ids: Vec<_> = truth
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let guess = if i == 0 { r } else { r * So3::exp(rng.rotation_vector(1.0)) };
                problem.add_variable(guess)
            })
            .collect();
        problem.fix(ids[0]);
        for i in 0..12 {
            for j in [(i + 1) % 12, (i + 5) % 12] {
                let measured = truth[i].inverse() * truth[j] * So3::exp(rng.gaussian(0.01));
                problem.add_robust_factor(
                    Between { from: ids[i], to: ids[j], measured },
                    Loss::Huber(0.05),
                );
            }
        }
        (problem, ids)
    };

    let (mut dense, dense_ids) = build();
    let (mut sparse, sparse_ids) = build();
    let dense_summary = LevenbergMarquardt::default().solve(&mut dense);
    let mut solver = LevenbergMarquardt::with_solver(LmOptions::default(), SparseLdlt::new());
    let sparse_summary = solver.solve(&mut sparse);

    assert!(dense_summary.converged(), "{dense_summary:?}");
    assert_eq!(dense_summary.iterations, sparse_summary.iterations);
    assert!((dense_summary.final_cost - sparse_summary.final_cost).abs() < 1e-12);
    for (&d, &s) in dense_ids.iter().zip(&sparse_ids) {
        assert!(angle_between(dense[d], sparse[s]) < 1e-10);
    }
    let count = solver.linear_solver().factorizations();
    assert_eq!(count.symbolic, 1);
    assert!(count.numeric >= sparse_summary.successful_steps);
}

#[test]
fn relative_pose_jacobians_match_finite_differences() {
    let PoseGraph { problem, ids, .. } = grid_pose_graph(2, 3, 41);
    let factor = Relative {
        from: ids[1],
        to: ids[4],
        measured: Se3::exp(Vector([0.3, -0.2, 0.1, 0.4, 0.2, -0.5])),
    };
    assert!(max_jacobian_error(&factor, problem.values(), 1e-6) < 1e-7);
}

fn assert_grid_converges<L: LinearSolver<f64>>(solver: L) {
    let (rows, cols) = (40, 50);
    let PoseGraph { mut problem, ids, truth } = grid_pose_graph(rows, cols, 43);
    let options = LmOptions { max_iterations: 30, ..LmOptions::default() };
    let mut lm = LevenbergMarquardt::with_solver(options, solver);
    let summary = lm.solve(&mut problem);

    assert!(summary.converged(), "{summary:?}");
    // At the optimum the cost is set by the measurement noise: each of the
    // 2rc − r − c edges contributes E‖r‖² = 3σ_v² + 3σ_ω² with σ_v = 0.002, σ_ω = 0.001.
    let edges = (2 * rows * cols - rows - cols) as f64;
    let expected = 0.5 * edges * (3.0 * 0.002f64.powi(2) + 3.0 * 0.001f64.powi(2));
    assert!(summary.final_cost < 1.5 * expected, "{summary:?}, expected ≈ {expected}");
    assert!(summary.initial_cost > 100.0 * expected, "the initial guess should be far off");
    // Far from the fixed pose the estimate drifts like a random walk, so only bound it loosely.
    let worst = ids
        .iter()
        .zip(&truth)
        .map(|(&id, &t)| (t.inverse() * problem[id]).log().norm())
        .fold(0.0, nan_max);
    assert!(worst < 0.2, "largest pose error {worst}");

    let count = lm.linear_solver().factorizations();
    assert_eq!(count.symbolic, 1, "the symbolic analysis must be reused");
    assert!(count.numeric >= summary.successful_steps);
}

#[test]
fn se3_grid_pose_graph_converges_with_sparse_ldlt() {
    assert_grid_converges(SparseLdlt::new());
}

#[cfg(feature = "faer")]
#[test]
fn se3_grid_pose_graph_converges_with_faer() {
    assert_grid_converges(FaerCholesky::new());
}

/// `r = x − y` whose Jacobian with respect to `y` is reported as zero, as a
/// stand-in for a factor whose coupling vanishes numerically.
struct Lopsided {
    x: VarId<Vector<f64, 3>>,
    y: VarId<Vector<f64, 3>>,
}

impl Factor<f64, 3> for Lopsided {
    fn keys(&self) -> impl Keys {
        (self.x, self.y)
    }

    fn residual(&self, v: &Values<f64>) -> Vector<f64, 3> {
        v[self.x] - Vector([1.0, 2.0, 3.0])
    }

    fn jacobians(&self, _: &Values<f64>, j: &mut Jacobians<f64, 3>) {
        j.set(self.x, Matrix::identity());
    }
}

/// `r = y − ȳ`.
struct Anchor {
    y: VarId<Vector<f64, 3>>,
}

impl Factor<f64, 3> for Anchor {
    fn keys(&self) -> impl Keys {
        self.y
    }

    fn residual(&self, v: &Values<f64>) -> Vector<f64, 3> {
        v[self.y] - Vector([-1.0, 0.0, 1.0])
    }

    fn jacobians(&self, _: &Values<f64>, j: &mut Jacobians<f64, 3>) {
        j.set(self.y, Matrix::identity());
    }
}

#[test]
fn vanishing_couplings_keep_their_structural_slots() {
    let mut problem = Problem::new();
    let x = problem.add_variable(Vector([5.0, 5.0, 5.0]));
    let y = problem.add_variable(Vector([0.0, 0.0, 0.0]));
    problem.add_factor(Lopsided { x, y });
    // A Cauchy kernel on a huge residual drives this factor's weight towards 0.
    problem.add_robust_factor(Lopsided { x, y }, Loss::Cauchy(1e-6));
    problem.add_factor(Anchor { y });

    let pattern = problem.pattern();
    assert_eq!(pattern.above(1), &[0], "the coupling is structural, whatever its value");
    assert_eq!(SparseSymmetric::<f64>::new(&pattern).nnz(), 6 + 6 + 9);

    let mut lm = LevenbergMarquardt::with_solver(LmOptions::default(), SparseLdlt::new());
    let summary = lm.solve(&mut problem);
    assert!(summary.converged(), "{summary:?}");
    assert!((problem[x] - Vector([1.0, 2.0, 3.0])).norm() < 1e-6);
    assert!((problem[y] - Vector([-1.0, 0.0, 1.0])).norm() < 1e-9);
    assert_eq!(lm.linear_solver().factorizations().symbolic, 1);
}

/// `max(m, x)` that keeps NaN: `f64::max` ignores it, which would let a NaN error pass a check.
fn nan_max(m: f64, x: f64) -> f64 {
    if x.is_nan() || x > m { x } else { m }
}
