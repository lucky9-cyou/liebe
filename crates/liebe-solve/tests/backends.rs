//! The three linear backends must drive Levenberg–Marquardt to the same outcome,
//! including on a rank-deficient `H` where pivot handling differs: the `LDLᵀ`
//! backends reject pivots `≤ nε|aᵢᵢ|`, while faer's `LLᵀ` rejects only `≤ 0`.

mod common;

use common::{Between, Rng};
use liebe::{LieGroup, So3};
use liebe_solve::{
    DenseLdlt, LevenbergMarquardt, LinearSolver, LmOptions, LmSummary, Problem, SparseLdlt,
};

/// A rotation pose graph; without a fixed node its gauge leaves `H` singular.
fn pose_graph(fix_gauge: bool) -> Problem<f64> {
    let mut rng = Rng::new(29);
    let truth: Vec<_> = (0..8).map(|_| rng.rotation()).collect();
    let mut problem = Problem::new();
    let ids: Vec<_> = truth
        .iter()
        .map(|&r| problem.add_variable(r * So3::exp(rng.rotation_vector(0.8))))
        .collect();
    if fix_gauge {
        problem.fix(ids[0]);
    }
    for (i, j) in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0), (0, 4), (2, 6)] {
        let measured = truth[i].inverse() * truth[j];
        problem.add_factor(Between { from: ids[i], to: ids[j], measured });
    }
    problem
}

fn solve_with<L: LinearSolver<f64>>(solver: L, fix_gauge: bool, lambda: f64) -> LmSummary<f64> {
    let options = LmOptions { initial_lambda: lambda, ..LmOptions::default() };
    LevenbergMarquardt::with_solver(options, solver).solve(&mut pose_graph(fix_gauge))
}

fn summaries(fix_gauge: bool, lambda: f64) -> Vec<LmSummary<f64>> {
    let dense = solve_with(DenseLdlt::new(), fix_gauge, lambda);
    let sparse = solve_with(SparseLdlt::new(), fix_gauge, lambda);
    #[cfg(feature = "faer")]
    return vec![dense, sparse, solve_with(liebe_solve::FaerCholesky::new(), fix_gauge, lambda)];
    #[cfg(not(feature = "faer"))]
    vec![dense, sparse]
}

fn assert_same_outcome(all: &[LmSummary<f64>]) {
    for s in all {
        assert!(s.converged(), "{all:#?}");
        assert_eq!(s.termination(), all[0].termination(), "{all:#?}");
        assert!(s.final_cost() < 1e-20, "{all:#?}");
    }
}

#[test]
fn backends_agree_on_a_well_posed_graph() {
    assert_same_outcome(&summaries(true, 1e-4));
}

#[test]
fn backends_agree_when_the_gauge_makes_h_singular() {
    assert_same_outcome(&summaries(false, 1e-4));
}

/// With `λ = 0` the first factorization sees the singular `H` itself.
#[test]
fn backends_agree_on_a_singular_h_without_initial_damping() {
    assert_same_outcome(&summaries(false, 0.0));
}

#[test]
fn backends_reject_non_finite_shifted_diagonals() {
    fn check(mut solver: impl LinearSolver<f64>) {
        let h = solver.allocate(&liebe_solve::Pattern::new([1], []));
        let mut x = [7.0];
        for d in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(
                solver.solve(&h, &[d], &[1.0], &mut x),
                Err(liebe_solve::NotPositiveDefinite)
            );
            assert_eq!(x, [7.0]);
        }
        assert_eq!(solver.factorizations().numeric, 3);
    }
    check(DenseLdlt::new());
    check(SparseLdlt::new());
    #[cfg(feature = "faer")]
    check(liebe_solve::FaerCholesky::new());
}

#[test]
fn default_pattern_is_the_empty_graph() {
    use liebe_solve::Pattern;

    let pattern = Pattern::default();
    assert_eq!(pattern.dim(), 0);
    assert_eq!(pattern.start(0), 0);
    assert_eq!(pattern, Pattern::new([], []));
}
