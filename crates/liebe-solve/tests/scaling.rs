//! Wall-clock scaling of the linear backends on SE(3) grid pose graphs.
//!
//! Ignored by default; run in release:
//!
//! ```text
//! cargo test --release -p liebe-solve --features faer --test scaling -- --ignored --nocapture
//! ```

mod common;

use std::time::Instant;

use common::se3::grid_pose_graph;
#[cfg(feature = "faer")]
use liebe_solve::FaerCholesky;
use liebe_solve::{DenseLdlt, LevenbergMarquardt, LinearSolver, LmOptions, SparseLdlt};

/// Milliseconds per LM iteration with `solver`, over `iterations` iterations.
fn time_per_iteration<L: LinearSolver<f64>>(
    rows: usize,
    cols: usize,
    iterations: usize,
    solver: L,
) -> f64 {
    let mut problem = grid_pose_graph(rows, cols, 43).problem;
    let options = LmOptions {
        max_iterations: iterations,
        gradient_tolerance: 0.0,
        step_tolerance: 0.0,
        cost_tolerance: 0.0,
        ..LmOptions::default()
    };
    let start = Instant::now();
    let summary = LevenbergMarquardt::with_solver(options, solver).solve(&mut problem);
    1e3 * start.elapsed().as_secs_f64() / summary.iterations as f64
}

#[test]
#[ignore = "benchmark; run in release with --ignored --nocapture"]
fn pose_graph_scaling() {
    println!("| poses | dim | dense LDLᵀ | SparseLdlt | FaerCholesky |");
    println!("| ---: | ---: | ---: | ---: | ---: |");
    for (rows, cols) in [(10, 10), (25, 40), (50, 100)] {
        let poses = rows * cols;
        let dense = (poses <= 1000).then(|| {
            time_per_iteration(rows, cols, if poses <= 100 { 10 } else { 2 }, DenseLdlt::new())
        });
        let sparse = time_per_iteration(rows, cols, 10, SparseLdlt::new());
        #[cfg(feature = "faer")]
        let faer = Some(time_per_iteration(rows, cols, 10, FaerCholesky::new()));
        #[cfg(not(feature = "faer"))]
        let faer: Option<f64> = None;

        let cell = |t: Option<f64>| t.map_or("—".to_owned(), |ms| format!("{ms:.1} ms"));
        println!(
            "| {poses} | {} | {} | {} | {} |",
            6 * poses,
            cell(dense),
            cell(Some(sparse)),
            cell(faer)
        );
    }
}
