//! Certifiable rotation averaging: chordal initialization, Shonan and certificates.

mod common;

use common::{Between, Rng, angle_between};
use liebe::{LieGroup, So3, Vec3};
use liebe_solve::global::{
    Level, RotationGraph, Shonan, ShonanOptions, smallest_eigenpair, symmetric_eigen,
};
use liebe_solve::{LevenbergMarquardt, Problem};

/// Ground truth and a graph of noisy relative measurements: a cycle plus `chords` random
/// edges, each measurement perturbed by `noise` radians (σ per axis).
fn problem(n: usize, chords: usize, noise: f64, seed: u64) -> (Vec<So3<f64>>, RotationGraph) {
    let mut rng = Rng::new(seed);
    let truth: Vec<So3<f64>> = (0..n).map(|_| rng.rotation()).collect();
    let mut graph = RotationGraph::new(n);
    let measure = |graph: &mut RotationGraph, rng: &mut Rng, i: usize, j: usize| {
        let measured = truth[i].inverse() * truth[j] * So3::exp(rng.gaussian(noise));
        graph.add(i, j, measured, 1.0);
    };
    for i in 0..n {
        measure(&mut graph, &mut rng, i, (i + 1) % n);
    }
    for _ in 0..chords {
        let i = (rng.uniform() * n as f64) as usize;
        let j = (i + 1 + (rng.uniform() * (n - 1) as f64) as usize) % n;
        measure(&mut graph, &mut rng, i, j);
    }
    (truth, graph)
}

/// Largest rotation error after removing the gauge `R₀`.
fn max_error(truth: &[So3<f64>], estimate: &[So3<f64>]) -> f64 {
    let gauge = truth[0] * estimate[0].inverse();
    liebe::linalg::max_abs(truth.iter().zip(estimate).map(|(t, e)| angle_between(*t, gauge * *e)))
}

fn identity(n: usize) -> Vec<So3<f64>> {
    vec![So3::IDENTITY; n]
}

#[test]
fn exact_measurements_are_recovered_and_certified() {
    let (truth, graph) = problem(30, 40, 0.0, 1);
    let solution = Shonan::default().solve(&graph);
    assert!(solution.certified(), "{:?}", solution.levels());
    assert!(solution.cost() < 1e-16, "cost {}", solution.cost());
    assert!(max_error(&truth, solution.rotations()) < 1e-9);
}

#[test]
fn weighted_hub_recovers_known_rotations_from_a_perturbed_start() {
    let (n, hub) = (65, 32);
    let mut rng = Rng::new(17);
    let truth: Vec<_> = (0..n).map(|_| rng.rotation()).collect();
    let mut graph = RotationGraph::new(n);
    for i in 0..n {
        if i != hub {
            let weight = if i % 2 == 0 { 8.0 } else { 1.0 };
            graph.add(i, hub, truth[i].inverse() * truth[hub], weight);
        }
    }
    let initial: Vec<_> = truth.iter().map(|&r| r * So3::exp(rng.gaussian(0.1))).collect();
    let options = ShonanOptions { gradient_tolerance: 1e-13, ..ShonanOptions::default() };
    let solution = Shonan::new(options).solve_from(&graph, &initial);
    assert!(solution.certified());
    assert!(solution.levels()[0].inner_iterations() > 0);
    // Each leaf gradient has norm 2√2 κ |sin θ|. Anchoring at leaf 0
    // combines at most two such errors, with κ ≥ 1.
    let target = options.gradient_tolerance * 8.0 * (n as f64).sqrt();
    assert!(max_error(&truth, solution.rotations()) < target);
}

#[test]
fn weak_edges_do_not_amplify_gauge_roundoff_into_a_stalled_step() {
    let measurement = So3::exp(Vec3::new(1.0, 1.5, 0.5));
    let mut initial = [So3::IDENTITY; 4];
    initial[1] = So3::exp(Vec3::new(0.4, 0.5, 0.3));
    let options = ShonanOptions { max_rank: 3, ..ShonanOptions::default() };
    for (connected, weight) in [(true, 1e-22), (false, 1e-13), (true, 1e-300)] {
        let mut graph = RotationGraph::new(4);
        graph.add(0, 1, measurement, 1.0);
        graph.add(2, 3, So3::IDENTITY, weight);
        if connected {
            graph.add(1, 2, So3::IDENTITY, weight);
        }
        let solution = Shonan::new(options).solve_from(&graph, &initial);
        let level = solution.levels()[0];
        // With n = 4 and κ_max = 1 the gradient target is 2 times the tolerance.
        let target = 2.0 * options.gradient_tolerance;
        assert!(level.gradient_norm() <= target, "connected={connected}, κ={weight:e}: {level:?}");
        assert!(solution.certified());
        let local = graph.refine(&initial);
        assert!(angle_between(local[0] * measurement, local[1]) <= target);
    }
}

#[test]
fn uniform_weight_scaling_preserves_trust_region_convergence() {
    for precondition in [false, true] {
        let options = ShonanOptions { max_rank: 3, precondition, ..ShonanOptions::default() };
        for theta in [2.99, 1.5] {
            let mut initial = [So3::IDENTITY; 3];
            initial[1] = So3::exp(Vec3::unit(2) * theta);
            let solve = |weight| {
                let mut graph = RotationGraph::new(3);
                graph.add(0, 1, So3::IDENTITY, weight);
                graph.add(1, 2, So3::IDENTITY, weight);
                let solution = Shonan::new(options).solve_from(&graph, &initial);
                let level = solution.levels()[0];
                let target = options.gradient_tolerance * 3.0_f64.sqrt();
                assert!(
                    level.gradient_norm() / weight <= target,
                    "κ={weight:e}, θ={theta}, precondition={precondition}, {level:?}"
                );
                assert!(solution.certified());
                assert_eq!(
                    solution.certificate().tolerance(),
                    options.certificate_tolerance * weight
                );
                // The identity measurements give an independent zero-cost solution.
                assert!(solution.rotations().iter().all(|r| r.angle() <= target));
                level
            };
            let unit = solve(1.0);
            for weight in [1e-14, 1e-10, 1e14] {
                assert_eq!(solve(weight).rank(), unit.rank());
            }
            // Binary rescaling is exact, including the entire iteration history.
            for weight in [2.0_f64.powi(-500), 2.0_f64.powi(500)] {
                let scaled = solve(weight);
                assert_eq!(scaled.iterations(), unit.iterations());
                assert_eq!(scaled.inner_iterations(), unit.inner_iterations());
                assert_eq!(scaled.cost() / weight, unit.cost());
                assert_eq!(scaled.gradient_norm() / weight, unit.gradient_norm());
            }
        }
    }
}

#[test]
fn chordal_initialization_is_independent_of_the_precision_unit() {
    let half_turn = So3::from_quaternion([0.0, 1.0, 0.0, 0.0]);
    for scale in [-600, 600] {
        let mut graph = RotationGraph::new(2);
        graph.add(0, 1, half_turn, 2.0_f64.powi(scale));
        assert_eq!(graph.chordal(), [So3::IDENTITY, half_turn]);
    }
}

#[test]
fn weighting_before_squaring_preserves_a_small_rotation_residual() {
    let mut graph = RotationGraph::new(2);
    graph.add(0, 1, So3::IDENTITY, 1e308);
    let delta = So3::from_quaternion([1.0, 0.5e-162, 0.0, 0.0]);
    let cost = graph.cost(&[So3::IDENTITY, delta]);
    // Two off-diagonal entries of magnitude 1e−162 dominate.
    assert!((cost / 2e-16 - 1.0).abs() < 8.0 * f64::EPSILON, "cost {cost}");
}

#[test]
fn tiny_rotation_costs_accumulate_after_a_half_turn() {
    let mut graph = RotationGraph::new(2);
    let half_turn = So3::from_quaternion([0.0, 1.0, 0.0, 0.0]);
    graph.add(0, 1, half_turn, 1.0);
    // Each new edge adds exactly half an ulp to the leading cost of eight.
    for _ in 0..64 {
        graph.add(0, 1, half_turn, 2.0_f64.powi(-53));
    }
    assert_eq!(graph.cost(&[So3::IDENTITY; 2]), 8.0 + 2.0_f64.powi(-44));
}

#[test]
fn identical_rotations_remain_exactly_anchored_after_projection() {
    let mut graph = RotationGraph::new(2);
    graph.add(0, 1, So3::IDENTITY, 1.0);
    let solution = Shonan::default().solve(&graph);
    assert_eq!(solution.rotations(), [So3::IDENTITY; 2]);
}

#[test]
fn the_final_shonan_certificate_uses_the_returned_rotations() {
    let (_, graph) = problem(7, 4, 0.1, 1);
    let mut solver = Shonan::default();
    let solution = solver.solve(&graph);
    assert_eq!(solution.levels()[0].rank(), 3);
    assert_eq!(solution.cost(), graph.cost(solution.rotations()));
    assert_eq!(solution.certificate(), solver.certify(&graph, solution.rotations()));
    assert_eq!(solution.certified(), solution.certificate().certified());
}

#[test]
fn positive_shift_can_certify_a_nearby_nonstationary_point() {
    let mut graph = RotationGraph::new(2);
    graph.add(0, 1, So3::IDENTITY, 1.0);
    let initial = [So3::IDENTITY, So3::exp(Vec3::unit(2) * 1e-3)];
    let options = ShonanOptions { iterations: 0, ..ShonanOptions::default() };
    let solution = Shonan::new(options).solve_from(&graph, &initial);
    assert!(solution.certified());
    assert!(solution.levels()[0].gradient_norm() > options.gradient_tolerance);
    // The exact minimum is zero, so the entire cost is suboptimality.
    assert!(solution.cost() > 0.0 && solution.cost() <= 6.0 * solution.certificate().tolerance());
}

#[test]
fn negligible_edges_leave_a_finite_chordal_initialization() {
    let mut graph = RotationGraph::new(3);
    graph.add(0, 1, So3::IDENTITY, 1e100);
    graph.add(1, 2, So3::IDENTITY, 1e-300);
    assert_eq!(graph.chordal(), [So3::IDENTITY; 3]);
}

#[test]
fn a_rounded_away_anchor_keeps_a_finite_chordal_start() {
    let half_turn = So3::from_quaternion([0.0, 1.0, 0.0, 0.0]);
    let mut graph = RotationGraph::new(3);
    // The rounded degree at vertex 1 is exactly one, singularizing the
    // anchored system. The second CG direction then has zero curvature.
    graph.add(0, 1, half_turn, f64::EPSILON / 2.0);
    graph.add(1, 2, So3::IDENTITY, 1.0);
    assert!(graph.cost(&graph.chordal()).is_finite());
}

#[test]
fn chordal_initialization_is_close_under_noise() {
    let (truth, graph) = problem(100, 200, 0.05, 2);
    let chordal = graph.chordal();
    assert_eq!(chordal[0], So3::IDENTITY);
    assert!(max_error(&truth, &chordal) < 0.15, "{}", max_error(&truth, &chordal));
}

#[test]
fn noisy_problems_are_solved_and_certified() {
    for seed in 3..8 {
        let (truth, graph) = problem(80, 160, 0.1, seed);
        let solution = Shonan::default().solve(&graph);
        assert!(solution.certified(), "seed {seed}: {:?}", solution.levels());
        assert!(max_error(&truth, solution.rotations()) < 0.3);
        // Global: no lower cost than a local refinement of the truth.
        assert!(solution.cost() <= graph.cost(&graph.refine(&truth)) * (1.0 + 1e-9));
    }
}

/// From the identity, a local method stops at a worse critical point; its certificate
/// fails with a clearly negative eigenvalue, and Shonan from the same start escapes it.
#[test]
fn local_minima_are_detected_and_escaped() {
    let mut found = 0;
    for seed in 10..40 {
        let (_, graph) = problem(60, 30, 0.2, seed);
        let local = graph.refine(&identity(graph.len()));
        let mut shonan = Shonan::default();
        let global = shonan.solve_from(&graph, &identity(graph.len()));
        assert!(global.certified(), "seed {seed}: {:?}", global.levels());
        if graph.cost(&local) > global.cost() * (1.0 + 1e-6) + 1e-9 {
            let certificate = shonan.certify(&graph, &local);
            assert!(!certificate.certified(), "seed {seed}: a non-global minimum was certified");
            assert!(
                certificate.min_eigenvalue() < -certificate.tolerance(),
                "seed {seed}: {certificate:?}"
            );
            found += 1;
        }
    }
    assert!(found > 0, "no seed produced a non-global local minimum");
}

/// Geodesic Levenberg–Marquardt from the identity gets trapped on some problems that
/// Shonan solves with a certificate.
#[test]
fn levenberg_marquardt_from_identity_can_fail_where_shonan_certifies() {
    let mut failures = 0;
    for seed in 10..20 {
        let (truth, graph) = problem(60, 30, 0.2, seed);
        let mut lm_problem = Problem::new();
        let ids: Vec<_> =
            (0..graph.len()).map(|_| lm_problem.add_variable(So3::IDENTITY)).collect();
        for e in graph.edges() {
            lm_problem.add_factor(Between {
                from: ids[e.from],
                to: ids[e.to],
                measured: e.rotation,
            });
        }
        let _ = LevenbergMarquardt::default().solve(&mut lm_problem);
        let lm: Vec<So3<f64>> = ids.iter().map(|&id| lm_problem[id]).collect();
        let solution = Shonan::default().solve_from(&graph, &identity(graph.len()));
        assert!(solution.certified(), "seed {seed}");
        assert!(solution.cost() <= graph.cost(&lm) * (1.0 + 1e-9), "seed {seed}");
        // Trapped: far from the truth *and* clearly worse than the certified optimum.
        if max_error(&truth, &lm) > 1.0 && graph.cost(&lm) > 1.5 * solution.cost() {
            failures += 1;
        }
    }
    assert!(failures > 0, "LM from identity never failed; the test would prove nothing");
}

#[test]
fn certificate_tolerance_is_reported_in_cost_units() {
    let (_, mut graph) = problem(20, 20, 0.05, 50);
    graph.add(0, 1, So3::IDENTITY, 4.0);
    let mut shonan =
        Shonan::new(ShonanOptions { certificate_tolerance: 1e-6, ..ShonanOptions::default() });
    let solution = shonan.solve(&graph);
    assert!((solution.certificate().tolerance() - 4e-6).abs() < 1e-18);
}

// ---- Eigen solvers ------------------------------------------------------------------------

fn random_symmetric(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let x = rng.normal();
            a[i * n + j] = x;
            a[j * n + i] = x;
        }
    }
    a
}

#[test]
fn jacobi_resolves_small_couplings_between_equal_diagonals() {
    // Squaring this coupling loses it in 1 + c², but the two roots split by 2c.
    let c = 2.0_f64.powi(-32);
    let (values, _) = symmetric_eigen(&[1.0, c, c, 1.0], 2);
    for (value, expected) in values.into_iter().zip([1.0 - c, 1.0 + c]) {
        assert!((value - expected).abs() <= 4.0 * f64::EPSILON, "{value} vs {expected}");
    }
}

#[test]
fn jacobi_stopping_rule_is_invariant_to_binary_scale() {
    for scale in [1e-300, 1e-180, 1e154, 1e160, 1e300] {
        let coupling = 0.5 * scale;
        let (values, _) = symmetric_eigen(&[scale, coupling, coupling, scale], 2);
        for (value, expected) in values.into_iter().zip([0.5, 1.5]) {
            assert!((value / scale - expected).abs() <= 4.0 * f64::EPSILON);
        }
    }
}

#[test]
fn jacobi_retains_representable_eigenvalues_across_extreme_scales() {
    let (values, _) = symmetric_eigen(&[1e300, 0.0, 0.0, 1e-100], 2);
    assert_eq!(values, [1e-100, 1e300]);
    // The two diagonals differ by more than f64::MAX, but the eigenvalues fit.
    let (values, _) = symmetric_eigen(&[1e308, 1e307, 1e307, -1e308], 2);
    let expected = 1.01_f64.sqrt();
    for (value, root) in values.into_iter().zip([-expected, expected]) {
        assert!((value / 1e308 - root).abs() < 4.0 * f64::EPSILON);
    }
}

#[test]
fn jacobi_diagonalizes_symmetric_matrices() {
    let n = 12;
    let a = random_symmetric(n, 60);
    let (values, vectors) = symmetric_eigen(&a, n);
    assert!(values.windows(2).all(|w| w[0] <= w[1]));
    for k in 0..n {
        for r in 0..n {
            let av: f64 = (0..n).map(|c| a[r * n + c] * vectors[c * n + k]).sum();
            assert!((av - values[k] * vectors[r * n + k]).abs() < 1e-12);
        }
    }
}

#[test]
fn lanczos_reports_the_value_and_residual_of_the_returned_unit_vector() {
    // A single step from e₁ gives Ae₁ = 2e₁ + 3e₂, exactly in binary.
    let apply = |x: &[f64]| vec![2.0 * x[0] + 3.0 * x[1], 3.0 * x[0] - 2.0 * x[1]];
    let pair = smallest_eigenpair(apply, &[4.0, 0.0], 1, 0, 0.0);
    let x: &[f64] = pair.vector();
    assert_eq!(x, [1.0, 0.0]);
    assert_eq!(pair.value(), 2.0);
    assert_eq!(pair.residual(), 3.0);
}

#[test]
fn lanczos_preserves_the_start_direction_across_extreme_scales() {
    // The exact unit vector has entries ±½. For diag(−2, −2, 4, 4)
    // the Rayleigh quotient is 1 and every residual entry has magnitude 3/2.
    let apply = |x: &[f64]| vec![-2.0 * x[0], -2.0 * x[1], 4.0 * x[2], 4.0 * x[3]];
    // (1.5 · 2⁻⁵³⁸)² rounds to the least subnormal, losing almost half a unit.
    for s in [f64::from_bits(1), f64::MIN_POSITIVE, 1.5 * 2.0_f64.powi(-538), f64::MAX] {
        let pair = smallest_eigenpair(apply, &[s, -s, s, -s], 1, 0, 0.0);
        assert_eq!(pair.vector(), [0.5, -0.5, 0.5, -0.5], "s = {s:e}");
        assert_eq!(pair.value(), 1.0, "s = {s:e}");
        assert_eq!(pair.residual(), 3.0, "s = {s:e}");
    }
}

#[test]
fn lanczos_propagates_undefined_start_directions() {
    for s in [0.0, f64::INFINITY, f64::NAN] {
        let pair = smallest_eigenpair(<[f64]>::to_vec, &[s, 0.0], 1, 0, 0.0);
        assert!(pair.value().is_nan());
        assert!(pair.residual().is_nan());
    }
}

#[test]
fn lanczos_matches_dense_eigenvalues() {
    for (n, seed) in [(8, 61), (40, 62), (120, 63)] {
        let a = random_symmetric(n, seed);
        let (values, _) = symmetric_eigen(&a, n);
        let apply = |x: &[f64]| (0..n).map(|r| (0..n).map(|c| a[r * n + c] * x[c]).sum()).collect();
        let start: Vec<f64> = (0..n).map(|i| ((i * 7919) % 13) as f64 - 6.0).collect();
        let pair = smallest_eigenpair(apply, &start, 40, 30, 1e-10);
        assert!(
            (pair.value() - values[0]).abs() < 1e-8 * liebe::linalg::max_abs([1.0, values[0]]),
            "n = {n}: {} vs {}",
            pair.value(),
            values[0]
        );
        assert!(pair.residual() < 1e-6);
    }
}

#[test]
fn lanczos_ritz_values_bound_the_minimum_from_above() {
    let n = 60;
    let a = random_symmetric(n, 64);
    let (values, _) = symmetric_eigen(&a, n);
    let apply = |x: &[f64]| (0..n).map(|r| (0..n).map(|c| a[r * n + c] * x[c]).sum()).collect();
    let start = vec![1.0; n];
    for basis in [2, 5, 10] {
        let pair = smallest_eigenpair(apply, &start, basis, 0, 0.0);
        assert!(pair.value() >= values[0] - 1e-12);
    }
}

// ---- Scaling (run with `cargo test --release -p liebe-solve --features faer --test global -- --ignored --nocapture`)

/// A ring with chords to the next two nodes (`long = false`, algebraic connectivity
/// ~ (2π/n)²) or, in addition, one random long chord per node (`long = true`, a small world).
fn ring_problem(n: usize, long: bool, noise: f64, seed: u64) -> RotationGraph {
    let mut rng = Rng::new(seed);
    let truth: Vec<So3<f64>> = (0..n).map(|_| rng.rotation()).collect();
    let mut graph = RotationGraph::new(n);
    for i in 0..n {
        let random = (i + 3 + (rng.uniform() * (n - 6) as f64) as usize) % n;
        let targets = [(i + 1) % n, (i + 2) % n].into_iter().chain(long.then_some(random));
        for j in targets {
            graph.add(i, j, truth[i].inverse() * truth[j] * So3::exp(rng.gaussian(noise)), 1.0);
        }
    }
    graph
}

#[test]
fn preconditioning_reduces_cg_work_at_the_same_certified_ring_minimum() {
    let graph = ring_problem(256, false, 0.05, 70);
    let initial = graph.chordal();
    let plain = Shonan::new(ShonanOptions { precondition: false, ..ShonanOptions::default() })
        .solve_from(&graph, &initial);
    let accelerated = Shonan::default().solve_from(&graph, &initial);
    assert!(plain.certified() && accelerated.certified());
    assert_eq!(plain.certificate().tolerance(), accelerated.certificate().tolerance());
    assert_eq!(plain.levels().len(), 1);
    assert_eq!(accelerated.levels().len(), 1);
    // A sum of two terms per vertex, independently rounded in each run.
    let budget = 4.0 * graph.len() as f64 * f64::EPSILON * plain.cost();
    assert!((plain.cost() - accelerated.cost()).abs() <= budget);
    let (before, after) = (plain.levels()[0], accelerated.levels()[0]);
    assert!(after.inner_iterations() < before.inner_iterations(), "{before:?} → {after:?}");
    let target = ShonanOptions::default().gradient_tolerance * (graph.len() as f64).sqrt();
    assert!(after.gradient_norm() <= target, "{after:?}");
}

#[cfg(feature = "faer")]
fn scaling_solver(options: ShonanOptions) -> Shonan<liebe_solve::FaerCholesky<f64>> {
    Shonan::with_solver(options, liebe_solve::FaerCholesky::default())
}

#[cfg(not(feature = "faer"))]
const fn scaling_solver(options: ShonanOptions) -> Shonan {
    Shonan::new(options)
}

#[test]
#[ignore = "timing"]
fn shonan_scaling() {
    for (n, long) in [(1_000, false), (1_000, true), (10_000, true)] {
        let graph = ring_problem(n, long, 0.05, 70);
        let start = std::time::Instant::now();
        let chordal = graph.chordal();
        let chordal_time = start.elapsed();
        for precondition in [false, true] {
            let options = ShonanOptions { precondition, ..ShonanOptions::default() };
            let start = std::time::Instant::now();
            let solution = scaling_solver(options).solve_from(&graph, &chordal);
            let total = start.elapsed();
            let iterations: usize = solution.levels().iter().map(Level::iterations).sum();
            let inner: usize = solution.levels().iter().map(Level::inner_iterations).sum();
            println!(
                "n = {n:>6} {}: precondition {precondition}, chordal {chordal_time:.2?}, \
                 shonan {total:.2?}, certified {}, ranks {:?}, iterations {iterations}, \
                 CG {inner}, cost {:.12e}, λ_min ≈ {:.1e}",
                if long { "small world" } else { "ring       " },
                solution.certified(),
                solution.levels().iter().map(Level::rank).collect::<Vec<_>>(),
                solution.cost(),
                solution.certificate().min_eigenvalue(),
            );
        }
    }
}

#[test]
fn a_nan_operator_propagates_to_both_ritz_value_and_residual() {
    let pair = smallest_eigenpair(|_| vec![f64::NAN, 1.0], &[1.0, 0.0], 2, 0, f64::EPSILON);
    assert!(pair.value().is_nan());
    assert!(pair.residual().is_nan());
}
