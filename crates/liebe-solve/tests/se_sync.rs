//! Translation elimination, staircase escapes and independent SE(3) fits.

mod common;

use common::Rng;
use liebe::numeric::central_difference;
use liebe::{LieGroup, Mat3, Matrix, Se3, So3, Vec3, Vector};
use liebe_solve::global::{PoseGraph, SeSync, SeSyncError, ShonanOptions};
use liebe_solve::{Factor, Jacobians, Keys, LevenbergMarquardt, Problem, Values, VarId};

/// The same squared cost in the source frame, with six variables per node.
struct Relative {
    from: VarId<Se3<f64>>,
    to: VarId<Se3<f64>>,
    measured: Se3<f64>,
    rotation_weight: f64,
    translation_weight: f64,
}

impl Relative {
    fn difference(&self, a: Se3<f64>, b: Se3<f64>) -> Vector<f64, 12> {
        let residual = (a.inverse() * b).to_matrix() - self.measured.to_matrix();
        Vector::from_fn(|k| {
            let weight = if k % 4 == 3 { self.translation_weight } else { self.rotation_weight };
            weight.sqrt() * residual[k / 4][k % 4]
        })
    }
}

impl Factor<f64, 12> for Relative {
    fn keys(&self) -> impl Keys {
        (self.from, self.to)
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 12> {
        self.difference(x[self.from], x[self.to])
    }

    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 12>) {
        let (a, b) = (x[self.from], x[self.to]);
        let h = f64::EPSILON.cbrt();
        j.set(self.from, central_difference(|d| self.difference(a * Se3::exp(d), b), h));
        j.set(self.to, central_difference(|d| self.difference(a, b * Se3::exp(d)), h));
    }
}

/// Directed cycles with chords and heterogeneous rotation and translation weights.
fn problem(seed: u64, noise: f64) -> (Vec<Se3<f64>>, PoseGraph, Problem<f64>) {
    let mut rng = Rng::new(seed);
    let n = 12;
    let truth: Vec<_> = (0..n).map(|_| Se3::new(rng.rotation(), rng.gaussian(0.5))).collect();
    let mut graph = PoseGraph::new(n);
    let mut lm = Problem::new();
    let ids: Vec<_> = truth.iter().map(|&pose| lm.add_variable(pose)).collect();
    lm.fix(ids[0]);
    for i in 0..n {
        for j in [(i + 1) % n, (i + 4) % n, (i + n - 2) % n] {
            let measured = truth[i].inverse() * truth[j] * Se3::exp(rng.gaussian(noise));
            let rotation_weight = 0.5 + rng.uniform();
            let translation_weight = 0.2 + 2.0 * rng.uniform();
            graph.add(i, j, measured, rotation_weight, translation_weight);
            lm.add_factor(Relative {
                from: ids[i],
                to: ids[j],
                measured,
                rotation_weight,
                translation_weight,
            });
        }
    }
    (truth, graph, lm)
}

#[test]
fn exact_relative_poses_recover_the_anchored_trajectory() {
    let (truth, graph, _) = problem(19, 0.0);
    let result = SeSync::default().solve(&graph).unwrap();
    assert!(result.certified(), "{:?}", result.levels());
    assert_eq!(result.poses()[0], Se3::IDENTITY);
    // The chordal initialization solves its linear system to 1e-12 relative residual.
    assert!(result.cost() < 1e-19, "{}", result.cost());
    for (&pose, &estimate) in truth.iter().zip(result.poses()) {
        let error = (truth[0].inverse() * pose).inverse() * estimate;
        assert!(error.rotation().angle() < 1e-10);
        assert!(error.translation().norm() < 1e-10);
    }
}

#[test]
fn noisy_optimum_matches_an_independent_full_pose_lm_fit() {
    for seed in 1..=4 {
        let (truth, graph, mut lm) = problem(seed, 0.03);
        let report = LevenbergMarquardt::default().solve(&mut lm);
        assert!(report.converged(), "{report:?}");
        let mut solver = SeSync::default();
        let result = solver.solve(&graph).unwrap();
        let check = solver.certify(&graph, result.poses()).unwrap();
        assert!(result.certified() && check.certified(), "{:?}", result.levels());
        assert!(check.lower_bound() > 0.0);
        assert!(check.lower_bound() <= 2.0 * report.final_cost());
        assert!(result.cost() < graph.cost(&truth));
        // LM reports half the squared norm. Account for its 1e-12 relative stopping rule.
        assert!((result.cost() - 2.0 * report.final_cost()).abs() < 1e-12);
        assert!(check.gap() <= check.tolerance() + f64::EPSILON * check.cost());
    }
}

#[test]
fn translation_loop_closure_changes_the_optimal_rotations() {
    let mut graph = PoseGraph::new(3);
    for (i, measured) in
        [Vec3::unit(0), Vec3::unit(1), Vec3::new(-1.4, -1.0, 0.0)].into_iter().enumerate()
    {
        graph.add(i, (i + 1) % 3, Se3::from_translation(measured), 1.0, 3.0);
    }
    let result = SeSync::default().solve(&graph).unwrap();
    assert!(result.certified());
    // Every rotation measurement is exact at I. There the optimal positions split
    // the closure error equally among the three equal-precision edges.
    assert_eq!(graph.rotation_graph().cost(&[So3::IDENTITY; 3]), 0.0);
    let fixed_rotation_cost = 3.0 * 3.0 * (0.4_f64 / 3.0).powi(2);
    assert!(result.cost() < 0.9 * fixed_rotation_cost);
    assert!(result.poses().iter().any(|p| p.rotation().angle() > 0.01));
}

#[test]
fn staircase_escapes_a_half_turn_critical_point() {
    let mut graph = PoseGraph::new(2);
    let half_turn = So3::from_quaternion([0.0, 1.0, 0.0, 0.0]);
    let measured = Se3::new(half_turn, Vec3::new(1.0, 2.0, -1.0));
    graph.add(0, 1, measured, 1.0, 1.0);
    let initial = [So3::IDENTITY; 2];
    let result = SeSync::default().solve_from(&graph, &initial).unwrap();
    assert!(!result.levels()[0].certificate().certified());
    assert!(result.levels()[0].certificate().min_eigenvalue() < -1.0);
    assert!(result.levels().len() > 1);
    assert!(result.certified(), "{:?}", result.levels());
    assert!(result.cost() < 1e-18);
}

#[test]
fn a_certified_relaxation_does_not_certify_rounded_reflections() {
    // The three measured half-turns sum to −I. The cost is 18 + 2 tr(R).
    // A reflection reaches 12 at −I, whereas rotations can only reach 16.
    let mut graph = PoseGraph::new(2);
    for axis in 0..3 {
        let [x, y, z] = Vec3::unit(axis).0;
        let rotation = So3::from_quaternion([0.0, x, y, z]);
        graph.add(0, 1, Se3::new(rotation, Vec3::unit(0)), 1.0, 1.0);
    }
    let mut solver = SeSync::default();
    let result = solver.solve_from(&graph, &[So3::IDENTITY; 2]).unwrap();
    assert!(result.levels().last().unwrap().certificate().certified(), "{:?}", result.levels());
    assert!(!result.certified());
    assert!(!solver.certify(&graph, result.poses()).unwrap().certified());
    let lower = result.certificate().lower_bound();
    assert!((lower - (12.0 - 6e-6)).abs() < 1e-12, "bound {lower}");
    assert!((result.cost() - 16.0).abs() < 1e-12);

    // Verify the lifted witness independently. All offsets coincide, so after
    // eliminating translations Q has blocks [3I, I; I, 3I].
    let (lambda, shift) = result.certificate().witness().unwrap();
    let mut slack = Matrix::<f64, 6, 6>::identity() * (3.0 + shift);
    let mut trace = 0.0;
    for (i, block) in lambda.iter().enumerate() {
        slack.set_block(3 * i, 3 * (1 - i), &Mat3::identity());
        for row in 0..3 {
            trace += block[row][row];
            for col in 0..3 {
                slack[3 * i + row][3 * i + col] -= block[row][col];
            }
        }
    }
    let (eigenvalues, _) = liebe_solve::global::symmetric_eigen(slack.as_flattened(), 6);
    assert!(eigenvalues[0] > 0.0);
    assert!((trace - 6.0 * shift - lower).abs() < 32.0 * f64::EPSILON * lower);
}

#[test]
fn externally_supplied_positions_must_also_satisfy_the_dual_gap() {
    let mut graph = PoseGraph::new(2);
    let step = Se3::from_translation(Vec3::unit(1));
    graph.add(1, 0, step, 4.0, 2.0);
    let mut solver = SeSync::default();
    let gauge = Se3::new(So3::exp(Vec3::unit(0)), Vec3::new(-3.0, 4.0, 1.0));
    let good = solver.certify(&graph, &[gauge * step, gauge]).unwrap();
    assert!(good.certified());
    assert_eq!(good.tolerance(), 6.0 * 4e-6);
    let bad = solver.certify(&graph, &[Se3::IDENTITY; 2]).unwrap();
    assert!(!bad.certified());
    assert_eq!(bad.gap(), 2.0);
}

#[test]
fn disconnected_and_empty_graphs_have_no_single_gauge() {
    let mut graph = PoseGraph::new(4);
    graph.add(0, 1, Se3::IDENTITY, 1.0, 1.0);
    graph.add(3, 2, Se3::IDENTITY, 1.0, 1.0);
    let mut solver = SeSync::default();
    assert_eq!(solver.solve(&PoseGraph::new(0)), Err(SeSyncError::Empty));
    assert_eq!(solver.solve(&graph), Err(SeSyncError::Disconnected));
    assert_eq!(solver.solve_from(&graph, &[So3::IDENTITY; 4]), Err(SeSyncError::Disconnected));
    assert_eq!(solver.certify(&graph, &[Se3::IDENTITY; 4]), Err(SeSyncError::Disconnected));
}

#[test]
fn a_single_node_is_the_reference_pose() {
    let result = SeSync::default().solve(&PoseGraph::new(1)).unwrap();
    assert_eq!(result.poses(), &[Se3::IDENTITY]);
    assert_eq!(result.cost(), 0.0);
    assert!(result.certified());
}

#[test]
fn invalid_inputs_cannot_issue_certificates() {
    let graph = PoseGraph::new(1);
    assert_eq!(SeSync::default().certify(&graph, &[]), Err(SeSyncError::WrongLength));
    let pose = Se3::from_translation(Vec3::new(f64::NAN, 0.0, 0.0));
    assert_eq!(SeSync::default().certify(&graph, &[pose]), Err(SeSyncError::NonFinite));
    let mut solver = SeSync::new(ShonanOptions {
        certificate_tolerance: f64::INFINITY,
        ..ShonanOptions::default()
    });
    assert_eq!(solver.solve(&graph), Err(SeSyncError::InvalidOptions));
}

#[cfg(feature = "faer")]
#[test]
fn faer_and_sparse_ldlt_certify_the_same_noisy_fit() {
    use liebe_solve::FaerCholesky;
    let (_, graph, _) = problem(42, 0.03);
    let sparse = SeSync::default().solve(&graph).unwrap();
    let mut solver =
        SeSync::with_solvers(ShonanOptions::default(), FaerCholesky::new(), FaerCholesky::new());
    let faer = solver.solve(&graph).unwrap();
    assert!(sparse.certified() && faer.certified());
    assert!((sparse.cost() - faer.cost()).abs() < 1e-12);
    assert!(solver.solve(&PoseGraph::new(1)).unwrap().certified());
}

#[test]
fn a_positive_ritz_estimate_alone_cannot_certify_a_saddle() {
    let mut graph = PoseGraph::new(16);
    for i in 1..graph.len() {
        let rotation =
            if i == 8 { So3::from_quaternion([0.0, 1.0, 0.0, 0.0]) } else { So3::IDENTITY };
        graph.add(i - 1, i, Se3::from_rotation(rotation), 1.0, 1.0);
    }
    let mut solver = SeSync::new(ShonanOptions { lanczos_basis: 1, ..ShonanOptions::default() });
    let result = solver.solve_from(&graph, &[So3::IDENTITY; 16]).unwrap();
    assert!(result.levels()[0].certificate().min_eigenvalue() > 0.0);
    assert!(!result.levels()[0].certificate().certified());
    assert!(!result.certified());
}

#[test]
fn numerically_singular_anchored_laplacians_are_reported() {
    // Losing the anchor weight in the sum τ₀₁ + τ₁₂ makes H singular in f64.
    let mut graph = PoseGraph::new(3);
    graph.add(0, 1, Se3::IDENTITY, 1.0, f64::EPSILON / 4.0);
    graph.add(1, 2, Se3::IDENTITY, 1.0, 1.0);
    assert_eq!(SeSync::default().solve(&graph), Err(SeSyncError::Singular));
}

#[test]
fn rescaling_every_precision_preserves_a_negative_curvature_escape() {
    // The initial rotations solve every edge except a single half turn.
    // Tiny units must not make Lanczos stop after a single positive quotient.
    for weight in [2.0_f64.powi(-100), 1.0, 2.0_f64.powi(100)] {
        let mut graph = PoseGraph::new(8);
        for i in 1..graph.len() {
            let rotation =
                if i == 4 { So3::from_quaternion([0.0, 1.0, 0.0, 0.0]) } else { So3::IDENTITY };
            graph.add(i - 1, i, Se3::new(rotation, Vec3::unit(1)), weight, weight);
        }
        let initial = [So3::IDENTITY; 8];
        let result = SeSync::default().solve_from(&graph, &initial).unwrap();
        assert!(result.certified(), "weight {weight}: {:?}", result.levels());
        assert!(result.levels()[0].certificate().min_eigenvalue() < -weight);
        assert!(result.cost() / weight < 1e-17);
    }
}

#[test]
fn weighting_precedes_squaring_even_at_extreme_translation_scales() {
    for (kappa, tau, delta, cost) in [(1e-20, 1e308, 1e-162, 1e-16), (1.0, 1e-300, 1e160, 1e20)] {
        let mut graph = PoseGraph::new(2);
        graph.add(0, 1, Se3::IDENTITY, kappa, tau);
        let poses = [Se3::IDENTITY, Se3::from_translation(Vec3::unit(0) * delta)];
        let check = SeSync::default().certify(&graph, &poses).unwrap();
        assert!(!check.certified(), "{check:?}");
        // The decimal inputs and two multiplications each round once.
        assert!((check.cost() / cost - 1.0).abs() < 8.0 * f64::EPSILON);
        assert_eq!(check.cost(), graph.cost(&poses));
    }
}

#[test]
fn repeating_one_large_offset_cannot_create_a_positive_dual_bound() {
    let mut graph = PoseGraph::new(2);
    let pose = |x| Se3::from_translation(Vec3::unit(0) * x);
    for _ in 0..100 {
        graph.add(0, 1, pose(10_000.1), 1.0, 1.0);
    }
    let mut solver = SeSync::default();
    let check = solver.certify(&graph, &[Se3::IDENTITY, pose(10_000.100_4)]).unwrap();
    assert!(check.cost() > check.tolerance());
    assert!(!check.certified(), "{check:?}");
    assert_eq!(check.lower_bound(), 0.0);
    let result = solver.solve(&graph).unwrap();
    assert_eq!(result.certificate().lower_bound(), 0.0);
    assert!(result.certified());
    assert_eq!(result.cost(), 0.0);
}

#[test]
fn dual_gap_fits_the_budget_even_when_the_objective_is_large() {
    for offset in [1.0, 2.0, 11.0, 67.0, 1e3, 1e4, 1e5] {
        let mut graph = PoseGraph::new(2);
        let pose = |x| Se3::from_translation(Vec3::unit(0) * x);
        graph.add(0, 1, Se3::IDENTITY, 1.0, 1.0);
        graph.add(0, 1, pose(offset), 1.0, 1.0);
        let check =
            SeSync::default().certify(&graph, &[Se3::IDENTITY, pose(0.5 * offset)]).unwrap();
        assert!(check.certified(), "{offset}: {check:?}");
        assert!(check.gap() <= check.tolerance(), "{offset}: {check:?}");
        assert!(check.lower_bound() <= 0.5 * offset * offset);
    }
}

#[test]
fn a_large_common_translation_cannot_certify_an_inconsistent_edge() {
    let mut graph = PoseGraph::new(2);
    let x = Vec3::unit(0);
    graph.add(0, 1, Se3::from_translation(x), 1.0, 1.0);
    // At this origin the unit offset rounds away if added before subtraction.
    for origin in [0.0, 1e17] {
        let poses = [Se3::from_translation(x * origin); 2];
        let check = SeSync::default().certify(&graph, &poses).unwrap();
        assert!(!check.certified());
        assert_eq!(check.cost(), 1.0);
        assert_eq!(graph.cost(&poses), 1.0);
    }
}

#[test]
fn a_large_observation_cannot_hide_the_error_at_either_endpoint() {
    let pose = |x| Se3::from_translation(Vec3::unit(0) * x);
    let mut graph = PoseGraph::new(2);
    graph.add(0, 1, pose(1e17), 1.0, 1.0);
    for poses in [[pose(1.0), pose(1e17)], [pose(-1e17), pose(1.0)]] {
        assert_eq!(graph.cost(&poses), 1.0);
        let check = SeSync::default().certify(&graph, &poses).unwrap();
        assert!(!check.certified());
    }
}

#[test]
fn a_large_irreducible_cost_cannot_hide_a_position_error() {
    let mut graph = PoseGraph::new(2);
    for offset in [-1e7, 1e7] {
        graph.add(0, 1, Se3::from_translation(Vec3::unit(0) * offset), 1.0, 1.0);
    }
    // The optimal x cost of 2e14 rounds away the y error of 2e−4.
    let candidate = Se3::from_translation(Vec3::unit(1) * 0.01);
    let check = SeSync::default().certify(&graph, &[Se3::IDENTITY, candidate]).unwrap();
    assert!(2e-4 > check.tolerance());
    assert!(!check.certified(), "{check:?}");
}

#[test]
fn finite_weighted_error_survives_an_overflowing_endpoint_difference() {
    let pose = |x| Se3::from_translation(Vec3::unit(0) * x);
    let mut graph = PoseGraph::new(2);
    graph.add(0, 1, pose(1e308), 1.0, 1e-308);
    let cost = graph.cost(&[pose(-1e308), pose(1e308)]);
    assert!((cost / 1e308 - 1.0).abs() < 4.0 * f64::EPSILON, "{cost}");
}

#[test]
fn a_cyclic_axis_permutation_preserves_small_position_errors() {
    // This exact unit quaternion maps (x, y, z) to (z, x, y).
    let rotation = So3::from_quaternion([0.5; 4]);
    let step = Vec3::new(1e17, 1.0, 0.0);
    let mut graph = PoseGraph::new(2);
    graph.add(0, 1, Se3::from_translation(step), 1.0, 1.0);
    let poses = [Se3::from_rotation(rotation), Se3::new(rotation, Vec3::unit(1) * 1e17)];
    assert_eq!(graph.cost(&poses), 1.0);
    assert!(!SeSync::default().certify(&graph, &poses).unwrap().certified());
}

#[test]
fn a_rounded_rotation_matrix_cannot_hide_a_long_baseline_error() {
    // Equal scalar and z coefficients represent an exact quarter turn.
    // Multiplying the rounded matrix by 2⁶⁰ instead moves x by 256 units.
    let quarter_turn = So3::from_quaternion([1.0, 0.0, 0.0, 1.0]);
    let baseline = 2.0_f64.powi(60);
    let offset = Vec3::unit(0) * baseline;
    let mut graph = PoseGraph::new(2);
    let measurement = Se3::new(quarter_turn.inverse(), offset);
    graph.add(0, 1, measurement, 1.0, 1.0);
    let rounded = quarter_turn.to_matrix() * measurement.translation();
    assert!(rounded[0].abs() > 1.0);
    let poses = [Se3::from_rotation(quarter_turn), Se3::from_translation(rounded)];
    let check = SeSync::default().certify(&graph, &poses).unwrap();
    assert!(!check.certified(), "{check:?}");
}

#[test]
fn a_finite_weighted_mean_can_span_opposite_extreme_offsets() {
    let mut graph = PoseGraph::new(2);
    for x in [-1e308, 1e308] {
        graph.add(0, 1, Se3::from_translation(Vec3::unit(0) * x), 1.0, 1e-309);
    }
    let check = SeSync::default().certify(&graph, &[Se3::IDENTITY; 2]).unwrap();
    // Subnormal precision and two weighted products per edge.
    assert!((check.cost() / 2e307 - 1.0).abs() < 16.0 * f64::EPSILON);
    assert!(!check.certified());
}

#[test]
fn many_half_ulp_position_errors_cannot_vanish_after_a_dominant_loop() {
    let n = 128;
    let mut graph = PoseGraph::new(n);
    let x = Vec3::unit(0) * 2.0_f64.powi(18);
    for offset in [x, -x] {
        graph.add(0, 1, Se3::from_translation(offset), 1.0, 1.0);
    }
    // Each subsequent edge contributes 2⁻¹⁶, half an ulp of the first pair's
    // irreducible cost 2³⁷. Together they exceed the graph's full gap budget.
    let mut poses = vec![Se3::IDENTITY; n];
    for i in 2..n {
        graph.add(i - 1, i, Se3::IDENTITY, 1.0, 1.0);
        if i % 2 == 0 {
            poses[i] = Se3::from_translation(Vec3::unit(1) * (1.0 / 256.0));
        }
    }
    let check = SeSync::default().certify(&graph, &poses).unwrap();
    let excess = (n - 2) as f64 * 2.0_f64.powi(-16);
    assert!(excess > check.tolerance());
    assert!(!check.certified(), "cost {}, gap {}", check.cost(), check.gap());
    assert_eq!(check.cost(), 2.0_f64.powi(37) + excess);
}
