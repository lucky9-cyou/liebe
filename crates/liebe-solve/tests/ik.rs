//! Optimization-based IK: random starts against the DLS solver, limits, redundancy, trees.

#[path = "../../robots.rs"]
pub mod robots;

use liebe::kinematics::{Chain, IkOptions, JointId, Screw, Tree};
use liebe::{LieGroup, Scalar, Se3, So3, Vec3, Vector};
use liebe_solve::ik::{AnalyticSeeds, Goal, IkProblem};
use liebe_solve::{LevenbergMarquardt, LmOptions, LmTermination, Loss, SparseLdlt};
use robots::{arm7, ur5};

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn translation(x: f64, y: f64, z: f64) -> Se3<f64> {
    Se3::new(So3::IDENTITY, v3(x, y, z))
}

/// A deterministic stream of uniform samples, so the success rates below are reproducible.
struct Samples(u64);

impl Samples {
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn joints<const N: usize>(
        &mut self,
        lower: &Vector<f64, N>,
        upper: &Vector<f64, N>,
    ) -> Vector<f64, N> {
        Vector::from_fn(|i| self.uniform(lower[i], upper[i]))
    }
}

const REACHED: f64 = 1e-6;
const STARTS: usize = 16;

fn options() -> LmOptions<f64> {
    LmOptions { max_iterations: 200, ..LmOptions::default() }
}

/// How often each solver reaches random targets from random starts inside the limits.
#[derive(Debug, Default)]
struct Tally {
    trials: usize,
    single: usize,
    single_iterations: usize,
    multistart: usize,
    dls: usize,
    dls_iterations: usize,
    worst_residual: f64,
}

fn compare<const N: usize>(chain: &Chain<f64, N>, trials: usize, seed: u64) -> Tally {
    let (lower, upper) = chain.limits();
    let inside = |q: &[f64]| (0..N).all(|i| lower[i] <= q[i] && q[i] <= upper[i]);
    let reached = |(t, r): (f64, f64)| Vector([t, r]).max_abs() < REACHED;
    let mut samples = Samples(seed);
    let mut tally = Tally { trials, ..Tally::default() };
    for _ in 0..trials {
        let target = chain.forward(&samples.joints(&lower, &upper));
        let starts: Vec<_> = (0..STARTS).map(|_| samples.joints(&lower, &upper).0).collect();
        let problem = IkProblem::from(chain).pose(chain.end_effector(), target, 1.0);

        let single = problem.solve(&starts[0], &options());
        assert!(inside(single.q()), "optimization IK left the joint limits");
        if reached(single.worst_residual()) {
            tally.single += 1;
            tally.single_iterations += single.summary().iterations;
        }

        let best = problem.solve_multistart(&starts, &options());
        assert!(inside(best.q()), "optimization IK left the joint limits");
        if reached(best.worst_residual()) {
            tally.multistart += 1;
            let (t, r) = best.worst_residual();
            tally.worst_residual = Vector([tally.worst_residual, t, r]).max_abs();
        }

        let mut q = Vector(starts[0]);
        let report = chain.solve_ik(&target, &mut q, &IkOptions::default());
        if reached((report.translation_error(), report.rotation_error())) {
            tally.dls += 1;
            tally.dls_iterations += report.iterations();
        }
    }
    let mean = |sum: usize, n: usize| sum as f64 / n.max(1) as f64;
    eprintln!(
        "{N}-DoF over {trials} targets: optim {} (mean {:.1} it), {STARTS}-start optim {} \
         (worst residual {:.1e}), DLS {} (mean {:.1} it)",
        tally.single,
        mean(tally.single_iterations, tally.single),
        tally.multistart,
        tally.worst_residual,
        tally.dls,
        mean(tally.dls_iterations, tally.dls),
    );
    tally
}

fn limited<const N: usize>(chain: Chain<f64, N>, limit: f64) -> Chain<f64, N> {
    chain.with_limits(Vector([-limit; N]), Vector([limit; N]))
}

/// Joint limits leave basins a single local solve cannot escape, for DLS and LM alike;
/// a few starts fix that, and only the optimization solver offers them as one call.
fn assert_multistart_reaches_nearly_everything(tally: &Tally) {
    assert!(tally.multistart * 100 >= tally.trials * 97, "{tally:?}");
    assert!(tally.multistart > tally.dls, "{tally:?}");
}

#[test]
fn ur5_reaches_random_targets_within_wide_limits() {
    assert_multistart_reaches_nearly_everything(&compare(&limited(ur5(), 3.0), 200, 0x5eed));
}

#[test]
fn ur5_reaches_random_targets_within_tight_limits() {
    assert_multistart_reaches_nearly_everything(&compare(&limited(ur5(), 1.2), 200, 0xbeef));
}

#[test]
fn seven_dof_arm_reaches_random_targets_within_limits() {
    assert_multistart_reaches_nearly_everything(&compare(&limited(arm7(), 2.5), 200, 0xa7));
}

#[test]
fn without_limits_one_start_reaches_every_target_of_the_redundant_arm() {
    let arm = arm7();
    let mut samples = Samples(0x7d0f);
    let range = Vector([2.5; 7]);
    for _ in 0..200 {
        let target = arm.forward(&samples.joints(&-range, &range));
        let q0 = samples.joints(&-range, &range);
        let solution =
            IkProblem::from(&arm).pose(arm.end_effector(), target, 1.0).solve(&q0.0, &options());
        let (t, r) = solution.worst_residual();
        assert!(Vector([t, r]).max_abs() < REACHED, "{t:e}, {r:e}");
    }
}

#[test]
fn a_prior_selects_the_redundant_solution_closest_to_rest() {
    let arm = limited(arm7(), 2.5);
    let rest = [0.1, 0.4, -0.2, 1.0, 0.3, -0.5, 0.2];
    let target = arm.forward(&Vector(rest));
    let solution = IkProblem::from(&arm)
        .pose(arm.end_effector(), target, 1.0)
        .prior(&rest, 0.1)
        .solve(&[0.0; 7], &options());
    let (t, r) = solution.worst_residual();
    assert!(Vector([t, r]).max_abs() < 1e-8, "pose residual {t:e}, {r:e}");
    let distance: f64 = solution.q().iter().zip(&rest).map(|(a, b)| (a - b).abs()).sum();
    assert!(distance < 1e-9, "the prior picks the rest configuration itself, off by {distance:e}");
}

#[test]
fn wide_joint_limits_preserve_feasible_seeds_and_steps() {
    let x = Vec3::unit(0);
    let slider = Chain::new([Screw::prismatic(x)], Se3::IDENTITY);
    let joint = slider.end_effector();
    for (a, b) in
        [(-1e308, 1e308), (-1e20, 1e20), (f64::NEG_INFINITY, 1e20), (-1e20, f64::INFINITY)]
    {
        let problem = IkProblem::from(&slider).limit(joint, a, b);
        let idle = problem.solve(&[1.0], &options());
        assert!(idle.summary().converged());
        assert_eq!(idle.q(), [1.0]);
        let moved = problem.position(joint, x, 1.0).solve(&[0.0], &options());
        assert!(moved.summary().converged());
        assert!((moved.q()[0] - 1.0).abs() <= options().gradient_tolerance);
    }
}

#[test]
fn a_target_outside_the_limits_stops_at_the_limit() {
    let arm = ur5().with_limits(Vector([-3.0, -3.0, -0.5, -3.0, -3.0, -3.0]), Vector([3.0; 6]));
    let mut q = [0.2, -0.3, -1.5, 0.4, 0.5, 0.6];
    let target = arm.forward(&Vector(q));
    q[2] = 0.0;
    let solution = IkProblem::from(&arm)
        .position(arm.end_effector(), target.translation(), 1.0)
        .solve(&q, &options());
    assert!(solution.q()[2] >= -0.5, "elbow at {}", solution.q()[2]);
}

/// A toy hand: two wrist joints, then five fingers of one abduction and three flexion joints.
fn hand() -> (Tree<f64>, [JointId; 5]) {
    let (x, y, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let mut tree = Tree::new();
    let flex = tree.add(None, Screw::revolute(y, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let wrist = tree.add(Some(flex), Screw::revolute(x, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let tips = [-0.04, -0.02, 0.0, 0.02, 0.04].map(|offset| {
        let knuckle = v3(0.09, offset, 0.0);
        let mut joint = tree.add(Some(wrist), Screw::revolute(z, knuckle), Se3::IDENTITY).unwrap();
        for k in 0..3 {
            let pivot = v3(0.09 + 0.03 * k as f64, offset, 0.0);
            let home = if k == 2 { translation(0.18, offset, 0.0) } else { Se3::IDENTITY };
            joint = tree.add(Some(joint), Screw::revolute(y, pivot), home).unwrap();
        }
        joint
    });
    (tree, tips)
}

#[test]
fn tree_and_chain_pose_goals_preserve_the_same_limits() {
    let arm = limited(ur5(), 0.5);
    let tree = arm.to_tree();
    let tip = arm.end_effector();
    let target = arm.forward(&Vector([0.2; 6]));
    let start = [1.0; 6];
    let budget = LmOptions { max_iterations: 0, ..options() };
    let chain = IkProblem::from(&arm).pose(tip, target, 1.0).solve(&start, &budget);
    let tree = IkProblem::from(&tree).pose(tip, target, 1.0).solve(&start, &budget);
    assert_eq!(tree, chain);
    assert!(tree.q().iter().all(|q| q.abs() <= 0.5));
}

#[test]
fn a_hand_reaches_five_fingertip_targets_at_once() {
    let (tree, tips) = hand();
    let mut problem = IkProblem::new(&tree);
    for j in tree.joints() {
        problem = problem.limit(j, -1.6, 1.6);
    }
    let mut samples = Samples(0x4a2d);
    let pose: Vec<f64> = (0..tree.len()).map(|_| samples.uniform(-0.9, 0.9)).collect();
    let links = tree.forward(&pose);
    for tip in tips {
        problem = problem.position(tip, links[tip.index()].translation(), 1.0);
    }
    let rest = vec![0.0; tree.len()];
    // A weak prior biases the goals by O(w²) but also makes progress along the redundant
    // directions slow (~450 accepted steps here), hence the larger budget.
    let budget = LmOptions { max_iterations: 1000, ..options() };
    let solution = problem.prior(&rest, 1e-5).solve(&rest, &budget);
    let (t, _) = solution.worst_residual();
    assert!(t < 1e-7, "worst fingertip residual {t:e}");
    assert_eq!(solution.residuals().len(), 5);
}

#[test]
fn a_robust_loss_bounds_the_pull_of_an_unreachable_goal() {
    let (tree, tips) = hand();
    let pose: Vec<f64> = (0..tree.len()).map(|j| 0.3 * ((j % 4) as f64 - 1.5)).collect();
    let links = tree.forward(&pose);
    let goals = |loss| {
        let mut problem = IkProblem::new(&tree);
        for &tip in &tips[..4] {
            problem = problem.position(tip, links[tip.index()].translation(), 1.0);
        }
        problem.goal(Goal::position(tips[4], v3(2.0, 2.0, 2.0)).loss(loss))
    };
    let rest = vec![0.0; tree.len()];
    let squared = goals(Loss::Squared).solve(&rest, &options());
    let huber = goals(Loss::Huber(1e-3)).solve(&rest, &options());
    let worst = |s: &liebe_solve::ik::IkSolution<f64>| {
        liebe::linalg::max_abs(s.residuals()[..4].iter().map(|r| r.translation.unwrap()))
    };
    assert!(worst(&huber) < worst(&squared), "{} vs {}", worst(&huber), worst(&squared));
}

#[test]
fn orientation_goals_leave_position_free() {
    let arm = ur5();
    let target = So3::exp(Vector([0.4, -0.7, 1.1]));
    let solution = IkProblem::from(&arm)
        .orientation(arm.end_effector(), target, 1.0)
        .solve(&[0.3; 6], &options());
    assert!(solution.residuals()[0].rotation.unwrap() < 1e-9);
    assert_eq!(solution.residuals()[0].translation, None);
}

/// How analytic seeds compare with random starts on one arm.
#[derive(Debug, Default)]
struct Seeding {
    random: usize,
    analytic: usize,
    mixed: usize,
    random_time: f64,
    analytic_time: f64,
    mixed_time: f64,
}

fn compare_seeding(chain: &Chain<f64, 6>, trials: usize, seed: u64) -> Seeding {
    use std::time::Instant;

    let (lower, upper) = chain.limits();
    let seeds = AnalyticSeeds::new(chain).expect("a closed-form arm");
    let reached = |s: &liebe_solve::ik::IkSolution<f64>| {
        let (t, r) = s.worst_residual();
        Vector([t, r]).max_abs() < REACHED
    };
    let mut samples = Samples(seed);
    let mut tally = Seeding::default();
    for _ in 0..trials {
        let target = chain.forward(&samples.joints(&lower, &upper));
        let random: Vec<_> = (0..STARTS).map(|_| samples.joints(&lower, &upper).0).collect();
        let problem = IkProblem::from(chain).pose(chain.end_effector(), target, 1.0);

        let clock = Instant::now();
        let best = problem.solve_multistart(&random, &options());
        tally.random_time += clock.elapsed().as_secs_f64();
        tally.random += usize::from(reached(&best));

        let clock = Instant::now();
        let best = problem.solve_multistart(seeds.starts(&target), &options());
        tally.analytic_time += clock.elapsed().as_secs_f64();
        tally.analytic += usize::from(reached(&best));

        let clock = Instant::now();
        let starts = seeds.starts(&target).chain(random.iter().take(4).copied());
        let best = problem.solve_multistart(starts, &options());
        tally.mixed_time += clock.elapsed().as_secs_f64();
        tally.mixed += usize::from(reached(&best));
    }
    let per = |t: f64| 1e3 * t / trials as f64;
    eprintln!(
        "seeding over {trials} targets: {STARTS} random {} ({:.2} ms), analytic {} ({:.2} ms), \
         analytic + 4 random {} ({:.2} ms)",
        tally.random,
        per(tally.random_time),
        tally.analytic,
        per(tally.analytic_time),
        tally.mixed,
        per(tally.mixed_time),
    );
    tally
}

/// Every reachable target has a closed-form solution, so its own basin is always among the
/// seeds; random starts only find it by luck.
#[test]
fn analytic_seeds_beat_random_starts_on_a_limited_ur5() {
    let tally = compare_seeding(&limited(ur5(), 3.0), 200, 0x5eed);
    assert!(tally.analytic >= tally.random, "{tally:?}");
    assert!(tally.mixed * 100 >= 200 * 99, "{tally:?}");
}

/// A single joint turning a unit arm about `z`.
fn pendulum() -> Chain<f64, 1> {
    let z = Vec3::new(0.0, 0.0, 1.0);
    Chain::new([Screw::revolute(z, Vec3::zeros())], translation(1.0, 0.0, 0.0))
}

#[test]
fn ik_diagnostics_describe_the_joint_values_transferred_to_the_caller() {
    let arm = pendulum();
    let solution = IkProblem::from(&arm)
        .position(arm.end_effector(), Vec3::zeros(), 1.0)
        .solve(&[0.0], &options());
    let distance = arm.forward(&solution.joints()).translation().norm();
    assert_eq!(solution.residuals()[0].translation, Some(distance));
    assert_eq!(solution.summary().final_cost, 0.5 * distance * distance);
    let buffer = solution.q().as_ptr();
    let q = solution.into_q();
    assert_eq!(q.as_ptr(), buffer);
    assert_eq!(q, [0.0]);
}

/// Recorded by the numerics review: with these limits `lower + (upper − lower)` rounds above
/// `upper`, so a joint folded at the upper limit came back 2 ulp outside it.
#[test]
fn a_joint_pushed_past_its_upper_limit_stays_inside_it() {
    let (lower, upper) = (-2.9935806, -0.9643805999999999);
    let arm = pendulum().with_limits(Vector([lower]), Vector([upper]));
    let past = upper + 0.5;
    let solution = IkProblem::from(&arm)
        .position(arm.end_effector(), Vec3::new(past.cos(), past.sin(), 0.0), 1.0)
        .solve(&[upper], &options());
    assert!((lower..=upper).contains(&solution.q()[0]), "q = {:?}", solution.q());
}

#[test]
fn ik_problems_can_be_shared_by_workers() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<IkProblem<f32>>();
    assert_send_sync::<IkProblem<f64>>();
}

#[test]
fn multistart_ties_keep_the_first_start() {
    // A joint with no goals stays where it started, at exactly zero cost.
    let problem = IkProblem::from(&pendulum());
    let starts = (0..64).map(|i| [f64::from(i) - 31.0]);
    let solution = problem.solve_multistart(starts, &options());
    assert_eq!(solution.q(), [-31.0]);
}

#[test]
fn multistart_keeps_the_first_start_if_all_costs_are_nan() {
    let arm = pendulum();
    let problem = IkProblem::from(&arm).position(arm.end_effector(), Vec3::new(0.0, 1.0, 0.0), 1.0);
    let solution = problem.solve_multistart([[f64::NAN], [-f64::NAN]], &options());
    assert!(solution.summary().final_cost.is_nan());
    assert_eq!(solution.q()[0].to_bits(), f64::NAN.to_bits());
}

/// With orthogonal slides and λ = 1, LM moves halfway to (6, −1) before reflection.
/// Starting at x = 4 is closer but overshoots the limit and folds back to x = 3.
/// The two middle starts tie at x = 4. Their input order selects y = 1/2 over −5/2.
#[test]
fn multistart_replays_the_winning_step_bit_for_bit() {
    fn result<S: Scalar>() -> [S; 5] {
        let slides = [0, 1].map(|i| Screw::prismatic(Vec3::<S>::unit(i)));
        let arm = Chain::new(slides, Se3::IDENTITY)
            .with_limits(Vector([S::ZERO, S::lit(-8.0)]), Vector([S::lit(4.0), S::lit(8.0)]));
        let target = Vec3::new(S::lit(6.0), -S::ONE, S::ZERO);
        let problem = IkProblem::from(&arm).position(arm.end_effector(), target, S::ONE);
        let starts = [[4.0, 2.0], [2.0, 2.0], [2.0, -4.0], [0.0, 2.0]].map(|q| q.map(S::lit));
        let options =
            LmOptions { max_iterations: 1, initial_lambda: S::ONE, ..LmOptions::default() };
        let solution = problem.solve_multistart(starts, &options);
        let [x, y] = solution.joints::<2>().0;
        let summary = solution.summary();
        assert_eq!(summary.termination, LmTermination::MaxIterations);
        assert_eq!((summary.iterations, summary.successful_steps), (1, 1));
        let [error] = solution.residuals() else { panic!("one position goal") };
        assert_eq!(error.rotation, None);
        assert_eq!(error.distance, None);
        [x, y, summary.initial_cost, summary.final_cost, error.translation.unwrap()]
    }

    // The winning residual goes from (−4, 3) to (−2, 3/2). All five numbers
    // (4, 1/2, 25/2, 25/8, 5/2) are exact in both precisions on every platform.
    let replay = || {
        assert_eq!(
            result::<f32>().map(f32::to_bits),
            [0x4080_0000, 0x3f00_0000, 0x4148_0000, 0x4048_0000, 0x4020_0000]
        );
        assert_eq!(
            result::<f64>().map(f64::to_bits),
            [
                0x4010_0000_0000_0000,
                0x3fe0_0000_0000_0000,
                0x4029_0000_0000_0000,
                0x4009_0000_0000_0000,
                0x4004_0000_0000_0000,
            ]
        );
    };
    #[cfg(feature = "rayon")]
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(replay);
    #[cfg(not(feature = "rayon"))]
    replay();
}

#[test]
fn multistart_matches_serial_ur5_solutions_bit_for_bit() {
    use std::time::{Duration, Instant};

    #[cfg(feature = "rayon")]
    eprintln!("Rayon workers: {}", rayon::current_num_threads());
    const TRIALS: usize = 16;
    let arm = limited(ur5(), 3.0);
    let (lower, upper) = arm.limits();
    for count in [16, 64] {
        let mut samples = Samples(0x5eed);
        let mut serial = Duration::ZERO;
        let mut multistart = Duration::ZERO;
        for _ in 0..TRIALS {
            let target = arm.forward(&samples.joints(&lower, &upper));
            let starts: Vec<_> = (0..count).map(|_| samples.joints(&lower, &upper).0).collect();
            let problem = IkProblem::from(&arm).pose(arm.end_effector(), target, 1.0);

            let clock = Instant::now();
            let expected = starts
                .iter()
                .map(|q| problem.solve(q, &options()))
                .reduce(|a, b| if b.summary().final_cost < a.summary().final_cost { b } else { a })
                .unwrap();
            serial += clock.elapsed();
            let clock = Instant::now();
            let actual = problem.solve_multistart(&starts, &options());
            multistart += clock.elapsed();

            assert_eq!(actual, expected);
            let bits = |solution: &liebe_solve::ik::IkSolution<f64>| {
                let goal = solution.residuals()[0];
                (
                    solution.joints::<6>().0.map(f64::to_bits),
                    solution.summary().initial_cost.to_bits(),
                    solution.summary().final_cost.to_bits(),
                    goal.translation.map(f64::to_bits),
                    goal.rotation.map(f64::to_bits),
                )
            };
            assert_eq!(bits(&actual), bits(&expected));
        }
        let ms = |elapsed: Duration| 1e3 * elapsed.as_secs_f64() / TRIALS as f64;
        eprintln!(
            "UR5 ±3 rad, {count} starts, mean of {TRIALS} targets: serial {:.3} ms, multistart {:.3} ms",
            ms(serial),
            ms(multistart)
        );
    }
}

#[test]
fn multistart_ignores_a_start_that_diverges_to_nan() {
    let arm = pendulum();
    let problem = IkProblem::from(&arm).position(arm.end_effector(), Vec3::new(0.0, 1.0, 0.0), 1.0);
    let solution = problem.solve_multistart([[f64::NAN], [0.0]], &options());
    assert!(solution.q()[0].is_finite(), "q = {:?}", solution.q());
    let (translation, _) = solution.worst_residual();
    assert!(translation < 1e-9, "worst translation residual {translation}");
}

#[test]
fn worst_residual_propagates_nan_per_component() {
    let arm = pendulum();
    let problem = IkProblem::from(&arm).position(arm.end_effector(), Vec3::new(0.0, 1.0, 0.0), 1.0);
    let solution = problem.solve(&[f64::NAN], &options());
    assert!(solution.worst_residual().0.is_nan(), "{:?}", solution.worst_residual());
    assert_eq!(solution.worst_residual().1, 0.0);
}

#[test]
#[should_panic(expected = "empty or NaN joint range")]
fn chains_reject_inverted_limits_in_release_builds_too() {
    let _ = pendulum().with_limits(Vector([1.0]), Vector([-1.0]));
}

#[test]
#[should_panic(expected = "empty or NaN joint range")]
fn chains_reject_nan_limits() {
    let _ = pendulum().with_limits(Vector([f64::NAN]), Vector([1.0]));
}

/// Building the problem from `chain.to_tree()` used to drop the chain's limits, so the elbow
/// went past them; the tree now carries them.
#[test]
fn a_problem_built_from_the_chain_tree_keeps_the_limits() {
    let arm = ur5().with_limits(Vector([-3.0, -3.0, -0.5, -3.0, -3.0, -3.0]), Vector([3.0; 6]));
    let mut q = [0.2, -0.3, -1.5, 0.4, 0.5, 0.6];
    let target = arm.forward(&Vector(q));
    q[2] = 0.0;
    let solution = IkProblem::new(&arm.to_tree())
        .position(arm.end_effector(), target.translation(), 1.0)
        .solve(&q, &options());
    assert!(solution.q()[2] >= -0.5, "elbow at {}", solution.q()[2]);
}

/// `solve` was hardwired to the dense solver; `solve_with` takes any backend and agrees.
#[test]
fn ik_can_run_on_a_sparse_linear_solver() {
    let (tree, tips) = hand();
    let q = [0.1; 22];
    let poses = tree.forward(&q);
    let problem = tips.iter().fold(IkProblem::new(&tree).prior(&[0.0; 22], 1e-5), |p, &tip| {
        p.position(tip, poses[tip.index()].translation(), 1.0)
    });
    let options = LmOptions { max_iterations: 1000, ..options() };
    let dense = problem.solve(&[0.0; 22], &options);
    let mut lm = LevenbergMarquardt::with_solver(options, SparseLdlt::new());
    let sparse = problem.solve_with(&[0.0; 22], &mut lm);
    assert_eq!(dense.summary().termination, sparse.summary().termination);
    for (d, s) in dense.q().iter().zip(sparse.q()) {
        assert!((d - s).abs() < 1e-8, "{d} vs {s}");
    }
}
