//! Homotopy continuation: known roots, singular endpoints, roots at infinity, parameter
//! homotopies, and every IK solution of general 6R arms.

#[path = "../../robots.rs"]
pub mod robots;

use liebe::kinematics::analytic::{SphericalWrist, ThreeParallel};
use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Se3, So3, Vec3, Vector};
use liebe_solve::homotopy::{
    Complex, Endpoint, LinearProduct, ParameterPath, ParametricSystem, Ring, StraightLine, System,
    Tracker,
};
use liebe_solve::ik::General6R;
use robots::{industrial, ur5};

type C = Complex<f64>;

fn ends<const N: usize>(
    start: &LinearProduct<f64, N>,
    target: &(impl System<f64, N> + Sync),
) -> Vec<Endpoint<f64, N>> {
    Tracker::default().track_all(&StraightLine::new(start, target), &start.solutions())
}

fn regular<const N: usize>(ends: &[Endpoint<f64, N>]) -> Vec<[C; N]> {
    ends.iter()
        .filter_map(|e| match e {
            Endpoint::Regular(x) => Some(*x),
            _ => None,
        })
        .collect()
}

fn close(a: C, b: C, tol: f64) -> bool {
    (a - b).abs() <= tol
}

// ---- Univariate and bivariate systems --------------------------------------------------------

/// `(x − 1)(x − 2)(x − 3)`.
struct Cubic;

impl System<f64, 1> for Cubic {
    fn evaluate<T: Ring<f64>>(&self, [x]: &[T; 1]) -> [T; 1] {
        let r = |k: f64| *x - T::real(k);
        [r(1.0) * r(2.0) * r(3.0)]
    }
}

/// `(x − 1)²(x + 2)`: a double root.
struct DoubleRoot;

impl System<f64, 1> for DoubleRoot {
    fn evaluate<T: Ring<f64>>(&self, [x]: &[T; 1]) -> [T; 1] {
        let one = *x - T::real(1.0);
        [one * one * (*x + T::real(2.0))]
    }
}

/// `x²y = 1`, `xy² = 2`: three finite roots, the rest of any Bézout count at infinity.
struct Cusp;

impl System<f64, 2> for Cusp {
    fn evaluate<T: Ring<f64>>(&self, [x, y]: &[T; 2]) -> [T; 2] {
        [*x * *x * *y - T::real(1.0), *x * *y * *y - T::real(2.0)]
    }
}

/// `(x − y)² = 0`, `x + y = 2`: the double point `(1, 1)`.
struct Tangent;

impl System<f64, 2> for Tangent {
    fn evaluate<T: Ring<f64>>(&self, [x, y]: &[T; 2]) -> [T; 2] {
        let d = *x - *y;
        [d * d, *x + *y - T::real(2.0)]
    }
}

/// `x² = p`.
struct Square;

impl ParametricSystem<f64, 1, 1> for Square {
    fn evaluate<T: Ring<f64>>(&self, [x]: &[T; 1], [p]: &[T; 1]) -> [T; 1] {
        [*x * *x - *p]
    }
}

#[test]
fn tracking_all_paths_preserves_start_order_and_endpoint_bits() {
    let start = LinearProduct::total_degree([3], 1);
    let path = StraightLine::new(&start, &Cubic);
    let roots = start.solutions();
    let starts = [roots[2], roots[0], roots[2], roots[1]];
    let tracker = Tracker::default();
    let bits = |endpoint| {
        let Endpoint::Regular([z]): Endpoint<f64, 1> = endpoint else {
            panic!("the cubic has three simple roots");
        };
        (z.re.to_bits(), z.im.to_bits())
    };
    let endpoints = tracker.track_all(&path, &starts);
    let serial = starts.map(|x| bits(tracker.track(&path, x)));
    assert_eq!(endpoints.into_iter().map(bits).collect::<Vec<_>>(), serial);
    assert!(tracker.track_all(&path, &[]).is_empty());
}

#[test]
fn tracking_all_paths_respects_the_callers_single_worker() {
    struct OnWorker(std::thread::ThreadId);

    impl System<f64, 1> for OnWorker {
        fn evaluate<T: Ring<f64>>(&self, x: &[T; 1]) -> [T; 1] {
            assert_eq!(std::thread::current().id(), self.0);
            Cubic.evaluate(x)
        }
    }

    let run = || {
        let start = LinearProduct::total_degree([3], 1);
        let target = OnWorker(std::thread::current().id());
        assert_eq!(regular(&ends(&start, &target)).len(), 3);
    };
    #[cfg(feature = "rayon")]
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run);
    #[cfg(not(feature = "rayon"))]
    run();
}

#[test]
fn total_degree_finds_every_root() {
    let start = LinearProduct::total_degree([3], 1);
    let roots = regular(&ends(&start, &Cubic));
    assert_eq!(roots.len(), 3);
    for k in [1.0, 2.0, 3.0] {
        assert!(roots.iter().any(|[x]| close(*x, Complex::real(k), 1e-12)), "{roots:?}");
    }
}

#[test]
fn the_cauchy_endgame_resolves_a_double_root() {
    let start = LinearProduct::total_degree([3], 2);
    let ends = ends(&start, &DoubleRoot);
    assert!(regular(&ends).iter().any(|[x]| close(*x, Complex::real(-2.0), 1e-12)));
    let double: Vec<_> = ends
        .iter()
        .filter_map(|e| match e {
            Endpoint::Singular { x: [x], winding } => Some((*x, *winding)),
            _ => None,
        })
        .collect();
    assert_eq!(double.len(), 2, "{ends:?}");
    for (x, winding) in double {
        assert!(close(x, Complex::ONE, 1e-8), "{x:?}");
        assert_eq!(winding, 2);
    }
}

#[test]
fn a_double_point_of_a_bivariate_system() {
    let start = LinearProduct::total_degree([2, 1], 3);
    let ends = ends(&start, &Tangent);
    assert_eq!(ends.len(), 2);
    for end in &ends {
        let [x, y] = *end.solution().expect("finite endpoint");
        assert!(close(x, Complex::ONE, 1e-7) && close(y, Complex::ONE, 1e-7), "{end:?}");
    }
}

#[test]
fn paths_to_infinity_are_told_apart_from_roots() {
    let real_cube_root = 2f64.powf(-1.0 / 3.0);
    let check = |ends: &[Endpoint<f64, 2>], paths: usize| {
        assert_eq!(ends.len(), paths);
        let roots = regular(ends);
        assert_eq!(roots.len(), 3, "{ends:?}");
        assert!(roots.iter().any(|[x, _]| close(*x, Complex::real(real_cube_root), 1e-12)));
        let infinite = ends.iter().filter(|e| matches!(e, Endpoint::AtInfinity)).count();
        assert_eq!(infinite, paths - 3, "{ends:?}");
    };
    // Total degree: 3 · 3 = 9 paths.
    check(&ends(&LinearProduct::total_degree([3, 3], 4), &Cusp), 9);
    // Groups {x}, {y} with degrees (2, 1) and (1, 2): (2α + β)(α + 2β) gives 5 paths.
    let mhom = LinearProduct::multihomogeneous(&[vec![0], vec![1]], &[[2, 1], [1, 2]], 5);
    assert_eq!(mhom.solutions().len(), 5);
    check(&ends(&mhom, &Cusp), 5);
}

#[test]
fn a_parameter_homotopy_follows_the_family() {
    // A generic member with known roots ±a, a² = p₀.
    let a = Complex::new(0.6, -0.8) * 1.3;
    let p0 = [a * a];
    let starts = [[a], [-a]];
    let tracker = Tracker::default();
    let to_four =
        tracker.track_all(&ParameterPath::new(&Square, p0, [Complex::real(4.0)]), &starts);
    let roots = regular(&to_four);
    assert_eq!(roots.len(), 2);
    assert!(roots.iter().any(|[x]| close(*x, Complex::real(2.0), 1e-12)));
    assert!(roots.iter().any(|[x]| close(*x, Complex::real(-2.0), 1e-12)));
    // At p = 0 both roots meet: one singular point of winding 2.
    for end in tracker.track_all(&ParameterPath::new(&Square, p0, [Complex::ZERO]), &starts) {
        assert!(matches!(end, Endpoint::Singular { winding: 2, .. }), "{end:?}");
        assert!(end.solution().expect("finite")[0].abs() < 1e-8);
    }
}

// ---- General 6R inverse kinematics ------------------------------------------------------------

/// Deterministic uniform samples.
struct Samples(u64);

impl Samples {
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn vector(&mut self, r: f64) -> Vec3<f64> {
        Vec3::new(self.uniform(-r, r), self.uniform(-r, r), self.uniform(-r, r))
    }

    fn unit(&mut self) -> Vec3<f64> {
        loop {
            let v = self.vector(1.0);
            if v.norm() > 0.2 {
                return v.normalized();
            }
        }
    }

    fn joints(&mut self) -> Vector<f64, 6> {
        Vector(core::array::from_fn(|_| self.uniform(-3.0, 3.0)))
    }

    /// Six revolute joints with random axes through random points: no special geometry.
    fn arm(&mut self) -> Chain<f64, 6> {
        let screws = core::array::from_fn(|i| {
            let along = Vec3::new(0.3 * i as f64, 0.0, 0.0);
            Screw::revolute(self.unit(), along + self.vector(0.4))
        });
        let tool = So3::exp(self.vector(2.0));
        Chain::new(screws, Se3::new(tool, Vec3::new(1.8, 0.0, 0.0) + self.vector(0.3)))
    }
}

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn pose_error(chain: &Chain<f64, 6>, q: &Vector<f64, 6>, target: &Se3<f64>) -> f64 {
    (chain.forward(q).inverse() * *target).log().norm()
}

/// `max |aᵢ − bᵢ|` with each difference wrapped into `(−π, π]`.
fn angle_gap(a: &Vector<f64, 6>, b: &Vector<f64, 6>) -> f64 {
    liebe::linalg::max_abs((0..6).map(|i| (a[i] - b[i]).sin().atan2((a[i] - b[i]).cos())))
}

#[test]
fn general_arms_yield_every_generating_configuration() {
    let mut samples = Samples(0x6a6f_696e_7473);
    for _ in 0..8 {
        let arm = samples.arm();
        let ik = General6R::new(&arm).expect("six revolute joints");
        assert_eq!(ik.paths(), 48);
        for _ in 0..3 {
            let q = samples.joints();
            let target = arm.forward(&q);
            let solutions = ik.solve(&target);
            assert!(solutions.len() % 2 == 0 && solutions.len() <= 16, "{}", solutions.len());
            for s in solutions.iter() {
                assert!(pose_error(&arm, &s, &target) < 1e-9);
            }
            assert!(solutions.iter().any(|s| angle_gap(&s, &q) < 1e-7), "q = {q:?} missing");
        }
    }
}

fn sampled_axes(seed: u64) -> Chain<f64, 6> {
    let mut samples = Samples(seed);
    let screws = core::array::from_fn(|i| {
        let along = v3(0.3 * i as f64, 0.0, 0.0);
        Screw::revolute(samples.vector(1.0), along + samples.vector(1.0) * 0.4)
    });
    Chain::new(screws, Se3::IDENTITY)
}

#[test]
fn a_singular_start_on_the_straight_route_is_recovered() {
    // One genuine path reaches a winding-one endpoint that fails complex Newton polishing.
    let arm = sampled_axes(0x3e51_01c6_f0b6_965b);
    let ik = General6R::new(&arm).expect("six skew axes");
    let q = Vector([0.5, 2.4, -2.9, -2.8, -2.5, 2.3]);
    let solutions = ik.solve(&arm.forward(&q));
    // At this pose the branches are well separated. The √ε check spans roundoff of the
    // complex correction and conversion to six real angles.
    assert!(solutions.iter().any(|s| angle_gap(&s, &q) < f64::EPSILON.sqrt()));
    assert_eq!(ik.paths(), 48);
}

#[test]
fn a_persistently_ill_conditioned_start_is_recovered() {
    for seed in [0x636b_6d81_d366_abe3, 0xde3c_32c4_cdb9_00e7, 0xfd6d_222b_a298_cf84] {
        let arm = sampled_axes(seed);
        let ik = General6R::new(&arm).expect("six skew axes");
        assert_eq!(ik.paths(), 48, "{seed:#x}");
    }
}

fn skew_arm<S: liebe::Scalar>() -> Chain<S, 6> {
    let v3 = |x, y, z| Vec3::new(S::lit(x), S::lit(y), S::lit(z));
    Chain::new(
        [
            Screw::revolute(v3(0.0, 0.0, 1.0), Vec3::zeros()),
            Screw::revolute(v3(0.0, 1.0, 0.2), v3(0.1, 0.0, 0.4)),
            Screw::revolute(v3(0.3, 1.0, 0.0), v3(0.5, 0.1, 0.5)),
            Screw::revolute(v3(1.0, 0.0, 0.4), v3(0.8, 0.0, 0.6)),
            Screw::revolute(v3(0.0, 0.6, 1.0), v3(0.9, 0.2, 0.3)),
            Screw::revolute(v3(1.0, 0.3, 0.0), v3(1.0, 0.1, 0.4)),
        ],
        Se3::from_translation(v3(1.1, 0.1, 0.4)),
    )
}

fn resized<S: liebe::Scalar>(arm: &Chain<S, 6>, scale: S) -> Chain<S, 6> {
    let home = arm.home();
    let axes = arm.screws().map(|s| Screw::from_parts(s.v() * scale, s.omega()));
    Chain::new(axes, Se3::new(home.rotation(), home.translation() * scale))
}

#[test]
fn changing_length_units_preserves_every_branch() {
    let arm = skew_arm::<f64>();
    let q = Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6]);
    let reference = General6R::new(&arm).unwrap().solve(&arm.forward(&q));
    assert_eq!(reference.len(), 8);
    for scale in [1e-3, 1e3] {
        let scaled = resized(&arm, scale);
        let ik = General6R::new(&scaled).expect("six scaled axes");
        assert_eq!(ik.paths(), 48);
        let solutions = ik.solve(&scaled.forward(&q));
        assert_eq!(solutions.len(), reference.len());
        for root in reference.iter() {
            // Away from folds, angular differences stay below the √ε deduplication radius.
            assert!(solutions.iter().any(|s| angle_gap(&s, &root) < f64::EPSILON.sqrt()));
        }
    }
}

#[test]
fn a_large_single_precision_arm_has_the_same_eight_roots() {
    let arm = resized(&skew_arm::<f32>(), 1e6);
    let q = Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6]);
    let ik = General6R::new(&arm).expect("six scaled axes");
    assert_eq!(ik.paths(), 48);
    let target = arm.forward(&q);
    let solutions = ik.solve(&target);
    assert_eq!(solutions.len(), 8);
    assert!(solutions.iter().any(|s| (s - q).norm() <= f32::EPSILON.sqrt()));
    // Check both components of the physical pose after six rounded motions.
    let tolerance = 64.0 * f32::EPSILON;
    for s in solutions {
        let error = arm.forward(&s).inverse() * target;
        assert!(error.rotation().log().norm() <= tolerance);
        assert!(error.translation().norm() <= tolerance * (1.0 + target.translation().norm()));
    }
}

#[test]
fn changing_length_units_keeps_a_nearly_straight_elbow_resolvable() {
    let arm = ur5();
    let q = Vector([0.3, -0.7, 1e-6, 0.4, -0.9, 0.6]);
    let reference = ThreeParallel::new(&arm).unwrap().solve(&arm.forward(&q));
    assert_eq!(reference.len(), 8);
    for scale in [1e-3, 1e3] {
        let scaled = resized(&arm, scale);
        let solutions = General6R::new(&scaled).unwrap().solve(&scaled.forward(&q));
        assert_eq!(solutions.len(), reference.len());
        for root in reference.iter() {
            // An ε-sized pose perturbation moves the angles by O(√ε) near this fold.
            assert!(solutions.iter().any(|s| angle_gap(&s, &root) < f64::EPSILON.sqrt()));
        }
    }
}

#[test]
fn a_single_precision_arm_keeps_the_eight_branches_of_the_example_pose() {
    let arm = skew_arm::<f32>();
    let q = Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6]);
    let target = arm.forward(&q);
    let ik = General6R::new(&arm).expect("six skew axes");
    let solutions = ik.solve(&target);
    assert_eq!(ik.paths(), 48);
    assert_eq!(solutions.len(), 8);
    // Allow √ε in joint space for inverse conditioning and 64 ε in the FK pose.
    assert!(solutions.iter().any(|s| (s - q).norm() <= f32::EPSILON.sqrt()));
    for s in solutions {
        let residual = (arm.forward(&s).inverse() * target).log();
        assert!(residual.norm() <= 64.0 * f32::EPSILON * (1.0 + target.translation().norm()));
    }
}

#[test]
fn half_turns_use_positive_pi_at_the_branch_cut() {
    fn check<S: liebe::Scalar>() {
        let arm = skew_arm::<S>();
        let ik = General6R::new(&arm).unwrap();
        for i in [0, 5] {
            let mut q = Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6].map(S::lit));
            q[i] = S::PI;
            let roots = ik.solve(&arm.forward(&q));
            // The original branch must survive up to the angular resolution √ε.
            assert!(roots.iter().any(|root| {
                let delta = (root - q).map(|angle| angle.sin().atan2(angle.cos()));
                delta.norm() < S::EPSILON.sqrt()
            }));
            for root in roots {
                assert!(root.iter().all(|&theta| theta > -S::PI && theta <= S::PI), "{root:?}");
            }
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn a_finite_double_root_survives_the_cauchy_endgame() {
    let arm = skew_arm();
    // Bisection on det J. The two paths coalesce to within the √ε angular resolution.
    let q = Vector([
        -3.227802666311849,
        -2.234449921297509,
        -3.7103585403173875,
        -1.3844096406705955,
        2.4687488815923047,
        3.5381304589433205,
    ]);
    let target = arm.forward(&q);
    let solutions = General6R::new(&arm).unwrap().solve(&target);
    assert_eq!(solutions.iter().filter(|s| angle_gap(s, &q) <= f64::EPSILON.sqrt()).count(), 1);
}

#[test]
fn two_real_branches_near_a_fold_are_distinct() {
    let arm = skew_arm();
    // A displacement of 1e-6 along a line crossing det J = 0. The other local root
    // is about 5.4e-6 rad away, while all remaining roots are over 0.1 rad away.
    let q = Vector([
        -2.7111689184398045,
        0.34907488836726785,
        2.044267054071718,
        1.0644912066959487,
        0.047780660786370444,
        0.4883505436910873,
    ]);
    let target = arm.forward(&q);
    let solutions = General6R::new(&arm).unwrap().solve(&target);
    let pair: Vec<_> = solutions.iter().filter(|s| angle_gap(s, &q) < 1e-5).collect();
    assert_eq!(pair.len(), 2);
    assert!(pair.iter().any(|s| angle_gap(s, &q) < f64::EPSILON.sqrt()));
    // Six exponentials and a pose logarithm fit inside 64 ε at the pose scale.
    for s in pair {
        assert!(
            pose_error(&arm, &s, &target)
                <= 64.0 * f64::EPSILON * (1.0 + target.translation().norm())
        );
    }
}

#[test]
fn a_winding_two_cluster_is_split_only_once() {
    let arm = skew_arm();
    let q = Vector([
        2.446548288351612,
        -4.468942429318165,
        2.8215012853644112,
        -1.8329026473034593,
        -0.6106215612008166,
        -3.6486290105503287,
    ]);
    let solutions = General6R::new(&arm).unwrap().solve(&arm.forward(&q));
    // The two branches are 6.7e-6 rad apart. The next root is over 0.01 rad away.
    assert_eq!(solutions.iter().filter(|s| angle_gap(s, &q) < 1e-4).count(), 2);
}

#[test]
fn a_real_root_with_complex_roundoff_survives_polishing() {
    let arm = skew_arm();
    // The projective endpoint retains imaginary components up to 6.7e-10.
    let q = Vector([
        4.410259210128393,
        0.7068974756614375,
        4.227968452359891,
        -1.1506907564927005,
        2.449878649433166,
        2.705983393529374,
    ]);
    let solutions = General6R::new(&arm).unwrap().solve(&arm.forward(&q));
    // The nearest singularity limits angular resolution to √ε.
    assert!(solutions.iter().any(|s| angle_gap(&s, &q) < f64::EPSILON.sqrt()));
}

#[test]
fn a_failed_cauchy_integral_is_retried_from_the_other_end() {
    let arm = skew_arm();
    let q = Vector([
        1.9172599593332031,
        -1.6088024500087386,
        -2.077401576023308,
        -1.4177794449409202,
        -2.606344344094334,
        -1.0587213705661647,
    ]);
    let solutions = General6R::new(&arm).unwrap().solve(&arm.forward(&q));
    // A displacement of 1e-4 from the fold leaves both branches distinguishable at √ε.
    assert!(solutions.iter().any(|s| angle_gap(&s, &q) < f64::EPSILON.sqrt()));
}

#[test]
fn a_double_root_next_to_a_regular_root_is_not_lost() {
    let arm = skew_arm();
    // The next regular root is only 0.012 rad away. Projecting along the sixth
    // joint can put all three paths in one Cauchy integral.
    let q = Vector([
        2.4465483082371584,
        -4.468942434470381,
        2.82150127679707,
        -1.8329026633710779,
        -0.6106215453304111,
        -3.6486289911477288,
    ]);
    let solutions = General6R::new(&arm).unwrap().solve(&arm.forward(&q));
    assert!(solutions.iter().any(|s| angle_gap(&s, &q) < f64::EPSILON.sqrt()));
}

#[test]
fn nearly_straight_elbows_retain_every_analytic_branch() {
    for (arm, bend) in [(ur5(), 0.0), (industrial(), -0.6_f64.atan2(0.1))] {
        let q = Vector([0.3, -0.7, bend + 1e-6, 0.4, -0.9, 0.6]);
        let target = arm.forward(&q);
        let analytic = if let Ok(parallel) = ThreeParallel::new(&arm) {
            parallel.solve(&target)
        } else {
            SphericalWrist::new(&arm).unwrap().solve(&target)
        };
        let solutions = General6R::new(&arm).unwrap().solve(&target);
        assert_eq!(solutions.len(), analytic.len());
        for expected in analytic {
            // At a fold a pose error of ε can perturb an angle by √ε.
            assert!(solutions.iter().any(|s| angle_gap(&s, &expected) < f64::EPSILON.sqrt()));
        }
    }
}

#[test]
fn extending_past_the_fold_does_not_create_a_real_root() {
    let arm = ur5();
    let q = Vector([0.3, -0.7, 0.0, 0.4, -0.9, 0.6]);
    let pose = arm.forward(&q);
    // This translation is far above FK roundoff but below the ordinary pose filter.
    // A projected complex pair used to masquerade as a straight-elbow solution.
    let target = Se3::new(pose.rotation(), pose.translation() + Vec3::unit(0) * 1e-12);
    let analytic = ThreeParallel::new(&arm).unwrap().solve(&target);
    let solutions = General6R::new(&arm).unwrap().solve(&target);
    assert_eq!(analytic.len(), 6);
    assert_eq!(solutions.len(), analytic.len());
}

#[test]
fn closed_form_solutions_are_among_the_general_ones() {
    let mut samples = Samples(0x636c_6f73_6564);
    for (arm, analytic) in [
        (
            ur5(),
            Box::new(|t: &Se3<f64>| ThreeParallel::new(&ur5()).unwrap().solve(t))
                as Box<dyn Fn(&_) -> _>,
        ),
        (
            industrial(),
            Box::new(|t: &Se3<f64>| SphericalWrist::new(&industrial()).unwrap().solve(t)),
        ),
    ] {
        let ik = General6R::new(&arm).expect("six revolute joints");
        for _ in 0..4 {
            let q = samples.joints();
            let target = arm.forward(&q);
            let general = ik.solve(&target);
            let closed = analytic(&target);
            assert!(!closed.is_empty());
            for s in closed.iter() {
                assert!(general.iter().any(|g| angle_gap(&g, &s) < 1e-7), "{s:?} not found");
            }
            for g in general.iter() {
                assert!(pose_error(&arm, &g, &target) < 1e-9);
            }
        }
    }
}

#[test]
fn a_nonunit_revolute_twist_cannot_be_a_radian_coordinate() {
    let arm = skew_arm::<f64>();
    for i in 0..6 {
        let mut joints = *arm.screws();
        let axis = joints[i];
        // Even a stretch below √ε moves ordinary configurations beyond the FK tolerance.
        for scale in [2.0, 1.0 + 1.4e-8] {
            joints[i] = Screw::from_parts(axis.v() * scale, axis.omega() * scale);
            assert!(General6R::new(&Chain::new(joints, arm.home())).is_none());
        }
    }
}

#[test]
fn non_revolute_joints_are_rejected() {
    let mut screws = *ur5().screws();
    screws[2] = Screw::prismatic(v3(1.0, 0.0, 0.0));
    assert!(General6R::new(&Chain::new(screws, ur5().home())).is_none());
    screws[2] = Screw::helical(v3(0.0, 1.0, 0.0), v3(0.4, 0.0, 0.1), 0.05);
    assert!(General6R::new(&Chain::new(screws, ur5().home())).is_none());
}

/// Real solution counts and timings over many random arms (release build).
#[test]
#[ignore = "report: cargo test --release -p liebe-solve --test homotopy -- --ignored --nocapture"]
fn report() {
    let mut samples = Samples(0x7265_706f_7274);
    let mut histogram = [0usize; 17];
    let (mut build, mut query, mut queries, mut paths) = (0.0, 0.0, 0usize, Vec::new());
    for _ in 0..50 {
        let arm = samples.arm();
        let started = std::time::Instant::now();
        let ik = General6R::new(&arm).expect("revolute");
        build += started.elapsed().as_secs_f64();
        paths.push(ik.paths());
        for _ in 0..4 {
            let q = samples.joints();
            let target = arm.forward(&q);
            let started = std::time::Instant::now();
            let solutions = ik.solve(&target);
            query += started.elapsed().as_secs_f64();
            queries += 1;
            histogram[solutions.len()] += 1;
            assert!(solutions.iter().any(|s| angle_gap(&s, &q) < 1e-7));
        }
    }
    eprintln!(
        "paths per arm: min {} max {}",
        paths.iter().min().unwrap(),
        paths.iter().max().unwrap()
    );
    eprintln!(
        "real solutions: {:?}",
        histogram.iter().enumerate().filter(|(_, n)| **n > 0).collect::<Vec<_>>()
    );
    eprintln!("new: {:.2} ms, solve: {:.2} ms", 1e3 * build / 50.0, 1e3 * query / queries as f64);
}

#[test]
fn nan_tracker_parameters_cannot_skip_a_segment() {
    use liebe_solve::homotopy::TrackerOptions;

    let route = StraightLine::new(&Cubic, &Cubic);
    let settings = TrackerOptions::default();
    for options in [
        TrackerOptions { max_step: f64::NAN, ..settings },
        TrackerOptions { min_step: f64::NAN, ..settings },
        TrackerOptions { endgame_radius: f64::NAN, ..settings },
        TrackerOptions { divergence: f64::NAN, ..settings },
        TrackerOptions { corrector_tolerance: f64::NAN, ..settings },
    ] {
        let end = Tracker::new(options).track(&route, [C::ONE]);
        assert!(matches!(end, Endpoint::Failed), "{options:?}: {end:?}");
    }
}
