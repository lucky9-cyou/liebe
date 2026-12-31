//! Closed-form IK: every subproblem solves its equation, and both arm solvers invert forward
//! kinematics completely.

#[path = "../../robots.rs"]
pub mod robots;

use core::f64::consts::PI;

use liebe::kinematics::analytic::{
    Fit, SphericalWrist, StructureError, ThreeParallel, real_roots, rotate_both_onto,
    rotate_into_plane, rotate_onto, rotate_pairs_into_planes, rotate_three_onto,
    rotate_to_distance,
};
use liebe::kinematics::{Chain, IkOptions, Screw};
use liebe::{Matrix, Scalar, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;
use robots::{industrial, ur5};

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn rotate(k: Vec3<f64>, theta: f64, p: Vec3<f64>) -> Vec3<f64> {
    So3::from_axis_angle(k, theta) * p
}

/// `a − b` folded into `(−π, π]`.
fn angle_gap(a: f64, b: f64) -> f64 {
    let d = a - b;
    d.sin().atan2(d.cos()).abs()
}

// Close to a harmonic extremum a perturbation of cos θ by ε moves θ
// by O(√ε). Allow for two projections with transverse lengths down to
// 0.01 and for composing the angles in a six-joint decomposition.
fn harmonic_resolution() -> f64 {
    64.0 * f64::EPSILON.sqrt()
}

fn same_joints(a: &Vector<f64, 6>, b: &Vector<f64, 6>) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| angle_gap(x, y) < harmonic_resolution())
}

fn pose_gap(a: &Se3<f64>, b: &Se3<f64>) -> f64 {
    (a.to_matrix() - b.to_matrix()).max_abs()
}

fn unit() -> impl Strategy<Value = Vec3<f64>> {
    proptest::array::uniform3(-1.0..1.0f64)
        .prop_filter("nonzero", |v| Vector(*v).norm() > 0.1)
        .prop_map(|v| Vector(v).normalized())
}

fn point(r: f64) -> impl Strategy<Value = Vec3<f64>> {
    proptest::array::uniform3(-r..r).prop_map(Vector)
}

fn angle() -> impl Strategy<Value = f64> {
    -PI..PI
}

fn joints() -> impl Strategy<Value = Vector<f64, 6>> {
    proptest::array::uniform6(-PI..PI).prop_map(Vector)
}

// ---- Subproblems ----------------------------------------------------------------------------

proptest! {
    #[test]
    fn sp1_recovers_the_rotation_angle(k in unit(), p in point(2.0), theta in angle()) {
        let radius = (p - k * k.dot(&p)).norm();
        prop_assume!(radius > 1e-3);
        let (found, fit) = rotate_onto(k, p, rotate(k, theta, p));
        prop_assert_eq!(fit, Fit::Exact);
        // A rotation and two projections cost a few dozen ulps. Recovering
        // azimuth from the projected point amplifies these by 1/radius.
        assert_close!(angle_gap(found, theta), 0.0, 64.0 * f64::EPSILON * p.norm() / radius);
    }

    #[test]
    fn sp1_off_the_circle_is_least_squares(k in unit(), p in point(2.0), theta in angle()) {
        let radius = (p - k * k.dot(&p)).norm();
        prop_assume!(radius > 1e-3);
        let target = rotate(k, theta, p) + k * 0.1;
        let (found, fit) = rotate_onto(k, p, target);
        prop_assert_eq!(fit, Fit::LeastSquares);
        // Include the axial shift in the projection scale, as in the exact case.
        let scale = (p.norm() + 0.1) / radius;
        assert_close!(angle_gap(found, theta), 0.0, 64.0 * f64::EPSILON * scale);
    }

    #[test]
    fn sp2_finds_both_crossings(
        k1 in unit(), k2 in unit(), p2 in point(2.0), t1 in angle(), t2 in angle(),
    ) {
        let sine = k1.cross(&k2).norm();
        prop_assume!(sine > 0.1 && p2.norm() > 0.1);
        let p1 = rotate(k1, -t1, rotate(k2, t2, p2));
        let solutions = rotate_both_onto(k1, p1, k2, p2);
        prop_assert_eq!(solutions.fit(), Fit::Exact);
        for (a, b) in solutions.iter() {
            // The plane intersection divides the rounded heights by sin θ.
            let error = (rotate(k1, a, p1) - rotate(k2, b, p2)).norm();
            assert_close!(error, 0.0, 128.0 * f64::EPSILON * p2.norm() / sine);
        }
        // At tangency each azimuth can move by √(2·4ε) as its chord closes.
        let budget = 6.0 * f64::EPSILON.sqrt();
        prop_assert!(solutions.iter().any(|(a, b)| angle_gap(a, t1) + angle_gap(b, t2) < budget));
    }

    #[test]
    fn sp3_hits_the_distance(
        k in unit(), p1 in point(2.0), p2 in point(2.0), theta in angle(),
    ) {
        prop_assume!((p1 - k * k.dot(&p1)).norm() > 1e-2);
        let d = (rotate(k, theta, p1) - p2).norm();
        let solutions = rotate_to_distance(k, p1, p2, d);
        prop_assert_eq!(solutions.fit(), Fit::Exact);
        for t in solutions.iter() {
            // Dot products and rotations accumulate O(ε) in squared distance.
            // Also check d directly to half a √ε unit near the double root d = 0.
            let length = p1.norm() + p2.norm();
            let found = (rotate(k, t, p1) - p2).norm();
            assert_close!(found.squared(), d.squared(), 64.0 * f64::EPSILON * length.squared());
            assert_close!(found, d, 0.5 * f64::EPSILON.sqrt());
        }
        prop_assert!(solutions.iter().any(|t| angle_gap(t, theta) < harmonic_resolution()));
    }

    #[test]
    fn sp3_out_of_reach_takes_the_closest_angle(k in unit(), p1 in point(2.0), p2 in point(2.0)) {
        prop_assume!((p1 - k * k.dot(&p1)).norm() > 1e-2);
        let far = p1.norm() + p2.norm() + 1.0;
        let solutions = rotate_to_distance(k, p1, p2, far);
        prop_assert_eq!(solutions.fit(), Fit::LeastSquares);
        prop_assert_eq!(solutions.len(), 1);
        let best = (rotate(k, solutions.get(0).unwrap(), p1) - p2).norm();
        // Each sampled distance uses a rotation, subtraction and norm.
        let roundoff = 64.0 * f64::EPSILON * far;
        for i in 0..64 {
            let t = -PI + 2.0 * PI * f64::from(i) / 64.0;
            prop_assert!((rotate(k, t, p1) - p2).norm() <= best + roundoff);
        }
    }

    #[test]
    fn sp4_lands_on_the_plane(k in unit(), h in unit(), p in point(2.0), theta in angle()) {
        prop_assume!((p - k * k.dot(&p)).norm() > 1e-2 && h.cross(&k).norm() > 1e-2);
        let d = h.dot(&rotate(k, theta, p));
        let solutions = rotate_into_plane(h, k, p, d);
        prop_assert_eq!(solutions.fit(), Fit::Exact);
        for t in solutions.iter() {
            // Two rotations and projections onto a unit normal.
            assert_close!(h.dot(&rotate(k, t, p)), d, 64.0 * f64::EPSILON * p.norm());
        }
        prop_assert!(solutions.iter().any(|t| angle_gap(t, theta) < harmonic_resolution()));
    }
}

#[test]
fn sp1_compares_the_radius_at_a_pole() {
    fn check<S: Scalar>(delta: S) {
        let (x, z) = (Vec3::<S>::unit(0), Vec3::unit(2));
        // A radial gap δ perturbs the length by only δ²/2.
        assert_eq!(rotate_onto(z, z, z + x * delta).1, Fit::LeastSquares);
        assert_eq!(rotate_onto(z, z + x * delta, z).1, Fit::LeastSquares);
    }
    check(1e-4_f64);
    check(1e-2_f32);
}

#[test]
fn sp2_compares_the_circle_offset_with_the_radius_at_a_pole() {
    fn check<S: Scalar>(delta: S) {
        let (x, z) = (Vec3::<S>::unit(0), Vec3::unit(2));
        // The first point is fixed, the second circle lies in the plane x = δ.
        let p = z + x * delta;
        assert_eq!(rotate_both_onto(z, z, x, p).fit(), Fit::LeastSquares);
        assert_eq!(rotate_both_onto(x, p, z, z).fit(), Fit::LeastSquares);
        assert_eq!(rotate_both_onto(z, z, x, z).fit(), Fit::Exact);
    }
    check(1e-4_f64);
    check(1e-2_f32);
}

#[test]
fn sp1_and_sp2_keep_their_angles_when_lengths_are_rescaled() {
    fn check<S: Scalar>() {
        let (x, y, z) = (Vec3::<S>::unit(0), Vec3::unit(1), Vec3::unit(2));
        for scale in [S::ONE, S::MIN_POSITIVE, S::MAX] {
            let (a, b) = (x * scale, y * scale);
            assert_eq!(rotate_onto(z, a, b), (S::HALF * S::PI, Fit::Exact));
            let pairs = rotate_both_onto(z, a, x, z * scale);
            assert_eq!((pairs.fit(), pairs.len()), (Fit::Exact, 2));
            for t in [-S::HALF * S::PI, S::HALF * S::PI] {
                assert!(pairs.iter().any(|pair| pair == (t, -t)));
            }
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn sp3_changing_length_units_keeps_the_farthest_point() {
    fn check<S: Scalar>() {
        let (x, z) = (Vec3::<S>::unit(0), Vec3::unit(2));
        for radius in [S::lit(1e-4), S::ONE, S::MIN_POSITIVE, S::MAX * S::HALF] {
            let p = x * radius;
            let far = rotate_to_distance(z, p, p, S::TWO * radius);
            assert_eq!((far.fit(), far.get(0), far.len()), (Fit::Exact, Some(S::PI), 1));
        }
        // A common height does not affect the distance between the points.
        let radius = S::lit(1e-8);
        let p = z + x * radius;
        let far = rotate_to_distance(z, p, p, S::TWO * radius);
        assert_eq!((far.fit(), far.get(0), far.len()), (Fit::Exact, Some(S::PI), 1));
        let beyond = rotate_to_distance(z, p, p, S::lit(3.0) * radius);
        assert_eq!((beyond.fit(), beyond.get(0)), (Fit::LeastSquares, Some(S::PI)));
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn sp3_a_fixed_point_allows_rounding_in_the_distance() {
    let (x, z) = (Vec3::<f64>::unit(0), Vec3::unit(2));
    for length in [1.0, 1e-200, 1e200] {
        let roots = rotate_to_distance(z, z * length, x * length, 2.0_f64.sqrt() * length);
        assert_eq!((roots.fit(), roots.get(0), roots.len()), (Fit::Exact, Some(0.0), 1));
    }
}

#[test]
fn sp4_scaling_the_plane_keeps_both_crossings_and_the_closest_angle() {
    fn check<S: Scalar>() {
        let (x, z) = (Vec3::<S>::unit(0), Vec3::unit(2));
        for scale in [S::lit(1e-8), S::ONE, S::MIN_POSITIVE, S::MAX * S::HALF] {
            let h = x * scale;
            let roots = rotate_into_plane(h, z, x, S::ZERO);
            assert_eq!((roots.fit(), roots.len()), (Fit::Exact, 2));
            for angle in [-S::HALF * S::PI, S::HALF * S::PI] {
                assert!(roots.iter().any(|theta| theta == angle));
            }
            let beyond = rotate_into_plane(h, z, x, -S::TWO * scale);
            assert_eq!((beyond.fit(), beyond.get(0)), (Fit::LeastSquares, Some(S::PI)));
            let axial = rotate_into_plane(h, z, z, scale);
            assert_eq!((axial.fit(), axial.get(0)), (Fit::LeastSquares, Some(S::ZERO)));
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn solution_counts_follow_the_geometry() {
    let (x, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0));
    // SP4: a unit circle in the xy plane meets x = d twice, once when tangent, never beyond.
    assert_eq!(rotate_into_plane(x, z, x, 0.5).len(), 2);
    let tangent = rotate_into_plane(x, z, x, 1.0);
    assert_eq!((tangent.len(), tangent.fit()), (1, Fit::Exact));
    let beyond = rotate_into_plane(x, z, x, 1.5);
    assert_eq!((beyond.len(), beyond.fit()), (1, Fit::LeastSquares));
    // SP1: a point on the axis is fixed by every angle.
    assert_eq!(rotate_onto(z, z * 2.0, z * 2.0), (0.0, Fit::Exact));
    // SP2: two great circles cross twice; two fixed points that differ never meet.
    let y = v3(0.0, 1.0, 0.0);
    let crossing = rotate_both_onto(x, z, y, z);
    assert_eq!((crossing.len(), crossing.fit()), (2, Fit::Exact));
    let missing = rotate_both_onto(z, z, x, x);
    assert_eq!((missing.len(), missing.fit()), (1, Fit::LeastSquares));
}

// ---- Arms -----------------------------------------------------------------------------------

fn check_inverts<F>(
    chain: &Chain<f64, 6>,
    q: &Vector<f64, 6>,
    solve: F,
) -> Result<usize, TestCaseError>
where
    F: Fn(&Se3<f64>) -> liebe::kinematics::analytic::Solutions<Vector<f64, 6>, 8>,
{
    let target = chain.forward(q);
    let solutions = solve(&target);
    prop_assert_eq!(solutions.fit(), Fit::Exact);
    // Two six-joint sweeps, decomposition and matrix conversion, each
    // at about 64ε on the scale of the tool reach.
    let budget = 256.0 * f64::EPSILON * (1.0 + target.translation().norm());
    for s in solutions.iter() {
        assert_close!(chain.forward(&s).to_matrix(), target.to_matrix(), budget, "joints {s:?}");
    }
    prop_assert!(solutions.iter().any(|s| same_joints(&s, q)), "q = {q:?} not found");
    Ok(solutions.len())
}

proptest! {
    // Random joints land near singularities often enough that the default reject budget
    // runs out at high case counts.
    #![proptest_config(ProptestConfig { cases: 512, max_global_rejects: 1 << 16, ..ProptestConfig::default() })]

    #[test]
    fn ur5_ik_returns_every_configuration(q in joints()) {
        let chain = ur5();
        prop_assume!(chain.kinematics(&q).manipulability() > 1e-3);
        let solver = ThreeParallel::new(&chain).unwrap();
        check_inverts(&chain, &q, |t| solver.solve(t))?;
    }

    #[test]
    fn spherical_wrist_ik_returns_every_configuration(q in joints()) {
        let chain = industrial();
        prop_assume!(chain.kinematics(&q).manipulability() > 1e-3);
        let solver = SphericalWrist::new(&chain).unwrap();
        check_inverts(&chain, &q, |t| solver.solve(t))?;
    }

    #[test]
    fn dls_converges_to_one_of_the_analytic_solutions(q in joints(), noise in proptest::array::uniform6(-0.2..0.2f64)) {
        let chain = ur5();
        prop_assume!(chain.kinematics(&q).manipulability() > 1e-3);
        let target = chain.forward(&q);
        let mut guess = q + Vector(noise);
        let report = chain.solve_ik(&target, &mut guess, &IkOptions::default());
        prop_assume!(report.converged());
        let solutions = ThreeParallel::new(&chain).unwrap().solve(&target);
        prop_assert!(solutions.iter().any(|s| same_joints(&s, &guess)));
    }
}

#[test]
fn generic_poses_have_eight_solutions() {
    let q = Vector([0.3, -0.8, 1.1, 0.4, -0.9, 0.6]);
    let ur5 = ur5();
    assert_eq!(ThreeParallel::new(&ur5).unwrap().solve(&ur5.forward(&q)).len(), 8);
    let arm = industrial();
    assert_eq!(SphericalWrist::new(&arm).unwrap().solve(&arm.forward(&q)).len(), 8);
}

#[test]
fn unreachable_targets_get_the_closest_configurations() {
    let ur5 = ur5();
    let far = Se3::new(So3::IDENTITY, v3(3.0, 1.0, 0.5));
    let solutions = ThreeParallel::new(&ur5).unwrap().solve(&far);
    assert_eq!(solutions.fit(), Fit::LeastSquares);
    assert!(!solutions.is_empty());
    assert!(solutions.iter().all(|q| q.iter().all(|x| x.is_finite())));

    let arm = industrial();
    let solutions = SphericalWrist::new(&arm).unwrap().solve(&far);
    assert_eq!(solutions.fit(), Fit::LeastSquares);
    assert!(solutions.iter().all(|q| q.iter().all(|x| x.is_finite())));
}

#[test]
fn solvers_check_the_axis_structure() {
    assert_eq!(SphericalWrist::new(&ur5()).unwrap_err(), StructureError::NotIntersecting(4, 5));
    assert_eq!(ThreeParallel::new(&industrial()).unwrap_err(), StructureError::NotParallel(1, 3));
    let mut screws = *ur5().screws();
    screws[2] = Screw::prismatic(v3(1.0, 0.0, 0.0));
    let slider = Chain::new(screws, ur5().home());
    assert_eq!(ThreeParallel::new(&slider).unwrap_err(), StructureError::NotRevolute(2));
}

#[test]
fn f32_solutions_reproduce_the_pose() {
    let cast = |s: &Screw<f64>| {
        Screw::new(Vector(s.v().0.map(|x| x as f32)), Vector(s.omega().0.map(|x| x as f32)))
    };
    let chain = ur5();
    let home = chain.home().to_matrix();
    let rotation = So3::from_matrix(&Matrix::from_fn(|i, j| home[i][j] as f32));
    let translation = Vec3::new(home[0][3] as f32, home[1][3] as f32, home[2][3] as f32);
    let chain32 = Chain::new(chain.screws().map(|s| cast(&s)), Se3::new(rotation, translation));
    let q = Vector([0.3f32, -0.8, 1.1, 0.4, -0.9, 0.6]);
    let target = chain32.forward(&q);
    let solutions = ThreeParallel::new(&chain32).unwrap().solve(&target);
    assert_eq!(solutions.len(), 8);
    // As above, two sweeps and the angular and matrix decompositions.
    let budget = 256.0 * f32::EPSILON * (1.0 + target.translation().norm());
    for s in solutions.iter() {
        assert_close!(chain32.forward(&s).to_matrix(), target.to_matrix(), budget);
    }
}

/// Solution counts, accuracy and speed over many random poses.
///
/// `cargo test --release -p liebe --test kinematics_analytic -- --ignored --nocapture`
#[test]
#[ignore = "timing report"]
fn analytic_ik_measures_pose_recovery_and_compares_runtime_with_dls() {
    use std::time::Instant;

    fn report(name: &str, chain: &Chain<f64, 6>, solve: impl Fn(&Se3<f64>) -> usize) {
        let configurations: Vec<_> = (0..20_000u32)
            .map(|i| {
                let t = f64::from(i);
                Vector::from_fn(|j| ((t * 0.37 + j as f64 * 1.3).sin() * (t * 0.11).cos()) * PI)
            })
            .collect();
        let poses: Vec<_> = configurations.iter().map(|q| chain.forward(q)).collect();

        let start = Instant::now();
        let found: usize = poses.iter().map(|pose| core::hint::black_box(solve(pose))).sum();
        let analytic = start.elapsed() / poses.len() as u32;

        let start = Instant::now();
        let mut converged = 0;
        for (pose, q) in poses.iter().zip(&configurations) {
            let mut guess = *q + Vector([0.2; 6]);
            let options = IkOptions::default();
            converged += usize::from(chain.solve_ik(pose, &mut guess, &options).converged());
        }
        let dls = start.elapsed() / poses.len() as u32;
        println!(
            "{name}: analytic {analytic:?}/pose, {:.2} solutions/pose; \
             DLS from +0.2 rad {dls:?}/pose, {converged}/{} converged",
            found as f64 / poses.len() as f64,
            poses.len(),
        );
    }

    fn accuracy(
        name: &str,
        chain: &Chain<f64, 6>,
        solve: impl Fn(&Se3<f64>) -> Vec<Vector<f64, 6>>,
    ) {
        let mut histogram = [0usize; 9];
        let (mut worst, mut missed, mut tested) = (0.0f64, 0, 0);
        for i in 0..20_000u32 {
            let t = f64::from(i);
            let q =
                Vector::from_fn(|j| ((t * 0.53 + j as f64 * 0.7).sin() * (t * 0.07).cos()) * PI);
            if chain.kinematics(&q).manipulability() < 1e-3 {
                continue;
            }
            tested += 1;
            let target = chain.forward(&q);
            let solutions = solve(&target);
            histogram[solutions.len()] += 1;
            for s in &solutions {
                worst = Vector([worst, pose_gap(&chain.forward(s), &target)]).max_abs();
            }
            missed += usize::from(!solutions.iter().any(|s| same_joints(s, &q)));
        }
        println!(
            "{name}: {tested} poses, counts {histogram:?}, worst pose error {worst:.1e}, \
             original q missed {missed} times"
        );
    }

    let ur5 = ur5();
    let three = ThreeParallel::new(&ur5).unwrap();
    report("UR5", &ur5, |t| three.solve(t).len());
    accuracy("UR5", &ur5, |t| three.solve(t).iter().collect());

    let arm = industrial();
    let wrist = SphericalWrist::new(&arm).unwrap();
    report("spherical wrist", &arm, |t| wrist.solve(t).len());
    accuracy("spherical wrist", &arm, |t| wrist.solve(t).iter().collect());
}

// ---- Quartic roots --------------------------------------------------------------------------

/// The ascending coefficients of `lead · Π (t − rᵢ)`.
fn polynomial(lead: f64, roots: &[f64]) -> [f64; 5] {
    let mut c = [0.0; 5];
    c[0] = lead;
    for (n, &r) in roots.iter().enumerate() {
        for i in (1..=n + 1).rev() {
            c[i] = c[i - 1] - r * c[i];
        }
        c[0] *= -r;
    }
    c
}

#[track_caller]
fn assert_roots(found: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(found.len(), expected.len(), "found {found:?}, expected {expected:?}");
    for (&f, &e) in found.iter().zip(expected) {
        // The bracket solver stops at one ulp of max(1, |t|).
        let scale = liebe::linalg::max_abs([1.0, e]);
        assert_close!(f, e, tol * scale, "found {found:?}, expected {expected:?}");
    }
}

#[test]
fn quartic_roots_match_known_factorizations() {
    // For these simple roots allow 32ε for expansion, Horner evaluation
    // and refinement. A linear polynomial needs one product and division.
    let budget = 32.0 * f64::EPSILON;
    let cases: [(&[f64], f64); 6] = [
        (&[-2.0, -0.5, 1.0, 3.0], budget),
        (&[-1e-3, 1e-3, 2.0, 1e3], budget),
        (&[0.0, 0.25, 0.5], budget),
        (&[-7.0], 2.0 * f64::EPSILON),
        (&[1e-8, 2e-8, 3.0, 4.0], budget),
        (&[-1.5, -0.1, 0.0, 1.5], budget),
    ];
    for (roots, tol) in cases {
        for lead in [1.0, -3.5, 1e-4] {
            let found: Vec<f64> = real_roots(polynomial(lead, roots)).iter().collect();
            assert_roots(&found, roots, tol);
        }
    }
}

#[test]
fn repeated_roots_are_reported_once_and_accurately() {
    // At multiplicity m, p(r + δ) starts at δᵐ, so coefficient errors
    // of order ε move the recovered root by order ε^(1/m).
    let found: Vec<f64> = real_roots(polynomial(1.0, &[1.0, 1.0, -2.0, 3.0])).iter().collect();
    assert_roots(&found, &[-2.0, 1.0, 3.0], f64::EPSILON.sqrt());
    let found: Vec<f64> = real_roots(polynomial(2.0, &[0.5, 0.5, 0.5, -1.0])).iter().collect();
    assert_roots(&found, &[-1.0, 0.5], f64::EPSILON.cbrt());
    let found: Vec<f64> = real_roots(polynomial(1.0, &[0.3, 0.3, 0.3, 0.3])).iter().collect();
    assert_roots(&found, &[0.3], f64::EPSILON.sqrt().sqrt());
}

#[test]
fn near_repeated_roots_stay_apart_when_rounding_allows() {
    let gap = 1e-4;
    let roots = [-2.0, 1.0, 1.0 + gap, 3.0];
    let found: Vec<f64> = real_roots(polynomial(1.0, &roots)).iter().collect();
    // The nearby factor reduces |p′(r)| by a factor of gap.
    assert_roots(&found, &roots, 32.0 * f64::EPSILON / gap);
}

#[test]
fn polynomials_without_real_roots_have_none() {
    // (t² + 1)(t² + 4) and (t² + 1)².
    assert!(real_roots([4.0, 0.0, 5.0, 0.0, 1.0]).is_empty());
    assert!(real_roots([1.0, 0.0, 2.0, 0.0, 1.0]).is_empty());
    assert!(real_roots([0.0; 5]).is_empty());
}

proptest! {
    #[test]
    fn quartic_roots_are_roots(c in proptest::array::uniform5(-10.0..10.0f64)) {
        prop_assume!(c[4].abs() > 1e-3);
        let size = |t: f64| c.iter().rev().fold(0.0, |acc, ci: &f64| acc * t.abs() + ci.abs());
        let value = |t: f64| c.iter().rev().fold(0.0, |acc, ci| acc * t + ci);
        let found: Vec<f64> = real_roots(c).iter().collect();
        for w in found.windows(2) {
            prop_assert!(w[0] < w[1], "not ascending: {found:?}");
        }
        for t in found {
            // Allow the 16ε contact test plus two four-stage Horner evaluations.
            assert_close!(value(t), 0.0, 32.0 * f64::EPSILON * size(t), "root {t}");
        }
    }
}

// ---- SP5, SP6 -------------------------------------------------------------------------------

// A tangency can move a root by √(2·16ε). Dividing by two transverse
// radii during elimination can amplify that error twice.
const MIN_RADIUS: f64 = 0.1;

fn projected_angle_budget() -> f64 {
    6.0 * f64::EPSILON.sqrt() / MIN_RADIUS.squared()
}

proptest! {
    #[test]
    fn sp5_closes_the_three_rotations(
        k in [unit(), unit(), unit()],
        p in [point(1.5), point(1.5), point(1.5)],
        theta in [angle(), angle(), angle()],
    ) {
        let [k1, k2, k3] = k;
        let [p1, p2, p3] = p;
        prop_assume!(k2.cross(&k1).norm() > 0.1 && k2.cross(&k3).norm() > 0.1);
        prop_assume!((p1 - k1 * k1.dot(&p1)).norm() > MIN_RADIUS);
        prop_assume!((p3 - k3 * k3.dot(&p3)).norm() > MIN_RADIUS);
        let right = |t: [f64; 3]| rotate(k2, t[1], p2 + rotate(k3, t[2], p3));
        let p0 = right(theta) - rotate(k1, theta[0], p1);
        let solutions = rotate_three_onto(p0, k1, p1, k2, p2, k3, p3);
        prop_assert_eq!(solutions.fit(), Fit::Exact);
        prop_assert!(solutions.len() <= 4);
        // SP5 accepts a tangency to √ε times one plus the point radius.
        let scale = 1.0 + p2.norm() + p3.norm();
        for t in solutions.iter() {
            let miss = (p0 + rotate(k1, t[0], p1) - right(t)).norm();
            assert_close!(miss, 0.0, f64::EPSILON.sqrt() * scale, "angles {t:?}");
        }
        let budget = projected_angle_budget();
        prop_assert!(
            solutions.iter().any(|t| (0..3).all(|i| angle_gap(t[i], theta[i]) < budget)),
            "{solutions:?} misses {theta:?}"
        );
    }

    #[test]
    fn sp6_meets_both_planes(
        h in [unit(), unit(), unit(), unit()],
        k in [unit(), unit()],
        p in [point(1.5), point(1.5), point(1.5), point(1.5)],
        theta in [angle(), angle()],
    ) {
        let k = [k[0], k[1], k[0], k[1]];
        prop_assume!((0..4).all(|i| (p[i] - k[i] * k[i].dot(&p[i])).norm() > MIN_RADIUS));
        let lhs = |t: (f64, f64)| {
            let term = |i: usize, a: f64| h[i].dot(&rotate(k[i], a, p[i]));
            [term(0, t.0) + term(1, t.1), term(2, t.0) + term(3, t.1)]
        };
        let d = lhs((theta[0], theta[1]));
        let solutions = rotate_pairs_into_planes(h, k, p, d);
        prop_assume!(!solutions.is_empty());
        prop_assert_eq!(solutions.fit(), Fit::Exact);
        // Each height sums two unit-normal projections of the circles.
        let scale = 1.0 + 2.0 * 1.5 * 3.0_f64.sqrt();
        for t in solutions.iter() {
            assert_close!(Vector(lhs(t)), Vector(d), f64::EPSILON.sqrt() * scale, "angles {t:?}");
        }
        let budget = projected_angle_budget();
        prop_assert!(
            solutions.iter().any(|(a, b)| {
                angle_gap(a, theta[0]) < budget && angle_gap(b, theta[1]) < budget
            }),
            "{solutions:?} misses {theta:?}"
        );
    }
}

#[test]
fn sp5_out_of_reach_returns_the_closest_configuration() {
    let (x, y, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    // |x₁| ≤ 0.5 + 1 but |x₃| ≥ 10 − 1: the circles can never be turned onto each other.
    let solutions = rotate_three_onto(x * 0.5, z, x, y, x * 10.0, x, y);
    assert_eq!(solutions.fit(), Fit::LeastSquares);
    assert_eq!(solutions.len(), 1);
    assert!(solutions.iter().all(|t| t.iter().all(|a| a.is_finite())));
}

#[test]
fn sp6_a_small_circle_still_meets_the_segment_twice() {
    fn check<S: Scalar>() {
        let (x, y, z) = (Vec3::<S>::unit(0), Vec3::unit(1), Vec3::unit(2));
        // cos θ + d cos φ = d and cos θ + d sin φ = 0 give φ = 0 or −π/2.
        let d = S::lit(1e-4);
        let roots = rotate_pairs_into_planes([x; 4], [z; 4], [x, x * d, x, -y * d], [d, S::ZERO]);
        assert_eq!((roots.fit(), roots.len()), (Fit::Exact, 4));
        // The pair of harmonic solves and evaluation cost a few ulps each.
        let budget = S::lit(32.0) * S::EPSILON;
        for (theta, phi) in roots {
            let heights = Vector([theta.cos() + d * phi.cos(), theta.cos() + d * phi.sin()]);
            assert_close!(heights, Vector([d, S::ZERO]), budget.to_f64());
        }
        for phi in [S::ZERO, -S::HALF * S::PI] {
            for sign in [-S::ONE, S::ONE] {
                assert!(roots.iter().any(|(t, p)| t * sign > S::ZERO && (p - phi).abs() <= budget));
            }
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn sp6_subtracting_near_parallel_planes_recovers_the_sine() {
    let (x, y, z) = (Vec3::<f64>::unit(0), Vec3::unit(1), Vec3::unit(2));
    let delta = 2.0_f64.powi(-25);
    let solve = |s| {
        rotate_pairs_into_planes([x, x, x, x + y * delta], [z; 4], [x; 4], [1., 1. + delta * s])
    };
    // The rows differ only by δ sin φ = δ s, with exact binary coefficients.
    for s in [0.0, 0.5] {
        let roots = solve(s);
        assert_eq!((roots.fit(), roots.len()), (Fit::Exact, 2));
        for (theta, phi) in roots {
            // A harmonic solve and two trig evaluations on the unit circle.
            assert_close!(theta.cos() + phi.cos(), 1.0, 16.0 * f64::EPSILON);
            assert_close!(phi.sin(), s, 16.0 * f64::EPSILON);
        }
    }
    assert_eq!(solve(1.0).fit(), Fit::Exact);
    assert_eq!(solve(1.5).fit(), Fit::LeastSquares);
}

#[test]
fn sp6_checks_both_planes_after_ellipse_elimination() {
    let (x, y, z) = (Vec3::<f64>::unit(0), Vec3::unit(1), Vec3::unit(2));
    let (t, p) = (0.72_f64, -0.3_f64);
    // The larger ellipse changes sides as d² crosses e.
    let e = 1e-10;
    for d in [1e-4, 1e-8] {
        let heights = |a: f64, b: f64| [a.cos() + d * b.cos(), a.cos() + e * a.sin() + d * b.sin()];
        let target = heights(t, p);
        let roots = rotate_pairs_into_planes([x; 4], [z; 4], [x, x * d, x - y * e, -y * d], target);
        assert_eq!((roots.fit(), roots.len()), (Fit::Exact, 4));
        for (theta, phi) in roots {
            for (actual, expected) in heights(theta, phi).into_iter().zip(target) {
                // Residual in the original planes after correcting the quartic roots.
                assert_close!(actual, expected, 64.0 * f64::EPSILON);
            }
        }
        // One ulp on the target perturbs φ by order ε/d.
        assert!(
            roots.iter().any(|(a, b)| angle_gap(t, a) + angle_gap(p, b) <= 32.0 * f64::EPSILON / d)
        );
    }
}

#[test]
fn sp6_degenerate_when_neither_angle_is_pinned() {
    // Rotating about h itself never changes hᵀR p: no equation depends on either angle.
    let z = v3(0.0, 0.0, 1.0);
    let p = v3(1.0, 0.0, 0.0);
    let solutions = rotate_pairs_into_planes([z; 4], [z; 4], [p; 4], [0.0, 0.0]);
    assert!(solutions.is_empty());
    assert_eq!(solutions.fit(), Fit::LeastSquares);
}

#[test]
fn sp5_recovers_the_generating_angles_in_f32() {
    let (x, y, z) =
        (Vec3::new(1.0f32, 0.0, 0.0), Vec3::new(0.0f32, 1.0, 0.0), Vec3::new(0.0f32, 0.0, 1.0));
    let r = |k: Vec3<f32>, t: f32, p: Vec3<f32>| So3::from_axis_angle(k, t) * p;
    let (p1, p2, p3) = (x + y * 0.3, z * 0.4 + x * 0.2, y + z * 0.5);
    let theta = [0.7f32, -1.1, 2.3];
    let p0 = r(y, theta[1], p2 + r(x, theta[2], p3)) - r(z, theta[0], p1);
    let solutions = rotate_three_onto(p0, z, p1, y, p2, x, p3);
    // The three rotations and quartic elimination each take tens of ulps.
    let budget = 256.0 * f32::EPSILON * Vector(theta).norm();
    assert!(
        solutions.iter().any(|t| (Vector(t) - Vector(theta)).max_abs() < budget),
        "{solutions:?}"
    );
}

#[test]
fn sp6_recovers_both_orders_of_two_unit_phasors_in_f32() {
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    // Two unit vectors with a given nonzero sum are unique up to permutation.
    let (a, b) = (0.7_f32, -1.1_f32);
    let target = [a.cos() + b.cos(), a.sin() + b.sin()];
    let roots = rotate_pairs_into_planes([x, x, y, y], [z; 4], [x; 4], target);
    assert_eq!((roots.fit(), roots.len()), (Fit::Exact, 2));
    // The angle difference is close to π/2, so the two height projections
    // and their angular inversion cost only a few dozen ulps on unit circles.
    let budget = 64.0 * f32::EPSILON;
    for expected in [Vector([a, b]), Vector([b, a])] {
        assert!(roots.iter().any(|(u, v)| (Vector([u, v]) - expected).max_abs() < budget));
    }
}
