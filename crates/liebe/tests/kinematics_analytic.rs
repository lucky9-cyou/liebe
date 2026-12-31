//! Closed-form IK: every subproblem solves its equation, and both arm solvers invert forward
//! kinematics completely.

use core::f64::consts::PI;

use liebe::kinematics::analytic::{
    Fit, SphericalWrist, Structure, ThreeParallel, rotate_both_onto, rotate_into_plane,
    rotate_onto, rotate_to_distance,
};
use liebe::kinematics::{Chain, IkOptions, Screw};
use liebe_core::{Matrix, Se3, So3, Vec3, Vector};
use proptest::prelude::*;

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

fn same_joints(a: &Vector<f64, 6>, b: &Vector<f64, 6>, tol: f64) -> bool {
    (0..6).all(|i| angle_gap(a[i], b[i]) < tol)
}

fn pose_gap(a: &Se3<f64>, b: &Se3<f64>) -> f64 {
    (a.matrix() - b.matrix()).max_abs()
}

/// The UR5 in its zero configuration (Lynch & Park, *Modern Robotics*, Example 4.5).
fn ur5() -> Chain<f64, 6> {
    let (w1, w2, l1, l2, h1, h2) = (0.109, 0.082, 0.425, 0.392, 0.089, 0.095);
    let (y, z) = (v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let screws = [
        Screw::revolute(z, v3(0.0, 0.0, 0.0)),
        Screw::revolute(y, v3(0.0, 0.0, h1)),
        Screw::revolute(y, v3(l1, 0.0, h1)),
        Screw::revolute(y, v3(l1 + l2, 0.0, h1)),
        Screw::revolute(-z, v3(l1 + l2, w1, 0.0)),
        Screw::revolute(y, v3(l1 + l2, 0.0, h1 - h2)),
    ];
    let r = So3::from_matrix(&Matrix([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]));
    Chain::new(screws, Se3::from_rotation_translation(r, v3(l1 + l2, w1 + w2, h1 - h2)))
}

/// An industrial arm with a shoulder offset, an elbow offset, a lateral offset along the
/// parallel axes, and a spherical wrist (KUKA/ABB/PUMA layout).
fn industrial() -> Chain<f64, 6> {
    let (a1, d1, a2, a3, d4, lateral, d6) = (0.15, 0.5, 0.7, 0.1, 0.6, 0.12, 0.08);
    let (x, y, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let wrist = v3(a1 + d4, lateral, d1 + a2 + a3);
    let screws = [
        Screw::revolute(z, v3(0.0, 0.0, 0.0)),
        Screw::revolute(y, v3(a1, 0.0, d1)),
        Screw::revolute(y, v3(a1, lateral, d1 + a2)),
        Screw::revolute(x, wrist),
        Screw::revolute(y, wrist),
        Screw::revolute(x, wrist),
    ];
    let tool = So3::from_axis_angle(v3(0.3, -0.5, 1.0), 0.7);
    Chain::new(screws, Se3::from_rotation_translation(tool, wrist + x * d6))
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
        prop_assume!((p - k * k.dot(&p)).norm() > 1e-3);
        let (found, fit) = rotate_onto(k, p, rotate(k, theta, p));
        prop_assert_eq!(fit, Fit::Exact);
        prop_assert!(angle_gap(found, theta) < 1e-10);
    }

    #[test]
    fn sp1_off_the_circle_is_least_squares(k in unit(), p in point(2.0), theta in angle()) {
        prop_assume!((p - k * k.dot(&p)).norm() > 1e-3);
        let target = rotate(k, theta, p) + k * 0.1;
        let (found, fit) = rotate_onto(k, p, target);
        prop_assert_eq!(fit, Fit::LeastSquares);
        prop_assert!(angle_gap(found, theta) < 1e-10, "moving along the axis keeps the angle");
    }

    #[test]
    fn sp2_finds_both_crossings(
        k1 in unit(), k2 in unit(), p2 in point(2.0), t1 in angle(), t2 in angle(),
    ) {
        prop_assume!(k1.cross(&k2).norm() > 0.1 && p2.norm() > 0.1);
        let p1 = rotate(k1, -t1, rotate(k2, t2, p2));
        let solutions = rotate_both_onto(k1, p1, k2, p2);
        prop_assert_eq!(solutions.fit(), Fit::Exact);
        for (a, b) in solutions.iter() {
            prop_assert!((rotate(k1, a, p1) - rotate(k2, b, p2)).norm() < 1e-9);
        }
        prop_assert!(solutions.iter().any(|(a, b)| angle_gap(a, t1) + angle_gap(b, t2) < 1e-7));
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
            prop_assert!(((rotate(k, t, p1) - p2).norm() - d).abs() < 1e-8);
        }
        prop_assert!(solutions.iter().any(|t| angle_gap(t, theta) < 1e-6));
    }

    #[test]
    fn sp3_out_of_reach_takes_the_closest_angle(k in unit(), p1 in point(2.0), p2 in point(2.0)) {
        prop_assume!((p1 - k * k.dot(&p1)).norm() > 1e-2);
        let far = p1.norm() + p2.norm() + 1.0;
        let solutions = rotate_to_distance(k, p1, p2, far);
        prop_assert_eq!(solutions.fit(), Fit::LeastSquares);
        prop_assert_eq!(solutions.len(), 1);
        let best = (rotate(k, solutions.get(0).unwrap(), p1) - p2).norm();
        for i in 0..64 {
            let t = -PI + 2.0 * PI * f64::from(i) / 64.0;
            prop_assert!((rotate(k, t, p1) - p2).norm() <= best + 1e-12);
        }
    }

    #[test]
    fn sp4_lands_on_the_plane(k in unit(), h in unit(), p in point(2.0), theta in angle()) {
        prop_assume!((p - k * k.dot(&p)).norm() > 1e-2 && h.cross(&k).norm() > 1e-2);
        let d = h.dot(&rotate(k, theta, p));
        let solutions = rotate_into_plane(h, k, p, d);
        prop_assert_eq!(solutions.fit(), Fit::Exact);
        for t in solutions.iter() {
            prop_assert!((h.dot(&rotate(k, t, p)) - d).abs() < 1e-9);
        }
        prop_assert!(solutions.iter().any(|t| angle_gap(t, theta) < 1e-6));
    }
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
    for s in solutions.iter() {
        prop_assert!(pose_gap(&chain.forward(&s), &target) < 1e-9, "{s:?} misses the pose");
    }
    prop_assert!(solutions.iter().any(|s| same_joints(&s, q, 1e-6)), "q = {q:?} not found");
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
        prop_assume!(report.converged);
        let solutions = ThreeParallel::new(&chain).unwrap().solve(&target);
        prop_assert!(solutions.iter().any(|s| same_joints(&s, &guess, 1e-6)));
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
    let far = Se3::from_rotation_translation(So3::IDENTITY, v3(3.0, 1.0, 0.5));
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
    assert_eq!(SphericalWrist::new(&ur5()).unwrap_err(), Structure::NotIntersecting(4, 5));
    assert_eq!(ThreeParallel::new(&industrial()).unwrap_err(), Structure::NotParallel(1, 3));
    let mut screws = *ur5().screws();
    screws[2] = Screw::prismatic(v3(1.0, 0.0, 0.0));
    let slider = Chain::new(screws, ur5().home());
    assert_eq!(ThreeParallel::new(&slider).unwrap_err(), Structure::NotRevolute(2));
}

#[test]
fn f32_solutions_reproduce_the_pose() {
    let cast = |s: &Screw<f64>| {
        let v = s.0;
        Screw(Vector::from_fn(|i| v[i] as f32))
    };
    let chain = ur5();
    let home = chain.home().matrix();
    let rotation = So3::from_matrix(&Matrix::from_fn(|i, j| home[i][j] as f32));
    let translation = Vec3::new(home[0][3] as f32, home[1][3] as f32, home[2][3] as f32);
    let chain32 = Chain::new(
        chain.screws().map(|s| cast(&s)),
        Se3::from_rotation_translation(rotation, translation),
    );
    let q = Vector([0.3f32, -0.8, 1.1, 0.4, -0.9, 0.6]);
    let target = chain32.forward(&q);
    let solutions = ThreeParallel::new(&chain32).unwrap().solve(&target);
    assert_eq!(solutions.len(), 8);
    for s in solutions.iter() {
        assert!((chain32.forward(&s).matrix() - target.matrix()).max_abs() < 2e-4);
    }
}

/// Solution counts, accuracy and speed over many random poses.
///
/// `cargo test --release -p liebe --test kinematics_analytic -- --ignored --nocapture`
#[test]
#[ignore = "timing report"]
fn analytic_ik_report() {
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
            converged += usize::from(chain.solve_ik(pose, &mut guess, &options).converged);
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
                worst = worst.max(pose_gap(&chain.forward(s), &target));
            }
            missed += usize::from(!solutions.iter().any(|s| same_joints(s, &q, 1e-6)));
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
