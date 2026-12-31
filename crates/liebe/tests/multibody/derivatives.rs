//! Torque derivatives against perturbed RNEA, CRBA and a pendulum's closed form.

use liebe::numeric::central_difference;
use proptest::prelude::*;

use super::{
    Link, Matrix, Multibody, Rng, Scalar, Screw, Se3, SpatialInertia, Tree, Vec3, Vector, Wrench,
    arm7_model, max_abs, max_diff, tree30_model,
};

/// Richardson extrapolation cancels the quadratic error of the central difference.
fn check_block<const N: usize>(
    block: &str,
    analytic: &Matrix<f64, N, N>,
    tau: &Vector<f64, N>,
    mut perturbed: impl FnMut(Vector<f64, N>) -> Vector<f64, N>,
) {
    let h = 1.0 / 1024.0;
    let fine = central_difference(&mut perturbed, h);
    let coarse = central_difference(perturbed, 2.0 * h);
    let reference = (fine * 4.0 - coarse) * (1.0 / 3.0);
    // O(h⁴) truncation plus O(ε/h) cancellation across up to 30 links in both passes.
    let scale = 1.0 + max_abs(&tau.0) + reference.max_abs();
    let tolerance = 64.0 * (h.powi(4) + f64::EPSILON / h) * scale;
    let error = (*analytic - reference).max_abs();
    assert!(error <= tolerance, "{block}: {error} > {tolerance}");
}

fn check_derivatives<const N: usize>(model: &Multibody<f64>, rng: &mut Rng) {
    let mut ws = model.workspace();
    let mut tau = Vector::<_, N>([f64::NAN; N]);
    let mut dq = Matrix([[f64::NAN; N]; N]);
    let (mut dqd, mut dqdd) = (dq, dq);
    for loaded in [true, false] {
        let q = Vector::from_fn(|_| rng.next() * 3.0);
        let qd = Vector::from_fn(|_| rng.next() * 2.0);
        let qdd = Vector::from_fn(|_| rng.next() * 5.0);
        let loads: [Wrench<Link>; N] =
            core::array::from_fn(|_| Wrench::from_load(rng.vec3(3.0), rng.vec3(2.0)));
        let external = loaded.then_some(loads.as_slice());
        model.inverse_dynamics_derivatives_into(
            &mut ws,
            &q.0,
            &qd.0,
            &qdd.0,
            external,
            &mut tau.0,
            dq.as_flattened_mut(),
            dqd.as_flattened_mut(),
            dqdd.as_flattened_mut(),
        );
        let mut torque = |q: Vector<_, N>, qd: Vector<_, N>, qdd: Vector<_, N>| {
            let mut out = Vector::zeros();
            model.inverse_dynamics_into(&mut ws, &q.0, &qd.0, &qdd.0, external, &mut out.0);
            out
        };
        assert_eq!(tau, torque(q, qd, qdd));
        assert_eq!(dqdd.as_flattened(), model.mass_matrix(&q.0));
        check_block("q", &dq, &tau, |d| torque(q + d, qd, qdd));
        check_block("qd", &dqd, &tau, |d| torque(q, qd + d, qdd));
        check_block("qdd", &dqdd, &tau, |d| torque(q, qd, qdd + d));
    }
}

#[test]
fn all_blocks_match_differences_on_an_arm_and_a_mixed_tree() {
    let mut rng = Rng(18);
    check_derivatives::<7>(&arm7_model(), &mut rng);
    check_derivatives::<30>(&tree30_model(), &mut rng);
}

proptest! {
    #[test]
    fn derivatives_follow_joint_ancestry_in_random_forests(
        parents in any::<[u8; 6]>(), seed in 1..u64::MAX,
    ) {
        let mut rng = Rng(seed);
        let mut tree = Tree::new();
        for (i, index) in parents.into_iter().enumerate() {
            // Choosing i makes the next joint a new root. Siblings may be interleaved.
            let parent = tree.joint(usize::from(index) % (i + 1));
            let screw = match i % 3 {
                0 => Screw::revolute(rng.vec3(1.0), rng.vec3(1.0)),
                1 => Screw::prismatic(rng.vec3(1.0)),
                _ => Screw::helical(rng.vec3(1.0), rng.vec3(1.0), 0.2),
            };
            let home = Se3::new(rng.rotation(), rng.vec3(1.0));
            let _joint = tree.add(parent, screw, home).expect("only previous joints can be parents");
        }
        let inertias: [_; 6] = core::array::from_fn(|_| rng.inertia());
        let model = Multibody::new(&tree, &inertias, rng.vec3(10.0));
        check_derivatives::<6>(&model, &mut rng);
    }
}

fn check_pendulum<S: Scalar>() {
    let mut tree = Tree::new();
    let axis = Screw::revolute(Vec3::unit(2), Vec3::zeros());
    let _pivot = tree.add(None, axis, Se3::IDENTITY).expect("root");
    let bob = SpatialInertia::point(S::TWO, Vec3::unit(0) * S::HALF);
    let g = S::lit(9.81);
    let model = Multibody::new(&tree, &[bob], Vec3::unit(1) * -g);
    for q in [S::ZERO, S::HALF, S::PI * S::HALF, -S::PI] {
        let result = model.inverse_dynamics_derivatives(&[q], &[S::TWO], &[S::TWO]);
        // τ = mℓ² q̈ + mgℓ cos(q). Allow 16 ulp at the gravitational torque scale.
        let tolerance = S::lit(16.0) * S::EPSILON * g;
        assert!((result.tau()[0] - (S::ONE + g * q.cos())).abs() <= tolerance);
        assert!((result.dq()[0] + g * q.sin()).abs() <= tolerance);
        assert_eq!(result.dqd(), &[S::ZERO]);
        assert_eq!(result.dqdd(), &[S::HALF]);
    }
}

#[test]
fn pendulum_derivatives_match_the_closed_form_in_both_precisions() {
    check_pendulum::<f32>();
    check_pendulum::<f64>();
}

/// A sliding point mass with kinetic energy m(ṙ² + r²θ̇²)/2 and potential mgr sin θ.
fn check_polar_arm<S: Scalar>() {
    let mut tree = Tree::new();
    let hinge = Screw::revolute(Vec3::unit(2), Vec3::zeros());
    let shoulder = tree.add(None, hinge, Se3::IDENTITY).expect("root");
    let slide = Screw::prismatic(Vec3::unit(0));
    let _slide = tree.add(Some(shoulder), slide, Se3::IDENTITY).expect("child");
    let (m, g) = (S::TWO, S::lit(9.81));
    let inertias = [SpatialInertia::ZERO, SpatialInertia::point(m, Vec3::zeros())];
    let model = Multibody::new(&tree, &inertias, Vec3::unit(1) * -g);
    let (theta, r) = (S::lit(0.7), S::lit(0.875));
    let (omega, speed) = (S::lit(-1.25), S::lit(0.625));
    let alpha = S::TWO;
    let result =
        model.inverse_dynamics_derivatives(&[theta, r], &[omega, speed], &[alpha, -S::HALF]);

    let (sin, cos) = theta.sin_cos();
    let dq = Matrix([
        [-g * r * sin, S::TWO * (r * alpha + speed * omega) + g * cos],
        [g * cos, -omega.squared()],
    ]) * m;
    let dqd = Matrix([[r * speed, r * omega], [-r * omega, S::ZERO]]) * (S::TWO * m);
    let dqdd = Matrix::diagonal(&Vector([r.squared(), S::ONE])) * m;
    for (actual, expected) in [(result.dq(), dq), (result.dqd(), dqd), (result.dqdd(), dqdd)] {
        // Two placements and a wrench transport introduce a few dozen rounded operations.
        let tolerance = S::lit(32.0) * S::EPSILON * expected.max_abs();
        assert!(
            max_diff(actual, expected.as_flattened()) <= tolerance,
            "{actual:?} vs {expected:?}"
        );
    }
}

#[test]
fn mixed_joint_couplings_match_the_lagrangian_in_both_precisions() {
    check_polar_arm::<f32>();
    check_polar_arm::<f64>();
}

#[test]
fn nan_velocity_propagates_within_its_branch_and_leaves_mass_unchanged() {
    let mut tree = Tree::new();
    let axis = Screw::revolute(Vec3::unit(2), Vec3::zeros());
    let root = tree.add(None, axis, Se3::IDENTITY).expect("root");
    let _other = tree.add(None, axis, Se3::IDENTITY).expect("second root");
    let _child = tree.add(Some(root), axis, Se3::IDENTITY).expect("child");
    let bob = SpatialInertia::point(1.0, Vec3::unit(0));
    let model = Multibody::new(&tree, &[bob; 3], Vec3::unit(1));
    let q = [0.5; 3];
    let result = model.inverse_dynamics_derivatives(&q, &[0.0, 0.0, f64::NAN], &[0.0; 3]);
    assert!(result.tau()[0].is_nan());
    assert!(result.tau()[1].is_finite());
    assert!(result.tau()[2].is_nan());
    for block in [result.dq(), result.dqd()] {
        assert!(block[0].is_nan());
        assert!(block[4].is_finite());
        assert!(block[8].is_nan());
        for i in [1, 3, 5, 7] {
            assert_eq!(block[i], 0.0);
        }
    }
    assert_eq!(result.dqdd(), model.mass_matrix(&q));
}

#[test]
fn empty_model_has_empty_torques_and_jacobians() {
    let model = Multibody::<f64>::new(&Tree::new(), &[], Vec3::zeros());
    let result = model.inverse_dynamics_derivatives(&[], &[], &[]);
    assert!(result.tau().is_empty());
    assert!(result.dq().is_empty());
    assert!(result.dqd().is_empty());
    assert!(result.dqdd().is_empty());
}
