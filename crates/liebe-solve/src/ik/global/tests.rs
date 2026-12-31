use liebe::kinematics::Screw;
use liebe::numeric::central_difference;
use liebe::{LieGroup, So3, Vec3};
use proptest::prelude::*;

use super::*;

const X: Vec3<f64> = Vector([1.0, 0.0, 0.0]);
const Y: Vec3<f64> = Vector([0.0, 1.0, 0.0]);
const Z: Vec3<f64> = Vector([0.0, 0.0, 1.0]);
const WEIGHT: f64 = 0.7;

fn mixed_chain(centre: Vector<f64, 3>, radii: Vector<f64, 3>) -> Chain<f64, 3> {
    let screws =
        [Screw::revolute(Z, X), Screw::prismatic(X - Y), Screw::helical(Y + Z, X + Y, 0.2)];
    let home = Se3::new(So3::exp(X * 0.6), Y - X);
    Chain::new(screws, home).with_limits(centre - radii, centre + radii)
}

fn residual(chain: &Chain<f64, 3>, q: Vector<f64, 3>) -> Direction {
    let pose = chain.forward(&q).to_matrix();
    Matrix::from_fn(|i, j| {
        let x = pose[i][j] - f64::from(i == j);
        if j == 3 { x } else { x * WEIGHT }
    })
}

fn flat(matrix: Direction) -> Vector<f64, 12> {
    Vector::from_fn(|i| matrix[i / 4][i % 4])
}

#[test]
fn interval_centre_derivatives_match_independent_motor_differences() {
    let centre = Vector([1.2, -0.4, -0.8]);
    let h = Vector([0.5, 0.25, 1.0]);
    let chain = mixed_chain(centre, h);
    let problem = GlobalIk::try_new(&chain, &Se3::IDENTITY, WEIGHT).unwrap();
    let model = problem.envelope(problem.domain()).unwrap();
    // h ≈ ε^(1/3) balances cancellation and truncation in the independent differences.
    let numeric = central_difference(|d| flat(residual(&chain, centre + d)), 6e-6);
    let analytic = Matrix::<_, 12, 3>::from_fn(|i, j| flat(model.b[j].midpoint())[i] / h[j]);
    assert!((analytic - numeric).max_abs() < 3e-10);
}

proptest! {
    #[test]
    fn mixed_joint_envelope_contains_the_motor_product(
        centre in proptest::array::uniform3(-3.5..3.5_f64),
        h in proptest::array::uniform3(0.02..0.9_f64),
        x in proptest::array::uniform3(-1.0..=1.0_f64),
    ) {
        let chain = mixed_chain(Vector(centre), Vector(h));
        let problem = GlobalIk::try_new(&chain, &Se3::IDENTITY, WEIGHT).unwrap();
        let model = problem.envelope(problem.domain()).unwrap();
        let point = problem.domain().feasible(Vector(x));
        let actual = residual(&chain, point);
        let affine = (0..3).fold(model.a.midpoint(), |r, i| r + model.b[i].midpoint() * x[i]);
        prop_assert!(flat(actual - affine).norm() <= model.radius);
        let y = actual * 17.0;
        prop_assert!(model.lower_bound(&y).unwrap() <= flat(actual).norm());
    }
}

#[test]
fn verification_rejects_inflated_bounds_bad_partitions_and_infeasible_joints() {
    let chain = mixed_chain(Vector::zeros(), Vector([0.3; 3]));
    let problem = GlobalIk::try_new(&chain, &Se3::IDENTITY, WEIGHT).unwrap();
    let mut solution = problem.solve(0.0, 2).unwrap();
    assert_eq!(solution.splits(), 2);
    assert!(problem.verify(&solution));

    let lower = solution.lower;
    solution.lower = lower.next_up();
    assert!(!problem.verify(&solution));
    solution.lower = lower;

    let child = solution.witnesses[0].first_child.take();
    assert!(!problem.verify(&solution));
    solution.witnesses[0].first_child = child;

    let y = solution.witnesses[1].direction;
    solution.witnesses[1].direction[0][0] = f64::NAN;
    assert!(!problem.verify(&solution));
    solution.witnesses[1].direction = y;

    solution.joints[1] = 0.3_f64.next_up();
    solution.upper = problem.upper_bound(solution.joints).unwrap();
    assert!(!problem.verify(&solution));
}

#[test]
fn invalid_inputs_and_overflow_cannot_become_certificates() {
    let chain = Chain::new([Screw::prismatic(X)], Se3::IDENTITY);
    let target = Se3::IDENTITY;
    assert_eq!(GlobalIk::try_new(&chain, &target, 0.0).unwrap_err(), GlobalIkError::UnboundedJoint);
    let bounded = chain.with_limits(Vector([-1.0]), Vector([1.0]));
    let problem = GlobalIk::try_new(&bounded, &target, 0.0).unwrap();
    assert_eq!(problem.solve(-1.0, 0), Err(GlobalIkError::NegativeParameter));
    assert_eq!(
        GlobalIk::try_new(&bounded, &target, -1.0).unwrap_err(),
        GlobalIkError::NegativeParameter
    );
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(problem.solve(x, 1), Err(GlobalIkError::NonFinite));
        let invalid = Se3::from_translation(X * x);
        assert_eq!(
            GlobalIk::try_new(&bounded, &invalid, 0.0).unwrap_err(),
            GlobalIkError::NonFinite
        );
        assert_eq!(GlobalIk::try_new(&bounded, &target, x).unwrap_err(), GlobalIkError::NonFinite);
    }
    let huge = Se3::from_translation((X + Y) * f64::MAX);
    let problem = GlobalIk::try_new(&bounded, &huge, 0.0).unwrap();
    assert_eq!(problem.solve(0.0, 0), Err(GlobalIkError::NonFinite));
}

#[test]
fn verification_rejects_reused_children_even_if_the_bound_is_unchanged() {
    let chain = Chain::new(
        [Screw::revolute(Z, Vec3::zeros()), Screw::revolute(Z, X)],
        Se3::from_translation(X * 2.0),
    )
    .with_limits(Vector([-core::f64::consts::PI; 2]), Vector([core::f64::consts::PI; 2]));
    let problem = GlobalIk::try_new(&chain, &Se3::from_translation(X), 0.0).unwrap();
    let mut solution = problem.solve(0.0, 3).unwrap();
    assert!(problem.verify(&solution));
    assert_eq!(solution.witnesses[2].first_child, Some(5));
    solution.witnesses[2].first_child = solution.witnesses[1].first_child;
    assert!(!problem.verify(&solution));
}

#[test]
fn affine_cone_matches_an_independent_box_qp() {
    use liebe::kinematics::differential::qp;

    let chain = mixed_chain(Vector([-0.2, 0.16, 0.32]), Vector([0.2, 0.75, 0.25]));
    let problem = GlobalIk::try_new(&chain, &Se3::IDENTITY, WEIGHT).unwrap();
    let model = problem.envelope(problem.domain()).unwrap();

    // Squaring the affine norm gives the same minimizer. The active-set
    // solver works directly on the box, without an epigraph or cone dual.
    let a = flat(model.a.midpoint());
    let b = Matrix::<_, 12, 3>::from_fn(|i, j| flat(model.b[j].midpoint())[i]);
    let reference = qp::solve(
        &(b.transpose() * b),
        &(b.transpose() * a),
        &Vector([-1.0; 3]),
        &Vector([1.0; 3]),
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(reference.active_count(), 1);
    let optimum = (a + b * reference.x()).norm();

    let (x, direction, lower) = model.propose().unwrap();
    assert!(x.iter().all(|v| (-1.0..=1.0).contains(v)));
    assert_eq!(lower, model.lower_bound(&direction).unwrap());
    assert!(lower > 0.0 && lower + model.radius <= optimum);
    // Compare the primal cost and supporting plane at the solver's unit-scale
    // gap tolerance. Interior coordinates alone are accurate only to its root.
    let cost = (a + b * x).norm();
    assert!(cost - (lower + model.radius) < 1e-8);
}

#[test]
fn a_zero_affine_model_certifies_the_fixed_pose_exactly() {
    let chain = Chain::new([Screw::prismatic(X)], Se3::IDENTITY)
        .with_limits(Vector::zeros(), Vector::zeros());
    let problem = GlobalIk::try_new(&chain, &Se3::IDENTITY, 0.0).unwrap();
    let solution = problem.solve(0.0, 0).unwrap();
    assert!(solution.converged() && problem.verify(&solution));
    assert_eq!(solution.upper_bound(), 0.0);
}
