//! Welds, including redundant constraints and a common moving base.

use liebe_solve::AlmSummary;
use liebe_solve::ik::{Goal, IkProblem, IkSolution};

use super::*;

const START: Vector<f64, 2> = Vector([0.25, 0.0]);

fn welded_slides(
    solver: &mut AugmentedLagrangian<f64>,
) -> (ClosedChain<f64, 2>, IkSolution<f64, AlmSummary<f64>>) {
    let mut tree = Tree::new();
    let slide = Screw::prismatic(Z);
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let a_from_b = Se3::from_translation(X * 2.0);
    let b = tree.add(None, slide, a_from_b).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_weld(a, b, a_from_b).unwrap();

    let relative = IkProblem::new(&tree)
        .constraint(Goal::relative(a, b, a_from_b).weights(0.5, 1.0))
        .solve_constrained(&START.0, solver);
    assert!(relative.summary().converged());
    (chain, relative)
}

#[test]
fn a_weld_and_a_scaled_relative_goal_give_identical_solutions() {
    let mut solver = AugmentedLagrangian::default();
    let (chain, relative) = welded_slides(&mut solver);
    assert_eq!(chain.ik().solve_constrained(&START.0, &mut solver), relative);
}

#[test]
fn weld_assembly_recovers_the_joints_of_the_scaled_relative_goal() {
    let mut solver = AugmentedLagrangian::default();
    let (chain, relative) = welded_slides(&mut solver);
    assert_eq!(chain.assemble_with(&START, [], &mut solver).unwrap(), relative.joints());
}

fn redundant_welds() -> (ClosedChain<f64, 3>, [JointId; 2]) {
    let mut tree = Tree::new();
    let base = tree.add(None, Screw::revolute(Z, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let joint = Screw::revolute(X, Y);
    let home_a = Se3::from_translation(X);
    let home_b = Se3::from_translation(Z);
    let a = tree.add(Some(base), joint, home_a).unwrap();
    let b = tree.add(Some(base), joint, home_b).unwrap();
    let mut chain = ClosedChain::<_, 3>::new(&tree);
    for _ in 0..2 {
        chain.add_weld(a, b, home_a.inverse() * home_b).unwrap();
    }
    (chain, [base, a])
}

#[test]
fn welded_rows_match_central_differences_off_the_loop() {
    let (chain, _) = redundant_welds();
    check_rows::<12, _>(&chain, Vector([0.4, 0.3, 0.1]));
}

#[test]
fn redundant_welds_cancel_the_shared_ancestor() {
    let (chain, _) = redundant_welds();
    let q = Vector([0.4, 0.3, 0.3]);
    let projected = chain.projector(&q).unwrap();
    let expected = Matrix([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.5, 0.5]]);
    assert_close!(projected, expected, BASIS_TOLERANCE);
}

#[test]
fn a_redundant_weld_still_assembles_to_equal_branch_angles() {
    let (chain, drives) = redundant_welds();
    let assembled = chain.assemble(&Vector([0.4, 0.3, 0.1]), drives).unwrap();
    // The relative rotation is simply the difference of the two angles.
    let expected = Vector([0.4, 0.3, 0.3]);
    assert_close!((assembled - expected).norm(), 0.0, ASSEMBLY_TOLERANCE);
}

#[test]
fn a_non_finite_weld_leaves_the_mechanism_unchanged() {
    let mut tree = Tree::new();
    let slide = Screw::prismatic(Z);
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let b = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    // Each dual coefficient stays finite in the product, but the decoded
    // translation contains twice its magnitude and overflows.
    let large = Se3::from_translation(X * (0.75 * f64::MAX));
    let rotation = So3::exp(X * f64::NAN);
    for target in [Se3::from_rotation(rotation), Se3::from_translation(Z * f64::NAN), large * large]
    {
        assert_eq!(chain.add_weld(a, b, target), Err(ClosureError::NonFinite));
    }
    assert!(chain.linearize(&Vector::zeros()).unwrap().is_empty());
    chain.add_weld(a, b, large).unwrap();
}

#[test]
fn a_weld_keeps_its_angular_constraint_on_large_mechanisms() {
    // Translation alone restricts only a. The weld must stop both rotations.
    let mut tree = Tree::new();
    let offset = X * 1e10;
    let a = tree.add(None, Screw::revolute(Z, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let b = tree.add(None, Screw::revolute(Z, offset), Se3::from_translation(offset)).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_weld(a, b, Se3::from_translation(offset)).unwrap();
    let projection = chain.projector(&Vector::zeros()).unwrap();
    // Subtracting the two unit-normal projectors should leave only roundoff.
    assert_close!(projection, Matrix::zeros(), 8.0 * EPS);
}

#[test]
fn a_weld_reports_the_unscaled_gap_across_length_units() {
    for length in [1e-200, 1.0, 1e200] {
        let mut tree = Tree::new();
        let slide = Screw::prismatic(Z);
        let offset = Se3::from_translation(X * length);
        let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
        let b = tree.add(None, slide, offset).unwrap();
        let mut chain = ClosedChain::<_, 2>::new(&tree);
        chain.add_weld(a, b, offset).unwrap();

        // The relative gap is already below tolerance, so neither slide moves.
        let gap = length * 1e-20;
        let solution =
            chain.ik().solve_constrained(&[0.0, gap], &mut AugmentedLagrangian::default());
        assert!(solution.summary().converged(), "{solution:?}");
        assert_eq!(solution.residuals()[0].translation(), Some(gap));
    }
}

#[test]
fn assembly_tolerance_can_account_for_rounding_at_a_distant_world_origin() {
    // The weld length includes a quarter of one ulp at the common offset.
    // Both home origins round to integers, so their difference loses this part.
    let offset = 2.0_f64.powi(20);
    let spacing = f64::EPSILON * offset;
    let length = 1.0 + 0.25 * spacing;
    let mut tree = Tree::new();
    let slide = Screw::prismatic(Z);
    let a = tree.add(None, slide, Se3::from_translation(X * offset)).unwrap();
    let b = tree.add(None, slide, Se3::from_translation(X * (offset + length))).unwrap();
    let mut mechanism = ClosedChain::<_, 2>::new(&tree);
    mechanism.add_weld(a, b, Se3::from_translation(X * length)).unwrap();

    let q = Vector::zeros();
    assert_eq!(mechanism.assemble(&q, [a, b]), Err(ClosureError::OpenLoop));
    let mut solver = AugmentedLagrangian::default();
    solver.options.constraint_tolerance = 0.5 * spacing / length;
    assert_eq!(mechanism.assemble_with(&q, [a, b], &mut solver), Ok(q));
}

#[test]
fn a_fully_locked_mechanism_needs_no_free_inertia() {
    let mut tree = Tree::new();
    let a = tree.add(None, Screw::prismatic(X), Se3::IDENTITY).unwrap();
    let b = tree.add(None, Screw::prismatic(Y), Se3::IDENTITY).unwrap();
    let mut mechanism = ClosedChain::<_, 2>::new(&tree);
    mechanism.add_weld(a, b, Se3::IDENTITY).unwrap();
    let mut dynamics = mechanism.dynamics(&[SpatialInertia::ZERO; 2], Vec3::zeros());
    let torque = Vector([2.0, -3.0]);
    let response = dynamics.forward_dynamics(&Vector::zeros(), &Vector::zeros(), &torque).unwrap();
    assert_eq!(response.acceleration(), Vector::zeros());
    assert_eq!(response.reaction(), -torque);
}
