//! Coupled parallel slides and a fixed-length rod on perpendicular slides.

use liebe::Scalar;

use super::*;

fn parallel_slides() -> (ClosedChain<f32, 2>, JointId) {
    let mut tree = Tree::<f32>::new();
    let slide = Screw::prismatic(Vec3::unit(0));
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let b = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let mut mechanism = ClosedChain::<_, 2>::new(&tree);
    mechanism.add_ball(a, Vec3::zeros(), b, Vec3::zeros()).unwrap();
    (mechanism, a)
}

#[test]
fn f32_assembly_aligns_the_two_slides() {
    let (mechanism, drive) = parallel_slides();
    let q = mechanism.assemble(&Vector([0.25, 0.0]), [drive]).unwrap();
    // The gap is linear. The two slides coincide to half the default 64ε.
    assert_close!(q[0], q[1], 32.0 * f32::EPSILON);
}

fn massless_follower() -> ConstrainedAcceleration<f32, 2> {
    let (mechanism, drive) = parallel_slides();
    let q = mechanism.assemble(&Vector([0.25, 0.0]), [drive]).unwrap();
    let inertias = [SpatialInertia::point(2.0, Vec3::zeros()), SpatialInertia::ZERO];
    mechanism
        .dynamics(&inertias, Vec3::zeros())
        .forward_dynamics(&q, &Vector::zeros(), &Vector([0.0, 3.0]))
        .unwrap()
}

#[test]
fn f32_both_slides_accelerate_at_force_over_total_mass() {
    // The one-dimensional reduced solve uses two projections and one division.
    let acceleration = massless_follower().acceleration();
    let error = (acceleration - Vector([1.5, 1.5])).norm();
    assert_close!(error, 0.0, 8.0 * f32::EPSILON * 1.5);
}

#[test]
fn f32_massless_follower_transmits_the_applied_force() {
    // With no inertia on the follower the full three-unit load is transmitted.
    let reaction = massless_follower().reaction();
    let error = (reaction - Vector([3.0, -3.0])).norm();
    assert_close!(error, 0.0, 4.0 * f32::EPSILON * 3.0);
}

fn perpendicular_slides(length: f64) -> ClosedChain<f64, 2> {
    let mut tree = Tree::new();
    let a = tree.add(None, Screw::prismatic(X), Se3::IDENTITY).unwrap();
    let b = tree.add(None, Screw::prismatic(Y), Se3::from_translation(X * length)).unwrap();
    let mut mechanism = ClosedChain::new(&tree);
    mechanism.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), length).unwrap();
    mechanism
}

fn orthogonal_motion() -> ConstrainedAcceleration<f64, 2> {
    let mechanism = perpendicular_slides(2.0);
    let inertias = [SpatialInertia::point(2.0, Vec3::zeros()); 2];
    let zero = Vector::zeros();
    // C = [−1, 0] fixes the first slide. All of the second force accelerates its mass.
    mechanism
        .dynamics(&inertias, Vec3::zeros())
        .forward_dynamics(&zero, &zero, &Vector([1.0, 6.0]))
        .unwrap()
}

#[test]
fn the_tangent_basis_skips_a_constrained_axis_and_keeps_the_free_slide() {
    assert_eq!(orthogonal_motion().acceleration(), Vector([0.0, 3.0]));
}

#[test]
fn the_rod_balances_only_the_constrained_slide_force() {
    assert_eq!(orthogonal_motion().reaction(), Vector([-1.0, 0.0]));
}

#[test]
fn a_rod_equation_preserves_the_signed_residual_and_its_physical_units() {
    let mechanism = perpendicular_slides(2.0);
    let rows = mechanism.linearize(&Vector([1.0, 0.0])).unwrap();
    // d = [2 − a, b, 0], so c = (dᵀd − 4)/4.
    assert_eq!(rows[0].residual(), -0.75);
}

#[test]
fn the_rod_row_is_the_derivative_of_the_signed_gap() {
    let mechanism = perpendicular_slides(2.0);
    let rows = mechanism.linearize(&Vector([1.0, 0.0])).unwrap();
    // C = [a − 2, b]/2 includes the ratio of the current length to the prescribed one.
    assert_eq!(rows[0].jacobian(), Vector([-0.5, 0.0]));
}

#[test]
fn rod_length_residual_stays_finite_across_scales() {
    for length in [1e200, 1e-200] {
        let mechanism = perpendicular_slides(length);
        let solution =
            mechanism.ik().solve_constrained(&[0.0; 2], &mut AugmentedLagrangian::default());
        assert!(solution.summary().converged(), "{solution:?}");
        assert_eq!(solution.residuals()[0].translation(), Some(0.0));
    }
}

#[test]
fn rod_curvature_scales_linearly_at_fixed_angular_rate() {
    let inertias = [SpatialInertia::point(1.0, Vec3::zeros()); 2];
    for length in [1e200, 1e-200] {
        let mechanism = perpendicular_slides(length);
        let mut dynamics = mechanism.dynamics(&inertias, Vec3::zeros());
        // d = [ℓ − a, b, 0]. At a = b = ȧ = 0 and ḃ = ℓ, ä = ḃ² / ℓ = ℓ.
        let response = dynamics
            .forward_dynamics(&Vector::zeros(), &Vector([0.0, length]), &Vector::zeros())
            .unwrap();
        assert_eq!(response.acceleration(), Vector([length, 0.0]));
    }
}

#[test]
fn small_rods_reject_relative_length_residuals() {
    let length = 1e-5;
    let mechanism = perpendicular_slides(length);
    // A displacement of 0.1% along the rod is much larger than √ε.
    assert_eq!(mechanism.projector(&Vector([length * 1e-3, 0.0])), Err(ClosureError::OpenLoop));
}

#[test]
fn a_scaled_rod_recovers_a_large_finite_normal_acceleration() {
    let length = 1e-200;
    let mechanism = perpendicular_slides(length);
    let mut dynamics =
        mechanism.dynamics(&[SpatialInertia::point(1.0, Vec3::zeros()); 2], Vec3::zeros());
    // ä = ḃ² / ℓ is representable even when the scaled curvature ḃ² / ℓ² is not.
    let response =
        dynamics.forward_dynamics(&Vector::zeros(), &Vector([0.0, 1.0]), &Vector::zeros()).unwrap();
    assert_eq!(response.acceleration(), Vector([1.0 / length, 0.0]));
}

// Each pair of slides shares a velocity, whatever the distance between them.
fn coupled_slides(length: f32) -> (ClosedChain<f32, 4>, [JointId; 2]) {
    let mut tree = Tree::new();
    let x = Vec3::unit(0);
    let [a, b, c, d] = [0.0, 1.0, 0.0, length]
        .map(|s| tree.add(None, Screw::prismatic(x), Se3::from_translation(x * s)).unwrap());
    let mut chain = ClosedChain::new(&tree);
    chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), 1.0).unwrap();
    chain.add_rod(c, Vec3::zeros(), d, Vec3::zeros(), length).unwrap();
    (chain, [a, c])
}

#[test]
fn a_short_rod_preserves_the_projection_of_an_independent_pair() {
    let (chain, _) = coupled_slides(1e-4);
    let p = chain.projector(&Vector::zeros()).unwrap();
    // Orthogonal projection averages each pair. Allow for normalizing by √2
    // and taking the outer product at unit scale.
    let average = Matrix::from_fn(|i, j| if i / 2 == j / 2 { 0.5 } else { 0.0 });
    assert!((p - average).max_abs() < 4.0 * f32::EPSILON);
}

#[test]
fn each_rod_transmits_its_driven_rate_at_different_scales() {
    let (chain, driven) = coupled_slides(1e-4);
    let t = chain.actuation(&Vector::zeros(), driven).unwrap();
    // Two projections and the actuator normalization cost a few ulps.
    assert!(
        (t * Vector([1.0, -1.0]) - Vector([1.0, 1.0, -1.0, -1.0])).max_abs() < 8.0 * f32::EPSILON
    );
}

#[test]
fn each_rod_shares_its_load_between_equal_masses_at_different_scales() {
    let (chain, _) = coupled_slides(1e4);
    let inertias = [SpatialInertia::point(1.0, Vec3::zeros()); 4];
    let mut dynamics = chain.dynamics(&inertias, Vec3::zeros());
    let forces = Vector([0.0, 2.0, 0.0, -2.0]);
    let response = dynamics.forward_dynamics(&Vector::zeros(), &Vector::zeros(), &forces).unwrap();
    // The two-dimensional reduced mass is the identity up to roundoff in
    // the tangent basis and its two projections.
    assert!(
        (response.acceleration() - Vector([1.0, 1.0, -1.0, -1.0])).max_abs() < 16.0 * f32::EPSILON
    );
}

#[test]
fn two_short_rods_lock_rotation_but_allow_the_slides_to_move_together() {
    fn check<S: Scalar>(length: S, axis: Vec3<S>) {
        let mut tree = Tree::new();
        let x = Vec3::unit(0);
        let home = Se3::from_translation(x * length);
        let a = tree.add(None, Screw::prismatic(x), Se3::IDENTITY).unwrap();
        let b = tree.add(None, Screw::prismatic(axis), home).unwrap();
        let rotor = tree.add(Some(b), Screw::revolute(Vec3::unit(2), x * length), home).unwrap();
        let mut chain = ClosedChain::<_, 3>::new(&tree);
        let pin = Vec3::unit(1) * length;
        chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), length).unwrap();
        chain.add_rod(a, pin, rotor, pin, length).unwrap();

        // The rows [−1, axis.x, 0] and [−1, axis.x, −length] differ only
        // in their last entry. Their common null direction is independent of length.
        let tangent = Vector([axis[0], S::ONE, S::ZERO]);
        let expected = tangent.outer(&tangent) * (S::ONE / tangent.norm_squared());
        let p = chain.projector(&Vector::zeros()).unwrap();
        // Two normalizations, two outer products and a 3-term dot product.
        let tolerance = S::lit(16.0) * S::EPSILON;
        assert!((p - expected).max_abs() < tolerance, "{p:?}");
        assert!((p * p - p).max_abs() < tolerance);
    }

    check(1e-6_f32, Vector([0.8, 0.6, 0.0]));
    check(1e-15_f32, Vec3::unit(0));
    check(1e-36_f64, Vec3::unit(0));
}

#[test]
fn three_short_rods_resolve_a_subnormal_angular_difference() {
    let length = f32::MIN_POSITIVE;
    let x = Vec3::unit(0);
    let mut tree = Tree::new();
    let [a, b, c] =
        [(x, 0.0), (Vector([0.8, 0.6, 0.0]), length), (Vector([0.6, 0.8, 0.0]), 2.0 * length)].map(
            |(axis, d)| {
                tree.add(None, Screw::prismatic(axis), Se3::from_translation(x * d)).unwrap()
            },
        );
    let span = x * (2.0 * length);
    let joint = Screw::revolute(Vec3::unit(2), span);
    let rotor = tree.add(Some(c), joint, Se3::from_translation(span)).unwrap();
    let tip = tree.add(Some(rotor), joint, Se3::from_translation(span)).unwrap();
    let mut chain = ClosedChain::<_, 5>::new(&tree);
    let pin = Vec3::unit(1) * (length * 0.001);
    chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), length).unwrap();
    chain.add_rod(b, Vec3::zeros(), c, Vec3::zeros(), length).unwrap();
    chain.add_rod(a, pin, tip, pin, 2.0 * length).unwrap();

    // The first two rods equate the horizontal slide speeds. Subtracting
    // their sum from the third row constrains the sum of the two angles.
    let slide = Vector([1.0, 1.0 / 0.8, 1.0 / 0.6, 0.0, 0.0]);
    let spin = Vector([0.0, 0.0, 0.0, 1.0, -1.0]);
    let expected = slide.outer(&slide) * (1.0 / slide.norm_squared()) + spin.outer(&spin) * 0.5;
    let p = chain.projector(&Vector::zeros()).unwrap();
    // A few ulps per normalization and outer product of the three normals.
    assert!((p - expected).max_abs() < 16.0 * f32::EPSILON);
}

fn slide_and_rotor(length: f32) -> (ClosedChain<f32, 2>, JointId, JointId, Vec3<f32>) {
    let mut tree = Tree::new();
    let offset = Vec3::unit(0) * length;
    let z = Vec3::unit(2);
    let slide = tree.add(None, Screw::prismatic(z), Se3::IDENTITY).unwrap();
    let rotor = tree.add(None, Screw::revolute(z, offset), Se3::from_translation(offset)).unwrap();
    (ClosedChain::new(&tree), slide, rotor, offset)
}

#[test]
fn a_weld_locks_a_slide_and_a_rotor_in_any_length_unit() {
    for length in [1e-4, 1e4] {
        let (mut chain, slide, rotor, offset) = slide_and_rotor(length);
        chain.add_weld(slide, rotor, Se3::from_translation(offset)).unwrap();
        // The two nonzero rows are signed coordinate vectors.
        assert_eq!(chain.projector(&Vector::zeros()).unwrap(), Matrix::zeros());
    }
}

#[test]
fn a_ball_joint_locks_perpendicular_slide_and_rotor_velocities_in_any_length_unit() {
    for length in [1e-4, 1e4] {
        let (mut chain, slide, rotor, offset) = slide_and_rotor(length);
        chain.add_ball(slide, Vec3::zeros(), rotor, -offset).unwrap();
        // The ball moves along z on the slide and along y on the rotor.
        assert_eq!(chain.projector(&Vector::zeros()).unwrap(), Matrix::zeros());
    }
}

#[test]
fn a_ball_at_both_rotation_centres_leaves_both_joints_free() {
    let mut tree = Tree::new();
    let centre = Vector([0.3, 0.4, 0.7]);
    let rotation = So3::exp(Vector([0.12, -0.04, 0.28]));
    let [pa, pb] = [Vector([0.1, -0.4, 0.5]), Vector([0.2, 0.3, -0.9])];
    let mut pivot = |axis, point| {
        let home = Se3::new(rotation, centre - rotation * point);
        tree.add(None, Screw::revolute(axis, centre), home).unwrap()
    };
    let (a, b) = (pivot(Z, pa), pivot(Y, pb));
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_ball(a, pa, b, pb).unwrap();
    // Body translation cancels rotation about the attachment. Any surviving
    // coefficient comes from rounding and must not seed a row-space basis.
    assert_eq!(chain.projector(&Vector([0.3, -0.5])).unwrap(), Matrix::identity());
}

#[test]
fn a_shallow_rod_angle_preserves_a_small_but_resolved_constraint() {
    let mut tree = Tree::new();
    let span = Vector([1e-7_f32, 1.0, 0.0]);
    let slide = Screw::prismatic(Vec3::unit(0));
    let a = tree.add(None, slide, Se3::IDENTITY).unwrap();
    let b = tree.add(None, slide, Se3::from_translation(span)).unwrap();
    let mut chain = ClosedChain::<_, 2>::new(&tree);
    chain.add_rod(a, Vec3::zeros(), b, Vec3::zeros(), span.norm()).unwrap();
    // Both slides still have the same rate. A small dot product without
    // cancellation supports the same relative accuracy as a horizontal rod.
    let p = chain.projector(&Vector::zeros()).unwrap();
    assert!((p - Matrix([[0.5; 2]; 2])).max_abs() < 4.0 * f32::EPSILON);
}

#[test]
fn a_subnormal_rod_derivative_locks_the_slide_and_leaves_the_rotation_free() {
    fn check<S: Scalar>(length: S, slope: S) {
        let mut tree = Tree::new();
        let x = Vec3::unit(0);
        let axis = Vector([slope, S::ONE, S::ZERO]);
        let slide = tree.add(None, Screw::prismatic(axis), Se3::IDENTITY).unwrap();
        let home = Se3::from_translation(x * length);
        let rotor = tree.add(None, Screw::revolute(x, Vec3::zeros()), home).unwrap();
        let mut chain = ClosedChain::<_, 2>::new(&tree);
        chain.add_rod(slide, Vec3::zeros(), rotor, Vec3::zeros(), length).unwrap();

        // C = [−slope, 0] because rotation about the rod fixes its endpoint.
        let q = Vector::zeros();
        assert_eq!(chain.linearize(&q).unwrap()[0].jacobian(), Vector([-slope, S::ZERO]));
        let spin = Vector::unit(1);
        assert_eq!(chain.projector(&q), Ok(spin.outer(&spin)), "{length:?}, {slope:?}");
    }

    check(1e-300_f64, 1e-320);
    // The PGA bivector stores half the twist, so two subnormal units
    // are the smallest slope that survives the frame change.
    check(f64::MIN_POSITIVE, f64::from_bits(2));
    check(f32::MIN_POSITIVE, f32::from_bits(2));
}

#[test]
fn dynamics_clones_reuse_independent_workspaces_after_an_open_loop() {
    let mechanism = perpendicular_slides(2.0);
    let inertias = [SpatialInertia::point(1.0, Vec3::zeros()); 2];
    let mut dynamics = mechanism.dynamics(&inertias, Vec3::zeros());
    let mut parallel = dynamics.clone();
    let zero = Vector::zeros();
    let velocity = Vector([0.0, 4.0]);
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || parallel.forward_dynamics(&zero, &velocity, &zero));
        let moving = dynamics.forward_dynamics(&zero, &velocity, &zero).unwrap();
        assert_eq!(moving.acceleration(), Vector([8.0, 0.0]));
        let open = Vector([1.0, 0.0]);
        assert_eq!(dynamics.forward_dynamics(&open, &zero, &zero), Err(ClosureError::OpenLoop));
        let resting = dynamics.forward_dynamics(&zero, &zero, &zero).unwrap();
        assert_eq!(resting.acceleration(), zero);
        assert_eq!(worker.join().unwrap(), Ok(moving));
    });
}
