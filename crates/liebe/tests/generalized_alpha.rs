//! Lie-group generalized-α against exact motion and a scalar implicit solve.

use liebe::dynamics::multibody::{
    AlphaError, Base, FloatingBase, GeneralizedAlpha, Multibody, SpatialInertia, World,
};
use liebe::frames::{Transform, Twist, Wrench};
use liebe::kinematics::{Screw, Tree};
use liebe::{LieGroup, Manifold, Mat3, Scalar, Se3, So3, Vec3, assert_close};
use proptest::prelude::*;

fn slider<S: Scalar>(mass: S) -> Multibody<S> {
    let mut tree = Tree::new();
    let _joint = tree.add(None, Screw::prismatic(Vec3::unit(2)), Se3::IDENTITY).unwrap();
    let link = SpatialInertia::point(mass, Vec3::zeros());
    Multibody::new(&tree, &[link], Vec3::zeros())
}

fn sphere(gravity: Vec3<f64>) -> FloatingBase<f64> {
    let body = SpatialInertia::new(1.0, Vec3::zeros(), Mat3::identity());
    FloatingBase::new(Multibody::new(&Tree::new(), &[], gravity), body)
}

proptest! {
    #[test]
    fn spring_damper_matches_direct_solution_of_the_first_two_steps(
        rho in 0.0_f64..=1.0, q0 in -2.0_f64..2.0, v0 in -2.0_f64..2.0,
        k in 0.0_f64..10.0, c in 0.0_f64..4.0, h in 0.05_f64..0.4,
    ) {
        let model = slider(1.0);
        let mut solve = GeneralizedAlpha::try_new(&model, 0.5, &[q0], &[v0], h, rho).unwrap();
        let (mut t, mut q, mut v) = (0.5, q0, v0);
        let mut a = t - k * q - c * v;
        // Eliminate the endpoint force to solve directly for the filtered acceleration.
        let beta = (1.0 + rho).powi(-2);
        let gamma = (3.0 - rho) / (2.0 * (1.0 + rho));
        for i in 1..=2 {
            let next_time = 0.5 + f64::from(i) * h;
            let q_star = q + h * v + h * h * (0.5 - beta) * a;
            let v_star = v + h * (1.0 - gamma) * a;
            let next_a = ((1.0 - 2.0 * rho) * a + rho * (t - k * q - c * v)
                + next_time - k * q_star - c * v_star)
                / (2.0 - rho + k * beta * h * h + c * gamma * h);
            q = q_star + h * h * beta * next_a;
            v = v_star + h * gamma * next_a;
            a = next_a;
            t = next_time;

            let report = solve.step(|state, tau, external| {
                tau[0] = -k * state.joint_positions()[0] - c * state.joint_velocities()[0];
                external[0] = Wrench::from_load(Vec3::unit(2) * state.time(), Vec3::zeros());
                Wrench::ZERO
            }).unwrap();
            prop_assert!(report.converged());
            prop_assert_eq!(solve.state().time(), t);
            // Two residuals scaled by endpoint acceleration and propagated for two steps.
            let tolerance = 16.0 * f64::EPSILON.powf(0.75) * (1.0 + q.abs() + v.abs());
            assert_close!(solve.state().joint_positions()[0], q, tolerance);
            assert_close!(solve.state().joint_velocities()[0], v, tolerance);
        }
    }
}

#[test]
fn high_frequency_spring_dissipation_tracks_the_spectral_radius() {
    let model = slider(1.0);
    let energy = |rho| {
        let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[1.0], &[0.0], 1.0, rho).unwrap();
        for _ in 0..24 {
            let report = solve
                .step(|state, tau, _| {
                    tau[0] = -64.0 * state.joint_positions()[0];
                    Wrench::ZERO
                })
                .unwrap();
            assert!(report.converged(), "{report:?}");
        }
        let q = solve.state().joint_positions()[0];
        let v = solve.state().joint_velocities()[0];
        q * q + v * v / 64.0
    };
    // Iterate the scalar recurrence above in rational arithmetic for 24
    // unforced steps with h = 1, k = 64, c = 0 and (q, v, a) = (1, 0, −64).
    // The Newton tolerance applies to amplitudes, so compare √(E/E₀).
    let tolerance = 24.0 * f64::EPSILON.powf(0.75);
    for (rho, reference) in [(0.0, 3.1293118513058017e-25_f64), (0.5, 2.536607509608198e-7)] {
        assert_close!(energy(rho).sqrt(), reference.sqrt(), tolerance, "ρ∞ = {rho}");
    }
    // At ρ∞ = 1 the linear oscillator preserves energy.
    assert_close!(energy(1.0), 1.0, tolerance);
}

const COARSE_STEPS: u32 = 32;

fn check_second_order(ratio: f64) {
    // E(h)/E(h/2) = 4(1 + O(h)). The ratio amplifies the accumulated
    // Newton residuals by the reciprocal fine-grid error O((h/2)⁻²).
    let h = 1.0 / f64::from(COARSE_STEPS);
    let residual = f64::from(2 * COARSE_STEPS) * f64::EPSILON.powf(0.75);
    assert_close!(ratio, 4.0, 4.0 * h + residual / (0.5 * h).powi(2));
}

fn rotation_error(steps: u32) -> (f64, f64, f64) {
    let g = Vec3::new(0.0, 0.0, -9.81);
    let body = sphere(g);
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    let r = So3::exp(y * 0.4);
    let start = Transform::new(Se3::from_rotation(r));
    let v = Twist::from_velocity(r.inverse() * x, x + z);
    let h = 1.0 / f64::from(steps);
    let mut solve =
        GeneralizedAlpha::try_floating(&body, 0.0, (start, &[]), (v, &[]), h, 0.5).unwrap();
    for _ in 0..steps {
        // For R(t) = R₀ Rz(t) Rx(t), ω = [1, sin t, cos t]. Spherical inertia is I.
        let report = solve
            .step(|state, _, _| {
                let (sin, cos) = state.time().sin_cos();
                Wrench::from_load(Vec3::zeros(), Vec3::new(0.0, cos, -sin))
            })
            .unwrap();
        assert!(report.converged(), "{report:?}");
    }
    let expected = r * So3::exp(z) * So3::exp(x);
    let pose = solve.state().world_from_base().into_inner();
    let omega = solve.state().base_velocity().angular();
    (
        (expected.inverse() * pose.rotation()).angle(),
        (pose.translation() - (x + g * 0.5)).norm(),
        (omega - Vec3::new(1.0, 1.0_f64.sin(), 1.0_f64.cos())).norm(),
    )
}

#[test]
fn noncommuting_rotations_in_free_fall_converge_at_second_order() {
    let (angle, position, omega) = rotation_error(COARSE_STEPS);
    let (fine_angle, fine_position, fine_omega) = rotation_error(2 * COARSE_STEPS);
    for ratio in [angle / fine_angle, position / fine_position, omega / fine_omega] {
        check_second_order(ratio);
    }
}

#[test]
fn base_and_sliding_mass_recoil_at_the_reduced_mass_frequency() {
    let inertia = SpatialInertia::new(2.0, Vec3::zeros(), Mat3::identity());
    let system = FloatingBase::new(slider(1.0), inertia);
    let start = Transform::new(Se3::from_rotation(So3::exp(Vec3::unit(0) * 0.7)));
    let error = |steps: u32| {
        let h = 1.0 / f64::from(steps);
        let mut solve = GeneralizedAlpha::try_floating(
            &system,
            0.0,
            (start, &[1.0]),
            (Twist::ZERO, &[0.0]),
            h,
            0.4,
        )
        .unwrap();
        for _ in 0..steps {
            let report = solve
                .step(|state, tau, _| {
                    tau[0] = -6.0 * state.joint_positions()[0];
                    Wrench::ZERO
                })
                .unwrap();
            assert!(report.converged(), "{report:?}");
        }
        // Reduced mass 2/3 with spring k = 6 gives ω = 3. The COM stays fixed.
        let q = solve.state().joint_positions()[0];
        let qd = solve.state().joint_velocities()[0];
        let base = start.inverse() * solve.state().world_from_base();
        let com = base.get().translation() + Vec3::unit(2) * ((q - 1.0) / 3.0);
        let momentum = solve.state().base_velocity().linear() * 3.0 + Vec3::unit(2) * qd;
        // The internal force cancels, up to one Newton residual per step.
        let tolerance = f64::from(steps) * f64::EPSILON.powf(0.75);
        assert_close!(com.norm(), 0.0, tolerance);
        assert_close!(momentum.norm(), 0.0, tolerance);
        (q - 3.0_f64.cos()).hypot(qd / 3.0 + 3.0_f64.sin())
    };
    check_second_order(error(COARSE_STEPS) / error(2 * COARSE_STEPS));
}

#[test]
fn constant_body_twist_follows_the_full_screw_through_a_half_turn() {
    let body = sphere(Vec3::zeros());
    let start: Transform<World, Base> = Transform::new(Se3::from_rotation(So3::exp(Vec3::unit(0))));
    let twist = Twist::from_velocity(Vec3::unit(0), Vec3::unit(2) * 4.0);
    let mut solve =
        GeneralizedAlpha::try_floating(&body, 0.0, (start, &[]), (twist, &[]), 1.0, 0.3).unwrap();
    let report = solve
        .step(|state, _, _| {
            let v = state.base_velocity();
            Wrench::from_load(v.angular().cross(&v.linear()), Vec3::zeros())
        })
        .unwrap();
    assert!(report.converged());
    assert_eq!(report.iterations(), 0);
    let relative = start.inverse() * solve.state().world_from_base();
    let expected = Se3::new(
        So3::exp(Vec3::unit(2) * 4.0),
        Vec3::new(4.0_f64.sin(), 1.0 - 4.0_f64.cos(), 0.0) * 0.25,
    );
    // Two pose products, Study projection and a logarithm.
    assert_close!(relative.get().boxminus(&expected).norm(), 0.0, 24.0 * f64::EPSILON);
}

#[test]
fn degenerate_inertia_is_reported_before_accepting_any_motion() {
    let model = slider(0.0);
    let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[0.0], &[1.0], 0.5, 0.0).unwrap();
    assert_eq!(solve.step(|_, _, _| Wrench::ZERO), Err(AlphaError::Dynamics));
    assert_eq!(solve.state().time(), 0.0);

    let model = FloatingBase::new(slider(1.0), SpatialInertia::ZERO);
    let mut solve = GeneralizedAlpha::try_floating(
        &model,
        0.0,
        (Transform::new(Se3::IDENTITY), &[0.0]),
        (Twist::ZERO, &[1.0]),
        0.5,
        0.0,
    )
    .unwrap();
    assert_eq!(solve.step(|_, _, _| Wrench::ZERO), Err(AlphaError::Dynamics));
    assert_eq!(solve.state().time(), 0.0);
}

#[test]
fn singular_endpoint_balance_does_not_advance_time() {
    let model = slider(1.0);
    let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[0.0], &[0.0], 1.0, 1.0).unwrap();
    // v' = (1 + x)/2 and x = 1 + 2v' are incompatible. The residual is constant.
    let result = solve.step(|state, tau, _| {
        tau[0] = 1.0 + 2.0 * state.joint_velocities()[0];
        Wrench::ZERO
    });
    assert_eq!(result, Err(AlphaError::SingularJacobian));
    assert_eq!(solve.state().time(), 0.0);
}

#[test]
fn nonfinite_trial_load_preserves_state_and_filter_history() {
    let model = slider(1.0);
    let advance = |solve: &mut GeneralizedAlpha<f64>| {
        let report = solve
            .step(|state, tau, _| {
                tau[0] = -state.joint_positions()[0];
                Wrench::ZERO
            })
            .unwrap();
        assert!(report.converged());
    };
    let mut test = GeneralizedAlpha::try_new(&model, 0.0, &[1.0], &[0.0], 0.1, 0.0).unwrap();
    let mut control = GeneralizedAlpha::try_new(&model, 0.0, &[1.0], &[0.0], 0.1, 0.0).unwrap();
    advance(&mut test);
    advance(&mut control);
    let result = test.step(|_, _, external| {
        external[0] = Wrench::from_load(Vec3::new(f64::NAN, 0.0, 0.0), Vec3::zeros());
        Wrench::ZERO
    });
    assert_eq!(result, Err(AlphaError::NonFinite));
    assert_eq!(control.state(), test.state());
    advance(&mut test);
    advance(&mut control);
    assert_eq!(control.state(), test.state());
}

#[test]
fn iteration_budget_exhaustion_keeps_the_previous_state() {
    let model = slider(1.0);
    let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[1.0], &[0.0], 0.25, 0.5)
        .unwrap()
        .with_max_iterations(0);
    let report = solve
        .step(|state, tau, _| {
            tau[0] = -state.joint_positions()[0];
            Wrench::ZERO
        })
        .unwrap();
    assert!(!report.converged());
    assert_eq!(report.iterations(), 0);
    assert!(report.relative_residual() > 0.0);
    assert_eq!(solve.state().time(), 0.0);
    assert_eq!(solve.state().joint_positions(), &[1.0]);
}

#[test]
fn initial_state_and_parameters_are_checked() {
    let model = slider(1.0);
    let error = |time, q: &[f64], v: &[f64], h, rho| {
        GeneralizedAlpha::try_new(&model, time, q, v, h, rho).unwrap_err()
    };
    for rho in [-0.1, 1.1, f64::NAN] {
        assert_eq!(error(0.0, &[0.0], &[0.0], 1.0, rho), AlphaError::SpectralRadius);
    }
    for h in [0.0, -0.1, f64::INFINITY] {
        assert_eq!(error(0.0, &[0.0], &[0.0], h, 0.5), AlphaError::Time);
    }
    assert_eq!(error(0.0, &[], &[0.0], 1.0, 0.5), AlphaError::Dimension);
    assert_eq!(error(0.0, &[0.0], &[f64::NAN], 1.0, 0.5), AlphaError::NonFinite);
    assert_eq!(error(f64::MAX, &[0.0], &[0.0], 1.0, 0.5), AlphaError::Time);
}

#[test]
fn a_free_slider_does_not_add_to_its_parents_inertia_along_the_rail() {
    let mut tree = Tree::<f32>::new();
    let rail = Screw::prismatic(Vec3::unit(0));
    let parent = tree.add(None, rail, Se3::IDENTITY).unwrap();
    let _slider = tree.add(Some(parent), rail, Se3::IDENTITY).unwrap();
    // The parent inertia is 16 ε times the slider's, above the 12 ε rank threshold.
    // 41 also distinguishes division from multiplication by a rounded reciprocal.
    for mass in [1.0, 2.0, 4.0, 41.0, 2.0_f32.powi(-80), 2.0_f32.powi(80)] {
        let parent_mass = 16.0 * f32::EPSILON * mass;
        let links = [parent_mass, mass].map(|m| SpatialInertia::point(m, Vec3::zeros()));
        let model = Multibody::new(&tree, &links, Vec3::zeros());
        let rest = [0.0; 2];
        let acceleration = model.forward_dynamics(&rest, &rest, &[parent_mass, 0.0]);
        assert_eq!(acceleration, [1.0, -1.0], "mass = {mass}");
        let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &rest, &rest, 1.0, 1.0).unwrap();
        let report = solve
            .step(|_, tau, _| {
                tau[0] = parent_mass;
                Wrench::ZERO
            })
            .unwrap();
        assert!(report.converged());
        // Constant acceleration for one second. The slider remains at rest in space.
        assert_eq!(solve.state().joint_velocities(), &[1.0, -1.0], "mass = {mass}");
    }
}

#[test]
fn f32_average_acceleration_integrates_a_force_ramp() {
    let model = slider(2.0_f32);
    let mut solve = GeneralizedAlpha::try_new(&model, 1.0, &[0.0], &[0.0], 0.125, 1.0).unwrap();
    for _ in 0..8 {
        let report = solve
            .step(|state, tau, _| {
                tau[0] = 2.0 * state.time();
                Wrench::ZERO
            })
            .unwrap();
        assert!(report.converged());
    }
    // The trapezoid rule is exact for linear acceleration, up to eight solve tolerances.
    let v = solve.state().joint_velocities()[0];
    assert_close!(v, 1.5, 8.0 * f32::EPSILON.powf(0.75));
}

#[test]
fn stiff_mode_resolves_a_small_endpoint_despite_a_large_initial_acceleration() {
    let model = slider(1.0);
    let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[1.0], &[0.0], 1.0, 0.0).unwrap();
    let report = solve
        .step(|state, tau, _| {
            tau[0] = -1024.0 * state.joint_positions()[0];
            Wrench::ZERO
        })
        .unwrap();
    assert!(report.converged(), "{report:?}");
    // At ρ∞ = 0 the first step gives q' = q + h v − (ωh)² q'/2.
    let q = solve.state().joint_positions()[0];
    // One Newton residual on each side of the endpoint balance.
    assert_close!(513.0 * q, 1.0, 2.0 * f64::EPSILON.powf(0.75));
}

#[test]
fn a_point_mass_on_its_joint_axis_cannot_accelerate_under_torque() {
    let center = Vec3::new(0.1, 0.2, 0.0);
    let mut tree = Tree::new();
    let _joint = tree.add(None, Screw::revolute(Vec3::unit(2), center), Se3::IDENTITY).unwrap();
    let link = SpatialInertia::point(1.2_f64, center);
    let model = Multibody::new(&tree, &[link], Vec3::zeros());
    let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[0.0], &[0.0], 0.01, 0.5).unwrap();
    // The three terms in Aᵀ G A cancel exactly. Round-off leaves a small positive pivot.
    let result = solve.step(|_, tau, _| {
        tau[0] = 1.0;
        Wrench::ZERO
    });
    assert_eq!(result, Err(AlphaError::Dynamics));
    assert_eq!(solve.state().joint_positions(), &[0.0]);
}

#[test]
fn nonsymmetric_velocity_feedback_requires_a_row_swap() {
    let mut tree = Tree::new();
    for i in 0..2 {
        let _joint = tree.add(None, Screw::prismatic(Vec3::unit(i)), Se3::IDENTITY).unwrap();
    }
    let mass = SpatialInertia::point(1.0_f64, Vec3::zeros());
    let model = Multibody::new(&tree, &[mass, mass], Vec3::zeros());
    let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[0.0; 2], &[0.0; 2], 1.0, 1.0).unwrap();
    let report = solve
        .step(|state, tau, _| {
            let v = state.joint_velocities();
            let t = state.time();
            tau[0] = 2.0 * v[0] - 2.0 * v[1] + t;
            tau[1] = -4.0 * v[0] + 2.0 * v[1] - 2.0 * t;
            Wrench::ZERO
        })
        .unwrap();
    assert!(report.converged());
    // v' = x/2 gives [[0, 1], [2, 0]] x = [1, −2].
    // The matrix has condition number 2 in the max norm.
    let v = solve.state().joint_velocities();
    let tolerance = 2.0 * f64::EPSILON.powf(0.75);
    assert_close!(v, &[-0.5, 0.5][..], tolerance);
}

#[test]
fn f32_endpoint_times_track_small_steps_after_a_large_start_time() {
    let model = slider(1.0_f32);
    let start = 8192.0;
    let mut solve = GeneralizedAlpha::try_new(&model, start, &[0.0], &[0.0], 0.00125, 1.0).unwrap();
    for _ in 0..800 {
        let report = solve
            .step(|state, tau, _| {
                tau[0] = state.time() - start;
                Wrench::ZERO
            })
            .unwrap();
        assert!(report.converged());
    }
    assert_eq!(solve.state().time(), start + 1.0);
    // Integrating a rounded time ramp incurs at most half a timestamp ulp plus
    // 800 velocity roundings and the implicit acceleration tolerance.
    let tolerance = (0.5 * start + 800.0) * f32::EPSILON + f32::EPSILON.powf(0.75);
    assert_close!(solve.state().joint_velocities()[0], 0.5, tolerance);
}

#[test]
fn coplanar_sliders_do_not_gain_an_inertial_degree_of_freedom_from_roundoff() {
    // A single planar mass moved by three joints has a rank-two mass matrix.
    let mut tree = Tree::new();
    let mut parent = None;
    for axis in [Vec3::unit(1), Vec3::unit(0), Vec3::new(1.0, 0.03, 0.0)] {
        parent = Some(tree.add(parent, Screw::prismatic(axis), Se3::IDENTITY).unwrap());
    }
    let mass = SpatialInertia::point(1.0_f64, Vec3::zeros());
    let inertias = [SpatialInertia::ZERO, SpatialInertia::ZERO, mass];
    let model = Multibody::new(&tree, &inertias, Vec3::zeros());
    let mut solve =
        GeneralizedAlpha::try_new(&model, 0.0, &[0.0; 3], &[0.0; 3], 0.01, 0.5).unwrap();
    let result = solve.step(|_, tau, _| {
        tau[0] = 1.0;
        Wrench::ZERO
    });
    assert_eq!(result, Err(AlphaError::Dynamics));
    assert_eq!(solve.state().time(), 0.0);
}

#[test]
fn f32_stiff_trapezoidal_velocity_is_consistent_with_displacement() {
    let model = slider(1.0_f32);
    let mut solve = GeneralizedAlpha::try_new(&model, 0.0, &[1.0], &[0.0], 1.0, 1.0).unwrap();
    // A predictor involving h²a would round 1 − k/2 to −k/2 in single precision.
    let k = 36_000_000.0;
    let report = solve
        .step(|state, tau, _| {
            tau[0] = -k * state.joint_positions()[0];
            Wrench::ZERO
        })
        .unwrap();
    assert!(report.converged());
    let q = solve.state().joint_positions()[0];
    let v = solve.state().joint_velocities()[0];
    // For a unit step the trapezoidal equations imply v = 2(q − 1) = −4k/(4 + k).
    // The limiting velocity scale is 4. Allow one relative Newton tolerance.
    let tolerance = 4.0 * f32::EPSILON.powf(0.75);
    assert_close!(v, 2.0 * (q - 1.0), tolerance);
    assert_close!(v, -4.0 * k / (4.0 + k), tolerance);
}
