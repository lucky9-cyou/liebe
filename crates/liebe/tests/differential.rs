//! Differential IK from right perturbations to integrated joint trajectories.

#[path = "../../robots.rs"]
pub mod robots;

use liebe::kinematics::differential::qp::{Halfspace, QpError};
use liebe::kinematics::differential::{DifferentialError, DifferentialIk, Task, TaskLinearization};
use liebe::kinematics::{Chain, Kinematics, Screw, task};
use liebe::numeric::central_difference;
use liebe::{LieGroup, Line, Matrix, Plane, Se3, Vec3, Vector, assert_close};
use proptest::prelude::*;
use robots::{arm7, ur5};

const DT: f64 = 0.002;

fn slider() -> Chain<f64, 1> {
    Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY)
        .with_limits(Vector([-1.0]), Vector([1.0]))
}

#[test]
fn a_finite_task_residual_survives_overflow_of_its_square() {
    let step = DifferentialIk::new(&slider(), &Vector::zeros(), DT);
    let target = step.linearize(&Vector([1e200]));
    let (_, report) = step.solve(&[target.objective().gain(0.0)]).unwrap();
    assert_eq!(report.task_residuals(), Vector([1e200]));
}

#[test]
fn a_tiny_task_residual_survives_underflow_of_its_square() {
    let step = DifferentialIk::new(&slider(), &Vector::zeros(), DT);
    let target = step.linearize(&Vector([1e-200]));
    let (_, report) = step.solve(&[target.objective().gain(0.0)]).unwrap();
    assert_eq!(report.task_residuals(), Vector([1e-200]));
}

#[test]
fn subnormal_task_components_round_only_after_taking_the_norm() {
    let step = DifferentialIk::new(&slider(), &Vector::zeros(), DT);
    let tiny = f64::from_bits(1);
    let task = TaskLinearization::new(Vector([tiny; 4]), Matrix::zeros());
    let (_, report) = step.solve(&[task.objective().gain(0.0)]).unwrap();
    assert_eq!(report.task_residuals(), Vector([2.0 * tiny]));
}

fn check<const D: usize>(
    q: Vector<f64, 7>,
    task: impl Fn(&DifferentialIk<f64, 7>) -> TaskLinearization<f64, 7, D>,
) {
    let arm = arm7();
    let at = |q| task(&DifferentialIk::new(&arm, &q, DT));
    let h = 1e-5;
    let numeric = central_difference(|delta| at(q + delta).residual(), h);
    // Second-order truncation and cancellation in the two evaluations,
    // over seven unit-scale joints and the final task residual.
    assert_close!(*at(q).jacobian(), numeric, 8.0 * (h * h + f64::EPSILON / h));
}

struct CoupledJoints;

impl Task<f64, 7, 1> for CoupledJoints {
    fn linearize(
        &self,
        q: &Vector<f64, 7>,
        _: &Kinematics<f64, 7>,
    ) -> (Vector<f64, 1>, Matrix<f64, 1, 7>) {
        (Vector([q[0] + q[3]]), Matrix([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]))
    }
}

#[test]
fn joint_jacobians_match_central_differences() {
    let q = Vector([0.2, 0.5, -0.3, 1.0, 0.4, -0.2, 0.3]);
    let pose = arm7().forward(&Vector([0.4, 0.1, -0.5, 1.2, 0.7, -0.3, 0.2]));
    let point = Vec3::new(1.0, 1.5, -0.3);
    let axis = Vec3::unit(2);
    check(q, |step| step.linearize(&pose));
    check(q, |step| step.linearize(&pose.rotation()));
    check(q, |step| step.linearize(&CoupledJoints));
    check(q, |step| step.at_tip(|t| task::position(t, point)));
    check(q, |step| step.at_tip(|t| task::axis(t, point, axis)));
    check(q, |step| step.at_tip(|t| task::look_at(t, axis, point)));
    check(q, |step| step.at_tip(|t| task::on_line(t, axis, Line::through(point, axis))));
    check(q, |step| step.at_tip(|t| task::on_plane(t, point, Plane::new(1.0, 0.0, 1.0, 0.5))));
}

proptest! {
    #[test]
    fn slider_matches_the_weighted_scalar_minimizer(
        q in -1.0..1.0_f64,
        target in -2.0..2.0_f64,
        weight in 0.0..3.0_f64,
        gain in 0.0..10.0_f64,
        damping in 0.0..1.0_f64,
    ) {
        let step = DifferentialIk::new(&slider(), &Vector([q]), DT)
            .velocity_limits(Vector([-0.4]), Vector([0.6]))
            .damping(damping);
        let position = step.linearize(&Vector([target]));
        let rest = step.linearize(&Vector::zeros());
        let (v, report) = step.solve(&[
            position.objective().weight(weight).gain(gain),
            rest.objective().weight(0.25),
        ]).unwrap();

        let free = (weight * gain * (target - q) - 0.25 * q) / (weight + 0.25 + damping);
        let expected = free.clamp(-0.4, 0.6).clamp((-1.0 - q) / DT, (1.0 - q) / DT);
        // Form two weighted rows, divide by the summed curvature, then clip at unit speed.
        assert_close!(v[0], expected, 16.0 * f64::EPSILON);
        prop_assert!(v[0] >= -0.4 && v[0] <= 0.6);
        prop_assert_eq!(report.task_residuals(), Vector([(q - target).abs(), q.abs()]));
        prop_assert!(report.iterations() > 0);
    }
}

#[test]
fn seven_axis_arm_tracks_a_smooth_pose_path_without_jumps() {
    let arm = arm7().with_limits(Vector([-2.0; 7]), Vector([2.0; 7]));
    let rest = Vector([0.2, 0.5, -0.3, 1.0, 0.4, -0.2, 0.3]);
    let mut q = rest;
    let mut previous = Vector::zeros();
    for i in 1..=3000 {
        let t = f64::from(i) * DT;
        let phases = Vector([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);
        let phase = phases.map(|phi: f64| (t + phi).sin() - phi.sin());
        let target = arm.forward(&(rest + phase * 0.1));
        let step = DifferentialIk::new(&arm, &q, DT)
            .velocity_limits(Vector([-0.4; 7]), Vector([0.4; 7]))
            .acceleration_limits(previous, Vector([-5.0; 7]), Vector([5.0; 7]));
        let pose = step.linearize(&target);
        let (v, report) = step.solve(&[pose.objective().gain(40.0)]).unwrap();

        // A 40 s⁻¹ servo following a path at < 0.4 units/s lags by < 0.01.
        assert!(report.task_residuals()[0] < 0.01, "{i}: {report:?}");
        assert!(v.iter().all(|x| x.abs() <= 0.4));
        // The step bounds are physical. One unit-scale ulp covers rounding
        // the bound or the integrated position before the difference.
        assert_close!(v, previous, 5.0 * DT + f64::EPSILON);
        let next = q + v * DT;
        assert_close!(next, q, 0.4 * DT + f64::EPSILON);
        assert_eq!(next, arm.clamp(next));
        q = next;
        previous = v;
    }
}

#[test]
fn wrist_crosses_a_singularity_at_bounded_speed() {
    let arm = ur5();
    let center = Vector([0.3, -1.1, 0.8, 0.4, 0.0, -0.6]);
    // The aligned wrist gives zero volume. For this fixed pose require
    // the six-column Gram elimination to resolve zero to 64 ulps per column.
    assert_close!(arm.kinematics(&center).manipulability(), 0.0, 64.0 * f64::EPSILON * 6.0);
    let mut q = center - Vector::unit(4) * 0.1;
    for i in -499..=500 {
        let target = arm.forward(&(center + Vector::unit(4) * (0.1 * f64::from(i) * DT)));
        let step =
            DifferentialIk::new(&arm, &q, DT).velocity_limits(Vector([-0.2; 6]), Vector([0.2; 6]));
        let (v, _) = step.solve(&[step.linearize(&target).objective().gain(50.0)]).unwrap();
        assert!(v.iter().all(|x| x.abs() <= 0.2));
        q += v * DT;
        // The 0.1 rad/s target gives about 0.002 rad lag at gain 50.
        // The tool offset adds a translation component to the twist.
        assert!((target.inverse() * arm.forward(&q)).log().norm() < 0.003);
    }
    assert!(q[4] > 0.09, "the wrist did not pass through zero: {q:?}");
}

#[test]
fn barrier_slows_at_both_joint_limits() {
    for sign in [-1.0, 1.0] {
        let mut q = Vector([sign * 0.98]);
        let mut previous_speed = f64::INFINITY;
        for _ in 0..30 {
            let step = DifferentialIk::new(&slider(), &q, DT).barrier_gain(0.25);
            let task = step.linearize(&Vector([sign * 2.0]));
            let (v, report) = step.solve(&[task.objective().gain(10.0)]).unwrap();
            assert_eq!(report.active_count(), 1);
            assert!(sign * v[0] > 0.0 && v[0].abs() < previous_speed);
            previous_speed = v[0].abs();
            q += v * DT;
            assert!(q[0].abs() <= 1.0);
        }
        // At gain ¼ the speed after 29 updates is 2.5 × (¾)²⁹ < 0.001.
        assert!(previous_speed < 0.001);
    }
}

#[test]
fn f32_servo_combines_acceleration_and_velocity_bounds() {
    let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let q = Vector([0.0_f32]);
    let mut previous = Vector::zeros();
    for i in 1_u8..=8 {
        let step = DifferentialIk::new(&arm, &q, 0.125)
            .velocity_limits(Vector([-1.0]), Vector([1.0]))
            .acceleration_limits(previous, Vector([-2.0]), Vector([2.0]));
        let task = step.linearize(&Vector([2.0]));
        let (v, _) = step.solve(&[task.objective()]).unwrap();
        assert_eq!(v[0], if i < 4 { 0.25 * f32::from(i) } else { 1.0 });
        previous = v;
    }
}

#[test]
fn invalid_or_conflicting_commands_do_not_produce_a_velocity() {
    let step = DifferentialIk::new(&slider(), &Vector([1.0]), DT);
    let rest = step.linearize(&Vector::zeros());
    let tasks = [rest.objective()];
    let non_finite = Err(DifferentialError::QuadraticProgram(QpError::NonFinite));
    let infeasible = Err(DifferentialError::QuadraticProgram(QpError::Infeasible));
    assert_eq!(step.solve(&[rest.objective().weight(-1.0)]), Err(DifferentialError::Coefficient));
    assert_eq!(step.barrier_gain(f64::NAN).solve(&tasks), Err(DifferentialError::BarrierGain));
    assert_eq!(step.damping(-1.0).solve(&tasks), Err(DifferentialError::Coefficient));
    assert_eq!(
        DifferentialIk::new(&slider(), &Vector([0.0]), 0.0).solve(&tasks),
        Err(DifferentialError::TimeStep)
    );
    assert_eq!(step.velocity_limits(Vector([f64::NAN]), Vector([2.0])).solve(&tasks), non_finite);
    assert_eq!(
        step.acceleration_limits(Vector([1.0]), Vector([-1.0]), Vector([1.0])).solve(&tasks),
        infeasible
    );
    let invalid = step.at_tip(|pose| task::look_at(pose, Vec3::unit(0), pose.translation()));
    assert_eq!(step.solve(&[invalid.objective()]), non_finite);
}

#[test]
fn integrating_a_saturated_velocity_cannot_round_through_the_stop() {
    for sign in [-1.0, 1.0] {
        let q = Vector([-0.926 * sign]);
        let step = DifferentialIk::new(&slider(), &q, DT);
        let target = step.linearize(&Vector([2.0 * sign]));
        let (v, _) = step.solve(&[target.objective().gain(1000.0)]).unwrap();
        let next = q + v * DT;
        assert!(next[0].abs() <= 1.0, "{next:?}");
        // The 4ε safety margin acts on a step of length < 2. Allow
        // another four unit-scale ulps for forming and integrating it.
        assert_close!(next[0].abs(), 1.0, 12.0 * f64::EPSILON);
    }
}

#[test]
fn unrepresentably_large_stop_velocity_does_not_lock_the_joint() {
    let step =
        DifferentialIk::new(&slider(), &Vector::zeros(), f64::MIN_POSITIVE / 16.0).damping(0.0);
    let target = step.linearize(&Vector([0.5]));
    let (v, _) = step.solve(&[target.objective()]).unwrap();
    assert_eq!(v, Vector([0.5]));
}

#[test]
fn coupled_joint_limits_meeting_at_rest_admit_a_descent_step() {
    let arm = arm7();
    let q = Vector([0.25, 0.75, 0.0, -1.0, -0.5, 0.75, -0.25]);
    let delta = Vector([0.0, -0.1, -0.1, -0.2, 0.2, -0.2, -0.1]);
    let target = arm.forward(&(q + delta));
    let rows = [
        Halfspace::new(Vector([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]), 0.0),
        Halfspace::new(Vector([0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0]), 0.0),
        Halfspace::new(Vector([0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), 0.0),
    ];
    let step = DifferentialIk::new(&arm, &q, 0.01)
        .velocity_limits(Vector([-0.5; 7]), Vector([0.5; 7]))
        .inequalities(&rows);
    let pose = step.linearize(&target);
    let (velocity, _) = step.solve(&[pose.objective()]).unwrap();
    // Two nonzero entries per row, with the seven-joint QR roundoff budget.
    for row in rows {
        assert!(row.normal().dot(&velocity) <= row.offset() + 64.0 * f64::EPSILON);
    }
    let residual = pose.residual();
    assert!((residual + *pose.jacobian() * velocity).norm() < residual.norm());
}

#[test]
fn braking_keeps_both_stops_reachable_over_successive_steps() {
    fn check<S: liebe::Scalar>() {
        let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY)
            .with_limits(Vector([-S::ONE]), Vector([S::ONE]));
        let dt = S::lit(0.01);
        let acceleration = S::lit(5.0);
        for sign in [-S::ONE, S::ONE] {
            for beta in [S::ONE, S::lit(0.1)] {
                let mut q = Vector::zeros();
                let mut previous = Vector::zeros();
                for _ in 0..1000 {
                    let step = DifferentialIk::new(&arm, &q, dt)
                        .barrier_gain(beta)
                        .velocity_limits(Vector([-S::ONE]), Vector([S::ONE]))
                        .acceleration_limits(
                            previous,
                            Vector([-acceleration]),
                            Vector([acceleration]),
                        );
                    let task = step.linearize(&Vector([sign * S::TWO]));
                    let (v, _) = step.solve(&[task.objective().gain(S::lit(10.0))]).unwrap();
                    let speed = sign * v[0];
                    let distance = S::ONE - sign * q[0];
                    assert!(speed >= S::ZERO && speed <= S::ONE);
                    assert!(v[0] >= previous[0] - acceleration * dt);
                    assert!(v[0] <= previous[0] + acceleration * dt);
                    // Independent continuous braking bound, with rounding for
                    // two squares/roots and a division at unit speed.
                    assert!(
                        speed.squared()
                            <= S::TWO * acceleration * distance + S::lit(8.0) * S::EPSILON
                    );
                    q += v * dt;
                    assert!(q[0].abs() <= S::ONE);
                    previous = v;
                }
                // The barrier moves at most beta times the remaining distance.
                // A stalled update is smaller than one position ulp.
                assert_close!((sign * q[0]).to_f64(), 1.0, (S::EPSILON / beta).to_f64());
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn a_joint_past_a_stop_can_return_over_multiple_steps() {
    for sign in [-1.0, 1.0] {
        for beta in [1.0, 0.1] {
            let mut q = Vector([1.01 * sign]);
            for _ in 0..11 {
                let step = DifferentialIk::new(&slider(), &q, DT)
                    .barrier_gain(beta)
                    .velocity_limits(Vector([-0.5]), Vector([0.5]));
                let target = step.linearize(&Vector::zeros());
                let (v, _) = step.solve(&[target.objective()]).unwrap();
                assert_eq!(v[0], -0.5 * sign);
                q += v * DT;
            }
            assert!(q[0].abs() <= 1.0);
        }
    }
}

#[test]
fn a_violated_limit_still_forbids_outward_commands() {
    let step = DifferentialIk::new(&slider(), &Vector([1.01]), DT)
        .velocity_limits(Vector([-0.5]), Vector([0.5]));
    let target = step.linearize(&Vector([2.0]));
    let (v, _) = step.solve(&[target.objective()]).unwrap();
    assert!(v[0] <= 0.0);
}

#[test]
fn braking_uses_the_acceleration_opposing_motion() {
    for sign in [-1.0, 1.0] {
        let (lower, upper) = if sign > 0.0 { (-2.0, 8.0) } else { (-8.0, 2.0) };
        let step = DifferentialIk::new(&slider(), &Vector([sign * 0.625]), 0.125)
            .acceleration_limits(Vector([sign]), Vector([lower]), Vector([upper]));
        let target = step.linearize(&Vector([sign * 2.0]));
        let (v, _) = step.solve(&[target.objective().gain(10.0)]).unwrap();
        // 0.375 = 1 × 0.125 + 1² / (2 × 2). Each root contributes at most one ulp.
        assert_close!(v[0], sign, 4.0 * f64::EPSILON);
    }
}

#[test]
fn a_single_remaining_braking_tick_can_land_on_the_stop() {
    let step = DifferentialIk::new(&slider(), &Vector([0.875]), 0.25).acceleration_limits(
        Vector([1.0]),
        Vector([-2.0]),
        Vector([2.0]),
    );
    let target = step.linearize(&Vector([2.0]));
    let (v, _) = step.solve(&[target.objective()]).unwrap();
    assert_eq!(v[0], 0.5);
}

#[test]
fn f32_braking_reserves_position_roundoff_at_low_acceleration() {
    let arm = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY)
        .with_limits(Vector([-1.0_f32]), Vector([1.0]));
    let dt = 0.001;
    let mut q = Vector([0.99]);
    let mut previous = Vector::zeros();
    for _ in 0..3000 {
        let step = DifferentialIk::new(&arm, &q, dt).acceleration_limits(
            previous,
            Vector([-0.01]),
            Vector([0.01]),
        );
        let target = step.linearize(&Vector([2.0]));
        let (v, _) = step.solve(&[target.objective().gain(10.0)]).unwrap();
        assert!(v[0] >= previous[0] - 0.01 * dt && v[0] <= previous[0] + 0.01 * dt);
        q += v * dt;
        assert!(q[0] <= 1.0);
        previous = v;
    }
    // At one ulp per tick, v²/(2a) costs 6 ulps and the rounding reserve 12.
    assert_close!(q[0], 1.0, 20.0 * f32::EPSILON);
}

#[test]
fn a_joint_without_braking_authority_cannot_accelerate_into_a_stop() {
    let step = DifferentialIk::new(&slider(), &Vector::zeros(), DT).acceleration_limits(
        Vector::zeros(),
        Vector::zeros(),
        Vector([1.0]),
    );
    let target = step.linearize(&Vector([2.0]));
    let (v, _) = step.solve(&[target.objective()]).unwrap();
    assert_eq!(v, Vector::zeros());
}

#[test]
fn braking_cannot_override_an_infeasible_acceleration_bound() {
    let step = DifferentialIk::new(&slider(), &Vector([1.0]), 0.01).acceleration_limits(
        Vector([0.01]),
        Vector([-0.5]),
        Vector([0.5]),
    );
    let target = step.linearize(&Vector::zeros());
    assert_eq!(
        step.solve(&[target.objective()]),
        Err(DifferentialError::QuadraticProgram(QpError::Infeasible))
    );
}

#[test]
fn cancelling_task_rows_do_not_create_a_descent_ray() {
    let joint = Screw::prismatic(Vec3::unit(0));
    let arm = Chain::new([joint; 2], Se3::IDENTITY);
    let step = DifferentialIk::new(&arm, &Vector::zeros(), DT).damping(0.0);
    let task = TaskLinearization::new(Vector([0.1, 0.2, -0.3]), Matrix([[1.0, 3.0]; 3]));
    let (v, _) = step.solve(&[task.objective()]).unwrap();
    // The mean target vanishes to rounding in the three-term sum.
    assert_close!(v[0] + 3.0 * v[1], 0.0, 3.0 * f64::EPSILON);
}

#[test]
fn a_resolved_task_after_cancellation_releases_the_bound() {
    let step = DifferentialIk::new(&slider(), &Vector::zeros(), DT)
        .damping(0.0)
        .velocity_limits(Vector([1.0]), Vector([4.0]));
    let task = TaskLinearization::new(Vector([1e16, -1e16, -6.0]), Matrix([[1.0]; 3]));
    let (v, _) = step.solve(&[task.objective()]).unwrap();
    // The large terms cancel exactly, leaving 3 v − 6 = 0.
    // Scaling, division and the final step round at speed 2.
    assert_close!(v[0], 2.0, 3.0 * f64::EPSILON * 2.0);
}

#[test]
fn opposite_large_gains_cancel_before_solving() {
    let step = DifferentialIk::new(&slider(), &Vector::zeros(), DT).damping(0.0);
    let task = TaskLinearization::new(Vector([1.0, -1.0]), Matrix([[1.0]; 2]));
    let (v, _) = step.solve(&[task.objective().gain(f64::MAX)]).unwrap();
    assert_eq!(v[0], 0.0);
}

#[test]
fn repeated_half_ulp_additions_cannot_create_a_descent_ray() {
    fn check<S: liebe::Scalar>() {
        let joint = Screw::prismatic(Vec3::unit(0));
        let arm = Chain::new([joint; 2], Se3::IDENTITY);
        let step = DifferentialIk::new(&arm, &Vector::zeros(), S::lit(DT)).damping(S::ZERO);
        // At 1 a half-ulp term rounds away, but three times that term rounds
        // up at 3. The two running sums no longer cancel proportionally.
        let mut residual = Vector([S::HALF * S::EPSILON; 34]);
        residual[0] = S::ONE;
        residual[33] = -S::ONE;
        let task = TaskLinearization::new(residual, Matrix([[S::ONE, S::lit(3.)]; 34]));
        let (v, _) = step.solve(&[task.objective()]).unwrap();
        let mean = S::lit(16. / 34.) * S::EPSILON;
        // Average at most one ulp per term and allow a two-term dot product.
        let error = v[0] + S::lit(3.) * v[1] + mean;
        assert_close!(error.to_f64(), 0.0, 3.0 * S::EPSILON.to_f64());
    }
    check::<f64>();
    check::<f32>();
}
