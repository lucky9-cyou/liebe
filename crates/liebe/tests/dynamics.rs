//! Rigid-body integrators: structure preservation and convergence order.

use liebe::dynamics::{
    CrouchGrossman3, ExternalLoad, Free, Integrator, Lgvi, Loads, RigidBody, RkMk4, State,
};
use liebe::{LieGroup, Mat3, Scalar, So3, Vec3, assert_close};

const EPS: f64 = f64::EPSILON;

/// An asymmetric body with all three principal moments distinct.
fn tumbler() -> RigidBody<f64> {
    RigidBody::principal(Vec3::new(1.0, 2.0, 3.0), 1.0)
}

/// Spinning close to the unstable intermediate axis, so the motion tumbles.
fn tumbling() -> State<f64> {
    State::spinning(So3::exp(Vec3::new(0.3, -0.2, 0.1)), Vec3::new(0.2, 2.0, 0.3))
}

/// A Lagrange top: symmetric about its body z axis, pivoting at the origin, with its centre
/// of mass at `ρ = (0, 0, ℓ)`.
struct HeavyTop {
    weight: f64,
    lever: Vec3<f64>,
}

impl HeavyTop {
    const fn new() -> Self {
        Self { weight: 9.81 * 0.5, lever: Vec3::new(0.0, 0.0, 0.5) }
    }

    /// Body inertia about the pivot.
    fn body() -> RigidBody<f64> {
        RigidBody::principal(Vec3::new(1.0, 1.0, 0.4), 1.0)
    }

    fn state() -> State<f64> {
        State::spinning(So3::exp(Vec3::new(0.5, 0.1, 0.0)), Vec3::new(0.3, -0.2, 4.0))
    }

    fn potential(&self, attitude: &So3<f64>) -> f64 {
        self.weight * (*attitude * self.lever)[2]
    }
}

impl Loads<f64> for HeavyTop {
    /// `τ = m g (Rᵀ e₃) × ρ`: gravity acting at the centre of mass, in the body frame.
    fn load(&self, attitude: &So3<f64>, _: &Vec3<f64>) -> ExternalLoad<f64> {
        let up = attitude.inverse() * Vec3::new(0.0, 0.0, 1.0);
        ExternalLoad::torque(up.cross(&self.lever) * self.weight)
    }
}

fn relative(a: Vec3<f64>, b: Vec3<f64>) -> f64 {
    (a - b).norm() / b.norm()
}

fn distance(a: &State<f64>, b: &State<f64>) -> f64 {
    let attitude = (a.attitude.inverse() * b.attitude).log().norm();
    attitude
        + (a.angular_momentum - b.angular_momentum).norm()
        + (a.position - b.position).norm()
        + (a.linear_momentum - b.linear_momentum).norm()
}

/// Energy errors `|E_k − E_0|` along a trajectory.
fn energy_errors(
    integrator: &impl Integrator<f64>,
    body: &RigidBody<f64>,
    state: State<f64>,
    h: f64,
    steps: usize,
) -> Vec<f64> {
    let initial = body.kinetic_energy(&state);
    let mut state = state;
    (0..steps)
        .map(|_| {
            state = integrator.step(body, &Free, &state, h).state();
            (body.kinetic_energy(&state) - initial).abs()
        })
        .collect()
}

fn max(errors: &[f64]) -> f64 {
    liebe::linalg::max_abs(errors.iter().copied())
}

// ---- LGVI ---------------------------------------------------------------------------------

#[test]
fn angular_velocity_is_independent_of_the_inertia_scale() {
    fn check<S: Scalar>() {
        let axis = Vec3::unit(2);
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        for moment in [S::MIN_POSITIVE, S::ONE / S::MIN_POSITIVE, tiny] {
            let body = RigidBody::new(Mat3::identity() * moment, S::ONE);
            let state = State::spinning(So3::IDENTITY, axis * moment);
            assert_eq!(body.angular_velocity(&state), axis);
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn angular_velocity_recovers_after_an_overflowing_inverse_product() {
    fn check<S: Scalar>() {
        let zero = S::ZERO;
        let one = S::ONE;
        let inertia =
            liebe::Matrix([[one, one, zero], [one, S::TWO, zero], [zero, zero, S::lit(3.)]]);
        let body = RigidBody::new(inertia, one);
        // The first row of J⁻¹ gives 2 MAX − MAX.
        let state = State::spinning(So3::IDENTITY, Vec3::new(S::MAX, S::MAX, zero));
        assert_eq!(body.angular_velocity(&state), Vec3::new(S::MAX, zero, zero));
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn lgvi_free_spin_is_independent_of_the_inertia_scale() {
    fn check<S: Scalar>() {
        let axis = Vec3::unit(2);
        // A spherical top satisfies sin θ = h |Π| / J = ½. Allow the Newton
        // tolerance plus the rounding in quaternion normalization and log.
        let expected = axis * (S::PI / S::lit(6.0));
        for moment in [
            S::MIN_POSITIVE.sqrt(),
            S::ONE / S::MIN_POSITIVE.sqrt(),
            S::MAX,
            S::MIN_POSITIVE * S::EPSILON,
        ] {
            let body = RigidBody::new(Mat3::identity() * moment, S::ONE);
            let state = State::spinning(So3::IDENTITY, axis * moment);
            let step = Lgvi::default().step(&body, &Free, &state, S::HALF);
            assert!(step.converged());
            assert!((step.state().attitude.log() - expected).norm() <= S::lit(32.) * S::EPSILON);
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn lgvi_resolves_angular_impulses_on_a_spherical_top_with_subnormal_inertia() {
    fn check<S: Scalar>() {
        let axis = Vec3::unit(2);
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let moment = S::MIN_POSITIVE / S::lit(4.);
        // Each case has sin θ = h(Π + hτ/2)/J = ½. Scaling Π, τ or h first
        // can overflow, while forming the unscaled half impulse can lose it.
        let expected = axis * (S::PI / S::lit(6.));
        for (inertia, h, momentum, torque) in [
            (moment, S::MIN_POSITIVE.sqrt() / S::lit(8.), S::ZERO, S::lit(16.)),
            (moment, moment / S::lit(32.), S::lit(16.), S::ZERO),
            (moment, S::lit(16.), S::ZERO, moment / S::lit(256.)),
            (tiny, S::ONE, S::ZERO, tiny),
        ] {
            let state = State::spinning(So3::IDENTITY, axis * momentum);
            let body = RigidBody::new(Mat3::identity() * inertia, S::ONE);
            let loads = |_: &So3<S>, _: &Vec3<S>| ExternalLoad::torque(axis * torque);
            let step = Lgvi::default().step(&body, &loads, &state, h);
            assert!(step.converged(), "{step:?}");
            assert!((step.state().attitude.log() - expected).norm() <= S::lit(32.) * S::EPSILON);
            assert_eq!(step.state().angular_momentum, axis * (momentum + torque * h));
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn lgvi_accepts_a_second_torque_too_large_for_the_cayley_scale() {
    let axis = Vec3::unit(2);
    let moment = f64::MIN_POSITIVE / 4.;
    let body = RigidBody::new(Mat3::identity() * moment, 1.);
    let state = State::spinning(So3::IDENTITY, Vec3::zeros());
    let loads = |attitude: &So3<f64>, _: &Vec3<f64>| {
        ExternalLoad::torque(axis * if *attitude == So3::IDENTITY { moment } else { 16. })
    };
    let step = Lgvi::default().step(&body, &loads, &state, 1.);
    assert!(step.converged());
    assert_eq!(step.state().angular_momentum, axis * 8.);
}

#[test]
fn lgvi_reports_a_singular_newton_matrix_without_applying_an_invalid_step() {
    let body = RigidBody::new(Mat3::identity(), 1.0);
    // With φ₀ = g/2 and |g|² = 2, the Newton matrix kills g.
    let state = State::spinning(So3::IDENTITY, Vec3::new(1.0, 1.0, 0.0));
    let step = Lgvi::default().step(&body, &Free, &state, 1.0);
    assert!(!step.converged());
    assert_eq!(step.iterations(), 1);
    assert_eq!(step.state(), state);
}

#[test]
fn lgvi_rejects_a_non_finite_torque_before_newton() {
    let body = tumbler();
    let state = tumbling();
    let loads = |_: &So3<f64>, _: &Vec3<f64>| ExternalLoad::torque(Vec3::new(f64::NAN, 0., 0.));
    let step = Lgvi::default().step(&body, &loads, &state, 0.1);
    assert!(!step.converged());
    assert_eq!(step.iterations(), 0);
    assert_eq!(step.state(), state);
}

#[test]
fn lgvi_keeps_the_initial_guess_with_a_zero_iteration_budget() {
    let body = tumbler();
    let state = State::spinning(So3::IDENTITY, Vec3::unit(0));
    let integrator = Lgvi { max_iterations: 0, ..Lgvi::default() };
    let step = integrator.step(&body, &Free, &state, 0.5);
    assert!(!step.converged());
    assert_eq!(step.iterations(), 0);
    assert_eq!(step.state().attitude, So3::from_quaternion([1., 0.25, 0., 0.]));
}

#[test]
fn lgvi_solves_its_implicit_equation() {
    let (body, state, h) = (tumbler(), tumbling(), 0.1);
    let step = Lgvi::default().step(&body, &Free, &state, h);
    assert!(step.converged() && step.iterations() <= 6, "{} iterations", step.iterations());

    let f = (state.attitude.inverse() * step.state().attitude).to_matrix();
    let j = body.inertia();
    let j_d = Mat3::identity() * (0.5 * (j[0][0] + j[1][1] + j[2][2])) - j;
    let lhs = (f * j_d - j_d * f.transpose()).vee();
    // The Cayley solve stops at 16ε. Recovering F from both attitudes
    // and evaluating its antisymmetric part adds a similar error.
    assert_close!(relative(lhs, state.angular_momentum * h), 0.0, 32.0 * EPS);
}

fn assert_momentum_conserved(steps: usize) {
    let (body, mut state, h) = (tumbler(), tumbling(), 0.05);
    let initial = state.spatial_angular_momentum();
    let lgvi = Lgvi::default();
    for _ in 0..steps {
        let step = lgvi.step(&body, &Free, &state, h);
        assert!(step.converged());
        state = step.state();
    }
    let drift = relative(state.spatial_angular_momentum(), initial);
    // The two rotations cancel analytically. Model their roundoff as
    // a random walk with a few ulps per step at the initial momentum scale.
    assert_close!(drift, 0.0, 4.0 * EPS * (steps as f64).sqrt(), "{steps} steps");
}

#[test]
fn lgvi_conserves_spatial_angular_momentum() {
    assert_momentum_conserved(10_000);
}

#[test]
fn lgvi_conserves_spatial_angular_momentum_over_a_million_steps() {
    assert_momentum_conserved(1_000_000);
}

#[test]
fn lgvi_energy_error_stays_bounded_while_rkmk_drifts() {
    let (body, state, h, steps) = (tumbler(), tumbling(), 0.2, 20_000);

    // At doubled duration the peak oscillation should be comparable (factor 1),
    // while a secular error doubles. Halfway separates the two regimes.
    let lgvi = energy_errors(&Lgvi::default(), &body, state, h, steps);
    let (early, late) = lgvi.split_at(steps / 2);
    assert!(
        max(late) < 1.5 * max(early),
        "LGVI energy error grew: {:e} → {:e}",
        max(early),
        max(late)
    );

    // Allow 10% departure from linear growth over the two halves.
    let rkmk = energy_errors(&RkMk4, &body, state, h, steps);
    let (half, end) = (rkmk[steps / 2 - 1], rkmk[steps - 1]);
    assert!(end > 1.8 * half, "RK-MK energy error did not drift: {half:e} → {end:e}");
}

#[test]
fn lgvi_heavy_top_conserves_its_momentum_maps() {
    let (top, body, mut state, h) = (HeavyTop::new(), HeavyTop::body(), HeavyTop::state(), 0.01);
    let vertical = |s: &State<f64>| s.spatial_angular_momentum()[2];
    let axial = |s: &State<f64>| s.angular_momentum[2];
    let energy = |s: &State<f64>| body.kinetic_energy(s) + top.potential(&s.attitude);
    let (vertical0, axial0, energy0) = (vertical(&state), axial(&state), energy(&state));

    let mut energy_error: f64 = 0.0;
    let steps = 10_000;
    for _ in 0..steps {
        let step = Lgvi::default().step(&body, &top, &state, h);
        assert!(step.converged());
        state = step.state();
        energy_error = liebe::linalg::max_abs([energy_error, energy(&state) - energy0]);
    }
    // Two torque kicks per step double the free-rotation roundoff budget.
    let roundoff = 8.0 * EPS * f64::from(steps).sqrt();
    assert_close!(vertical(&state), vertical0, roundoff * vertical0.abs());
    assert_close!(axial(&state), axial0, roundoff * axial0.abs());
    // Second-order LGVI conserves a modified energy differing by O(h²).
    assert_close!(energy_error, 0.0, (h * h + roundoff) * energy0.abs());
}

// ---- Convergence order --------------------------------------------------------------------

const COARSE_STEPS: usize = 32;
const REFERENCE_STEPS: usize = 4096;

fn observed_order(integrator: &impl Integrator<f64>) -> f64 {
    let (top, body, state, duration) = (HeavyTop::new(), HeavyTop::body(), HeavyTop::state(), 1.0);
    let run = |integrator: &dyn Fn(&State<f64>, f64) -> State<f64>, steps: usize| {
        let h = duration / steps as f64;
        (0..steps).fold(state, |s, _| integrator(&s, h))
    };
    let reference = run(&|s, h| RkMk4.step(&body, &top, s, h).state(), REFERENCE_STEPS);
    let coarse = run(&|s, h| integrator.step(&body, &top, s, h).state(), COARSE_STEPS);
    let fine = run(&|s, h| integrator.step(&body, &top, s, h).state(), 2 * COARSE_STEPS);
    (distance(&coarse, &reference) / distance(&fine, &reference)).log2()
}

#[test]
fn integrators_converge_at_their_nominal_order() {
    for (name, order, observed) in [
        ("LGVI", 2, observed_order(&Lgvi::default())),
        ("Crouch–Grossman", 3, observed_order(&CrouchGrossman3)),
        ("RK-MK", 4, observed_order(&RkMk4)),
    ] {
        // E(h) = C hᵖ(1 + O(ωh)), so the log ratio also has O(ωh) bias.
        // The top spins at 4 rad/s. The smaller, fine-grid error (h/2)ᵖ
        // amplifies the accumulated roundoff of the reference trajectory.
        let h = 1.0 / COARSE_STEPS as f64;
        let roundoff = REFERENCE_STEPS as f64 * EPS / (0.5 * h).powi(order);
        assert_close!(observed, f64::from(order), 4.0 * h + roundoff, "{name}");
    }
}

// ---- Translation and SE(3) ----------------------------------------------------------------

#[test]
fn lgvi_follows_a_ballistic_parabola_exactly() {
    let (body, gravity) = (RigidBody::principal(Vec3::new(1.0, 2.0, 3.0), 2.0), 9.81);
    let loads =
        |_: &So3<f64>, _: &Vec3<f64>| ExternalLoad::force(Vec3::new(0.0, 0.0, -2.0 * gravity));
    let state = State {
        linear_momentum: Vec3::new(2.0, 0.0, 10.0),
        ..State::spinning(So3::IDENTITY, Vec3::new(0.0, 0.3, 0.0))
    };
    let (h, steps) = (0.01, 200);
    let end = Lgvi::default().integrate(&body, &loads, &state, h, steps);
    assert!(end.converged());

    let t = h * steps as f64;
    let expected = Vec3::new(t, 0.0, 5.0 * t - 0.5 * gravity * t * t);
    // Constant acceleration is integrated exactly, leaving two sums
    // (momentum and position) at the scale of the gravitational displacement.
    let tolerance = steps as f64 * EPS * (0.5 * gravity * t * t);
    assert_close!((end.state().position - expected).norm(), 0.0, tolerance);
}

#[test]
fn free_body_away_from_the_origin_conserves_total_angular_momentum() {
    let body = tumbler();
    let state = State {
        position: Vec3::new(1.0, -2.0, 0.5),
        linear_momentum: Vec3::new(0.3, 0.1, -0.2),
        ..tumbling()
    };
    let initial = state.spatial_angular_momentum();
    let steps = 2_000;
    let end = Lgvi::default().integrate(&body, &Free, &state, 0.05, steps).state();
    // Include rounding of the orbital term x × p as the lever arm grows.
    let roundoff = 9.0 * EPS * (steps as f64).sqrt();
    assert_close!(relative(end.spatial_angular_momentum(), initial), 0.0, roundoff);
    assert_eq!(end.linear_momentum, state.linear_momentum);
    let drifted = state.position + state.linear_momentum * (0.05 * steps as f64);
    // Adding the same increment can round in the same direction for an
    // entire binade. This trajectory accumulates about 2ε per addition.
    assert_close!((end.position - drifted).norm(), 0.0, 2.0 * EPS * steps as f64);
    // The attitude enters twice in the motor round trip. Its norm
    // accumulates O(√N ε) roundoff across the free rotations.
    let tolerance = 2.0 * EPS * (steps as f64).sqrt() * end.position.norm();
    assert_close!((end.pose().translation() - end.position).norm(), 0.0, tolerance);
}

// ---- f32 ----------------------------------------------------------------------------------

#[test]
fn f32_lgvi_conserves_momentum() {
    let body = RigidBody::<f32>::principal(Vec3::new(1.0, 2.0, 3.0), 1.0);
    let state = State::spinning(So3::exp(Vec3::new(0.3, -0.2, 0.1)), Vec3::new(0.2, 2.0, 0.3));
    let initial = state.spatial_angular_momentum();
    let end = Lgvi::default().integrate(&body, &Free, &state, 0.05, 1_000);
    assert!(end.converged());
    let drift = (end.state().spatial_angular_momentum() - initial).norm() / initial.norm();
    // Two rotations per step, with drift growing as √N in this free motion.
    assert_close!(drift, 0.0, 2.0 * f32::EPSILON * 1_000.0_f32.sqrt());
}

#[test]
fn lgvi_retains_tiny_torque_when_another_axis_needs_unscaled_impulses() {
    fn check<S: Scalar>() {
        let tiny = S::MIN_POSITIVE * S::EPSILON;
        let body = RigidBody::new(Mat3::identity() * tiny, S::ONE);
        let state = State::spinning(So3::IDENTITY, Vec3::zeros());
        let loads = |r: &So3<S>, _: &Vec3<S>| {
            let x = if *r == So3::IDENTITY { S::ZERO } else { S::lit(16.0) };
            ExternalLoad::torque(Vec3::new(x, S::ZERO, tiny))
        };
        // The spin about z leaves both half impulses parallel to z. Their
        // sum is exactly representable even though each rounds to zero.
        let step = Lgvi::default().step(&body, &loads, &state, S::ONE);
        assert!(step.converged());
        assert_eq!(step.state().angular_momentum, Vec3::new(S::lit(8.0), S::ZERO, tiny));
    }
    check::<f32>();
    check::<f64>();
}
