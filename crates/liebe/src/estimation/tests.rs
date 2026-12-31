//! Finite differences in the invariant chart and consistency over independent trajectories.

use core::f64::consts::{PI, TAU};

use proptest::prelude::*;
use proptest::test_runner::{RngAlgorithm, TestRng};

use super::*;
use crate::assert_close;
use crate::numeric::central_difference;

mod contact;
mod subnormal;

const GRAVITY: Vec3<f64> = Vec3::new(0., 0., -9.81);
const FORCE: Vec3<f64> = Vec3::new(1.1, -0.2, 9.7);

// Central differences balance O(h²) truncation against O(ε/h) roundoff.
const H: f64 = 1e-5;

const fn difference_error(h: f64) -> f64 {
    h * h + f64::EPSILON / h
}

// The shared assertion uses ≤. Keep the original strict ulp budgets.
const fn roundoff(ulps: f64, scale: f64) -> f64 {
    (ulps * f64::EPSILON * scale).next_down()
}

fn initial() -> Se23<f64> {
    Se23::new(So3::exp(Vec3::new(0.8, -0.4, 0.2)), Vec3::new(0.3, -0.7, 2.), Vec3::new(1.5, 2., 4.))
}

/// Independent power series for a spinning IMU's velocity and position increments.
fn reference(x: Se23<f64>, f: Vec3<f64>, omega: Vec3<f64>, dt: f64) -> Se23<f64> {
    let k = (omega * dt).skew();
    let mut term = f * dt;
    let mut dv = GRAVITY * dt;
    let mut dp = (x.velocity() + GRAVITY * (dt * 0.5)) * dt;
    for n in 2..42 {
        dv += x.rotation() * term;
        dp += x.rotation() * term * (dt / f64::from(n));
        term = k * term * (1. / f64::from(n));
    }
    Se23::new(x.rotation() * So3::exp(omega * dt), x.velocity() + dv, x.position() + dp)
}

#[test]
fn imu_increments_and_noise_jacobian_match_independent_series() {
    let x = initial();
    let dt = 0.3;
    let axis = Vec3::new(1., -2., 3.).normalized();
    for angle in [0., 1e-14, 1e-4, 0.1, 0.19, 0.5, 1., 1.7, PI, TAU] {
        let omega = axis * (angle / dt);
        let ImuStep { next: predicted, b, .. } = propagate(x, GRAVITY, FORCE, omega, dt);
        let exact = reference(x, FORCE, omega, dt);
        // Terms grow before cancelling in the series at 2π.
        assert_close!((predicted * exact.inverse()).log().norm(), 0., roundoff(512., 1.));
        let h = 2. * H;
        let numeric = central_difference(
            |d: Vector<f64, 6>| {
                let moved = reference(x, FORCE + d.segment(0), omega + d.segment(3), dt);
                (moved * exact.inverse()).log()
            },
            h,
        );
        // Allow for cancellation in the series over a full 2π rotation.
        assert_close!(b, numeric, 6. * difference_error(h), "angle {angle}");
    }
}

fn vector() -> impl Strategy<Value = Vec3<f64>> {
    proptest::array::uniform3(-2.0..2.0).prop_map(Vector)
}

proptest! {
    #[test]
    fn invariant_error_follows_the_same_linear_map_for_finite_offsets(
        attitude in vector(), velocity in vector(), position in vector(),
        omega in vector(), f in vector(), dt in 0.001..0.5f64,
    ) {
        let x = Se23::new(So3::exp(attitude), velocity, position);
        let xi = Vector([1.2, -0.3, 0.2, 1.0, 1.2, -3.1, 0.5, -1.8, 0.1]);
        let advance = |state| propagate(state, GRAVITY, f, omega, dt).next;
        let measured = (advance(Se23::exp(xi) * x) * advance(x).inverse()).log();
        let expected = transition(GRAVITY, dt) * xi;
        // Both trajectories accumulate rotation, integration and chart errors.
        assert_close!((measured - expected).norm(), 0., roundoff(128., 1. + expected.norm()));
    }
}

#[test]
fn position_jacobian_matches_left_perturbations() {
    let x = initial();
    let numeric = central_difference(|delta| (Se23::exp(delta) * x).position(), H);
    // The third derivative of the rotated position is bounded by ‖p‖.
    assert_close!(observation(x.position()), numeric, 1.5 * difference_error(H));
}

#[test]
fn scalar_position_update_reduces_to_gaussian_conditioning() {
    // With known attitude there is no angular uncertainty to transport on reset.
    let mut prior = Matrix::zeros();
    prior.set_block(3, 3, &(Mat3::identity() * 3.));
    let mut filter = InEkf::new(Se23::IDENTITY, prior, GRAVITY);
    let measured = Vec3::new(1., -1., 4.);
    filter.update_position(measured, Mat3::identity()).unwrap();
    let posterior = filter.covariance().block::<3, 3>(3, 3);
    // The diagonal gain is 3/4. Budget the scalar solve and Joseph update.
    assert_close!((filter.state().position() - measured * 0.75).norm(), 0., roundoff(8., 1.));
    assert_close!(posterior, Mat3::identity() * 0.75, roundoff(8., 1.));
}

#[test]
fn position_injection_transports_the_covariance_to_the_new_origin() {
    let x = initial();
    let prior = Matrix::identity() * 3.;
    let mut filter = InEkf::new(x, prior, GRAVITY);
    let measured = Vec3::new(1., -1., 4.);
    let noise = Mat3::identity();
    filter.update_position(measured, noise).unwrap();
    let (delta, posterior) =
        condition(prior, observation(x.position()), measured - x.position(), noise).unwrap();
    let reset: Matrix<_, 9, 9> = central_difference(
        |error| (Se23::exp(delta + error) * x * filter.state().inverse()).log(),
        H,
    );
    // Two nine-column products amplify the numerical reset error.
    let expected = reset * posterior.to_matrix() * reset.transpose();
    assert_close!(filter.covariance(), expected, 16. * difference_error(H));
}

#[test]
fn rejected_steps_leave_the_estimate_unchanged() {
    let mut invalid = Matrix::identity();
    invalid[0][1] = 2.;
    invalid[1][0] = 2.;
    assert_eq!(InEkf::try_new(initial(), invalid, GRAVITY), Err(FilterError::InvalidCovariance));

    let mut filter = InEkf::new(initial(), Matrix::zeros(), GRAVITY);
    let before = filter;
    assert_eq!(
        filter.update_position(Vec3::zeros(), Mat3::zeros()),
        Err(FilterError::SingularInnovation)
    );
    assert_eq!(
        filter.predict(FORCE, Vec3::zeros(), -0.1, Matrix::zeros()),
        Err(FilterError::InvalidTimeStep)
    );
    let nan = Vec3::new(f64::NAN, 0., 0.);
    assert_eq!(
        filter.predict(nan, Vec3::zeros(), 0.1, Matrix::zeros()),
        Err(FilterError::NonFinite)
    );
    assert_eq!(filter.update_position(nan, Mat3::identity()), Err(FilterError::NonFinite));
    assert_eq!(filter, before);
}

#[test]
fn stationary_f32_updates_preserve_a_symmetric_positive_covariance() {
    let gravity = Vec3::new(0.0f32, 0., -9.81);
    let mut filter = InEkf::new(Se23::IDENTITY, Matrix::identity(), gravity);
    for _ in 0..1000 {
        filter.predict(-gravity, Vec3::zeros(), 0.01, Matrix::identity() * 0.001).unwrap();
        filter.update_position(Vec3::zeros(), Mat3::identity() * 0.01).unwrap();
    }
    assert_eq!(filter.state(), Se23::IDENTITY);
    let p = filter.covariance();
    assert_eq!(p, p.transpose());
    let solved = Cholesky::try_new(p).unwrap().solve(Vector([1.; 9]));
    assert!(solved.norm().is_finite());
}

fn gaussian<const N: usize>(rng: &mut TestRng) -> Vector<f64, N> {
    Vector::from_fn(|_| {
        let radius = (-2. * (1. - rng.random::<f64>()).ln()).sqrt();
        radius * (TAU * rng.random::<f64>()).cos()
    })
}

/// Ordinary multiplicative EKF, additive world velocity and position errors.
struct Ordinary {
    x: Se23<f64>,
    p: Matrix<f64, 9, 9>,
}

impl Ordinary {
    fn predict(&mut self, f: Vec3<f64>, omega: Vec3<f64>, dt: f64, q: Matrix<f64, 6, 6>) {
        let ImuStep { next, b, .. } = propagate(self.x, GRAVITY, f, omega, dt);
        let dv = next.velocity() - self.x.velocity() - GRAVITY * dt;
        let dp =
            next.position() - self.x.position() - (self.x.velocity() + GRAVITY * (dt * 0.5)) * dt;
        let mut phi = Matrix::identity();
        phi.set_block(0, 6, &-dv.skew());
        phi.set_block(3, 0, &(Mat3::identity() * dt));
        phi.set_block(3, 6, &-dp.skew());
        // Undo the invariant coordinates for the two additive blocks of IMU noise.
        let mut additive = Matrix::<_, 9, 9>::identity();
        additive.set_block(0, 6, &-next.velocity().skew());
        additive.set_block(3, 6, &-next.position().skew());
        let g = additive * b;
        self.x = next;
        self.p = phi * self.p * phi.transpose() + g * q * g.transpose();
    }

    fn update(&mut self, z: Vec3<f64>, noise: Mat3<f64>) {
        let mut h = Matrix::zeros();
        h.set_block(0, 3, &Mat3::identity());
        let (correction, posterior) = condition(self.p, h, z - self.x.position(), noise).unwrap();
        let angle = correction.segment(6);
        self.x = Se23::new(
            So3::exp(angle) * self.x.rotation(),
            self.x.velocity() + correction.segment(0),
            self.x.position() + correction.segment(3),
        );
        let mut reset = Matrix::<_, 9, 9>::identity();
        reset.set_block(6, 6, &So3::left_jacobian(angle));
        self.p = reset * posterior.to_matrix() * reset.transpose();
    }

    fn error(&self, truth: Se23<f64>) -> Vector<f64, 9> {
        let columns = Vector::<_, 6>::concat(
            truth.velocity() - self.x.velocity(),
            truth.position() - self.x.position(),
        );
        Vector::concat(columns, (truth.rotation() * self.x.rotation().inverse()).log())
    }
}

/// `NEES = eᵀ P⁻¹ e`, one terminal sample per independent trajectory.
fn nees(error: Vector<f64, 9>, covariance: Matrix<f64, 9, 9>) -> f64 {
    error.dot(&Cholesky::try_new(covariance).unwrap().solve(error))
}

const RUNS: usize = 400;

/// One pair per trajectory shares the truth, IMU and position measurements.
fn terminal_nees(mut rng: TestRng) -> [(f64, f64); RUNS] {
    let dt = 0.02;
    let initial_sigma =
        Matrix::diagonal(&Vector([0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01]));
    let imu_sigma = Matrix::diagonal(&Vector([0.1, 0.1, 0.1, 0.03, 0.03, 0.03]));
    let position_sigma = 0.03;
    let p = initial_sigma * initial_sigma;
    let q = imu_sigma * imu_sigma;
    let noise = Mat3::identity() * (position_sigma * position_sigma);
    core::array::from_fn(|_| {
        let mut truth = Se23::exp(initial_sigma * gaussian(&mut rng));
        let mut invariant = InEkf::new(Se23::IDENTITY, p, GRAVITY);
        let mut ordinary = Ordinary { x: Se23::IDENTITY, p };
        for step in 1..=80 {
            let t = f64::from(step) * dt;
            let f = FORCE + Vec3::new(t.sin(), (2. * t).cos(), 0.);
            let omega = Vec3::new(0.2 * t.cos(), 0.1 * t.sin(), 0.5);
            truth = reference(truth, f, omega, dt);
            let error = imu_sigma * gaussian(&mut rng);
            let measured_f = f + error.segment(0);
            let measured_omega = omega + error.segment(3);
            invariant.predict(measured_f, measured_omega, dt, q).unwrap();
            ordinary.predict(measured_f, measured_omega, dt, q);
            if step % 5 == 0 {
                let z = truth.position() + gaussian(&mut rng) * position_sigma;
                invariant.update_position(z, noise).unwrap();
                ordinary.update(z, noise);
            }
        }
        let xi = (truth * invariant.state().inverse()).log();
        (nees(xi, invariant.covariance()), nees(ordinary.error(truth), ordinary.p))
    })
}

/// Under the calibrated nine-state model, NEES has mean 9 and variance 18.
fn check_consistency(mean: f64, count: f64) {
    let four_sigma = 4. * (18. / count).sqrt();
    assert_close!(mean, 9., four_sigma.next_down());
}

fn check_nees(samples: &[(f64, f64)]) {
    let count = samples.len() as f64;
    let invariant = samples.iter().map(|&(i, _)| i).sum::<f64>() / count;
    let ordinary = samples.iter().map(|&(_, o)| o).sum::<f64>() / count;
    println!("NEES over {count} trajectories: InEKF {invariant:.4}, ordinary EKF {ordinary:.4}");
    check_consistency(invariant, count);
    check_consistency(ordinary, count);
}

#[test]
fn invariant_and_ordinary_ekf_nees_are_consistent_on_the_same_trajectories() {
    let samples = terminal_nees(TestRng::deterministic_rng(RngAlgorithm::ChaCha));
    check_nees(&samples);
}

#[test]
fn paired_nees_means_agree_across_independent_seeds() {
    let batches = [1, 2, 3].map(|seed| {
        let samples = terminal_nees(TestRng::from_seed(RngAlgorithm::ChaCha, &[seed; 32]));
        check_paired_nees(&samples);
        samples
    });
    check_paired_nees(batches.as_flattened());
}

fn check_paired_nees(samples: &[(f64, f64)]) {
    check_nees(samples);
    // The two errors have strong common noise. Estimate the standard error
    // of their mean difference from independent trajectory pairs.
    let count = samples.len() as f64;
    let differences = || samples.iter().map(|&(i, o)| i - o);
    let mean = differences().sum::<f64>() / count;
    let variance = differences().map(|d| (d - mean).powi(2)).sum::<f64>() / (count - 1.);
    let standard_error = (variance / count).sqrt();
    println!("Paired NEES difference {mean:.6}, standard error {standard_error:.6}");
    // The charts differ for finite perturbations. Using the same NEES
    // sample twice would make the comparison vacuous.
    assert!(standard_error > 0.);
    assert_close!(mean, 0., 4. * standard_error);
}

#[test]
fn semidefinite_covariance_can_have_correlated_noiseless_directions() {
    // All coordinates depend on a single scalar of variance three.
    let covariance = Matrix([[3.; 9]; 9]);
    let filter = InEkf::try_new(initial(), covariance, GRAVITY).unwrap();
    assert_eq!(filter.covariance(), covariance);
}

#[test]
fn overflow_in_innovation_does_not_produce_a_zero_gain_update() {
    let p = Matrix::identity() * f64::MAX;
    let mut filter = InEkf::new(Se23::IDENTITY, p, GRAVITY);
    let before = filter;
    let noise = Mat3::identity() * f64::MAX;
    assert_eq!(filter.update_position(FORCE, noise), Err(FilterError::NonFinite));
    assert_eq!(filter, before);
}

#[test]
fn f32_prediction_keeps_accelerometer_gyro_correlations() {
    let force = Vec3::new(1.0_f32, -0.25, 9.5);
    let gravity = Vec3::new(0., 0., -9.81_f32);
    let direction = Vector([0.25, 0., 0., 0., -0.125, 0.]);
    let noise = direction.outer(&direction);
    let dt = 0.25;
    for angle in [0.0_f32, 1e-6, 0.01, 0.5, 1., core::f32::consts::PI] {
        let omega = Vec3::new(0., angle / dt, 0.);
        let mut filter = InEkf::new(Se23::IDENTITY, Matrix::zeros(), gravity);
        filter.predict(force, omega, dt, noise).unwrap();
        // A single random variable drives both sensors, so the output has rank one.
        let at = |u: f64| {
            let error = Vector(direction.0.map(f64::from)) * u;
            reference(
                Se23::IDENTITY,
                Vector(force.0.map(f64::from)) + error.segment(0),
                Vector(omega.0.map(f64::from)) + error.segment(3),
                f64::from(dt),
            )
        };
        let base = at(0.).inverse();
        let derivative: Matrix<_, 9, 1> =
            central_difference(|delta| (at(delta[0]) * base).log(), H);
        let expected = derivative * derivative.transpose();
        let measured = Matrix(filter.covariance().0.map(|row| row.map(f64::from)));
        // The reference uses f64 gravity while the filter rounds every product in f32.
        let tolerance = 32. * f64::from(f32::EPSILON) * expected.max_abs();
        assert_close!(measured, expected, tolerance.next_down());
    }
}

#[test]
fn noiseless_prediction_preserves_extreme_position_covariances() {
    for value in [f64::from_bits(1), f64::MAX] {
        let mut prior = Matrix::zeros();
        prior.set_block(3, 3, &Matrix([[value; 2]; 2]));
        let mut filter = InEkf::new(Se23::IDENTITY, prior, Vec3::zeros());
        filter.predict(Vec3::zeros(), Vec3::zeros(), 1., Matrix::zeros()).unwrap();
        assert_eq!(filter.covariance(), prior);
    }
}

#[test]
fn zero_variance_excludes_even_tiny_cross_covariance() {
    let mut invalid = Matrix::zeros();
    invalid[0][0] = 1.;
    invalid[0][1] = 1e-200;
    invalid[1][0] = 1e-200;
    assert_eq!(InEkf::try_new(initial(), invalid, GRAVITY), Err(FilterError::InvalidCovariance));
}

#[test]
fn perfectly_correlated_position_axes_give_a_singular_innovation() {
    let mut filter = InEkf::new(Se23::IDENTITY, Matrix::zeros(), GRAVITY);
    let before = filter;
    let noise = Matrix([[2., 2., 0.], [2., 2., 0.], [0., 0., 1.]]);
    assert_eq!(filter.update_position(FORCE, noise), Err(FilterError::SingularInnovation));
    assert_eq!(filter, before);
}

#[test]
fn adjoint_transport_of_a_body_prior_keeps_its_symmetric_part() {
    let mut body = Matrix::identity() * 0.01;
    body[0][1] = 0.003;
    body[1][0] = 0.003;
    body[4][8] = 0.001;
    body[8][4] = 0.001;
    let ad = initial().adjoint();
    let world = ad * body * ad.transpose();
    let filter = InEkf::try_new(initial(), world, GRAVITY).unwrap();
    assert_eq!(filter.covariance(), (world + world.transpose()) * 0.5);
}

#[test]
fn unrelated_large_variances_cannot_mask_an_asymmetric_measurement() {
    let mut noise = Mat3::identity();
    noise[2][2] = f64::MAX;
    noise[0][1] = 1.;
    let mut filter = InEkf::new(initial(), Matrix::identity(), GRAVITY);
    let before = filter;
    assert_eq!(filter.update_position(Vec3::zeros(), noise), Err(FilterError::InvalidCovariance));
    assert_eq!(filter, before);
}

#[test]
fn averaging_near_maximum_cross_covariances_does_not_overflow() {
    let a = f64::MAX * 0.75;
    let b = a.next_down();
    let p = try_covariance(Matrix([[f64::MAX, a], [b, f64::MAX]])).unwrap();
    assert_eq!(p[0][1], a * 0.5 + b * 0.5);
    assert_eq!(p, p.transpose());
}

#[test]
fn skew_is_bounded_in_correlation_units_at_both_f32_scale_extremes() {
    // σ₁σ₂ = 1, although the covariances span 240 binary exponents.
    let limit = 64. * f32::EPSILON;
    let prior = |skew| Matrix([[2_f32.powi(120), skew], [0., 2_f32.powi(-120)]]);
    assert_eq!(try_covariance(prior(limit)).unwrap()[0][1], limit * 0.5);
    assert_eq!(try_covariance(prior(limit.next_up())), Err(FilterError::InvalidCovariance));
}

/// The third row is exactly three times the second. After two pivot steps
/// the final pivot rounds to a small positive value in binary64.
fn rank_two() -> Mat3<f64> {
    let u = Vec3::unit(0);
    let v = Vec3::new(3., 1., 3.);
    u.outer(&u) + v.outer(&v)
}

#[test]
fn a_rounded_positive_pivot_cannot_create_an_observable_direction() {
    let mut p = Matrix::identity();
    p.set_block(3, 3, &rank_two());
    let mut filter = InEkf::new(Se23::IDENTITY, p, GRAVITY);
    let before = filter;
    let residual = Vec3::new(0., -3., 1.);
    assert_eq!(
        filter.update_position(residual, Mat3::zeros()),
        Err(FilterError::SingularInnovation)
    );
    assert_eq!(filter, before);
}

#[test]
fn changing_the_error_frame_cannot_create_position_uncertainty() {
    let position = Vec3::new(-0.05545668303362028, 1.9954360807707863, 3.9213702952282867);
    let state = Se23::new(So3::IDENTITY, Vec3::zeros(), position);
    let mut body = Matrix::zeros();
    body.set_block(6, 6, &Mat3::identity());
    // H Ad = [0, I, 0]. All three components of H P Hᵀ vanish in exact arithmetic.
    let ad = state.adjoint();
    let mut filter = InEkf::new(state, ad * body * ad.transpose(), GRAVITY);
    let before = filter;
    assert_eq!(
        filter.update_position(position + Vec3::unit(0), Mat3::zeros()),
        Err(FilterError::SingularInnovation)
    );
    assert_eq!(filter, before);
}

#[test]
fn innovation_rank_tracks_relative_variance_in_both_precisions() {
    fn check<S: Scalar>() {
        let position = Vec3::zeros();
        for variance in [S::MIN_POSITIVE, S::ONE, S::MAX] {
            let mut filter = InEkf::new(Se23::IDENTITY, Matrix::zeros(), position);
            let noise = Mat3::identity() * variance;
            let mut weak = noise;
            weak[1][1] = S::EPSILON * variance;
            assert_eq!(
                filter.update_position(position, weak),
                Err(FilterError::SingularInnovation)
            );
            filter.update_position(position, noise).unwrap();
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn an_overflowing_squared_lever_can_still_have_a_unit_variance_contribution() {
    // The lever is 2⁵¹² and its angular variance is 2⁻¹⁰²⁴, so H P Hᵀ = diag(1, 2, 2).
    let position = Vec3::unit(0) * 2_f64.powi(512);
    let state = Se23::new(So3::IDENTITY, Vec3::zeros(), position);
    let mut p = Matrix::identity();
    p.set_block(6, 6, &(Mat3::identity() * (f64::MIN_POSITIVE * 0.25)));
    let mut filter = InEkf::new(state, p, GRAVITY);
    filter.update_position(position, Mat3::zeros()).unwrap();
    assert_eq!(filter.state(), state);
}

#[test]
fn full_rank_subnormal_noise_remains_observable() {
    let mut filter = InEkf::new(Se23::IDENTITY, Matrix::zeros(), GRAVITY);
    let before = filter;
    filter.update_position(FORCE, Mat3::identity() * f64::from_bits(1)).unwrap();
    assert_eq!(filter, before);
}
