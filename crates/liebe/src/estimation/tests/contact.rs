//! Independent checks of the kinematic observation, invariant coordinates and walking error.

use super::*;
use crate::Se3;
use crate::kinematics::{Chain, Screw};

const TOE: Vec3<f64> = Vec3::new(0., 0., -0.05);
const LENGTH: f64 = 0.35;

fn hip(side: f64) -> Vec3<f64> {
    Vec3::new(0.025, side * 0.09, -0.035)
}

/// Hip roll, hip pitch and knee pitch. The toe lies below the ankle frame.
fn leg(side: f64) -> Chain<f64, 3> {
    let hip = hip(side);
    let knee = hip - Vec3::unit(2) * LENGTH;
    let ankle = knee - Vec3::unit(2) * LENGTH - TOE;
    Chain::new(
        [
            Screw::revolute(Vec3::unit(0), hip),
            Screw::revolute(Vec3::unit(1), hip),
            Screw::revolute(Vec3::unit(1), knee),
        ],
        Se3::from_translation(ankle),
    )
}

fn encoder_sigma() -> Mat3<f64> {
    Matrix([[0.003, 0., 0.], [0.001, 0.002, 0.], [0., -0.001, 0.004]])
}

fn contact() -> FootContact<f64> {
    let q = Vector([0.3, -0.9, 1.2]);
    let sigma = encoder_sigma();
    FootContact::try_new(&leg(1.), &q, TOE, sigma * sigma.transpose()).unwrap()
}

proptest! {
    #[test]
    fn toe_covariance_matches_central_differences_of_the_offset_point(
        q in vector(), local in vector(),
    ) {
        let chain = leg(1.);
        let sigma = encoder_sigma();
        let foot = FootContact::try_new(&chain, &q, local, sigma * sigma.transpose()).unwrap();
        let at = |delta| chain.forward(&(q + delta)) * local;
        let j: Mat3<_> = central_difference(at, H);
        let expected = (j * sigma) * (j * sigma).transpose();
        // Two different orders of the four pose products. The derivative also has
        // O(h² + ε/h) error, scaled by the squared encoder standard deviation.
        assert_close!((foot.position() - at(Vec3::zeros())).norm(), 0., roundoff(64., 1.));
        let tolerance = 16. * difference_error(H) * sigma.max_abs().powi(2);
        assert_close!(foot.covariance(), expected, tolerance);
    }
}

#[test]
fn known_anchor_jacobian_differentiates_the_body_observation() {
    let x = initial();
    let anchor = Vec3::new(-0.3, 1.4, 0.2);
    let h = central_difference(
        |delta| {
            let moved = Se23::exp(delta) * x;
            let y = moved.rotation().inverse() * (anchor - moved.position());
            anchor - x.position() - x.rotation() * y
        },
        H,
    );
    // The derivative includes one world-to-body rotation and its inverse.
    assert_close!(h, observation(anchor), 3. * difference_error(H));
}

#[test]
fn known_anchor_conditions_on_rotated_correlated_encoder_noise() {
    let x = initial();
    let foot = contact();
    let rotation = x.rotation().to_matrix();
    let anchor = x.position() + rotation * foot.position() + Vec3::new(0.02, -0.01, 0.03);
    let noise = Mat3::diagonal(&Vector([2e-6, 3e-6, 5e-6]));
    let prior = Matrix::identity() * 1e-5;
    let mut filter = InEkf::new(x, prior, GRAVITY);
    filter.update_contact(foot, anchor, noise).unwrap();

    // In body coordinates use y − R̂ᵀ(d − p̂), leaving the encoder noise unrotated.
    let (delta, p) = condition(
        prior,
        -rotation.transpose() * observation(anchor),
        foot.position() - rotation.transpose() * (anchor - x.position()),
        foot.covariance() + rotation.transpose() * noise * rotation,
    )
    .unwrap();
    let reset = Se23::left_jacobian(delta);
    let expected = Se23::exp(delta) * x;
    // The rotated 3×3 system and its inverse introduce a few dozen ulps.
    assert_close!((filter.state() * expected.inverse()).log().norm(), 0., roundoff(64., 1.));
    assert_close!(
        filter.covariance(),
        reset * p.to_matrix() * reset.transpose(),
        roundoff(64., prior.max_abs())
    );
}

#[test]
fn a_second_surveyed_foot_resolves_yaw_about_the_first() {
    let z = Vec3::<f64>::unit(2);
    let x = Vec3::unit(0);
    let chain = Chain::new([Screw::prismatic(x)], Se3::IDENTITY);
    let foot = |q| FootContact::try_new(&chain, &Vector([q]), -z, Matrix::zeros()).unwrap();
    let first = x - z;
    // An infinitesimal world yaw about d is [0; d × z; z] in this chart.
    let yaw = Vector::concat(Vec3::zeros(), Vector::<_, 6>::concat(first.cross(&z), z));
    let prior = yaw.outer(&yaw);
    let mut filter = InEkf::new(Se23::IDENTITY, prior, GRAVITY);
    filter.update_contact(foot(1.), first, Mat3::identity()).unwrap();
    assert_eq!(filter.covariance(), prior);
    filter.update_contact(foot(-1.), -x - z, Mat3::identity()).unwrap();
    // The baseline of two metres contributes four units of yaw information.
    assert_close!(filter.covariance()[8][8], 0.2, roundoff(4., 1.));
}

#[test]
fn touchdown_and_lift_off_preserve_the_navigation_marginal() {
    let filter = InEkf::new(initial(), Matrix::identity(), GRAVITY);
    let foot = contact();
    let stance = filter.touchdown(foot).unwrap();
    let r = initial().rotation().to_matrix();
    let noise = r * foot.covariance() * r.transpose();
    let p = stance.covariance();
    assert_eq!(p.block::<9, 3>(0, 9), Matrix::zeros());
    // Symmetrizing the rotated three-term products costs a few ulps.
    assert_close!(p.block::<3, 3>(9, 9), noise, roundoff(4., noise.max_abs()));
    assert_eq!(stance.lift_off(), filter);
}

/// Product chart on the navigation state and an additional spatial column.
fn perturb(x: Se23<f64>, u: Vec3<f64>, delta: Vector<f64, 12>) -> (Se23<f64>, Vec3<f64>) {
    let increment = Se23::exp(delta.segment(0));
    let lever = increment.rotation() * u + So3::left_jacobian(delta.segment(6)) * delta.segment(9);
    (increment * x, lever)
}

fn difference(
    (x, u): (Se23<f64>, Vec3<f64>),
    (base, lever): (Se23<f64>, Vec3<f64>),
) -> Vector<f64, 12> {
    let error = x * base.inverse();
    let foot = So3::left_jacobian_inv(error.rotation().log()) * (u - error.rotation() * lever);
    Vector::concat(error.log(), foot)
}

#[test]
fn fixed_foot_prediction_matches_differentiating_the_joint_flow() {
    let mut stance =
        InEkf::new(initial(), Matrix::identity() * 0.01, GRAVITY).touchdown(contact()).unwrap();
    let dt = 0.12;
    let omega = Vec3::new(1., -2., 0.3);
    let noise = Matrix::identity() * 0.3;
    let p = stance.covariance();
    let x = stance.state();
    let u = stance.anchor() - x.position();
    let advance = |delta, error: Vector<f64, 6>| {
        let (start, lever) = perturb(x, u, delta);
        let next = reference(start, FORCE + error.segment(0), omega + error.segment(3), dt);
        (next, lever + start.position() - next.position())
    };
    let exact = advance(Vector::zeros(), Vector::zeros());
    let phi = central_difference(|d| difference(advance(d, Vector::zeros()), exact), H);
    let b = central_difference(|e| difference(advance(Vector::zeros(), e), exact), H);
    let expected = phi * p * phi.transpose() + b * noise * b.transpose();
    stance.predict(FORCE, omega, dt, noise).unwrap();
    // The series and two poses in the difference each accumulate roundoff divided by h.
    assert_close!(stance.covariance(), expected, 16. * difference_error(H) * expected.max_abs());
    // Recovering the fixed point adds two rounded world-frame coordinates.
    assert_close!((stance.anchor() - (x.position() + u)).norm(), 0., roundoff(16., 1.));
}

#[test]
fn stance_correction_transports_all_cross_covariances() {
    let foot = contact();
    let mut stance =
        InEkf::new(initial(), Matrix::identity() * 0.1, GRAVITY).touchdown(foot).unwrap();
    stance.predict(FORCE, Vec3::new(-1., 1., 0.5), 0.1, Matrix::identity()).unwrap();
    let x = stance.state();
    let u = stance.anchor() - x.position();
    let r = x.rotation().to_matrix();
    let mut h = Matrix::zeros();
    h.set_block(0, 9, &Mat3::identity());
    let (delta, posterior) = condition(
        stance.covariance(),
        h,
        r * foot.position() - u,
        r * foot.covariance() * r.transpose(),
    )
    .unwrap();
    let exact = perturb(x, u, delta);
    let reset: Matrix<_, 12, 12> =
        central_difference(|e| difference(perturb(x, u, delta + e), exact), H);
    let expected = reset * posterior.to_matrix() * reset.transpose();
    stance.update_contact(foot).unwrap();
    let corrected = (stance.state(), stance.anchor() - stance.state().position());
    // Subtracting the two world positions costs a few ulps, amplified by the gain.
    assert_close!(difference(corrected, exact).norm(), 0., roundoff(256., 1.));
    // The finite-difference reset enters both sides of the covariance.
    assert_close!(stance.covariance(), expected, 16. * difference_error(H) * expected.max_abs());
}

#[test]
fn relative_contacts_preserve_translation_and_yaw_gauge_freedoms() {
    let mut p = Matrix::zeros();
    p.set_block(3, 3, &Mat3::identity());
    p[8][8] = 1.;
    let foot = contact();
    let mut stance = InEkf::new(Se23::IDENTITY, p, GRAVITY).touchdown(foot).unwrap();
    for _ in 0..20 {
        stance.predict(-GRAVITY, Vec3::zeros(), 0.1, Matrix::zeros()).unwrap();
        stance.update_contact(foot).unwrap();
    }
    assert_eq!(stance.lift_off().covariance(), p);
}

#[test]
fn position_fix_during_stance_updates_the_foot_through_cross_covariance() {
    let mut filter = InEkf::new(initial(), Matrix::identity() * 0.1, GRAVITY);
    let mut stance = filter.touchdown(contact()).unwrap();
    let omega = Vec3::new(0.1, -0.2, 0.3);
    filter.predict(FORCE, omega, 0.1, Matrix::identity()).unwrap();
    stance.predict(FORCE, omega, 0.1, Matrix::identity()).unwrap();
    let anchor = stance.anchor();
    let z = filter.state().position() + Vec3::unit(0);
    filter.update_position(z, Mat3::identity() * 0.01).unwrap();
    stance.update_position(z, Mat3::identity() * 0.01).unwrap();
    assert_ne!(stance.anchor(), anchor);
    assert_eq!(stance.lift_off(), filter);
}

#[test]
fn invalid_contact_inputs_and_singular_measurements_leave_estimates_unchanged() {
    let chain = leg(-1.);
    let q = Vector([0., -0.3, 0.6]);
    let mut noise = Mat3::identity();
    noise[0][1] = f64::NAN;
    assert_eq!(FootContact::try_new(&chain, &q, TOE, noise), Err(FilterError::InvalidCovariance));
    let nan = Vec3::new(0., f64::NAN, 0.);
    assert_eq!(
        FootContact::try_new(&chain, &nan, TOE, Mat3::identity()),
        Err(FilterError::NonFinite)
    );

    let foot = FootContact::try_new(&chain, &q, TOE, Mat3::zeros()).unwrap();
    let mut filter = InEkf::new(initial(), Matrix::zeros(), GRAVITY);
    let before = filter;
    assert_eq!(
        filter.update_contact(foot, Vec3::zeros(), noise),
        Err(FilterError::InvalidCovariance)
    );
    assert_eq!(filter.update_contact(foot, nan, Mat3::identity()), Err(FilterError::NonFinite));
    assert_eq!(
        filter.update_contact(foot, Vec3::zeros(), Mat3::zeros()),
        Err(FilterError::SingularInnovation)
    );
    assert_eq!(filter, before);

    let mut stance = filter.touchdown(foot).unwrap();
    let before = stance;
    assert_eq!(stance.update_contact(foot), Err(FilterError::SingularInnovation));
    assert_eq!(stance.update_position(nan, Mat3::identity()), Err(FilterError::NonFinite));
    assert_eq!(
        stance.predict(nan, Vec3::zeros(), 0.1, Matrix::identity()),
        Err(FilterError::NonFinite)
    );
    assert_eq!(stance, before);
}

#[test]
fn a_small_f32_leg_variance_survives_a_large_translation_prior() {
    let x = Vec3::<f32>::unit(0);
    let z = Vec3::unit(2);
    let chain = Chain::new([Screw::revolute(x, Vec3::zeros())], Se3::IDENTITY);
    let encoder_variance = 1e-8;
    let foot =
        FootContact::try_new(&chain, &Vector([0.]), -z, Matrix([[encoder_variance]])).unwrap();
    let filter = InEkf::new(Se23::IDENTITY, Matrix::identity(), -z);
    let mut stance = filter.touchdown(foot).unwrap();
    // Subtracting two absolute variances of order one would erase 1e−8 in f32.
    let mut noise = Matrix::zeros();
    noise.set_block(0, 0, &(Mat3::identity() * 1e-4));
    for _ in 0..100 {
        stance.predict(z, Vec3::zeros(), 0.01, noise).unwrap();
        stance.update_contact(foot).unwrap();
    }
    assert_eq!(stance.state(), Se23::IDENTITY);
    let p = stance.covariance();
    assert_eq!(p, p.transpose());
    assert!(p[10][10] > 0. && p[10][10] < encoder_variance);
}

/// Closed-form inverse geometry for the leg. Generates encoder angles without
/// using either the tested PoE forward kinematics or its Jacobian.
fn encoders(truth: Se23<f64>, side: f64, anchor: Vec3<f64>) -> Vec3<f64> {
    let target = truth.rotation().inverse() * (anchor - truth.position()) - hip(side);
    let [x, y, z] = target.0;
    let half_knee = (target.norm() / (2. * LENGTH)).acos();
    Vector([y.atan2(-z), (-x).atan2(y.hypot(z)) - half_knee, 2. * half_knee])
}

const DT: f64 = 0.02;
const ANCHOR_SIGMA: f64 = 0.002;
const HIP_SPEED: f64 = 0.25;
const YAW_RATE: f64 = 0.15;

/// Constant speed and yaw rate give exactly known IMU samples and trajectories.
fn walking(frame: u32) -> Se23<f64> {
    let t = f64::from(frame) * DT;
    let v = Vec3::unit(0) * HIP_SPEED;
    Se23::new(So3::exp(Vec3::unit(2) * (t * YAW_RATE)), v, v * t + Vec3::unit(2) * 0.56)
}

#[derive(Default)]
struct Statistics {
    nees: f64,
    position_squared: f64,
    speed_squared: f64,
}

impl Statistics {
    fn record(&mut self, filter: InEkf<f64>, truth: Se23<f64>) {
        let x = filter.state();
        self.nees += nees((truth * x.inverse()).log(), filter.covariance());
        self.position_squared += (truth.position() - x.position()).norm_squared();
        self.speed_squared += (truth.velocity() - x.velocity()).norm_squared();
    }

    fn report(&self, name: &str, count: f64) -> (f64, f64) {
        let mean_nees = self.nees / count;
        let position = (self.position_squared / count).sqrt();
        let velocity = (self.speed_squared / count).sqrt();
        println!(
            "{name} over {count} walks: NEES {mean_nees:.4}, position {position:.6} m, velocity {velocity:.6} m/s"
        );
        check_consistency(mean_nees, count);
        (position, velocity)
    }
}

#[test]
fn walking_with_changes_of_support_improves_accuracy_and_preserves_consistency() {
    const RUNS: u32 = 400;
    let mut inertial = Statistics::default();
    let mut relative = Statistics::default();
    let mut anchored = Statistics::default();
    let mut rng = TestRng::deterministic_rng(RngAlgorithm::ChaCha);
    let prior_sigma =
        Matrix::diagonal(&Vector([0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01]));
    let imu_sigma = Matrix::diagonal(&Vector([0.1, 0.1, 0.1, 0.01, 0.01, 0.01]));
    let imu_noise = imu_sigma * imu_sigma;
    let anchor_noise = Mat3::identity() * ANCHOR_SIGMA.powi(2);
    let encoder_noise = encoder_sigma() * encoder_sigma().transpose();

    for _ in 0..RUNS {
        let prior = Se23::exp(prior_sigma * gaussian(&mut rng)) * walking(0);
        let mut imu = InEkf::new(prior, prior_sigma * prior_sigma, GRAVITY);
        let mut odometry = imu;
        let mut surveyed = imu;
        let mut frame = 0;
        for side in [-1., 1., -1., 1.] {
            let chain = leg(side);
            let anchor = Vec3::new(walking(frame + 10).position()[0], side * 0.1, 0.);
            let sample = |frame, rng: &mut TestRng| {
                let q = encoders(walking(frame), side, anchor) + encoder_sigma() * gaussian(rng);
                FootContact::try_new(&chain, &q, TOE, encoder_noise).unwrap()
            };
            let mut stance = odometry.touchdown(sample(frame, &mut rng)).unwrap();
            for _ in 0..20 {
                frame += 1;
                let e = imu_sigma * gaussian(&mut rng);
                let f = -GRAVITY + e.segment(0);
                let omega = Vec3::unit(2) * YAW_RATE + e.segment(3);
                imu.predict(f, omega, DT, imu_noise).unwrap();
                surveyed.predict(f, omega, DT, imu_noise).unwrap();
                stance.predict(f, omega, DT, imu_noise).unwrap();
                let foot = sample(frame, &mut rng);
                let measured = anchor + gaussian(&mut rng) * ANCHOR_SIGMA;
                surveyed.update_contact(foot, measured, anchor_noise).unwrap();
                stance.update_contact(foot).unwrap();
            }
            odometry = stance.lift_off();
        }
        let truth = walking(frame);
        inertial.record(imu, truth);
        relative.record(odometry, truth);
        anchored.record(surveyed, truth);
    }

    let (drift, speed_drift) = inertial.report("IMU", f64::from(RUNS));
    let (position, velocity) = relative.report("relative", f64::from(RUNS));
    let (fixed, speed) = anchored.report("known anchor", f64::from(RUNS));
    assert!(position < drift && velocity < speed_drift);
    // Absolute point measurements should resolve position within the initial
    // per-axis standard deviation. Both modes should beat the initial speed uncertainty.
    assert!(fixed < position && fixed < prior_sigma[3][3]);
    assert!(velocity < prior_sigma[0][0] && speed < prior_sigma[0][0]);
}

#[test]
fn a_distant_world_origin_does_not_erase_local_motion_or_gyro_uncertainty() {
    let x = Vec3::<f32>::unit(0);
    let z = Vec3::unit(2);
    let leg = Chain::new([Screw::prismatic(x)], Se3::IDENTITY);
    let foot =
        |distance| FootContact::try_new(&leg, &Vector([distance]), -z, Matrix([[1e-4]])).unwrap();
    let step = |position| {
        let state = Se23::new(So3::IDENTITY, x, position);
        let filter = InEkf::new(state, Matrix::identity(), -z);
        let mut stance = filter.touchdown(foot(0.)).unwrap();
        stance.predict(z, Vec3::zeros(), 0.125, Matrix::identity()).unwrap();
        let covariance = stance.covariance().block::<3, 3>(9, 9);
        stance.update_contact(foot(-0.125)).unwrap();
        (stance.state().velocity(), covariance)
    };
    // With binary fractions the displacement is exact but below one world-position ulp.
    assert_eq!(step(Vec3::zeros()), step(x * 16_777_216.));
}

#[test]
fn contact_and_position_observations_average_roundoff_before_conditioning() {
    let mut noise = Mat3::identity();
    noise[0][1] = 0.5;
    noise[1][0] = 0.5 + f64::EPSILON;
    let mean = (noise + noise.transpose()) * 0.5;
    let foot = |covariance| {
        FootContact::try_new(&leg(1.), &Vector([0.3, -0.9, 1.2]), TOE, covariance).unwrap()
    };
    assert_eq!(foot(noise), foot(mean));
    let mut filter = InEkf::new(initial(), Matrix::identity(), GRAVITY);
    let mut reference = filter;
    filter.update_contact(foot(noise), Vec3::zeros(), noise).unwrap();
    reference.update_contact(foot(mean), Vec3::zeros(), mean).unwrap();
    assert_eq!(filter, reference);
    let mut stance = filter.touchdown(foot(noise)).unwrap();
    let mut stance_reference = stance;
    stance.update_position(Vec3::unit(0), noise).unwrap();
    stance_reference.update_position(Vec3::unit(0), mean).unwrap();
    assert_eq!(stance, stance_reference);
    filter.update_position(Vec3::unit(0), noise).unwrap();
    reference.update_position(Vec3::unit(0), mean).unwrap();
    assert_eq!(filter, reference);
}

#[test]
fn both_predictors_use_the_symmetric_part_of_mapped_imu_noise() {
    let g = Matrix([[0.1, 0.0], [0.3, 1.0]]);
    let mut noise = Matrix::identity() * 0.01;
    noise.set_block(0, 0, &(g * 0.01 * g.transpose()));
    assert_ne!(noise, noise.transpose());
    let expected = (noise + noise.transpose()) * 0.5;
    let omega = Vec3::new(0.1, 0.2, 0.3);
    let mut filter = InEkf::new(initial(), Matrix::identity() * 0.01, GRAVITY);
    let mut stance = filter.touchdown(contact()).unwrap();
    let mut reference = filter;
    let mut stance_reference = stance;
    filter.predict(FORCE, omega, 0.01, noise).unwrap();
    reference.predict(FORCE, omega, 0.01, expected).unwrap();
    assert_eq!(filter, reference);
    stance.predict(FORCE, omega, 0.01, noise).unwrap();
    stance_reference.predict(FORCE, omega, 0.01, expected).unwrap();
    assert_eq!(stance, stance_reference);
}

#[test]
fn both_contact_updates_reject_an_unobservable_direction_without_mutation() {
    let leg = Chain::new(
        core::array::from_fn::<_, 3, _>(|i| Screw::prismatic(Vec3::unit(i))),
        Se3::IDENTITY,
    );
    let foot = |q, noise| FootContact::try_new(&leg, &q, Vec3::zeros(), noise).unwrap();
    let residual = Vec3::new(0., -3., 1.);
    let mut filter = InEkf::new(Se23::IDENTITY, Matrix::zeros(), GRAVITY);
    let before = filter;
    let contact = foot(residual, rank_two());
    assert_eq!(
        filter.update_contact(contact, Vec3::zeros(), Mat3::zeros()),
        Err(FilterError::SingularInnovation)
    );
    assert_eq!(filter, before);
    let mut stance = filter.touchdown(contact).unwrap();
    let before = stance;
    let exact = foot(Vec3::zeros(), Mat3::zeros());
    assert_eq!(stance.update_contact(exact), Err(FilterError::SingularInnovation));
    assert_eq!(stance.update_position(residual, rank_two()), Err(FilterError::SingularInnovation));
    assert_eq!(stance, before);
}
