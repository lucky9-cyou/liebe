//! Integer multiples of the least positive subnormal have exact reference covariances.

use super::*;
use crate::Se3;
use crate::kinematics::{Chain, Screw};

const UNIT: f64 = f64::from_bits(1);

#[test]
fn a_subnormal_indefinite_block_is_invalid_at_any_background_scale() {
    fn check<S: Scalar>() {
        let unit = S::MIN_POSITIVE * S::EPSILON;
        // 2² > 3 × 1, even though 2²/3 rounds down to one subnormal unit.
        let block = Matrix([[S::lit(3.), S::TWO], [S::TWO, S::ONE]]) * unit;
        for other in [S::ZERO, S::ONE, S::MAX] {
            let mut p = Mat3::zeros();
            p[0][0] = other;
            p.set_block(1, 1, &block);
            assert_eq!(try_covariance(p), Err(FilterError::InvalidCovariance));
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn a_large_pivot_cannot_round_away_a_negative_subnormal_schur_complement() {
    let cross = 1.125 * UNIT.sqrt();
    let p = Matrix([[1., cross], [cross, UNIT]]);
    assert_eq!(try_covariance(p), Err(FilterError::InvalidCovariance));
}

#[test]
fn the_skew_budget_cannot_round_up_to_one_subnormal_unit() {
    // 64 ε σ₁ σ₂ equals exactly three quarters of one subnormal unit.
    let variance = f64::MIN_POSITIVE * (3. / 256.);
    let p = Matrix([[variance, UNIT], [0., variance]]);
    assert_eq!(try_covariance(p), Err(FilterError::InvalidCovariance));
}

#[test]
fn a_subnormal_gram_matrix_keeps_its_unobservable_direction() {
    let u = Vec3::new(-2., 6., 2.);
    let v = Vec3::new(1., 6., 6.);
    let mut p = Matrix::identity();
    p.set_block(3, 3, &((u.outer(&u) + v.outer(&v)) * UNIT));
    let mut filter = InEkf::new(Se23::IDENTITY, p, GRAVITY);
    let before = filter;
    assert_eq!(
        filter.update_position(u.cross(&v), Mat3::zeros()),
        Err(FilterError::SingularInnovation)
    );
    assert_eq!(filter, before);
}

#[test]
fn equal_correlated_subnormal_covariances_give_half_gain() {
    fn check<S: Scalar>() {
        let unit = S::MIN_POSITIVE * S::EPSILON;
        let mut noise = Mat3::identity() * unit;
        noise.set_block(0, 0, &(Matrix([[S::TWO, S::ONE], [S::ONE, S::ONE]]) * unit));
        let mut prior = Matrix::zeros();
        prior[0][0] = S::MAX;
        prior.set_block(3, 3, &noise);
        let mut filter = InEkf::new(Se23::IDENTITY, prior, Vec3::zeros());
        let z = Vec3::unit(1);
        filter.update_position(z, noise).unwrap();
        // Two short triangular solves with a well-conditioned 2×2 block.
        assert!((filter.state().position() - z * S::HALF).norm() < S::lit(8.) * S::EPSILON);
        assert_eq!(filter.covariance()[0][0], S::MAX);
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn an_angular_variance_contributes_before_the_innovation_is_rounded() {
    let position = Vec3::unit(0) * 0.5;
    let state = Se23::new(So3::IDENTITY, Vec3::zeros(), position);
    let mut prior = Matrix::zeros();
    prior[8][8] = 2. * UNIT;
    let mut filter = InEkf::new(state, prior, GRAVITY);
    filter.update_position(position + Vec3::unit(1), Mat3::identity() * UNIT).unwrap();
    // Hᵧθ = 1/2 gives Kθᵧ = 1/(1 + 1/2). Allow for Cholesky and exp/log.
    assert!((filter.state().rotation().log()[2] - 2. / 3.).abs() < 16. * f64::EPSILON);
}

#[test]
fn joseph_adds_two_half_units_before_rounding() {
    let noise = Mat3::identity() * (2. * UNIT);
    let mut prior = Matrix::zeros();
    prior[0][0] = f64::MAX;
    prior.set_block(3, 3, &noise);
    let mut filter = InEkf::new(Se23::IDENTITY, prior, GRAVITY);
    filter.update_position(Vec3::unit(1), noise).unwrap();
    assert_eq!(filter.covariance().block::<3, 3>(3, 3), Mat3::identity() * UNIT);
}

#[test]
fn prediction_retains_a_subnormal_position_variance_from_two_sources() {
    // dt = 1/2. Both dt² Pvv and (dt²/2)² Qff are exactly half a unit.
    let mut prior = Matrix::zeros();
    prior[0][0] = 2. * UNIT;
    prior[8][8] = f64::MAX;
    let mut noise = Matrix::zeros();
    noise[0][0] = 32. * UNIT;
    let mut filter = InEkf::new(Se23::IDENTITY, prior, Vec3::zeros());
    let leg = Chain::new([Screw::prismatic(Vec3::unit(0))], Se3::IDENTITY);
    let foot = FootContact::try_new(&leg, &Vector([0.]), Vec3::zeros(), Matrix::zeros()).unwrap();
    let mut stance = filter.touchdown(foot).unwrap();
    stance.predict(Vec3::zeros(), Vec3::zeros(), 0.5, noise).unwrap();
    filter.predict(Vec3::zeros(), Vec3::zeros(), 0.5, noise).unwrap();
    assert_eq!(filter.covariance()[3][3], UNIT);
    assert_eq!(stance.covariance()[9][9], UNIT);
    assert_eq!(filter, stance.lift_off());
}

#[test]
fn resetting_the_tangent_keeps_a_subnormal_angular_contribution() {
    let mut prior = Matrix::zeros();
    prior.set_block(3, 3, &Mat3::identity());
    prior[8][8] = 4. * UNIT;
    let mut filter = InEkf::new(Se23::IDENTITY, prior, GRAVITY);
    filter.update_position(Vec3::unit(0) * 1.25, Mat3::zeros()).unwrap();
    // The reset couples δθz to δpy with coefficient −5/8. 4 (5/8)² rounds to 2.
    assert_eq!(filter.covariance()[4][4], 2. * UNIT);
}

#[test]
fn encoder_covariance_is_rounded_after_both_jacobian_factors() {
    let leg = Chain::new([Screw::revolute(Vec3::unit(2), Vec3::zeros())], Se3::IDENTITY);
    let tip = Vec3::unit(0) * 0.625;
    let foot = FootContact::try_new(&leg, &Vector([0.]), tip, Matrix([[4. * UNIT]])).unwrap();
    // Var(y) in subnormal units is 4 (5/8)² = 25/16.
    assert_eq!(foot.covariance()[1][1], 2. * UNIT);
}

#[test]
fn joseph_and_reset_round_only_the_final_variance() {
    let noise = Mat3::identity() * UNIT;
    let mut prior = Matrix::zeros();
    prior.set_block(3, 3, &noise);
    prior[8][8] = UNIT;
    let mut filter = InEkf::new(Se23::IDENTITY, prior, GRAVITY);
    filter.update_position(Vec3::unit(0) * 2., noise).unwrap();
    // K = 1/2. In subnormal units Joseph gives 1/2 and the reset adds 1/4.
    assert_eq!(filter.covariance()[4][4], UNIT);
}

#[test]
fn an_exact_attitude_keeps_a_huge_lever_out_of_tiny_position_variances() {
    let position = Vec3::unit(0) * f64::MAX;
    let state = Se23::new(So3::IDENTITY, Vec3::zeros(), position);
    let noise = Mat3::identity() * (2. * UNIT);
    let mut prior = Matrix::zeros();
    prior.set_block(3, 3, &noise);
    let mut filter = InEkf::new(state, prior, GRAVITY);
    filter.update_position(position, noise).unwrap();
    assert_eq!(filter.covariance().block::<3, 3>(3, 3), Mat3::identity() * UNIT);
}
