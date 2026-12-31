//! Reflecting charts that turn joint limits into unconstrained coordinates.
//!
//! The solver works on a chart coordinate `φ ∈ ℝ`, and the joint value `q = q(φ)` is `φ`
//! reflected off the limits like light between two mirrors:
//!
//! | Limits | Chart | `dq/dφ` |
//! | :--- | :--- | :--- |
//! | none | `q = φ` | `1` |
//! | `[a, b]` | `φ` folded into `[a, b]` (a triangle wave of period `2(b − a)`) | `±1` |
//! | `[a, ∞)` | `q = a + abs(φ − a)` | `±1` |
//! | `(−∞, b]` | `q = b − abs(b − φ)` | `±1` |
//! | `[a, a]` | `q = a` (the joint is held fixed) | `0` |
//!
//! Every chart maps all of `ℝ` into the limits, so no step can leave them and nothing is
//! clamped; inside the limits the chart is the identity, so the solver sees the true joint.
//!
//! Why reflection rather than a smooth chart such as `q = c + r sin φ`: a smooth bounded
//! chart must flatten out at the limits, `dq/dφ → 0`. Gauss–Newton ignores second-order
//! terms, so a joint resting there has (nearly) zero gradient *and* zero curvature and cannot
//! leave the limit even when the cost wants it to. Measured on a UR5 with ±3 rad limits from
//! 200 random starts, the sin chart reached 154 targets and its failures crept to the
//! iteration limit; reflection reached 169 in fewer iterations (11.9 vs 16.0 on average) and
//! its failures are genuine constrained minima on the boundary. The price is a kink at each
//! limit, where an iterate that overshoots is mirrored back and the step rejected or damped.

use liebe::Scalar;

/// The chart of one joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Chart<S> {
    Free,
    Interval { lower: S, upper: S },
    Above(S),
    Below(S),
    Fixed(S),
}

impl<S: Scalar> Chart<S> {
    /// The chart for `lower ≤ q ≤ upper`; infinite bounds mean no limit.
    pub(crate) fn new(lower: S, upper: S) -> Self {
        debug_assert!(lower <= upper, "empty joint range");
        match (lower.is_finite(), upper.is_finite()) {
            (true, true) if lower == upper => Self::Fixed(lower),
            (true, true) => Self::Interval { lower, upper },
            (true, false) => Self::Above(lower),
            (false, true) => Self::Below(upper),
            (false, false) => Self::Free,
        }
    }

    /// Whether the limits pin the joint to a single value.
    pub(crate) const fn is_fixed(self) -> bool {
        matches!(self, Self::Fixed(_))
    }

    /// The joint value `q(φ)`.
    #[inline]
    pub(crate) fn joint(self, phi: S) -> S {
        self.evaluate(phi).0
    }

    /// The slope `dq/dφ`, with a one-sided derivative at each fold.
    #[inline]
    pub(crate) fn slope(self, phi: S) -> S {
        self.evaluate(phi).1
    }

    /// `(q(φ), q′(φ))`. Inside the interval, forming a distance from a
    /// distant limit can erase φ, and even the width can overflow.
    #[inline]
    fn evaluate(self, phi: S) -> (S, S) {
        match self {
            Self::Fixed(q) => (q, S::ZERO),
            Self::Above(a) if phi < a => (a + (a - phi), -S::ONE),
            Self::Below(b) if phi > b => (b - (phi - b), -S::ONE),
            Self::Interval { lower, upper } if phi < lower || phi > upper => {
                fold(phi, lower, upper)
            }
            Self::Interval { upper, .. } if phi == upper => (phi, -S::ONE),
            _ => (phi, S::ONE),
        }
    }

    /// The chart coordinate of `q`, which is `q` itself once moved inside the limits.
    pub(crate) fn coordinate(self, q: S) -> S {
        match self {
            Self::Free => q,
            Self::Interval { lower, upper } => clamp(q, lower, upper),
            Self::Above(lower) => clamp(q, lower, S::lit(f64::INFINITY)),
            Self::Below(upper) => clamp(q, S::lit(f64::NEG_INFINITY), upper),
            Self::Fixed(value) => value,
        }
    }
}

/// Reflect an exterior coordinate about the crossed endpoint. For a small
/// overshoot, the opposite endpoint need not enter the reflected value.
#[inline]
fn fold<S: Scalar>(phi: S, lower: S, upper: S) -> (S, S) {
    let edge = if phi < lower { lower } else { upper };
    let overshoot = phi - edge;
    if overshoot.abs() < upper - lower {
        return (clamp(edge - overshoot, lower, upper), -S::ONE);
    }

    // Reduce φ and the origin separately so a large number of turns cannot
    // erase the origin. Widen before subtracting f32 bounds. A finite f64
    // overshoot can cross multiple widths only when the width itself fits.
    let (a, b) = (lower.to_f64(), upper.to_f64());
    let scale = if (b - a) > f64::MAX / 2.0 { 0.5 } else { 1.0 };
    let width = (b - a) * scale;
    let period = 2.0 * width;
    let phase = |x: f64| (x * scale).rem_euclid(period);
    let offset = (phase(phi.to_f64()) - phase(a)).rem_euclid(period);
    let (q, slope) = if offset < width {
        (a + offset / scale, S::ONE)
    } else {
        (b - (offset - width) / scale, -S::ONE)
    };
    // Rounding a reflected endpoint can place it one ulp outside.
    (clamp(S::lit(q), lower, upper), slope)
}

/// `q` moved into `[lower, upper]`. Unlike `max`/`min`, a NaN stays NaN instead of silently
/// becoming a bound.
#[inline(always)]
fn clamp<S: Scalar>(q: S, lower: S, upper: S) -> S {
    if q < lower {
        lower
    } else if q > upper {
        upper
    } else {
        q
    }
}

#[cfg(test)]
mod tests {
    use liebe::Vector;
    use liebe::numeric::central_difference;

    use super::*;

    const CHARTS: [Chart<f64>; 4] = [
        Chart::Free,
        Chart::Interval { lower: -1.0, upper: 1.5 },
        Chart::Above(-1.0),
        Chart::Below(2.0),
    ];

    #[test]
    fn the_chart_is_the_identity_inside_the_limits() {
        for chart in CHARTS {
            for q in [-0.9, 0.0, 0.3, 1.4] {
                assert_eq!(chart.coordinate(q), q);
                assert!((chart.joint(q) - q).abs() < 1e-15, "{chart:?} at {q}");
                assert_eq!(chart.slope(q), 1.0);
            }
        }
    }

    #[test]
    fn distant_limits_preserve_the_coordinate_and_its_slope() {
        fn check<S: Scalar>() {
            let inf = S::lit(f64::INFINITY);
            for bound in [S::MAX, S::lit(1e20)] {
                for chart in [
                    Chart::new(-bound, bound),
                    Chart::new(-bound, inf),
                    Chart::new(-inf, bound),
                    Chart::new(-bound, S::TWO),
                ] {
                    for q in [-S::ONE, S::ZERO, S::MIN_POSITIVE, S::ONE] {
                        assert_eq!(chart.joint(q), q);
                        assert_eq!(chart.slope(q), S::ONE);
                    }
                }
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn folding_preserves_small_overshoots_and_large_turn_counts() {
        let wide = Chart::new(-1e20, 2.0);
        assert_eq!(wide.joint(3.0), 1.0);
        assert_eq!(wide.slope(3.0), -1.0);
        let narrow = Chart::new(0.25, 0.75);
        // A whole number of unit periods puts φ at the same point as zero.
        for phi in [-1e20, 1e20] {
            assert_eq!(narrow.joint(phi), 0.5);
            assert_eq!(narrow.slope(phi), -1.0);
        }
        let a = 2.0_f64.powi(1022);
        // The period 4a overflows, the two endpoints and the answer do not.
        let chart = Chart::new(-3.0 * a, -a);
        assert_eq!(chart.joint(3.0 * a), -a);
        assert_eq!(chart.slope(3.0 * a), -1.0);
    }

    #[test]
    fn slopes_are_the_derivative_away_from_the_folds() {
        let h = 1e-6;
        for chart in CHARTS {
            for phi in [-7.3, -2.2, -0.4, 0.8, 2.6, 4.9, 9.1] {
                let joint = |Vector([delta])| Vector([chart.joint(phi + delta)]);
                let numeric = central_difference(joint, h)[0][0];
                assert!((chart.slope(phi) - numeric).abs() < 1e-8, "{chart:?} at {phi}");
            }
        }
    }

    #[test]
    fn every_coordinate_lands_inside_the_limits() {
        let chart = Chart::new(-0.5, 0.25);
        for phi in [-1e6, -3.0, -0.75, 0.0, 0.26, 1.0, 1e6] {
            assert!((-0.5..=0.25).contains(&chart.joint(phi)), "φ = {phi}");
        }
        assert!(Chart::new(-1.0, f64::INFINITY).joint(-5.0) >= -1.0);
        assert!(Chart::new(f64::NEG_INFINITY, 2.0).joint(7.0) <= 2.0);
    }

    #[test]
    fn folds_mirror_the_overshoot_back_inside() {
        let chart = Chart::new(0.0, 1.0);
        assert!((chart.joint(1.25) - 0.75).abs() < 1e-15);
        assert!((chart.joint(-0.25) - 0.25).abs() < 1e-15);
        assert_eq!(chart.slope(1.25), -1.0);
    }

    /// `lower + (upper − lower)` rounds past `upper` for about 1% of random intervals.
    #[test]
    fn folds_never_round_past_the_limits() {
        let (lower, upper) = (-2.9935806, -0.9643805999999999);
        assert!(lower + (upper - lower) > upper, "the recorded case still rounds over");
        let chart = Chart::new(lower, upper);
        for phi in [upper, upper + 1e-12, upper + 0.3, lower - 0.7, 3.0 * upper - 2.0 * lower] {
            assert!((lower..=upper).contains(&chart.joint(phi)), "φ = {phi}");
        }

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = move || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..100_000 {
            let a = 6.0 * uniform() - 3.0;
            let b = a + 3.0 * uniform() + 1e-3;
            let chart = Chart::new(a, b);
            for phi in [b, a + 3.0 * (b - a), a - (b - a)] {
                assert!((a..=b).contains(&chart.joint(phi)), "[{a}, {b}] at φ = {phi}");
            }
        }
    }

    #[test]
    fn nan_stays_nan_instead_of_becoming_a_limit() {
        for chart in [Chart::new(-1.0, 2.0), Chart::new(-1.0, f64::INFINITY), Chart::Free] {
            assert!(chart.coordinate(f64::NAN).is_nan(), "{chart:?}");
            assert!(chart.joint(f64::NAN).is_nan(), "{chart:?}");
        }
    }

    #[test]
    fn coincident_limits_fix_the_joint() {
        let chart = Chart::new(0.7, 0.7);
        assert!(chart.is_fixed());
        assert_eq!(chart.joint(3.0), 0.7);
        assert_eq!(chart.slope(3.0), 0.0);
    }
}
