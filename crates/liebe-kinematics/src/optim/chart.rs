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

use liebe_core::Scalar;

/// The chart of one joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Chart<S> {
    Free,
    Interval { lower: S, width: S },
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
            (true, true) => Self::Interval { lower, width: upper - lower },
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
        match self {
            Self::Free => phi,
            Self::Interval { lower, width } => {
                lower + width * (S::ONE - (phase(phi, lower, width) - S::ONE).abs())
            }
            Self::Above(lower) => lower + (phi - lower).abs(),
            Self::Below(upper) => upper - (upper - phi).abs(),
            Self::Fixed(q) => q,
        }
    }

    /// The slope `dq/dφ`, taking the inward side at a limit.
    #[inline]
    pub(crate) fn slope(self, phi: S) -> S {
        match self {
            Self::Free => S::ONE,
            Self::Interval { lower, width } => {
                if phase(phi, lower, width) < S::ONE {
                    S::ONE
                } else {
                    -S::ONE
                }
            }
            Self::Above(lower) => S::ONE.copysign(phi - lower),
            Self::Below(upper) => S::ONE.copysign(upper - phi),
            Self::Fixed(_) => S::ZERO,
        }
    }

    /// The chart coordinate of `q`, which is `q` itself once moved inside the limits.
    pub(crate) fn coordinate(self, q: S) -> S {
        match self {
            Self::Free => q,
            Self::Interval { lower, width } => q.max(lower).min(lower + width),
            Self::Above(lower) => q.max(lower),
            Self::Below(upper) => q.min(upper),
            Self::Fixed(value) => value,
        }
    }
}

/// Where `φ` falls in the fold period, `((φ − a)/w) mod 2 ∈ [0, 2)`: below 1 on the way
/// up from `a` to `a + w`, above 1 on the way back down.
#[inline(always)]
fn phase<S: Scalar>(phi: S, lower: S, width: S) -> S {
    S::lit(((phi - lower) / width).to_f64().rem_euclid(2.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHARTS: [Chart<f64>; 4] = [
        Chart::Free,
        Chart::Interval { lower: -1.0, width: 2.5 },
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
    fn slopes_are_the_derivative_away_from_the_folds() {
        let h = 1e-6;
        for chart in CHARTS {
            for phi in [-7.3, -2.2, -0.4, 0.8, 2.6, 4.9, 9.1] {
                let numeric = (chart.joint(phi + h) - chart.joint(phi - h)) / (2.0 * h);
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

    #[test]
    fn coincident_limits_fix_the_joint() {
        let chart = Chart::new(0.7, 0.7);
        assert!(chart.is_fixed());
        assert_eq!(chart.joint(3.0), 0.7);
        assert_eq!(chart.slope(3.0), 0.0);
    }
}
