//! The closed union of feasible swivel intervals.

use core::ops::Deref;
use core::{fmt, slice};

use liebe_core::Scalar;

use super::MAX_CUTS;

/// A closed interval of feasible arm angles in `[−π, π]`, in radians.
///
/// An isolated feasible angle has identical endpoints.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval<S> {
    lo: S,
    hi: S,
}

impl<S: Scalar> Interval<S> {
    /// The smallest angle in this interval.
    pub const fn lo(&self) -> S {
        self.lo
    }

    /// The largest angle in this interval.
    pub const fn hi(&self) -> S {
        self.hi
    }

    /// `lo ≤ psi ≤ hi`, without reducing `psi` modulo a full turn.
    pub fn contains(&self, psi: S) -> bool {
        self.lo <= psi && psi <= self.hi
    }
}

/// The sorted, disjoint intervals returned by [`SevenSrs::feasible_psi`](super::SevenSrs::feasible_psi).
///
/// Stored inline and accessible as a slice. A range crossing the cut at
/// `±π` is split into the first and last intervals.
#[must_use]
#[derive(Clone, Copy, PartialEq)]
pub struct Intervals<S> {
    items: [Interval<S>; MAX_CUTS],
    len: usize,
}

impl<S> Deref for Intervals<S> {
    type Target = [Interval<S>];

    fn deref(&self) -> &Self::Target {
        &self.items[..self.len]
    }
}

impl<'a, S> IntoIterator for &'a Intervals<S> {
    type Item = &'a Interval<S>;
    type IntoIter = slice::Iter<'a, Interval<S>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<S: fmt::Debug> fmt::Debug for Intervals<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self).finish()
    }
}

impl<S: Scalar> Intervals<S> {
    /// Each cut closes at most one interval, including isolated points.
    pub(super) fn from_cuts(cuts: &[S], feasible: impl Fn(S) -> bool) -> Self {
        let mut intervals =
            Self { items: [Interval { lo: S::ZERO, hi: S::ZERO }; MAX_CUTS], len: 0 };
        let mut start = None;
        for (i, &psi) in cuts.iter().enumerate() {
            let inside =
                cuts.get(i + 1).map(|&next| (psi + next) * S::HALF).filter(|&mid| feasible(mid));
            match (start, inside) {
                (None, Some(mid)) => start = Some(endpoint(psi, mid, &feasible)),
                (Some(lo), None) => {
                    let mid = (cuts[i - 1] + psi) * S::HALF;
                    intervals.push(lo, endpoint(psi, mid, &feasible));
                    start = None;
                }
                (None, None) if feasible(psi) => intervals.push(psi, psi),
                _ => {}
            }
        }
        intervals
    }

    const fn push(&mut self, lo: S, hi: S) {
        self.items[self.len] = Interval { lo, hi };
        self.len += 1;
    }
}

/// An analytic crossing can round to the wrong side of a joint bound, especially
/// at a spherical singularity. Keep the nearest feasible representative inside
/// the known feasible cell. Isolated crossings are tested separately.
fn endpoint<S: Scalar>(mut edge: S, mut inside: S, feasible: impl Fn(S) -> bool) -> S {
    if feasible(edge) {
        return edge;
    }
    // 64 halvings exceed the mantissa width of both supported scalars.
    for _ in 0..64 {
        let mid = (edge + inside) * S::HALF;
        if mid == edge || mid == inside {
            break;
        }
        if feasible(mid) {
            inside = mid;
        } else {
            edge = mid;
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::{Intervals, MAX_CUTS};

    #[test]
    fn every_cut_can_be_an_isolated_interval() {
        // Dyadic cuts have distinct, exactly representable midpoints.
        let mut cuts = [0.0; MAX_CUTS];
        let mut psi = -1.0;
        for cut in &mut cuts {
            *cut = psi;
            psi += 1.0 / 128.0;
        }
        let intervals = Intervals::from_cuts(&cuts, |angle| cuts.contains(&angle));
        assert_eq!(intervals.len(), MAX_CUTS);
        for (interval, angle) in intervals.iter().zip(cuts) {
            assert_eq!((interval.lo(), interval.hi()), (angle, angle));
            assert!(interval.contains(angle));
            assert!(!interval.contains(f64::NAN));
        }
    }
}
