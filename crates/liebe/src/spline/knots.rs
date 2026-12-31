//! Uniform knot vectors.

use liebe_core::Scalar;

/// `count` control points on uniform knots `start, start + step, …`.
///
/// They span `count − 3` segments on `[start, end]`; segment `i` covers
/// `[start + i·step, start + (i+1)·step]` and depends on control points `i … i+3`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knots<S> {
    start: S,
    step: S,
    count: usize,
}

/// Where an instant falls: its segment and the parameter `u ∈ [0, 1]` inside it.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentTime<S> {
    segment: usize,
    u: S,
}

impl<S: Scalar> SegmentTime<S> {
    /// Segment index, which is also the first of its four control points.
    #[inline]
    pub const fn segment(&self) -> usize {
        self.segment
    }

    /// Normalized time `u ∈ [0, 1]` for a valid query.
    ///
    /// [`Knots::locate`] propagates a NaN query in release builds.
    #[inline]
    pub const fn u(&self) -> S {
        self.u
    }
}

impl<S: Scalar> Knots<S> {
    /// `count` control points with knot spacing `step`.
    ///
    /// # Panics
    ///
    /// If [`Self::try_new`] rejects the count, start or spacing.
    pub fn new(start: S, step: S, count: usize) -> Self {
        Self::try_new(start, step, count)
            .expect("invalid knot count, start, spacing or acceleration weights")
    }

    /// Uniform knots with finite acceleration weights.
    ///
    /// Returns `None` for fewer than four controls, a nonfinite start,
    /// nonpositive or nonfinite spacing, or overflow in `2 / step²`.
    pub fn try_new(start: S, step: S, count: usize) -> Option<Self> {
        if count < 4 || !start.is_finite() || !step.is_finite() || step <= S::ZERO {
            return None;
        }
        // At u = 0 the ordinary cubic has acceleration weights [1, −2, 1, 0] / step².
        (S::TWO * (S::ONE / step).squared()).is_finite().then_some(Self { start, step, count })
    }

    /// The fewest control points whose domain covers `[start, end]`.
    ///
    /// # Panics
    ///
    /// If the endpoints or spacing are nonfinite, `end < start`, the spacing is
    /// not positive, `2 / step²` overflows or the knot count would overflow `usize`.
    pub fn covering(start: S, end: S, step: S) -> Self {
        assert!(start.is_finite() && end.is_finite() && start <= end, "invalid time interval");
        assert!(step > S::ZERO && step.is_finite(), "invalid knot spacing");
        let segments = (((end - start) / step).ceil().to_f64() as usize).max(1);
        assert!(segments <= usize::MAX - 3, "knot count overflow");
        Self::new(start, step, segments + 3)
    }

    /// The first instant of the domain.
    #[inline(always)]
    pub const fn start(&self) -> S {
        self.start
    }

    /// The last instant of the domain, `start + (count − 3)·step`.
    #[inline(always)]
    pub fn end(&self) -> S {
        self.boundary(self.segment_count())
    }

    /// The knot spacing `Δt`.
    #[inline(always)]
    pub const fn step(&self) -> S {
        self.step
    }

    /// The number of control points.
    #[inline(always)]
    pub const fn point_count(&self) -> usize {
        self.count
    }

    /// The number of segments, `count − 3`.
    #[inline(always)]
    pub const fn segment_count(&self) -> usize {
        self.count - 3
    }

    /// Local midpoints `u = (q + ½) / samples` in each segment, in time order.
    ///
    /// Using local coordinates avoids rounding a midpoint to a knot when
    /// the time origin is large. Zero samples yield an empty iterator.
    pub fn midpoints(self, samples: usize) -> impl Iterator<Item = SegmentTime<S>> {
        let count = S::lit(samples as f64);
        (0..self.segment_count()).flat_map(move |segment| {
            (0..samples)
                .map(move |q| SegmentTime { segment, u: (S::lit(q as f64) + S::HALF) / count })
        })
    }

    /// The instant control point `k` matters most, `start + (k − 1)·step`.
    ///
    /// At a knot the basis weighs points `k − 1, k, k + 1` by `(1, 4, 1)/6`.
    #[inline(always)]
    pub fn center(&self, k: usize) -> S {
        if k == 0 { self.start - self.step } else { self.boundary(k - 1) }
    }

    /// `tᵢ = start + i·step`, rounded in the spline's precision.
    #[inline(always)]
    fn boundary(&self, i: usize) -> S {
        self.start + self.step * S::lit(i as f64)
    }

    /// Whether `t` lies in the domain `[start, end]`.
    #[inline(always)]
    pub fn contains(&self, t: S) -> bool {
        t >= self.start && t <= self.end()
    }

    /// The segment holding `t`, or `None` if `t` is outside the domain or NaN.
    #[inline(always)]
    pub fn try_locate(&self, t: S) -> Option<SegmentTime<S>> {
        self.contains(t).then(|| self.locate(t))
    }

    /// The segment holding `t`.
    ///
    /// For distinct knot times, each interior knot starts the segment to its
    /// right at `u = 0`. The last knot ends the final segment at `u = 1`.
    ///
    /// Querying outside the domain is a logic error: debug builds panic,
    /// release builds clamp `t`. A NaN `t` gives a NaN `u`, so whatever is evaluated from it is
    /// NaN rather than a plausible pose.
    ///
    /// # Panics
    ///
    /// In debug builds if `t` is outside the domain or NaN.
    #[inline(always)]
    pub fn locate(&self, t: S) -> SegmentTime<S> {
        debug_assert!(self.contains(t), "t = {t:?} outside [{:?}, {:?}]", self.start, self.end());
        if t <= self.start {
            return SegmentTime { segment: 0, u: S::ZERO };
        }
        if t >= self.end() {
            return SegmentTime { segment: self.segment_count() - 1, u: S::ONE };
        }
        let s = (t - self.start) / self.step;
        let segment = self.segment_at(t, s.to_f64() as usize);
        // Keep the uniform time scale between knots. Comparisons preserve a NaN query.
        let u = s - S::lit(segment as f64);
        let u = if t == self.boundary(segment) || u < S::ZERO {
            S::ZERO
        } else if u > S::ONE {
            S::ONE
        } else {
            u
        };
        SegmentTime { segment, u }
    }

    /// Find `i` with `tᵢ ≤ t < tᵢ₊₁`. Usually the quotient gives it directly,
    /// but rounding the knot time and subtracting the origin need not cancel.
    #[inline]
    fn segment_at(&self, t: S, estimate: usize) -> usize {
        let (mut first, mut last) = (0, self.segment_count() - 1);
        let mut segment = estimate.min(last);
        while first < last {
            if t < self.boundary(segment) {
                last = segment - 1;
            } else if t >= self.boundary(segment + 1) {
                first = segment + 1;
            } else {
                break;
            }
            segment = first.midpoint(last);
        }
        segment
    }
}
