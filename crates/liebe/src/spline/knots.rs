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
    /// Segment index, which is also the first of its four control points.
    pub segment: usize,
    /// Normalized time inside the segment.
    pub u: S,
}

impl<S: Scalar> Knots<S> {
    /// `count` control points with knot spacing `step`.
    ///
    /// # Panics
    ///
    /// If `count < 4`, `start` or `step` is nonfinite, or `step` is not positive.
    pub fn new(start: S, step: S, count: usize) -> Self {
        assert!(count >= 4, "a cubic spline needs at least four control points");
        assert!(start.is_finite(), "invalid start time");
        assert!(step > S::ZERO && step.is_finite(), "invalid knot spacing");
        Self { start, step, count }
    }

    /// The fewest control points whose domain covers `[start, end]`.
    ///
    /// # Panics
    ///
    /// If the endpoints or spacing are nonfinite, `end < start`, the spacing is
    /// not positive or the knot count would overflow `usize`.
    pub fn covering(start: S, end: S, step: S) -> Self {
        assert!(start.is_finite() && end.is_finite() && start <= end, "invalid time interval");
        assert!(step > S::ZERO && step.is_finite(), "invalid knot spacing");
        let segments = (libm_ceil(((end - start) / step).to_f64()) as usize).max(1);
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
        self.start + self.step * S::lit(self.segment_count() as f64)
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

    /// The instant control point `k` matters most, `start + (k − 1)·step`.
    ///
    /// At a knot the basis weighs points `k − 1, k, k + 1` by `(1, 4, 1)/6`.
    #[inline(always)]
    pub fn center(&self, k: usize) -> S {
        self.start + self.step * (S::lit(k as f64) - S::ONE)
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
        // Comparisons rather than `max`/`min`, which ignore NaN and would land it on a knot.
        let s = (t - self.start) / self.step;
        let s = if s < S::ZERO { S::ZERO } else { s };
        // The saturating cast floors non-negative values (and maps NaN to 0); `min` keeps
        // `t = end` in the last segment.
        let segment = (s.to_f64() as usize).min(self.segment_count() - 1);
        let u = s - S::lit(segment as f64);
        let u = if u > S::ONE { S::ONE } else { u };
        SegmentTime { segment, u }
    }
}

/// `⌈x⌉` for the non-negative segment counts above, without `std`.
#[inline(always)]
fn libm_ceil(x: f64) -> f64 {
    let floor = x as u64 as f64;
    if floor < x { floor + 1.0 } else { floor }
}
