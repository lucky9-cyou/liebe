//! Predictor–corrector path tracking with a Cauchy endgame.

use liebe::Scalar;
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::complex::max_abs;
use super::dense::solve;
use super::{Complex, Homotopy};

/// Where a path ended at `t = 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Endpoint<S, const N: usize> {
    /// A regular solution: `∂H/∂x` is invertible there and Newton converges to it.
    Regular([Complex<S>; N]),
    /// A singular solution, `winding` paths meeting at it (`winding = 1` for a regular point
    /// of a badly conditioned system); its accuracy is that of the Cauchy integral.
    Singular {
        /// The solution.
        x: [Complex<S>; N],
        /// The winding number of the path around `t = 1`.
        winding: usize,
    },
    /// A divergence test fired. Large finite solutions can also exceed these bounds.
    AtInfinity,
    /// The tracker gave up (step size underflow or too many steps).
    Failed,
}

impl<S: Scalar, const N: usize> Endpoint<S, N> {
    /// The solution, if the path ended at a finite point.
    pub const fn solution(&self) -> Option<&[Complex<S>; N]> {
        match self {
            Self::Regular(x) | Self::Singular { x, .. } => Some(x),
            Self::AtInfinity | Self::Failed => None,
        }
    }
}

/// Step-size and tolerance settings of a [`Tracker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackerOptions<S> {
    /// Largest step in `t` on the line or `φ` on an endgame circle.
    pub max_step: S,
    /// Steps shrinking below this give up the path.
    pub min_step: S,
    /// Newton accepts a contracting correction when `‖Δx‖∞ ≤ corrector_tolerance · (1 + ‖x‖∞)`.
    pub corrector_tolerance: S,
    /// Newton iterations per corrector before the step is rejected.
    pub corrector_iterations: usize,
    /// Initial circle radius `1 − t` if direct continuation to the endpoint fails.
    pub endgame_radius: S,
    /// Magnitude limit on `‖x‖∞` during tracking. The endgame mean and a path
    /// with exhausted step size use the more conservative `√divergence`.
    pub divergence: S,
    /// Largest winding number the Cauchy endgame tries.
    pub max_winding: usize,
    /// Predictor–corrector attempts per path. A failed direct approach to
    /// `t = 1` does not consume the remaining endgame budget.
    pub max_steps: usize,
}

impl<S: Scalar> Default for TrackerOptions<S> {
    fn default() -> Self {
        let root_eps = S::EPSILON.sqrt();
        Self {
            // At least ten steps per unit. Even at the last angle of eight
            // turns (16π < 64), the minimum step must still advance the parameter.
            max_step: S::lit(0.1),
            min_step: S::EPSILON * S::lit(64.0),
            // Aim two decimal digits beyond √ε. A brief correction limits path jumping.
            corrector_tolerance: root_eps * S::lit(0.01),
            corrector_iterations: 3,
            // Save a point half a full step from the target for the first circle.
            endgame_radius: S::lit(0.05),
            // At this size even a quadratic term can lose a unit to roundoff.
            divergence: S::ONE / root_eps,
            max_winding: 8,
            // Six radii of eight turns take 3072 steps at four per arc,
            // leaving room for the straight segments and step reductions.
            max_steps: 5000,
        }
    }
}

/// A predictor–corrector path tracker for [`Homotopy`]s.
///
/// Away from `t = 1` it integrates `∂H/∂x · ẋ = −∂H/∂t` with a fourth-order Runge–Kutta
/// predictor and a Newton corrector at the new `t`, halving the step on failure and doubling
/// it after three successes. If direct tracking and refinement at `t = 1` fail, the Cauchy
/// endgame tracks around `t = 1 − r e^{iφ}` until the path closes after `c` loops. Averaging
/// the samples estimates the constant term of the Puiseux series at a finite endpoint.
/// Two successive radii must agree on the estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tracker<S> {
    /// Settings.
    pub options: TrackerOptions<S>,
}

impl<S: Scalar> Default for Tracker<S> {
    fn default() -> Self {
        Self::new(TrackerOptions::default())
    }
}

/// Sixteen equally spaced samples cancel the first fifteen nonconstant harmonics.
const SAMPLES: usize = 16;

/// Why a segment stopped early.
enum Stop {
    Diverged,
    Failed,
}

impl<S: Scalar> Tracker<S> {
    /// A tracker with the given settings.
    pub const fn new(options: TrackerOptions<S>) -> Self {
        Self { options }
    }

    /// The endpoint at `t = 1` of the path starting at the solution `start` of `H(·, 0)`.
    ///
    /// A NaN setting returns [`Endpoint::Failed`] before the first step.
    pub fn track<const N: usize>(
        &self,
        h: &impl Homotopy<S, N>,
        start: [Complex<S>; N],
    ) -> Endpoint<S, N> {
        let o = &self.options;
        // NaN bounds could otherwise disable a step limit or skip the entire segment.
        if [o.max_step, o.min_step, o.corrector_tolerance, o.endgame_radius, o.divergence]
            .into_iter()
            .any(S::is_nan)
        {
            return Endpoint::Failed;
        }
        let mut steps = 0;
        let r = o.endgame_radius;
        let edge = S::ONE - r;
        let x = match self.segment(h, start, real_line, S::ZERO, edge, &mut steps) {
            Ok(x) => x,
            Err(Stop::Diverged) => return Endpoint::AtInfinity,
            Err(Stop::Failed) => return Endpoint::Failed,
        };
        // A regular endpoint is reached by tracking straight on and polishing.
        let mut direct_steps = steps;
        if let Ok(end) = self.segment(h, x, real_line, edge, S::ONE, &mut direct_steps)
            && let Some(end) = self.polish(h, end)
        {
            return Endpoint::Regular(end);
        }
        self.endgame(h, x, r, &mut steps)
    }

    /// The endpoint of each path in the order of `starts`.
    ///
    /// With the default `rayon` feature the paths share the current Rayon
    /// pool. Disabling it tracks them in sequence on the calling thread.
    ///
    /// # Panics
    /// If path evaluation panics or Rayon cannot initialize its thread pool.
    pub fn track_all<const N: usize, H: Homotopy<S, N> + Sync>(
        &self,
        h: &H,
        starts: &[[Complex<S>; N]],
    ) -> Vec<Endpoint<S, N>> {
        #[cfg(feature = "rayon")]
        let paths = starts.par_iter();
        #[cfg(not(feature = "rayon"))]
        let paths = starts.iter();

        // Keep each endpoint paired with its start even when workers finish out of order.
        paths.map(|&x| self.track(h, x)).collect()
    }

    /// Newton at `t = 1` with a pivot-ratio check for a nearly singular endpoint.
    fn polish<const N: usize>(
        &self,
        h: &impl Homotopy<S, N>,
        mut x: [Complex<S>; N],
    ) -> Option<[Complex<S>; N]> {
        // Allow a few dozen ulps for the small dense solve. Regular endpoints
        // should reach this floor in a few quadratically convergent steps.
        const POLISH_STEPS: usize = 6;
        let roundoff = S::EPSILON * S::lit(64.0);
        for _ in 0..POLISH_STEPS {
            let e = h.evaluate(&x, Complex::ONE);
            let (dx, ratio) = solve(&e.jacobian, &e.value.map(|v| -v))?;
            // A loss of half the digits calls for the Cauchy estimate.
            if ratio < S::EPSILON.sqrt() {
                return None;
            }
            for i in 0..N {
                x[i] += dx[i];
            }
            if max_abs(&dx) <= roundoff * (S::ONE + max_abs(&x)) {
                return Some(x);
            }
        }
        // Ill-conditioning can stall Newton at the requested tracking accuracy.
        let e = h.evaluate(&x, Complex::ONE);
        let (dx, _) = solve(&e.jacobian, &e.value.map(|v| -v))?;
        (max_abs(&dx) <= self.options.corrector_tolerance * (S::ONE + max_abs(&x))).then_some(x)
    }

    /// The Cauchy endgame from `x` at `t = 1 − r`, on circles shrinking by 4.
    ///
    /// Around a finite endpoint the samples close in on the estimate, their spread shrinking
    /// like `r^{1/c}`. A path leaving for infinity has Laurent terms of negative order, which
    /// the circle mean averages away, so its estimate looks stable; its spread grows instead,
    /// and that is how it is told apart.
    fn endgame<const N: usize>(
        &self,
        h: &impl Homotopy<S, N>,
        mut x: [Complex<S>; N],
        mut r: S,
        steps: &mut usize,
    ) -> Endpoint<S, N> {
        // Closing a loop only identifies a sheet. Require three more decimal
        // digits of agreement between estimates before returning the endpoint.
        const MAX_RADII: usize = 6;
        let estimate_tolerance = self.closure_tolerance() * S::lit(1e-3);
        let mut previous: Option<([Complex<S>; N], S)> = None;
        for _ in 0..MAX_RADII {
            let (estimate, winding, spread) = match self.loops(h, x, r, steps) {
                Ok(result) => result,
                Err(Stop::Diverged) => return Endpoint::AtInfinity,
                Err(Stop::Failed) => return Endpoint::Failed,
            };
            let size = max_abs(&estimate);
            if size.is_nan() || size >= self.options.divergence.sqrt() {
                return Endpoint::AtInfinity;
            }
            if let Some((p, last_spread)) = previous {
                if spread > last_spread {
                    return Endpoint::AtInfinity;
                }
                let gap = max_abs(&core::array::from_fn::<_, N, _>(|i| estimate[i] - p[i]));
                if gap <= estimate_tolerance * (S::ONE + size) {
                    return match (winding, self.polish(h, estimate)) {
                        (1, Some(regular)) => Endpoint::Regular(regular),
                        _ => Endpoint::Singular { x: estimate, winding },
                    };
                }
            }
            previous = Some((estimate, spread));
            // Quartering r halves the leading √r spread of a double root.
            let inner = r * S::lit(0.25);
            x = match self.segment(h, x, real_line, S::ONE - r, S::ONE - inner, steps) {
                Ok(x) => x,
                Err(Stop::Diverged) => return Endpoint::AtInfinity,
                Err(Stop::Failed) => return Endpoint::Failed,
            };
            r = inner;
        }
        Endpoint::Failed
    }

    /// `√τ` for corrector tolerance `τ`, guided by the square-root splitting
    /// of a double root under perturbation.
    fn closure_tolerance(&self) -> S {
        self.options.corrector_tolerance.sqrt()
    }

    /// Mean, winding number and spread `max |x(φ) − mean|` on the first closed path.
    fn loops<const N: usize>(
        &self,
        h: &impl Homotopy<S, N>,
        start: [Complex<S>; N],
        r: S,
        steps: &mut usize,
    ) -> Result<([Complex<S>; N], usize, S), Stop> {
        let circle = move |phi: S| {
            let e = Complex::polar(r, phi);
            (Complex::ONE - e, -(Complex::I * e))
        };
        let arc = S::TWO * S::PI / S::lit(SAMPLES as f64);
        let mut x = start;
        let mut samples = Vec::with_capacity(SAMPLES);
        for winding in 1..=self.options.max_winding {
            for k in 0..SAMPLES {
                let phi = arc * S::lit(((winding - 1) * SAMPLES + k) as f64);
                x = self.segment(h, x, circle, phi, phi + arc, steps)?;
                samples.push(x);
            }
            let gap = max_abs(&core::array::from_fn::<_, N, _>(|i| x[i] - start[i]));
            if gap <= self.closure_tolerance() * (S::ONE + max_abs(&x)) {
                let weight = S::ONE / S::lit(samples.len() as f64);
                let mean: [Complex<S>; N] = core::array::from_fn(|i| {
                    samples.iter().fold(Complex::ZERO, |sum, y| sum + y[i]) * weight
                });
                let spread = liebe::linalg::max_abs(samples.iter().flat_map(|y| {
                    y.iter().zip(&mean).map(|(&value, &centre)| (value - centre).abs())
                }));
                return Ok((mean, winding, spread));
            }
        }
        Err(Stop::Failed)
    }

    /// Tracks from `x` at path parameter `from` to `to`, where `route(σ) = (t, dt/dσ)`.
    fn segment<const N: usize>(
        &self,
        h: &impl Homotopy<S, N>,
        mut x: [Complex<S>; N],
        route: impl Fn(S) -> (Complex<S>, Complex<S>),
        from: S,
        to: S,
        steps: &mut usize,
    ) -> Result<[Complex<S>; N], Stop> {
        let o = &self.options;
        let mut sigma = from;
        let mut step = o.max_step.min(to - from);
        let mut streak = 0;
        // dx/dσ = −(∂H/∂x)⁻¹ ∂H/∂t · dt/dσ
        let velocity = |x: &[Complex<S>; N], sigma: S| {
            let (t, dt) = route(sigma);
            let e = h.evaluate(x, t);
            solve(&e.jacobian, &e.rate.map(|r| -(r * dt))).map(|(v, _)| v)
        };
        while sigma < to {
            *steps += 1;
            if *steps > o.max_steps {
                return Err(Stop::Failed);
            }
            let s = step.min(to - sigma);
            let next = sigma + s;
            let accepted = self
                .predict(&velocity, &x, sigma, s)
                .and_then(|guess| self.correct(h, guess, route(next).0));
            match accepted {
                Some(corrected) => {
                    x = corrected;
                    sigma = next;
                    let size = max_abs(&x);
                    if size.is_nan() || size >= o.divergence {
                        return Err(Stop::Diverged);
                    }
                    // Waiting for three successes avoids alternating growth and rejection.
                    streak += 1;
                    if streak == 3 {
                        step = (step * S::TWO).min(o.max_step);
                        streak = 0;
                    }
                }
                None => {
                    step *= S::HALF;
                    streak = 0;
                    if step < o.min_step {
                        // Far out and still shrinking: the path is leaving for infinity.
                        return Err(if max_abs(&x) > o.divergence.sqrt() {
                            Stop::Diverged
                        } else {
                            Stop::Failed
                        });
                    }
                }
            }
        }
        Ok(x)
    }

    /// The classical Runge–Kutta step of `dx/dσ` from `(σ, x)` over `s`.
    fn predict<const N: usize>(
        &self,
        velocity: &impl Fn(&[Complex<S>; N], S) -> Option<[Complex<S>; N]>,
        x: &[Complex<S>; N],
        sigma: S,
        s: S,
    ) -> Option<[Complex<S>; N]> {
        let along = |k: &[Complex<S>; N], a: S| -> [Complex<S>; N] {
            core::array::from_fn(|i| x[i] + k[i] * a)
        };
        let k1 = velocity(x, sigma)?;
        let k2 = velocity(&along(&k1, s * S::HALF), sigma + s * S::HALF)?;
        let k3 = velocity(&along(&k2, s * S::HALF), sigma + s * S::HALF)?;
        let k4 = velocity(&along(&k3, s), sigma + s)?;
        let sixth = s / S::lit(6.0);
        Some(core::array::from_fn(|i| x[i] + (k1[i] + (k2[i] + k3[i]) * S::TWO + k4[i]) * sixth))
    }

    /// Newton at fixed `t` from `guess`; `None` unless it converges, contracting, within the
    /// iteration budget — a cheap guard against jumping onto a neighbouring path.
    fn correct<const N: usize>(
        &self,
        h: &impl Homotopy<S, N>,
        mut x: [Complex<S>; N],
        t: Complex<S>,
    ) -> Option<[Complex<S>; N]> {
        let mut last = S::INFINITY;
        for _ in 0..self.options.corrector_iterations {
            let e = h.evaluate(&x, t);
            let (dx, _) = solve(&e.jacobian, &e.value.map(|v| -v))?;
            let size = max_abs(&dx);
            if last.is_finite() && (size.is_nan() || size >= last * S::HALF) {
                return None;
            }
            for i in 0..N {
                x[i] += dx[i];
            }
            if size <= self.options.corrector_tolerance * (S::ONE + max_abs(&x)) {
                return Some(x);
            }
            last = size;
        }
        None
    }
}

/// The real segment `t = σ`.
const fn real_line<S: Scalar>(sigma: S) -> (Complex<S>, Complex<S>) {
    (Complex::real(sigma), Complex::ONE)
}
