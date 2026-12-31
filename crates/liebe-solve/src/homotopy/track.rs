//! Predictor–corrector path tracking with a Cauchy endgame.

use std::vec::Vec;

use liebe::Scalar;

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
    /// The path diverged: the target system has no finite solution at its end.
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
    /// Largest step in the path parameter.
    pub max_step: S,
    /// Steps shrinking below this give up the path.
    pub min_step: S,
    /// Newton converges when its step is below `corrector_tolerance · (1 + ‖x‖)`.
    pub corrector_tolerance: S,
    /// Newton iterations per corrector before the step is rejected.
    pub corrector_iterations: usize,
    /// Distance `1 − t` at which the endgame takes over.
    pub endgame_radius: S,
    /// `‖x‖∞` above which a path is taken to diverge.
    pub divergence: S,
    /// Largest winding number the Cauchy endgame tries.
    pub max_winding: usize,
    /// Predictor–corrector steps per path before giving up.
    pub max_steps: usize,
}

impl<S: Scalar> Default for TrackerOptions<S> {
    fn default() -> Self {
        let eps = S::EPSILON;
        Self {
            max_step: S::lit(0.1),
            min_step: S::lit(1e-14).max(eps * S::lit(64.0)),
            corrector_tolerance: eps.sqrt() * S::lit(1e-2),
            corrector_iterations: 3,
            endgame_radius: S::lit(0.05),
            divergence: S::ONE / eps.sqrt(),
            max_winding: 8,
            max_steps: 5000,
        }
    }
}

/// A predictor–corrector path tracker for [`Homotopy`]s.
///
/// Away from `t = 1` it integrates `∂H/∂x · ẋ = −∂H/∂t` with a fourth-order Runge–Kutta
/// predictor and a Newton corrector at the new `t`, halving the step on failure and doubling
/// it after a run of successes. Near `t = 1` it first tries to arrive directly; if the
/// endpoint is singular it switches to the Cauchy endgame: track around the circle
/// `t = 1 − r e^{iφ}` until the path closes after `c` loops, and average the samples —
/// the Cauchy integral of `x(t)` around `t = 1`, exact for the Puiseux series of a singular
/// endpoint. Two radii agreeing confirm the estimate.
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

/// Samples per loop of the Cauchy endgame.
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

    /// The endpoints of all paths, in order, tracked on all available cores: paths are
    /// independent and each takes milliseconds, far more than a thread costs. Use
    /// [`track`](Self::track) in a loop to stay on the calling thread.
    ///
    /// # Panics
    /// If a tracking thread cannot be created or a path evaluation panics.
    pub fn track_all<const N: usize, H: Homotopy<S, N> + Sync>(
        &self,
        h: &H,
        starts: &[[Complex<S>; N]],
    ) -> Vec<Endpoint<S, N>> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        if starts.len() < 2 || threads == 1 {
            return starts.iter().map(|&x| self.track(h, x)).collect();
        }
        let chunk = starts.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = starts
                .chunks(chunk)
                .map(|part| {
                    scope.spawn(move || part.iter().map(|&x| self.track(h, x)).collect::<Vec<_>>())
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("tracking thread panicked"))
                .collect()
        })
    }

    /// Newton at `t = 1` to full precision; `Some` only if it converges quadratically on a
    /// well-conditioned Jacobian.
    fn polish<const N: usize>(
        &self,
        h: &impl Homotopy<S, N>,
        mut x: [Complex<S>; N],
    ) -> Option<[Complex<S>; N]> {
        let tight = S::EPSILON * S::lit(64.0);
        for _ in 0..6 {
            let e = h.evaluate(&x, Complex::ONE);
            let (dx, ratio) = solve(&e.jacobian, &e.value.map(|v| -v))?;
            if ratio < S::EPSILON.sqrt() {
                return None;
            }
            for i in 0..N {
                x[i] += dx[i];
            }
            if max_abs(&dx) <= tight * (S::ONE + max_abs(&x)) {
                return Some(x);
            }
        }
        // Converged to the tracker's tolerance if not to the last ulp: still regular.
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
        let mut previous: Option<([Complex<S>; N], S)> = None;
        for _ in 0..6 {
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
                if gap <= self.options.corrector_tolerance.sqrt() * S::lit(1e-3) * (S::ONE + size) {
                    return match (winding, self.polish(h, estimate)) {
                        (1, Some(regular)) => Endpoint::Regular(regular),
                        _ => Endpoint::Singular { x: estimate, winding },
                    };
                }
            }
            previous = Some((estimate, spread));
            // Move in to a smaller circle and estimate again.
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

    /// Loops around `t = 1` at radius `r` until the path closes; returns the mean of the
    /// samples — the Cauchy integral — the winding number, and the samples' spread
    /// `max |x(φ) − mean|`.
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
            if gap <= self.options.corrector_tolerance.sqrt() * (S::ONE + max_abs(&x)) {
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
