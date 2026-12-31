//! Real roots of polynomials up to degree four, and of trigonometric polynomials of degree two.
//!
//! SP5 and SP6 both end in `Q(θ) = 0` for a degree-2 trigonometric polynomial
//!
//! `Q(θ) = α₀ + α₁ cos θ + β₁ sin θ + α₂ cos 2θ + β₂ sin 2θ`,
//!
//! which the half-angle `t = tan(θ/2)` turns into a quartic. Closed-form quartic formulas lose
//! accuracy at (near-)repeated roots, so roots are *isolated* instead: the derivative's roots
//! split the line into intervals where the polynomial is monotone, each holding at most one
//! root, found by safeguarded Newton. That recursion bottoms out at a linear equation and
//! handles repeated roots naturally, as derivative roots where the polynomial vanishes.

use liebe_core::Scalar;

use super::subproblem::wrap;
use super::{Fit, Solutions};

/// The real roots of `c₀ + c₁t + c₂t² + c₃t³ + c₄t⁴`, ascending, each listed once.
///
/// A repeated root is reported once; roots closer than the rounding of the polynomial near
/// them merge. The zero polynomial has no isolated roots and yields none.
pub fn real_roots<S: Scalar>(coefficients: [S; 5]) -> Solutions<S, 4> {
    let degree = coefficients.iter().rposition(|&c| c != S::ZERO).unwrap_or(0);
    roots(&coefficients[..=degree])
}

/// Roots of the polynomial with ascending coefficients `c`, whose leading one is nonzero.
fn roots<S: Scalar>(c: &[S]) -> Solutions<S, 4> {
    let mut found = Solutions::new(Fit::Exact);
    match c.len() - 1 {
        0 => {}
        1 => found.push(-c[0] / c[1]),
        degree => {
            let mut slope = [S::ZERO; 4];
            for i in 1..=degree {
                slope[i - 1] = c[i] * S::lit(i as f64);
            }
            let turns = roots(&slope[..degree]);

            // Cauchy: every root lies strictly inside `|t| < 1 + max |cᵢ / cₙ|`.
            let lead = c[degree];
            let bound =
                S::ONE + c[..degree].iter().fold(S::ZERO, |m, &ci| m.max((ci / lead).abs()));

            let (mut left, mut f_left) = (-bound, horner(c, -bound));
            for (x, is_turn) in turns.iter().map(|x| (x, true)).chain([(bound, false)]) {
                if x <= left {
                    continue;
                }
                let fx = horner(c, x);
                let touches = is_turn && fx.abs() <= S::lit(16.0) * S::EPSILON * size(c, x);
                if !touches && f_left * fx < S::ZERO {
                    found.push(bracketed_root(c, left, x, f_left));
                }
                if touches {
                    found.push(x);
                }
                (left, f_left) = (x, if touches { S::ZERO } else { fx });
            }
        }
    }
    found
}

/// The root of `c` in `(a, b)`, where `c(a)` has sign `f_a` and `c(b)` the opposite one:
/// Newton steps that stay inside the bracket, bisection otherwise.
fn bracketed_root<S: Scalar>(c: &[S], mut a: S, mut b: S, f_a: S) -> S {
    let mut x = S::HALF * (a + b);
    for _ in 0..200 {
        let (f, df) = horner_with_slope(c, x);
        if f == S::ZERO {
            return x;
        }
        if (f < S::ZERO) == (f_a < S::ZERO) {
            a = x;
        } else {
            b = x;
        }
        let newton = x - f / df;
        let next = if newton > a && newton < b { newton } else { S::HALF * (a + b) };
        if (next - x).abs() <= S::EPSILON * x.abs().max(S::ONE) || b - a <= S::EPSILON * b.abs() {
            return next;
        }
        x = next;
    }
    x
}

/// `c(t)` by Horner's rule.
#[inline(always)]
fn horner<S: Scalar>(c: &[S], t: S) -> S {
    c.iter().rev().fold(S::ZERO, |acc, &ci| acc.mul_add(t, ci))
}

/// `(c(t), c′(t))` in one Horner pass.
#[inline(always)]
fn horner_with_slope<S: Scalar>(c: &[S], t: S) -> (S, S) {
    c.iter().rev().fold((S::ZERO, S::ZERO), |(f, df), &ci| (f.mul_add(t, ci), df.mul_add(t, f)))
}

/// `Σ |cᵢ| |t|ⁱ`, the scale of the rounding error in `c(t)`.
#[inline(always)]
fn size<S: Scalar>(c: &[S], t: S) -> S {
    c.iter().rev().fold(S::ZERO, |acc, &ci| acc.mul_add(t.abs(), ci.abs()))
}

/// `Q(θ) = α₀ + α₁ cos θ + β₁ sin θ + α₂ cos 2θ + β₂ sin 2θ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrigQuadratic<S> {
    pub(crate) alpha0: S,
    pub(crate) first: [S; 2],
    pub(crate) second: [S; 2],
}

impl<S: Scalar> TrigQuadratic<S> {
    /// `Q(θ)`.
    pub(crate) fn at(&self, theta: S) -> S {
        let [a1, b1] = self.first;
        let [a2, b2] = self.second;
        let (s1, c1) = theta.sin_cos();
        let (s2, c2) = (S::TWO * theta).sin_cos();
        self.alpha0 + a1 * c1 + b1 * s1 + a2 * c2 + b2 * s2
    }

    /// `Q′(θ)`, again a trigonometric quadratic (with no constant term).
    pub(crate) fn derivative(&self) -> Self {
        let [a1, b1] = self.first;
        let [a2, b2] = self.second;
        Self { alpha0: S::ZERO, first: [b1, -a1], second: [S::TWO * b2, -S::TWO * a2] }
    }

    /// The roots in `(−π, π]`, at most four.
    ///
    /// `t = tan(ψ/2)` misses `ψ = π`, and roots near it become huge `t`, so the variable is
    /// first shifted, `θ = θ₀ + ψ`, by the multiple of `π/4` that keeps `Q(θ₀ + π)` largest;
    /// each root is then polished by Newton on `Q` itself.
    pub(crate) fn roots(&self) -> Solutions<S, 4> {
        let quarter = S::PI * S::lit(0.25);
        let offset = (0..8)
            .map(|i| quarter * S::lit(i as f64))
            .fold((S::ZERO, S::lit(-1.0)), |best, theta| {
                let away = self.at(theta + S::PI).abs();
                if away > best.1 { (theta, away) } else { best }
            })
            .0;

        let [a1, b1] = rotate(self.first, offset);
        let [a2, b2] = rotate(self.second, S::TWO * offset);
        let a0 = self.alpha0;
        let quartic = [
            a0 + a1 + a2,
            S::TWO * b1 + S::lit(4.0) * b2,
            S::TWO * a0 - S::lit(6.0) * a2,
            S::TWO * b1 - S::lit(4.0) * b2,
            a0 - a1 + a2,
        ];

        let slope = self.derivative();
        let mut found = Solutions::new(Fit::Exact);
        for t in real_roots(quartic) {
            let mut theta = offset + S::TWO * t.atan2(S::ONE);
            for _ in 0..2 {
                let (q, dq) = (self.at(theta), slope.at(theta));
                let step = q / dq;
                if step.abs() < S::lit(0.1) && self.at(theta - step).abs() < q.abs() {
                    theta -= step;
                }
            }
            found.push(wrap(theta));
        }
        found
    }
}

/// The coefficients `(a, b)` of `a cos kθ + b sin kθ` after `θ ↦ θ₀ + ψ`, with `angle = kθ₀`.
#[inline(always)]
fn rotate<S: Scalar>([a, b]: [S; 2], angle: S) -> [S; 2] {
    let (sin, cos) = angle.sin_cos();
    [a * cos + b * sin, b * cos - a * sin]
}
