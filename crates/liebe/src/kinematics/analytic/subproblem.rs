//! The geometric subproblems (Paden–Kahan 1–3, IK-Geo 4).
//!
//! `R(k, θ)` is the rotation by `θ` about the unit axis `k`, and every result angle lies in
//! `(−π, π]`. They all rest on Rodrigues' split of a rotated vector into its parts along,
//! across and around the axis:
//!
//! `R(k, θ) p = (k·p) k + cos θ (p − (k·p) k) + sin θ (k × p)`.

use liebe_core::{Scalar, Vec3};

use super::{Fit, Solutions};

/// SP1: the angle `θ` with `R(k, θ) p₁ = p₂`.
///
/// Exact when `p₁` and `p₂` have the same length and the same height `k·p` along the axis;
/// otherwise the angle that best aligns their projections onto the plane `⟂ k`. If `p₁` lies
/// on the axis every angle works, and `0` is returned.
#[inline]
pub fn rotate_onto<S: Scalar>(k: Vec3<S>, p1: Vec3<S>, p2: Vec3<S>) -> (S, Fit) {
    let (h1, h2) = (k.dot(&p1), k.dot(&p2));
    let theta = k.dot(&p1.cross(&p2)).atan2(p1.dot(&p2) - h1 * h2);
    let scale = S::ONE + p1.norm().max(p2.norm());
    let same_circle = (h1 - h2).abs() <= tolerance::<S>() * scale
        && (p1.norm() - p2.norm()).abs() <= tolerance::<S>() * scale;
    (theta, if same_circle { Fit::Exact } else { Fit::LeastSquares })
}

/// SP2: the angle pairs `(θ₁, θ₂)` with `R(k₁, θ₁) p₁ = R(k₂, θ₂) p₂`, for non-parallel axes.
///
/// Both sides sweep circles on the sphere `‖x‖ = ‖p‖`; the answers are where the circles
/// cross. Writing the crossing point as `x = α k₁ + β k₂ ± γ (k₁ × k₂)`, the heights
/// `k₁·x = k₁·p₁`, `k₂·x = k₂·p₂` fix `α, β`, and the sphere fixes `γ`. Circles that miss each
/// other give the least-squares point `γ = 0`. Only directions matter, so `p₁` and `p₂` are
/// normalized first; unequal lengths make the result least-squares.
///
/// # Panics
///
/// In debug builds, if `k₁ ∥ k₂`. Release builds skip the check; parallel axes, or `p₁ = 0`
/// or `p₂ = 0`, then give NaN angles.
#[inline]
pub fn rotate_both_onto<S: Scalar>(
    k1: Vec3<S>,
    p1: Vec3<S>,
    k2: Vec3<S>,
    p2: Vec3<S>,
) -> Solutions<(S, S), 2> {
    let (u1, u2) = (p1.normalized(), p2.normalized());
    let (a1, a2, c) = (k1.dot(&u1), k2.dot(&u2), k1.dot(&k2));
    let across = k1.cross(&k2);
    let sin2 = across.norm_squared();
    debug_assert!(sin2 > S::EPSILON, "SP2 needs non-parallel axes");

    let alpha = (a1 - c * a2) / sin2;
    let beta = (a2 - c * a1) / sin2;
    let gamma2 = (S::ONE - alpha.squared() - beta.squared() - S::TWO * alpha * beta * c) / sin2;

    let lengths_match = (p1.norm() - p2.norm()).abs() <= tolerance::<S>() * (S::ONE + p1.norm());
    let circles_cross = gamma2 >= -tolerance::<S>();
    let fit = if lengths_match && circles_cross { Fit::Exact } else { Fit::LeastSquares };

    let base = k1 * alpha + k2 * beta;
    let angles = |x: Vec3<S>| (rotate_onto(k1, u1, x).0, rotate_onto(k2, u2, x).0);
    let gamma = gamma2.max(S::ZERO).sqrt();
    // Tangent circles: `±γ` give the same point up to rounding, so report it once.
    if gamma <= tolerance::<S>() {
        return Solutions::one(angles(base), fit);
    }
    let mut solutions = Solutions::new(fit);
    solutions.push(angles(base + across * gamma));
    solutions.push(angles(base - across * gamma));
    solutions
}

/// SP3: the angles `θ` with `‖R(k, θ) p₁ − p₂‖ = d`.
///
/// Squaring turns the distance into a dot product, `p₂ᵀ R(k, θ) p₁ = (‖p₁‖² + ‖p₂‖² − d²)/2`,
/// which is [`rotate_into_plane`]. Out of reach, the least-squares answer is the angle whose
/// distance comes closest to `d`.
#[inline]
pub fn rotate_to_distance<S: Scalar>(
    k: Vec3<S>,
    p1: Vec3<S>,
    p2: Vec3<S>,
    d: S,
) -> Solutions<S, 2> {
    rotate_into_plane(p2, k, p1, S::HALF * (p1.norm_squared() + p2.norm_squared() - d.squared()))
}

/// SP4: the angles `θ` with `hᵀ R(k, θ) p = d`: rotating `p` about `k` until it reaches the
/// plane `hᵀx = d`.
///
/// Rodrigues' split makes the left side `A cos θ + B sin θ + (h·k)(k·p)`, with
/// `A = hᵀ(p − (k·p) k)` and `B = hᵀ(k × p)`. A plane that the circle misses gives the
/// least-squares angle, the one that gets closest.
#[inline]
pub fn rotate_into_plane<S: Scalar>(h: Vec3<S>, k: Vec3<S>, p: Vec3<S>, d: S) -> Solutions<S, 2> {
    let along = k.dot(&p);
    let a = h.dot(&p) - h.dot(&k) * along;
    let b = h.dot(&k.cross(&p));
    harmonic(a, b, d - h.dot(&k) * along)
}

/// The angles `θ` with `a cos θ + b sin θ = c`, i.e. `ρ cos(θ − φ) = c` with
/// `ρ e^{iφ} = a + i b`.
#[inline]
fn harmonic<S: Scalar>(a: S, b: S, c: S) -> Solutions<S, 2> {
    let rho = (a.squared() + b.squared()).sqrt();
    let phi = b.atan2(a);
    let scale = S::ONE + rho.max(c.abs());
    if rho <= tolerance::<S>() * scale {
        // The circle degenerates to a point: every angle gives the same value.
        let fit = if c.abs() <= tolerance::<S>() * scale { Fit::Exact } else { Fit::LeastSquares };
        return Solutions::one(S::ZERO, fit);
    }
    let ratio = c / rho;
    let fit = if ratio.abs() <= S::ONE + tolerance::<S>() { Fit::Exact } else { Fit::LeastSquares };
    let ratio = ratio.max(-S::ONE).min(S::ONE);
    let spread = (S::ONE - ratio.squared()).max(S::ZERO).sqrt().atan2(ratio);
    // At `c = ±ρ` the roots `φ ± spread` coincide: spread 0, or ±π, which is one angle too.
    // `spread` is an angle, so the unit-scale `√ε` applies to it directly.
    if spread <= tolerance::<S>() || spread >= S::PI - tolerance::<S>() {
        return Solutions::one(wrap(phi + spread), fit);
    }
    let mut solutions = Solutions::new(fit);
    solutions.push(wrap(phi + spread));
    solutions.push(wrap(phi - spread));
    solutions
}

/// `R(k, θ) p` by Rodrigues' formula.
#[inline(always)]
pub(crate) fn rotate<S: Scalar>(k: Vec3<S>, theta: S, p: Vec3<S>) -> Vec3<S> {
    let (sin, cos) = theta.sin_cos();
    let along = k * k.dot(&p);
    along + (p - along) * cos + k.cross(&p) * sin
}

/// `θ` folded into `(−π, π]`, for `θ ∈ (−3π, 3π]`.
#[inline(always)]
pub(crate) fn wrap<S: Scalar>(theta: S) -> S {
    let turn = S::TWO * S::PI;
    if theta > S::PI {
        theta - turn
    } else if theta <= -S::PI {
        theta + turn
    } else {
        theta
    }
}

/// Relative tolerance for deciding exactness and coincident roots: `√ε`.
///
/// The subproblem inputs come out of forward kinematics with `O(ε)` rounding, so an exact
/// configuration misses its equation by `O(ε)`; `√ε` leaves a wide margin above that while
/// staying far below any geometric feature. Lengths are compared against `1 + ‖p‖`: absolute
/// near the origin, where a relative test would demand impossible accuracy, and relative far
/// from it. Angles are compared directly, since radians are already of unit scale.
#[inline(always)]
pub(crate) fn tolerance<S: Scalar>() -> S {
    S::EPSILON.sqrt()
}
