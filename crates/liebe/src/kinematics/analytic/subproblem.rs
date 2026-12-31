//! The geometric subproblems (Paden–Kahan 1–3, IK-Geo 4–6).
//!
//! `R(k, θ)` is the rotation by `θ` about the unit axis `k`, and every result angle lies in
//! `(−π, π]`. They all rest on Rodrigues' split of a rotated vector into its parts along,
//! across and around the axis:
//!
//! `R(k, θ) p = (k·p) k + cos θ (p − (k·p) k) + sin θ (k × p)`.

use liebe_core::{Scalar, Vec3};

use super::polynomial::TrigQuadratic;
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

/// SP5: the angle triples `[θ₁, θ₂, θ₃]` with
/// `p₀ + R(k₁, θ₁) p₁ = R(k₂, θ₂) (p₂ + R(k₃, θ₃) p₃)`.
///
/// Rotating about `k₂` keeps the height along `k₂` and the distance to the origin, so the two
/// circle points `x₁ = p₀ + R(k₁, θ₁) p₁` and `x₃ = p₂ + R(k₃, θ₃) p₃` must agree in both:
/// `k₂·x₁ = k₂·x₃` and `‖x₁‖² = ‖x₃‖²`. Each side is linear in its own `(cos, sin)`, which
/// leaves a quartic for `(θ₁, θ₃)` — up to four answers — and SP1 then turns `x₃` onto `x₁`
/// for `θ₂`. Without an exact answer, the closest one is returned.
pub fn rotate_three_onto<S: Scalar>(
    p0: Vec3<S>,
    k1: Vec3<S>,
    p1: Vec3<S>,
    k2: Vec3<S>,
    p2: Vec3<S>,
    k3: Vec3<S>,
    p3: Vec3<S>,
) -> Solutions<[S; 3], 4> {
    let (x1, x3) = (Circle::new(p0, k1, p1), Circle::new(p2, k3, p3));
    let pairs = circle_pair([x1.height(k2), x1.norm_squared()], [x3.height(k2), x3.norm_squared()]);
    let turns = pairs.into_iter().map(|(theta1, theta3)| {
        let (theta2, fit) = rotate_onto(k2, x3.at(theta3), x1.at(theta1));
        ([theta1, theta2, theta3], fit)
    });
    let fit = turns.clone().fold(pairs.fit(), |fit, (_, turn)| fit.and(turn));
    let mut solutions = Solutions::new(fit);
    turns.for_each(|(angles, _)| solutions.push(angles));
    solutions
}

/// SP6: the angle pairs `(θ₁, θ₂)` with
///
/// `h₁ᵀ R(k₁, θ₁) p₁ + h₂ᵀ R(k₂, θ₂) p₂ = d₁` and `h₃ᵀ R(k₃, θ₁) p₃ + h₄ᵀ R(k₄, θ₂) p₄ = d₂`,
///
/// two SP4 conditions sharing their angles. Each term is linear in its own `(cos, sin)`, so
/// the pair is a quartic: up to four answers, or the closest one without an exact answer.
pub fn rotate_pairs_into_planes<S: Scalar>(
    h: [Vec3<S>; 4],
    k: [Vec3<S>; 4],
    p: [Vec3<S>; 4],
    d: [S; 2],
) -> Solutions<(S, S), 4> {
    let term = |i: usize| Circle::new(Vec3::zeros(), k[i], p[i]).height(h[i]);
    let ([a1, b1, c1], [a3, b3, c3]) = (term(0), term(2));
    let ([a2, b2, c2], [a4, b4, c4]) = (term(1), term(3));
    circle_pair([[a1 - d[0], b1, c1], [a3 - d[1], b3, c3]], [[-a2, -b2, -c2], [-a4, -b4, -c4]])
}

/// The circle `x(θ) = c + R(k, θ) p = centre + cos θ · u + sin θ · v`, with `u ⟂ v` and
/// `‖u‖ = ‖v‖` (Rodrigues' split around the axis).
#[derive(Clone, Copy)]
struct Circle<S: Scalar> {
    centre: Vec3<S>,
    u: Vec3<S>,
    v: Vec3<S>,
}

impl<S: Scalar> Circle<S> {
    fn new(c: Vec3<S>, k: Vec3<S>, p: Vec3<S>) -> Self {
        let along = k * k.dot(&p);
        Self { centre: c + along, u: p - along, v: k.cross(&p) }
    }

    fn at(&self, theta: S) -> Vec3<S> {
        let (sin, cos) = theta.sin_cos();
        self.centre + self.u * cos + self.v * sin
    }

    /// `hᵀx(θ)` as coefficients of `(1, cos θ, sin θ)`.
    fn height(&self, h: Vec3<S>) -> [S; 3] {
        [h.dot(&self.centre), h.dot(&self.u), h.dot(&self.v)]
    }

    /// `‖x(θ)‖² = ‖centre‖² + ‖u‖² + 2 cos θ centre·u + 2 sin θ centre·v`.
    fn norm_squared(&self) -> [S; 3] {
        let c = self.centre;
        [c.norm_squared() + self.u.norm_squared(), S::TWO * c.dot(&self.u), S::TWO * c.dot(&self.v)]
    }
}

/// The angle pairs `(θ, φ)` with `L (1, cos θ, sin θ) = R (1, cos φ, sin φ)`, for two-row
/// `L` and `R`: the core of SP5 and SP6.
///
/// Solving the `2 × 2` part of one side for its `(cos, sin)` and asking for a unit vector
/// leaves a trigonometric quadratic in the other angle. The side with the better-conditioned
/// block is eliminated. Without real roots the angle that comes closest to a unit vector is
/// returned as least squares; if neither block is invertible the problem is degenerate (its
/// two equations do not pin both angles) and no answer is returned.
fn circle_pair<S: Scalar>(l: [[S; 3]; 2], r: [[S; 3]; 2]) -> Solutions<(S, S), 4> {
    let conditioning = |m: [[S; 3]; 2]| {
        let det = m[0][1] * m[1][2] - m[0][2] * m[1][1];
        let scale = (m[0][1].squared() + m[0][2].squared()).sqrt()
            * (m[1][1].squared() + m[1][2].squared()).sqrt();
        if scale > S::ZERO { det.abs() / scale } else { S::ZERO }
    };
    let (cl, cr) = (conditioning(l), conditioning(r));
    if cl.max(cr) <= tolerance::<S>() {
        return Solutions::new(Fit::LeastSquares);
    }
    if cr >= cl {
        eliminate(l, r)
    } else {
        let swapped = eliminate(r, l);
        let mut solutions = Solutions::new(swapped.fit());
        swapped.iter().for_each(|(phi, theta)| solutions.push((theta, phi)));
        solutions
    }
}

/// [`circle_pair`] with `R`'s block invertible: `(cos φ, sin φ) = w(θ) = W (1, cos θ, sin θ)`,
/// and `‖w(θ)‖² = 1` is the quadratic.
fn eliminate<S: Scalar>(l: [[S; 3]; 2], r: [[S; 3]; 2]) -> Solutions<(S, S), 4> {
    let det = r[0][1] * r[1][2] - r[0][2] * r[1][1];
    let solve = |x: S, y: S| -> [S; 2] {
        [(r[1][2] * x - r[0][2] * y) / det, (r[0][1] * y - r[1][1] * x) / det]
    };
    let w = [
        solve(l[0][0] - r[0][0], l[1][0] - r[1][0]),
        solve(l[0][1], l[1][1]),
        solve(l[0][2], l[1][2]),
    ];
    let dot = |a: [S; 2], b: [S; 2]| a[0] * b[0] + a[1] * b[1];
    let (n1, n2) = (dot(w[1], w[1]), dot(w[2], w[2]));
    let quadratic = TrigQuadratic {
        alpha0: dot(w[0], w[0]) - S::ONE + S::HALF * (n1 + n2),
        first: [S::TWO * dot(w[0], w[1]), S::TWO * dot(w[0], w[2])],
        second: [S::HALF * (n1 - n2), dot(w[1], w[2])],
    };
    let phi = |theta: S| {
        let (sin, cos) = theta.sin_cos();
        let [x, y] = [0, 1].map(|i| w[0][i] + w[1][i] * cos + w[2][i] * sin);
        (theta, y.atan2(x))
    };

    let roots = quadratic.roots();
    if !roots.is_empty() {
        let mut solutions = Solutions::new(Fit::Exact);
        roots.iter().for_each(|theta| solutions.push(phi(theta)));
        return solutions;
    }
    let closest = quadratic.derivative().roots().iter().fold((S::ZERO, None), |best, theta| {
        let miss = quadratic.at(theta).abs();
        match best.1 {
            Some(m) if m <= miss => best,
            _ => (theta, Some(miss)),
        }
    });
    Solutions::one(phi(closest.0), Fit::LeastSquares)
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
