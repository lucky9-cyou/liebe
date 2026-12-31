//! The geometric subproblems (Paden–Kahan 1–3, IK-Geo 4–6).
//!
//! `R(k, θ)` is the rotation by `θ` about the unit axis `k`, and every result angle lies in
//! `(−π, π]`. They all rest on Rodrigues' split of a rotated vector into its parts along,
//! across and around the axis:
//!
//! `R(k, θ) p = (k·p) k + cos θ (p − (k·p) k) + sin θ (k × p)`.

use liebe_core::{Matrix, Scalar, Vec3, Vector};

use super::polynomial::TrigQuadratic;
use super::{Fit, Solutions};

/// `pᵢ / L = sᵢ uᵢ`, with `L = maxᵢ ‖pᵢ‖∞` and `‖uᵢ‖∞ = 1` for nonzero points.
/// Keep the directions separate so a large length ratio cannot erase one of them.
#[inline]
fn scaled_pair<S: Scalar>(p1: Vec3<S>, p2: Vec3<S>) -> [(Vec3<S>, S); 2] {
    let length = Matrix([p1.0, p2.0]).max_abs();
    [p1, p2].map(|p| {
        let scale = p.max_abs();
        if scale == S::ZERO { (p, S::ZERO) } else { (p.map(|x| x / scale), scale / length) }
    })
}

/// SP1: the angle `θ` with `R(k, θ) p₁ = p₂`.
///
/// Exact when the axial heights and circle radii agree. Otherwise the angle
/// best aligns the projections onto the plane perpendicular to `k`. If either
/// point lies on the axis every angle gives the same distance, so `0` is returned.
#[inline]
pub fn rotate_onto<S: Scalar>(k: Vec3<S>, p1: Vec3<S>, p2: Vec3<S>) -> (S, Fit) {
    let [(p1, s1), (p2, s2)] = scaled_pair(p1, p2);
    let (u, v) = (k.cross(&p1), k.cross(&p2));
    let theta = k.dot(&u.cross(&v)).atan2(u.dot(&v));
    // At a pole a radial miss δ changes the total length only by O(δ²).
    let height = s1 * k.dot(&p1) - s2 * k.dot(&p2);
    let radius = s1 * u.norm() - s2 * v.norm();
    let same_circle = height.squared() + radius.squared() <= S::EPSILON;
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
    let [(p1, s1), (p2, s2)] = scaled_pair(p1, p2);
    let (u1, u2) = (p1.normalized(), p2.normalized());
    let (h1, h2, c) = (k1.dot(&u1), k2.dot(&u2), k1.dot(&k2));
    let across = k1.cross(&k2);
    let sin2 = across.norm_squared();
    debug_assert!(sin2 > S::EPSILON, "SP2 needs non-parallel axes");

    // In the smaller circle's plane the two height constraints define a
    // line at signed distance `offset` from the centre, along k₁ × k₂.
    let sin = sin2.sqrt();
    let normal = across * (S::ONE / sin);
    let (r1, r2) = (k1.cross(&u1).norm(), k2.cross(&u2).norm());
    let (axis, height, radius, offset) = if r1 <= r2 {
        (k1, h1, r1, (h2 - c * h1) / sin)
    } else {
        (k2, h2, r2, (c * h2 - h1) / sin)
    };
    let base = axis * height + normal.cross(&axis) * offset;
    let angles = |x: Vec3<S>| (rotate_onto(k1, u1, x).0, rotate_onto(k2, u2, x).0);

    let lengths_match = (s1 * p1.norm() - s2 * p2.norm()).abs() <= tolerance::<S>();
    // Compare distances before squaring. A gap δ at a pole has squared gap δ².
    let circles_cross = offset.abs() <= radius + tolerance::<S>();
    let fit = if lengths_match && circles_cross { Fit::Exact } else { Fit::LeastSquares };

    let chord2 = (radius - offset) * (radius + offset);
    let length = if chord2 < S::ZERO { S::ZERO } else { chord2.sqrt() };
    let half_chord = normal * length;
    let mut solutions = Solutions::one(angles(base + half_chord), fit);
    // Distinct azimuths on a small circle can be close in absolute distance.
    if length > roundoff::<S>() && length > tolerance::<S>() * radius {
        solutions.push(angles(base - half_chord));
    }
    solutions
}

/// SP3: the angles `θ` with `‖R(k, θ) p₁ − p₂‖ = d`.
///
/// With `u = k × p₁` and `v = k × p₂`, squaring gives
/// `2 vᵀ R(k, θ) u = ‖u‖² + ‖v‖² + (k·(p₁ − p₂))² − d²`. A common height cancels
/// before squaring. Out of reach, the returned angle gets closest to `d`.
#[inline]
pub fn rotate_to_distance<S: Scalar>(
    k: Vec3<S>,
    p1: Vec3<S>,
    p2: Vec3<S>,
    d: S,
) -> Solutions<S, 2> {
    // Work in a common length unit before forming squares.
    let scale = Matrix([p1.0, p2.0]).max_abs();
    if scale == S::ZERO {
        return harmonic(S::ZERO, S::ZERO, d, S::ZERO);
    }
    let (p1, p2, d) = (p1.map(|x| x / scale), p2.map(|x| x / scale), d / scale);
    let (u, v) = (k.cross(&p1), k.cross(&p2));
    let height = k.dot(&(p1 - p2));
    let radii = S::HALF * (u.norm_squared() + v.norm_squared());
    let transverse = S::HALF * (d - height) * (d + height);
    harmonic(u.dot(&v), k.dot(&u.cross(&v)), radii, transverse)
}

/// SP4: the angles `θ` with `hᵀ R(k, θ) p = d`: rotating `p` about `k` until it reaches the
/// plane `hᵀx = d`.
///
/// Rodrigues' split makes the left side `A cos θ + B sin θ + (h·k)(k·p)`, with
/// `A = hᵀ(p − (k·p) k)` and `B = hᵀ(k × p)`. A plane that the circle misses gives the
/// least-squares angle, the one that gets closest.
#[inline]
pub fn rotate_into_plane<S: Scalar>(h: Vec3<S>, k: Vec3<S>, p: Vec3<S>, d: S) -> Solutions<S, 2> {
    // Scale the two factors independently. If their product is outside the
    // normal range, successive divisions keep the offset in the same units.
    let (sh, sp) = (Matrix([h.0]).max_abs(), p.max_abs());
    if sh == S::ZERO || sp == S::ZERO {
        return harmonic(S::ZERO, S::ZERO, d, S::ZERO);
    }
    let scale = sh * sp;
    let d = if scale.is_finite() && scale >= S::MIN_POSITIVE { d / scale } else { d / sh / sp };
    let (h, p) = (h.map(|x| x / sh), p.map(|x| x / sp));
    let (u, v) = (k.cross(&p), k.cross(&h));
    harmonic(u.dot(&v), k.dot(&u.cross(&v)), d, h.dot(&k) * k.dot(&p))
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
    let equations = |t, p| position_gap(k2, x1.at(t), x3.at(p));
    let mut exact = Solutions::new(Fit::Exact);
    let mut closest = Solutions::new(Fit::LeastSquares);
    for (theta1, theta3) in pairs.iter() {
        let (theta1, theta3) = if pairs.fit() == Fit::Exact {
            polish_pair(theta1, theta3, equations)
        } else {
            (theta1, theta3)
        };
        let ((x, _), (y, _)) = (x1.at(theta1), x3.at(theta3));
        let theta2 = rotate_onto(k2, y, x).0;
        let angles = [theta1, theta2, theta3];
        // Tangency can round a double quartic root just outside the real
        // line. Classify its stationary point in the original equation.
        let miss = x - rotate(k2, theta2, y);
        let budget = if pairs.fit() == Fit::Exact { tolerance::<S>() } else { roundoff::<S>() };
        if miss.norm() <= budget * (S::ONE + x.norm()) {
            exact.push(angles);
        } else {
            closest.push(angles);
        }
    }
    if exact.is_empty() { closest } else { exact }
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

    /// `(x(θ), x′(θ))` on the circle.
    fn at(&self, theta: S) -> (Vec3<S>, Vec3<S>) {
        let (sin, cos) = theta.sin_cos();
        (self.centre + self.u * cos + self.v * sin, self.v * cos - self.u * sin)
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

/// `[k·(x − y), ‖k × x‖ − ‖k × y‖]` and its Jacobian on the two SP5 circles.
/// Squared lengths lose the radius when the points lie close to the middle axis.
fn position_gap<S: Scalar>(
    k: Vec3<S>,
    (x, dx): (Vec3<S>, Vec3<S>),
    (y, dy): (Vec3<S>, Vec3<S>),
) -> (Vector<S, 2>, Matrix<S, 2, 2>) {
    let (u, v) = (k.cross(&x), k.cross(&y));
    let (a, b) = (u.norm(), v.norm());
    let residual = Vector([k.dot(&(x - y)), a - b]);
    if a == S::ZERO || b == S::ZERO {
        return (residual, Matrix::zeros());
    }
    let height = [k.dot(&dx), -k.dot(&dy)];
    let radii = [u.dot(&k.cross(&dx)) / a, -v.dot(&k.cross(&dy)) / b];
    (residual, Matrix([height, radii]))
}

/// Apply at most three Newton corrections to an isolated quartic root.
/// A step that increases their residual can cross a nearby fold, so retain the
/// best point. A rank-deficient pair already at a pole needs no correction.
pub(super) fn polish_pair<S: Scalar>(
    mut theta: S,
    mut phi: S,
    equations: impl Fn(S, S) -> (Vector<S, 2>, Matrix<S, 2, 2>),
) -> (S, S) {
    let (mut residual, mut jacobian) = equations(theta, phi);
    for _ in 0..3 {
        let [x, y] = residual.0;
        let [[a, b], [c, d]] = jacobian.0;
        let det = a * d - b * c;
        if det == S::ZERO || !det.is_finite() {
            break;
        }
        let t = principal(theta + (y * b - x * d) / det);
        let p = principal(phi + (x * c - y * a) / det);
        let (next, slope) = equations(t, p);
        if next.norm_squared() < residual.norm_squared() {
            (theta, phi, residual, jacobian) = (t, p, next, slope);
        } else {
            break;
        }
    }
    (theta, phi)
}

/// The angle pairs `(θ, φ)` with `L (1, cos θ, sin θ) = R (1, cos φ, sin φ)`.
///
/// Scale both sides of each equation together. The second pivot measures
/// transverse extent, whereas the determinant shrinks quadratically even for
/// a well-conditioned small circle.
fn circle_pair<S: Scalar>(mut l: [[S; 3]; 2], mut r: [[S; 3]; 2]) -> Solutions<(S, S), 4> {
    for (left, right) in l.iter_mut().zip(&mut r) {
        let [x, a, b] = *left;
        let [y, c, d] = *right;
        let scale = Matrix([[a, b], [c, d]]).max_abs();
        if scale == S::ZERO || !scale.is_finite() {
            return Solutions::new(Fit::LeastSquares);
        }
        *left = [(x - y) / scale, a / scale, b / scale];
        *right = [S::ZERO, c / scale, d / scale];
    }

    // When both ellipses have full rank, eliminate the larger area so
    // the linear map in the quartic has determinant of magnitude at most one.
    let area = |[[_, a, b], [_, c, d]]: [[S; 3]; 2]| {
        let scale = Matrix([[a, b], [c, d]]).max_abs();
        let det = (a * d - b * c).abs();
        if det <= roundoff::<S>() * scale { S::ZERO } else { det }
    };
    let solve = |left, right, dl, dr| {
        if dl == S::ZERO {
            let pairs = segment(Matrix(left), Matrix(right));
            // If the segment misses an ellipse, its closest point still
            // comes from a stationary value of the quartic.
            if pairs.fit() == Fit::Exact || dr == S::ZERO {
                return pairs;
            }
        }
        eliminate(left, right)
    };
    let (dl, dr) = (area(l), area(r));
    let pairs = if dl <= dr {
        solve(l, r, dl, dr)
    } else {
        let swapped = solve(r, l, dr, dl);
        let mut pairs = Solutions::new(swapped.fit());
        swapped.iter().for_each(|(phi, theta)| pairs.push((theta, phi)));
        pairs
    };
    if pairs.fit() == Fit::LeastSquares {
        return pairs;
    }

    // Recover both constraints after projecting or eliminating an angle.
    let gap = |t, p| plane_gap(Matrix(l), Matrix(r), t, p);
    let mut exact = Solutions::new(Fit::Exact);
    let mut closest = Solutions::new(Fit::LeastSquares);
    for (t, p) in pairs {
        let (theta, phi) = polish_pair(t, p, gap);
        let (residual, _) = gap(theta, phi);
        if residual.iter().all(|x| x.abs() <= roundoff::<S>()) {
            exact.push((theta, phi));
        } else {
            closest.push((theta, phi));
        }
    }
    if exact.is_empty() { closest } else { exact }
}

/// `L (1, cos θ, sin θ) − R (1, cos φ, sin φ)` and its two angle derivatives.
fn plane_gap<S: Scalar>(
    l: Matrix<S, 2, 3>,
    r: Matrix<S, 2, 3>,
    theta: S,
    phi: S,
) -> (Vector<S, 2>, Matrix<S, 2, 2>) {
    let at = |m: Matrix<S, 2, 3>, angle: S| {
        let (sin, cos) = angle.sin_cos();
        let (u, v) = (m.column(1), m.column(2));
        (m.column(0) + u * cos + v * sin, v * cos - u * sin)
    };
    let ((x, dx), (y, dy)) = (at(l, theta), at(r, phi));
    (x - y, Matrix([dx.0, (-dy).0]).transpose())
}

/// A rank-one left block traces a segment. Project normal to it for φ,
/// then along it for θ at each distinct intersection with the right ellipse.
fn segment<S: Scalar>(l: Matrix<S, 2, 3>, r: Matrix<S, 2, 3>) -> Solutions<(S, S), 4> {
    let (u, v) = (l.column(1), l.column(2));
    let along = if u.norm_squared() > v.norm_squared() { u } else { v };
    let [x, y] = along.0;
    let normal = Vector([-y, x]);
    let (a, b) = (r.column(1), r.column(2));
    let (na, nb) = (normal.dot(&a), normal.dot(&b));
    // Parallel segments or a free angle have no isolated crossings.
    if na.abs() + nb.abs() <= roundoff::<S>() * along.norm() * (a.norm() + b.norm()) {
        return Solutions::new(Fit::LeastSquares);
    }
    let offset = r.column(0) - l.column(0);
    let angles = harmonic(na, nb, -normal.dot(&offset), S::ZERO);
    let mut exact = Solutions::new(Fit::Exact);
    let mut closest = Solutions::new(Fit::LeastSquares);
    for phi in angles {
        let (sin, cos) = phi.sin_cos();
        let height = along.dot(&(offset + a * cos + b * sin));
        let turns = harmonic(along.dot(&u), along.dot(&v), height, S::ZERO);
        let pairs =
            if angles.fit().and(turns.fit()) == Fit::Exact { &mut exact } else { &mut closest };
        for theta in turns {
            pairs.push((theta, phi));
        }
    }
    if exact.is_empty() { closest } else { exact }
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

/// The angles `θ` with `a cos θ + b sin θ = d − offset`.
///
/// Retain the offset to estimate cancellation in a constant equation.
#[inline]
fn harmonic<S: Scalar>(a: S, b: S, d: S, offset: S) -> Solutions<S, 2> {
    let c = d - offset;
    // The units of the coefficients are arbitrary. Only a constant equation
    // leaves the angle free, and scaling before squaring preserves tiny circles.
    let scale = Vector([a, b]).max_abs();
    if scale == S::ZERO {
        let exact = c.is_finite() && c.abs() <= tolerance::<S>() * offset.abs();
        let fit = if exact { Fit::Exact } else { Fit::LeastSquares };
        return Solutions::one(if c.is_nan() { c } else { S::ZERO }, fit);
    }
    let (a, b) = (a / scale, b / scale);
    let phi = b.atan2(a);
    let ratio = (c / scale) / (a.squared() + b.squared()).sqrt();
    let fit = if ratio.abs() <= S::ONE + tolerance::<S>() { Fit::Exact } else { Fit::LeastSquares };
    let ratio = if ratio.abs() > S::ONE { S::ONE.copysign(ratio) } else { ratio };
    let spread = (S::ONE - ratio.squared()).sqrt().atan2(ratio);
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

/// Reduce an arbitrary number of turns before combining angles of different magnitudes.
pub(super) fn principal<S: Scalar>(angle: S) -> S {
    // A principal angle may already be exactly on a joint stop.
    if (-S::PI..=S::PI).contains(&angle) {
        return angle;
    }
    let (sin, cos) = angle.sin_cos();
    sin.atan2(cos)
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

/// Product and decomposition of several rotations cost a few dozen ulps.
pub(super) fn roundoff<S: Scalar>() -> S {
    S::lit(64.0) * S::EPSILON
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

#[cfg(test)]
mod tests {
    use liebe_core::numeric::central_difference;

    use super::*;
    use crate::assert_close;

    #[test]
    fn a_nan_harmonic_target_cannot_generate_a_finite_angle() {
        let angles = super::harmonic(1.0, 0.0, f64::NAN, 0.0);
        assert!(!angles.is_empty() && angles.iter().all(|angle| angle.is_nan()));
    }

    #[test]
    fn sp6_plane_jacobian_matches_central_differences() {
        let l = Matrix([[0.1, -0.7, 0.3], [0.2, 0.4, -1.0]]);
        let r = Matrix([[0.0, 0.4, -0.2], [0.0, -0.1, 0.6]]);
        let q = Vector([0.7_f64, -0.3]);
        let gap = |Vector([t, p])| plane_gap(l, r, t, p);
        // h³ = ε balances truncation and rounding in the centred stencil.
        // Allow 16ε for evaluating each unit-scale projection before differencing.
        let h = f64::EPSILON.cbrt();
        let numeric = central_difference(|delta| gap(q + delta).0, h);
        assert_close!(numeric, gap(q).1, 16.0 * f64::EPSILON / h);
    }

    #[test]
    fn sp5_height_and_radius_jacobian_matches_central_differences() {
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        let left = Circle::new(x * 0.6, z, x + y * 0.2);
        let right = Circle::new(z * 0.4, x, y - z * 0.3);
        let gap = |Vector([a, b])| position_gap(y, left.at(a), right.at(b));
        let q = Vector([0.7_f64, -0.3]);
        // h³ = ε balances truncation and rounding in the centred stencil.
        // Allow 16ε for evaluating each unit-scale projection before differencing.
        let h = f64::EPSILON.cbrt();
        let numeric = central_difference(|delta| gap(q + delta).0, h);
        assert_close!(numeric, gap(q).1, 16.0 * f64::EPSILON / h);
    }
}
