// SPDX-License-Identifier: Apache-2.0
// Copyright 2022 University of Oxford Control Group
// Modified by liebe contributors to solve the affine joint box with a feasible start.
// Adapted from Clarabel.rs 0.11.1, src/solver/core/solver.rs,
// src/solver/core/cones/{socone,nonnegativecone,symmetric_common}.rs and
// src/solver/implementations/default/{variables,kktsystem,settings}.rs.

//! Primal-dual predictor-corrector for one Lorentz cone and paired bounds.
//! Both interiors are known, so no homogeneous embedding or feasibility
//! search is needed. The epigraph column fixes the first dual entry at one.

use liebe::Vector;

use super::{Direction, GlobalIkError, inner};

/// `(t, v) ∈ ℝ × ℝ³ˣ⁴` with the Frobenius product on the tail.
#[must_use]
#[derive(Clone, Copy)]
struct Soc {
    t: f64,
    v: Direction,
}

impl Soc {
    /// `det(x) = t² − ‖v‖²`, factored near the cone boundary.
    fn det(self) -> f64 {
        let length = inner(&self.v, &self.v).sqrt();
        (self.t - length) * (self.t + length)
    }

    /// `x ∘ y = (⟨x,y⟩, x₀y₁ + y₀x₁)` in the Lorentz Jordan algebra.
    fn jordan(self, y: Self) -> Self {
        Self { t: self.t * y.t + inner(&self.v, &y.v), v: y.v * self.t + self.v * y.t }
    }

    /// First positive root of `det(x + αd) = 0`, capped by the scalar face.
    fn step_length(self, d: Self, mut alpha: f64) -> Result<f64, GlobalIkError> {
        let a = d.det();
        let b = 2.0 * (self.t * d.t - inner(&self.v, &d.v));
        let c = self.det();
        let disc = b * b - 4.0 * a * c;
        if !disc.is_finite() {
            return Err(GlobalIkError::NonFinite);
        }
        if d.t < 0.0 {
            alpha = alpha.min(-self.t / d.t);
        }
        if disc < 0.0 || (a >= 0.0 && b >= 0.0) {
            return Ok(alpha);
        }
        // Choose the form without cancellation. The first also covers
        // a negative boundary ray (a = 0, b < 0).
        let root =
            if b < 0.0 { 2.0 * c / (disc.sqrt() - b) } else { -(b + disc.sqrt()) / (2.0 * a) };
        Ok(if alpha < root { alpha } else { root })
    }
}

/// Nesterov–Todd scaling `λ = Wz = W⁻¹s`, `W² = η²(2wwᵀ − diag(1, −I))`.
#[must_use]
struct Scaling {
    w: Soc,
    eta: f64,
    lambda: Soc,
}

impl Scaling {
    /// Normalize `s / √det(s) + (z₀, −z₁) / √det(z)` to unit determinant.
    fn new(s: Soc, z: Soc) -> Self {
        let p = s.det().sqrt();
        let q = z.det().sqrt();
        let (u, v) = (s.t / p, z.t / q);
        let w = Soc { t: u + v, v: s.v * p.recip() - z.v * q.recip() };
        let scale = w.det().sqrt();
        let tail = w.v * scale.recip();
        let w = Soc { t: (1.0 + inner(&tail, &tail)).sqrt(), v: tail };

        // Clarabel's symmetric formula avoids cancellation in Wz near the boundary.
        let gamma = 0.5 * scale;
        let norm = (p * q).sqrt();
        let lambda = Soc {
            t: gamma * norm,
            v: (s.v * ((gamma + v) / p) + z.v * ((gamma + u) / q)) * (norm / (u + v + 2.0 * gamma)),
        };
        Self { w, eta: (p / q).sqrt(), lambda }
    }

    /// `Wx`. Reversing the tail of w and reciprocating η gives `W⁻¹x`.
    fn product(w: Soc, eta: f64, x: Soc) -> Soc {
        let dot = inner(&w.v, &x.v);
        let c = x.t + dot / (1.0 + w.t);
        Soc { t: eta * (w.t * x.t + dot), v: (x.v + w.v * c) * eta }
    }

    /// `s + W(λ ∖ (m W⁻¹Δs ∘ WΔz − σμe))` for the combined step.
    fn offset(&self, s: Soc, z: Soc, ds: Soc, dz: Soc, m: f64, target: f64) -> Soc {
        let Self { w, eta, lambda } = *self;
        let u = Self::product(Soc { t: w.t, v: -w.v }, eta.recip(), ds);
        let v = Self::product(w, eta * m, dz);
        let mut shift = u.jordan(v);
        shift.t -= target;

        // Solve the Jordan system directly in terms of z, as in socone.rs.
        let c = (lambda.t * shift.t - inner(&lambda.v, &shift.v)) / z.det();
        let dot = inner(&w.v, &shift.v);
        let tail = shift.v + w.v * (dot / (1.0 + w.t));
        Soc {
            t: s.t + (c * z.t + eta * dot) / lambda.t,
            v: s.v + (tail * eta - z.v * c) * lambda.t.recip(),
        }
    }

    /// `G⁻¹ᐟ² v` for the tail block `G = η²(I + 2w₁w₁ᵀ)` of W².
    fn whiten(&self, v: Direction) -> Direction {
        let w = self.w.v;
        let root = (1.0 + 2.0 * inner(&w, &w)).sqrt();
        (v - w * (2.0 * inner(&w, &v) / (root * (root + 1.0)))) * self.eta.recip()
    }

    /// `Δz₀ = 0`, `Δz₁ = G⁻¹ᐟ² residual` with `residual = −G⁻¹ᐟ²(BΔx + q₁)`.
    fn recover(&self, q: Soc, dr: Direction, residual: Direction) -> (Soc, Soc) {
        // Forming w₁ᵀΔz after projecting onto the tail loses the small
        // component parallel to w₁. Compute the projection only once.
        let w = self.w;
        let rhs = dr + q.v;
        let beta = 2.0 * inner(&w.v, &rhs) / (1.0 + 2.0 * inner(&w.v, &w.v));
        let dt = w.t * beta - q.t;
        let dv = self.whiten(residual);
        (Soc { t: dt, v: dr }, Soc { t: 0.0, v: dv })
    }
}

/// QR factors of `[diag(d); G⁻¹ᐟ²B]` shared by predictor and corrector.
#[must_use]
struct Qr<'a, const N: usize> {
    d: Vector<f64, N>,
    columns: [Direction; N],
    r: &'a [Vector<f64, N>],
}

impl<'a, const N: usize> Qr<'a, N> {
    /// Each Householder reflection touches one diagonal entry and the
    /// twelve rows of the Lorentz tail. Forming the Gram matrix instead
    /// would lose the short axis of a nearly flat box.
    fn factor(
        d: Vector<f64, N>,
        mut columns: [Direction; N],
        r: &'a mut [Vector<f64, N>],
    ) -> Result<Self, GlobalIkError> {
        for i in 0..N {
            let norm = (d[i] * d[i] + inner(&columns[i], &columns[i])).sqrt();
            if !norm.is_finite() {
                return Err(GlobalIkError::NonFinite);
            }
            if d[i] == 0.0 || norm == 0.0 {
                return Err(GlobalIkError::ConicSolver);
            }
            r[i][i] = norm;
            let v = columns[i] * (norm + d[i]).recip();
            columns[i] = v;
            let tau = 1.0 + d[i] / norm;
            for j in i + 1..N {
                r[i][j] = tau * inner(&v, &columns[j]);
                columns[j] -= v * r[i][j];
            }
        }
        Ok(Self { d, columns, r })
    }

    /// Apply Qᵀ to `[g / d; −G⁻¹ᐟ²q₁]` and return Δx and the residual tail.
    fn solve(&self, g: Vector<f64, N>, mut tail: Direction) -> (Vector<f64, N>, Direction) {
        let Self { d, columns, r } = self;
        let mut dx = Vector::zeros();
        for i in 0..N {
            let dot = inner(&columns[i], &tail);
            dx[i] = (g[i] + (r[i][i] + d[i]) * dot) / r[i][i];
            tail -= columns[i] * (dx[i] + g[i] / d[i]);
        }
        for i in (0..N).rev() {
            for j in i + 1..N {
                dx[i] -= r[i][j] * dx[j];
            }
            dx[i] /= r[i][i];
        }
        // Undo Qᵀ on the least-squares residual [0; tail]. Near
        // the apex, explicitly subtracting BΔx from −q₁ loses Δz.
        for i in (0..N).rev() {
            let tau = 1.0 + d[i] / r[i][i];
            tail -= columns[i] * (tau * inner(&columns[i], &tail));
        }
        (dx, tail)
    }
}

/// Primal x, Lorentz slack s and dual z, and multipliers of `1 ± x`.
#[must_use]
struct Variables<const N: usize> {
    x: Vector<f64, N>,
    s: Soc,
    z: Soc,
    plus: Vector<f64, N>,
    minus: Vector<f64, N>,
}

impl<const N: usize> Variables<N> {
    /// Largest common primal-dual step in `[0,1]`.
    fn step_length(&self, d: &Self) -> Result<f64, GlobalIkError> {
        let alpha = self.s.step_length(d.s, 1.0)?;
        let mut alpha = self.z.step_length(d.z, alpha)?;
        for i in 0..N {
            for (s, ds) in [
                (1.0 + self.x[i], d.x[i]),
                (1.0 - self.x[i], -d.x[i]),
                (self.plus[i], d.plus[i]),
                (self.minus[i], d.minus[i]),
            ] {
                if !s.is_finite() || !ds.is_finite() {
                    return Err(GlobalIkError::NonFinite);
                }
                if ds < 0.0 {
                    alpha = alpha.min(-s / ds);
                }
            }
        }
        Ok(alpha)
    }

    /// `sᵀz` summed over all three cones.
    fn gap(&self) -> f64 {
        let mut gap = self.s.t + inner(&self.s.v, &self.z.v);
        for i in 0..N {
            gap += (1.0 + self.x[i]) * self.plus[i] + (1.0 - self.x[i]) * self.minus[i];
        }
        gap
    }

    /// Two solves of `Δs + W²Δz = −q`, first affine then centred.
    fn predict_correct(
        &self,
        b: &[Direction; N],
        r: &mut [Vector<f64, N>],
        gap: f64,
        first: bool,
    ) -> Result<Self, GlobalIkError> {
        let Self { x, s, z, plus, minus } = *self;
        let scaling = Scaling::new(s, z);
        let h_plus = plus.zip_map(x, |z, x| z / (1.0 + x));
        let h_minus = minus.zip_map(x, |z, x| z / (1.0 - x));
        // Eliminating Δz₀ = 0 and the two bound multipliers leaves a
        // least-squares problem with normal matrix BᵀG⁻¹B + diag(h₊ + h₋).
        let d = (h_plus + h_minus).map(f64::sqrt);
        let qr = Qr::factor(d, b.map(|v| scaling.whiten(v)), r)?;
        let stationarity = Vector::from_fn(|i| inner(&b[i], &z.v)) + plus - minus;

        let direction = |q: Soc, q_plus: Vector<f64, N>, q_minus: Vector<f64, N>, sigma: f64| {
            let g = stationarity * (1.0 - sigma) - q_plus + q_minus;
            let (dx, tail) = qr.solve(g, -scaling.whiten(q.v));
            let dr = (0..N).fold(Direction::zeros(), |r, i| r + b[i] * dx[i]);
            let (ds, dz) = scaling.recover(q, dr, tail);
            Variables {
                x: dx,
                s: ds,
                z: dz,
                plus: Vector::from_fn(|i| -q_plus[i] - h_plus[i] * dx[i]),
                minus: Vector::from_fn(|i| -q_minus[i] + h_minus[i] * dx[i]),
            }
        };

        let affine = direction(s, plus, minus, 0.0);
        let alpha = self.step_length(&affine)?;
        let sigma = (1.0 - alpha).powi(3);
        let target = sigma * gap / (1 + 2 * N) as f64;
        // Clarabel damps the first Mehrotra correction by the affine step.
        let m = if first { alpha } else { 1.0 };
        let q = scaling.offset(s, z, affine.s, affine.z, m, target);
        let q_plus = Vector::from_fn(|i| {
            plus[i] + (m * affine.x[i] * affine.plus[i] - target) / (1.0 + x[i])
        });
        let q_minus = Vector::from_fn(|i| {
            minus[i] - (m * affine.x[i] * affine.minus[i] + target) / (1.0 - x[i])
        });
        Ok(direction(q, q_plus, q_minus, sigma))
    }
}

/// `min t` over `s = (t, a + Bx) ∈ Q₁₃` and `1 ± x ≥ 0`.
pub(super) fn solve<const N: usize>(
    a: Direction,
    b: &[Direction; N],
) -> Result<(Vector<f64, N>, Direction), GlobalIkError> {
    let ones = Vector([1.0; N]);
    let mut point = Variables {
        x: Vector::zeros(),
        s: Soc { t: 1.0 + inner(&a, &a).sqrt(), v: a },
        z: Soc { t: 1.0, v: Direction::zeros() },
        plus: ones,
        minus: ones,
    };
    let mut r = vec![Vector::zeros(); N];
    for iteration in 0..200 {
        let gap = point.gap();
        if !gap.is_finite() {
            return Err(GlobalIkError::NonFinite);
        }
        // The independent certificate can still use a finite iterate when
        // the cone margin rounds to zero before the scaled gap closes.
        if gap <= 1e-10
            || point.s.det() <= 0.0
            || point.z.det() <= 0.0
            || (0..N)
                .any(|i| point.x[i].abs() >= 1.0 || point.plus[i] <= 0.0 || point.minus[i] <= 0.0)
        {
            break;
        }

        let step = point.predict_correct(b, &mut r, gap, iteration == 0)?;
        let alpha = 0.99 * point.step_length(&step)?;
        point.x += step.x * alpha;
        point.s.t += step.s.t * alpha;
        point.s.v += step.s.v * alpha;
        point.z.v += step.z.v * alpha;
        point.plus += step.plus * alpha;
        point.minus += step.minus * alpha;
    }
    if !point.x.is_finite() || !point.z.v.max_abs().is_finite() {
        return Err(GlobalIkError::NonFinite);
    }
    Ok((point.x, -point.z.v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(i: usize) -> Direction {
        Direction::from_fn(|j, k| f64::from(4 * j + k == i))
    }

    /// Both objectives squeeze the analytic optimum before the independent
    /// coordinate sweep and interval evaluator get a chance to improve them.
    fn bracket<const N: usize>(a: Direction, b: [Direction; N], optimum: f64) -> Vector<f64, N> {
        let (x, y) = solve(a, &b).unwrap();
        assert!(x.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert!(inner(&y, &y) <= 1.0);
        let r = (0..N).fold(a, |r, i| r + b[i] * x[i]);
        let primal = inner(&r, &r).sqrt();
        let dual = inner(&a, &y) - b.iter().map(|c| inner(c, &y).abs()).sum::<f64>();
        // The normalized objective is O(1). Allow rounding in the dot products.
        assert!(dual <= optimum + 64.0 * f64::EPSILON && optimum <= primal + 64.0 * f64::EPSILON);
        assert!(primal - dual <= 1e-9, "{primal} − {dual}");
        x
    }

    #[test]
    fn coupled_projection_and_dual_separate_both_active_faces() {
        let (u, v, w) = (axis(0), axis(6), axis(11));
        // At x = (1, −1, 1/4), r = (−3/4, 1/2, 0) is orthogonal to
        // the free column and points out through the two opposite stops.
        let b = [u * 0.25 + w * 0.5, v * 0.5 + w * 0.25, w];
        let x = bracket(-u + v - w * 0.5, b, 13_f64.sqrt() / 4.0);
        assert!((x - Vector([1.0, -1.0, 0.25])).norm() <= 1e-5);
    }

    #[test]
    fn rank_deficient_box_reaches_the_cone_apex() {
        let (u, v) = (axis(2), axis(9));
        let x = bracket(u * 0.25 - v * 0.75, [u + v, v, v, Direction::zeros()], 0.0);
        assert!((x[0] + 0.25).abs() <= 1e-9);
        assert!((x[1] + x[2] - 1.0).abs() <= 1e-9);
    }

    #[test]
    fn nearly_parallel_columns_preserve_the_dual_support() {
        let (u, v) = (axis(3), axis(7));
        let a = u * 0.5 - v * 8e-9;
        let b = [u * 0.81 - v * 4.8e-9, u - v * 5.4e-9];
        // The closest point has x₀ = −1. Its distance is the area of
        // the parallelogram spanned by (a − b₀, b₁) divided by ‖b₁‖.
        let optimum = (3.2 + 0.31 * 5.4) * 1e-9 / 1.0_f64.hypot(5.4e-9);
        let x = bracket(a, b, optimum);
        // Moving 0.1 off this stop adds about 4.3e−11 to the distance.
        assert!(x[0] < -0.9);
    }

    #[test]
    fn scaling_and_elimination_satisfy_the_full_lorentz_system() {
        let (u, v, r) = (axis(2), axis(5), axis(10));
        let s = Soc { t: 3.0, v: u + v * 0.5 };
        let z = Soc { t: 1.0, v: r * 0.25 - u * 0.5 };
        let scaling = Scaling::new(s, z);
        let w = |x| Scaling::product(scaling.w, scaling.eta, x);
        // The exact identities are Wz = λ and Wλ = s. Allow a few ulps
        // per product through normalization and the two matrix products.
        let check = |x: Soc, y: Soc| {
            assert!((x.t - y.t).abs() <= 64.0 * f64::EPSILON);
            assert!((x.v - y.v).max_abs() <= 64.0 * f64::EPSILON);
        };
        check(w(z), scaling.lambda);
        check(w(scaling.lambda), s);

        let q = Soc { t: -0.5, v: v - u };
        let (ds, dz) = scaling.recover(q, r + v, -scaling.whiten(q.v + r + v));
        check(w(w(dz)), Soc { t: -ds.t - q.t, v: -ds.v - q.v });
    }

    #[test]
    fn lorentz_step_handles_a_negative_boundary_ray() {
        let u = axis(4);
        let x = Soc { t: 2.0, v: u };
        let d = Soc { t: -1.0, v: u };
        assert_eq!(x.step_length(d, 1.0).unwrap(), 0.5);
    }
}
