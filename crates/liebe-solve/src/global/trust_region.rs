//! Riemannian trust region (Absil, Baker & Gallivan 2007) for `min tr(Zᵀ L Z)` on `St(3, p)ⁿ`.
//!
//! With `G = 2 L Z` the Euclidean gradient and `Λᵢ = sym((L Z)ᵢ Zᵢᵀ)` the constraint
//! multipliers, the Riemannian gradient is `P_Z(G)` and the Riemannian Hessian is
//! `Hess[ξ] = P_Z(2 (L − Λ) ξ)`: the same certificate matrix `S = L − Λ` that proves
//! optimality drives the second-order model. Each subproblem is solved by truncated
//! conjugate gradients (Steihaug–Toint).

use super::lifted::{Connection, Lifted};

/// When the trust region stops.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stopping {
    /// `‖grad f‖_F` at which the estimate counts as a critical point.
    pub(crate) gradient: f64,
    /// Outer iterations.
    pub(crate) iterations: usize,
    /// Truncated-CG iterations per subproblem.
    pub(crate) inner_iterations: usize,
}

/// A critical point and how it was reached.
#[derive(Clone, Debug)]
pub(crate) struct Minimum {
    pub(crate) z: Lifted,
    pub(crate) cost: f64,
    pub(crate) gradient_norm: f64,
    pub(crate) iterations: usize,
}

/// The objective `f(Z) = tr(Zᵀ L Z)` and its derivatives at one point.
struct Point {
    z: Lifted,
    cost: f64,
    gradient: Lifted,
    multipliers: Vec<liebe_core::Mat3<f64>>,
}

impl Point {
    fn new(laplacian: &Connection, z: Lifted) -> Self {
        let lz = laplacian.apply(&z);
        let cost = z.dot(&lz);
        let multipliers = lz.symmetric_products(&z);
        let mut gradient = lz.scaled(2.0);
        gradient.project_onto_tangent(&z);
        Self { z, cost, gradient, multipliers }
    }

    /// `Hess f[ξ] = P_Z(2 (L − Λ) ξ)`.
    fn hessian(&self, laplacian: &Connection, xi: &Lifted) -> Lifted {
        let mut h = laplacian.certificate_apply(&self.multipliers, xi).scaled(2.0);
        h.project_onto_tangent(&self.z);
        h
    }
}

/// Minimizes `tr(Zᵀ L Z)` over `St(3, p)ⁿ` from `z`.
pub(crate) fn minimize(laplacian: &Connection, z: Lifted, stop: &Stopping) -> Minimum {
    let mut point = Point::new(laplacian, z);
    let mut radius = (point.z.blocks() as f64).sqrt();
    let max_radius = 8.0 * radius;
    let mut iterations = 0;
    let mut stalled = 0;
    while iterations < stop.iterations && point.gradient.norm() > stop.gradient && stalled < 10 {
        iterations += 1;
        let (step, hessian_step) = truncated_cg(laplacian, &point, radius, stop.inner_iterations);
        let candidate = Point::new(laplacian, point.z.retract(&step));
        let predicted = -(point.gradient.dot(&step) + 0.5 * step.dot(&hessian_step));
        let actual = point.cost - candidate.cost;
        // Near convergence the decrease sinks below the rounding of f itself; the ratio is
        // noise then, and the gradient — which still has digits — decides instead.
        let negligible = predicted <= 1e3 * f64::EPSILON * point.cost.abs().max(1.0);
        let (rho, accept) = if negligible {
            let better = candidate.gradient.norm() < point.gradient.norm();
            (if better { 1.0 } else { 0.0 }, better)
        } else {
            let rho = actual / predicted;
            (rho, rho > 0.1)
        };
        if rho < 0.25 {
            radius *= 0.25;
        } else if rho > 0.75 && step.norm() >= 0.99 * radius {
            radius = (2.0 * radius).min(max_radius);
        }
        // Ten rejected steps in a row at rounding level: the gradient has hit its floor.
        stalled = if accept || !negligible { 0 } else { stalled + 1 };
        if accept {
            point = candidate;
        }
        if radius < f64::EPSILON * max_radius {
            break;
        }
    }
    let gradient_norm = point.gradient.norm();
    Minimum { z: point.z, cost: point.cost, gradient_norm, iterations }
}

/// Approximately minimizes the model `f + ⟨g, η⟩ + ½⟨η, Hess η⟩` over `‖η‖ ≤ radius`,
/// returning `η` and `Hess η`.
fn truncated_cg(
    laplacian: &Connection,
    point: &Point,
    radius: f64,
    iterations: usize,
) -> (Lifted, Lifted) {
    let (n, p) = (point.z.blocks(), point.z.p);
    let mut eta = Lifted::zeros(n, p);
    let mut h_eta = Lifted::zeros(n, p);
    let mut r = point.gradient.clone();
    let mut d = r.scaled(-1.0);
    let mut rr = r.dot(&r);
    let r0 = rr.sqrt();
    for _ in 0..iterations {
        let hd = point.hessian(laplacian, &d);
        let curvature = d.dot(&hd);
        let alpha = rr / curvature;
        let mut next = eta.clone();
        next.add_scaled(alpha, &d);
        if curvature <= 0.0 || next.norm() >= radius {
            // Follow d to the boundary: ‖η + τ d‖ = radius.
            let (ed, dd, ee) = (eta.dot(&d), d.dot(&d), eta.dot(&eta));
            let tau = ((ed * ed + dd * (radius * radius - ee)).sqrt() - ed) / dd;
            eta.add_scaled(tau, &d);
            h_eta.add_scaled(tau, &hd);
            return (eta, h_eta);
        }
        eta = next;
        h_eta.add_scaled(alpha, &hd);
        r.add_scaled(alpha, &hd);
        let rr_next = r.dot(&r);
        // Superlinear stopping rule ‖r‖ ≤ ‖r₀‖ min(‖r₀‖, 0.1).
        if rr_next.sqrt() <= r0 * r0.min(0.1) {
            break;
        }
        let beta = rr_next / rr;
        d = d.scaled(beta);
        d.add_scaled(-1.0, &r);
        rr = rr_next;
    }
    (eta, h_eta)
}
