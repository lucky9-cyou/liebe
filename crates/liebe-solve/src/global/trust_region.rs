//! Riemannian trust region (Absil, Baker & Gallivan 2007) for `min tr(Zᵀ L Z)` on `St(3, p)ⁿ`.
//!
//! With `G = 2 L Z` the Euclidean gradient and `Λᵢ = sym((L Z)ᵢ Zᵢᵀ)` the constraint
//! multipliers, the Riemannian gradient is `P_Z(G)` and the Riemannian Hessian is
//! `Hess[ξ] = P_Z(2 (L − Λ) ξ)`: the same certificate matrix `S = L − Λ` that proves
//! optimality drives the second-order model. Each subproblem is solved by truncated
//! conjugate gradients (Steihaug–Toint).

use liebe::Mat3;

use super::graph::block_transpose;
use super::lifted::{Lifted, Quadratic};
use super::preconditioner::Preconditioner;

/// When the trust region stops.
#[derive(Debug)]
pub(crate) struct Stopping {
    /// Unit of cost `κ_max` for both stopping tests and the model reduction.
    pub(super) weight_scale: f64,
    /// `‖grad f‖_F / κ_max` at which the estimate counts as a critical point.
    pub(crate) gradient: f64,
    /// Outer iterations.
    pub(crate) iterations: usize,
    /// Truncated-CG iterations per subproblem.
    pub(crate) inner_iterations: usize,
    /// Shared by all ranks of the staircase.
    pub(super) preconditioner: Option<Preconditioner>,
}

/// A critical point and how it was reached.
#[derive(Clone, Debug)]
pub(crate) struct Minimum {
    pub(crate) z: Lifted,
    pub(crate) cost: f64,
    pub(crate) gradient_norm: f64,
    pub(crate) iterations: usize,
    pub(crate) inner_iterations: usize,
}

/// The model for `f(Z) / κ_max`, retaining multipliers in the units of `L`.
struct Point {
    z: Lifted,
    cost: f64,
    gradient: Lifted,
    multipliers: Vec<Mat3<f64>>,
    weight_scale: f64,
}

impl Point {
    fn new(laplacian: &impl Quadratic, z: Lifted, weight_scale: f64) -> Self {
        let lz = laplacian.apply(&z);
        let cost = z.dot(&lz) / weight_scale;
        let multipliers = lz.symmetric_products(&z);
        let gradient = Self::derivative(lz, &z, weight_scale);
        Self { z, cost, gradient, multipliers, weight_scale }
    }

    /// `Hess f[ξ] / κ_max = P_Z(2 (L − Λ) ξ / κ_max)`.
    fn hessian(&self, laplacian: &impl Quadratic, xi: &Lifted) -> Lifted {
        let sx = laplacian.certificate_apply(&self.multipliers, xi);
        Self::derivative(sx, &self.z, self.weight_scale)
    }

    /// `P_Z(2 X / κ_max)`. Divide before taking norms or inner products so
    /// that rescaling every edge does not square or cube the unit of weight.
    fn derivative(mut x: Lifted, z: &Lifted, weight_scale: f64) -> Lifted {
        for a in &mut x.data {
            *a = 2.0 * (*a / weight_scale);
        }
        x.project_onto_tangent(z);
        x
    }
}

/// Minimizes `tr(Zᵀ L Z)` over `St(3, p)ⁿ` from `z`.
pub(crate) fn minimize(laplacian: &impl Quadratic, z: Lifted, stop: &Stopping) -> Minimum {
    let mut point = Point::new(laplacian, z, stop.weight_scale);
    let mut radius = (point.z.blocks() as f64).sqrt();
    let max_radius = 8.0 * radius;
    let mut iterations = 0;
    let mut inner_iterations = 0;
    let mut stalled = 0;
    while iterations < stop.iterations && stalled < 10 {
        // An infinite norm passes a lower-bound test and poisons every CG step.
        let gradient = point.gradient.norm();
        if !point.cost.is_finite() || !gradient.is_finite() || gradient <= stop.gradient {
            break;
        }
        iterations += 1;
        let (step, hessian_step, count) = truncated_cg(laplacian, &point, radius, stop);
        inner_iterations += count;
        let candidate = Point::new(laplacian, point.z.retract(&step), stop.weight_scale);
        let predicted = -(point.gradient.dot(&step) + 0.5 * step.dot(&hessian_step));
        let actual = point.cost - candidate.cost;
        // Near convergence the decrease sinks below the rounding of f itself; the ratio is
        // noise then, and the gradient — which still has digits — decides instead.
        let cost_scale = if point.cost.abs() < 1.0 { 1.0 } else { point.cost.abs() };
        let negligible = predicted <= 1e3 * f64::EPSILON * cost_scale;
        let (rho, accept) = if negligible {
            let better = candidate.gradient.norm() < gradient;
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
    let gradient_norm = stop.weight_scale * point.gradient.norm();
    let cost = stop.weight_scale * point.cost;
    Minimum { z: point.z, cost, gradient_norm, iterations, inner_iterations }
}

/// At rank three the gradient has the form `gᵢ = Zᵢ Ωᵢ`, with `Σᵢ Ωᵢ = 0`
/// by invariance under a common rotation. Remove roundoff in these constraints
/// before an inverse Laplacian can turn it into a large gauge step.
fn horizontal_gradient(z: &Lifted, g: &mut Lifted) {
    let mut sum = Mat3::zeros();
    for i in 0..z.blocks() {
        let a = block_transpose(z.block(i)) * block_transpose(g.block(i)).transpose();
        let omega = (a - a.transpose()) * 0.5;
        sum += omega;
        g.block_mut(i).copy_from_slice(omega.as_flattened());
    }
    let mean = sum * (1.0 / z.blocks() as f64);
    for i in 0..z.blocks() {
        let omega = block_transpose(g.block(i)).transpose() - mean;
        let tangent = block_transpose(z.block(i)).transpose() * omega;
        g.block_mut(i).copy_from_slice(tangent.as_flattened());
    }
}

/// Approximately minimizes the model `f + ⟨g, η⟩ + ½⟨η, Hess η⟩` over `‖η‖ ≤ radius`,
/// returning `η`, `Hess η` and the number of Hessian products.
fn truncated_cg(
    laplacian: &impl Quadratic,
    point: &Point,
    radius: f64,
    stop: &Stopping,
) -> (Lifted, Lifted, usize) {
    let (n, p) = (point.z.blocks(), point.z.p);
    let mut eta = Lifted::zeros(n, p);
    let mut h_eta = Lifted::zeros(n, p);
    let mut r = point.gradient.clone();
    if stop.preconditioner.is_some() && p == 3 {
        horizontal_gradient(&point.z, &mut r);
    }
    let r0 = r.norm();
    let mut work = vec![0.0; n];
    let mut precondition = |r: &Lifted, z: &mut Lifted| match &stop.preconditioner {
        Some(m) => m.apply(&point.z, r, z, &mut work),
        None => z.data.copy_from_slice(&r.data),
    };
    let mut z = Lifted::zeros(n, p);
    precondition(&r, &mut z);
    let mut d = z.scaled(-1.0);
    let mut rz = r.dot(&z);
    let mut iterations = 0;
    while iterations < stop.inner_iterations && rz.is_finite() && rz != 0.0 {
        iterations += 1;
        let hd = point.hessian(laplacian, &d);
        let curvature = d.dot(&hd);
        if !curvature.is_finite() {
            break;
        }
        let alpha = rz / curvature;
        let next_norm = || {
            eta.data.iter().zip(&d.data).map(|(e, di)| (e + alpha * di).powi(2)).sum::<f64>().sqrt()
        };
        if curvature <= 0.0 || next_norm() >= radius {
            // Follow d to the boundary: ‖η + τ d‖ = radius.
            let (ed, dd, ee) = (eta.dot(&d), d.dot(&d), eta.dot(&eta));
            let tau = ((ed * ed + dd * (radius * radius - ee)).sqrt() - ed) / dd;
            eta.add_scaled(tau, &d);
            h_eta.add_scaled(tau, &hd);
            break;
        }
        eta.add_scaled(alpha, &d);
        h_eta.add_scaled(alpha, &hd);
        r.add_scaled(alpha, &hd);
        // Keep the forcing term in the original Frobenius norm.
        if r.norm() <= r0 * r0.min(0.1) {
            break;
        }
        precondition(&r, &mut z);
        let rz_next = r.dot(&z);
        let beta = rz_next / rz;
        for (di, zi) in d.data.iter_mut().zip(&z.data) {
            *di = beta * *di - zi;
        }
        rz = rz_next;
    }
    (eta, h_eta, iterations)
}

#[cfg(test)]
mod tests {
    use liebe::numeric::central_difference;
    use liebe::{LieGroup, So3, Vec3, Vector};

    use super::*;
    use crate::global::{RotationGraph, ShonanOptions};

    #[test]
    fn rank_three_gradient_projection_removes_common_rotation_and_normal_components() {
        let z = Lifted::from_rotations(&[So3::IDENTITY, So3::exp(Vec3::new(0.5, 0.2, -0.4))]);
        let gauge = Vec3::new(0.5, 0.25, 1.0).skew();
        let omega = Vec3::new(0.25, -0.5, 0.5).skew();
        let mut g = Lifted::zeros(2, 3);
        let mut expected = Lifted::zeros(2, 3);
        for (i, relative) in [omega, -omega].into_iter().enumerate() {
            let zi = block_transpose(z.block(i)).transpose();
            let contaminated = zi * (Mat3::identity() + gauge + relative);
            g.block_mut(i).copy_from_slice(contaminated.as_flattened());
            expected.block_mut(i).copy_from_slice((zi * relative).as_flattened());
        }
        horizontal_gradient(&z, &mut g);
        g.add_scaled(-1.0, &expected);
        // Three short matrix products on unit-scale blocks.
        assert!(g.norm() <= 32.0 * f64::EPSILON);
    }

    #[test]
    fn lifted_hessian_matches_the_projected_change_in_gradient() {
        let mut graph = RotationGraph::new(2);
        graph.add(0, 1, So3::exp(Vec3::new(0.4, -0.3, 0.2)), 5.0);
        let laplacian = graph.laplacian();
        let z = Lifted::from_rotations(&[So3::IDENTITY; 2]).widened();
        let point = Point::new(&laplacian, z, graph.weight_scale());
        // The first three columns are skew. The fourth is a free tangent
        // component in the extra dimension of the rank-four relaxation.
        let mut xi = Lifted::zeros(2, 4);
        for (node, omega, extra) in [
            (0, Vec3::new(0.0, 0.0, -0.5), Vec3::new(1.0, 0.0, -0.5)),
            (1, Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 0.5, 0.0)),
        ] {
            let spin = omega.skew();
            for (i, row) in xi.block_mut(node).as_chunks_mut::<4>().0.iter_mut().enumerate() {
                row[..3].copy_from_slice(&spin[i]);
                row[3] = extra[i];
            }
        }
        let hessian = point.hessian(&laplacian, &xi);
        let h = f64::EPSILON.cbrt();
        let gradient = |Vector([t])| {
            let trial = point.z.retract(&xi.scaled(t));
            let mut g = Point::new(&laplacian, trial, graph.weight_scale()).gradient;
            g.project_onto_tangent(&point.z);
            Vector::<_, 24>::from_fn(|i| g.data[i])
        };
        let numeric = central_difference(gradient, h).column(0);
        let actual = Vector::from_fn(|i| hessian.data[i]);
        // Central differences balance O(h²) truncation with O(ε/h)
        // roundoff from the polar retraction and two projections.
        assert!((actual - numeric).max_abs() <= 64.0 * h * h);
    }

    #[test]
    fn preconditioned_negative_curvature_reaches_the_frobenius_boundary() {
        // f(θ) = 4(1 − cos θ) has f″(θ) < 0 here. A unit relative turn
        // split equally across the two blocks has unit Frobenius norm.
        let theta = 3.0;
        let rotation = So3::exp(Vec3::unit(2) * theta);
        let mut graph = RotationGraph::new(2);
        graph.add(0, 1, So3::IDENTITY, 1.0);
        let laplacian = graph.laplacian();
        let z = Lifted::from_rotations(&[So3::IDENTITY, rotation]);
        let point = Point::new(&laplacian, z, graph.weight_scale());
        let stop = ShonanOptions::default().stopping(&graph);
        let radius = 0.5;
        let (step, hessian_step, count) = truncated_cg(&laplacian, &point, radius, &stop);
        assert_eq!(count, 1);
        assert!(point.gradient.dot(&step) < 0.0);
        assert!((step.norm() - radius).abs() <= 8.0 * f64::EPSILON);
        let expected = 4.0 * theta.cos() * radius * radius;
        // Projection, normalizing the step and forming the two-block Hessian product.
        assert!((step.dot(&hessian_step) - expected).abs() <= 64.0 * f64::EPSILON);
    }
}
