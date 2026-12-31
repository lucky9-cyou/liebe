//! Split a winding-two Cauchy mean into real solutions near a simple fold.

use liebe::kinematics::Chain;
use liebe::kinematics::analytic::{Fit, Solutions};
use liebe::{LieAlgebra, LieGroup, Matrix, Scalar, Se3, Vector};

use crate::global::symmetric_eigen;
use crate::homotopy::{Complex, solve_linear};

/// The Cauchy mean is a midpoint. Along the weakest joint direction `v` the linear term
/// vanishes at a fold. With `u` the weakest output direction, solve `Jd + uh = r`, `d ⟂ v`.
/// The leading normal displacement `h ≈ ½ t² uᵀ J̇(v) v` gives two real Newton starts
/// `q + d ± t v` on the reachable side and none on the opposite side.
pub(super) fn resolve<S: Scalar>(
    chain: &Chain<S, 6>,
    target: &Se3<S>,
    q: Vector<S, 6>,
) -> Solutions<Vector<S, 6>, 2> {
    let mut roots = Solutions::new(Fit::Exact);
    let j = chain.body_jacobian(&q);
    let Some(v) = weakest_direction(j) else { return roots };
    let Some(u) = weakest_direction(j.transpose()) else { return roots };
    let mut bordered = Matrix::<S, 7, 7>::zeros();
    bordered.set_block(0, 0, &j);
    for i in 0..6 {
        bordered[i][6] = u[i];
        bordered[6][i] = v[i];
    }
    let mut rhs = Vector::zeros();
    rhs.set_segment(0, &(chain.forward(&q).inverse() * *target).log());
    let Some(step) = solve(bordered, rhs) else { return roots };
    let center = q + step.segment::<6>(0);
    // If both branches already agree to the rounding error of six motions, there is
    // insufficient precision to distinguish a double root from two nearby roots.
    let tolerance = pose_tolerance(target);
    if (chain.forward(&center).inverse() * *target).log().norm() <= tolerance {
        roots.push(wrap(center));
        return roots;
    }
    let half_gap_squared = S::TWO * step[6] / u.dot(&drift(j, v));
    if half_gap_squared.is_finite() && half_gap_squared > S::ZERO {
        let offset = v * half_gap_squared.sqrt();
        for seed in [center + offset, center - offset] {
            if let Some(root) = polish(chain, target, seed) {
                roots.push(root);
            }
        }
    }
    roots
}

/// Unit eigenvector of `JᵀJ` for the smallest eigenvalue.
fn weakest_direction<S: Scalar>(j: Matrix<S, 6, 6>) -> Option<Vector<S, 6>> {
    let scale = j.max_abs();
    if !scale.is_finite() || scale == S::ZERO {
        return None;
    }
    let scaled = Matrix::<f64, 6, 6>::from_fn(|i, k| (j[i][k] / scale).to_f64());
    let gram = scaled.transpose() * scaled;
    let (_, vectors) = symmetric_eigen(gram.0.as_flattened(), 6);
    Some(Vector::from_fn(|i| S::lit(vectors[6 * i])))
}

/// `J̇(v) v = Σᵢ<ⱼ [Jᵢ vᵢ, Jⱼ vⱼ]` in the body frame.
fn drift<S: Scalar>(j: Matrix<S, 6, 6>, v: Vector<S, 6>) -> Vector<S, 6> {
    let mut velocity = Vector::zeros();
    let mut acceleration = Vector::zeros();
    for i in (0..6).rev() {
        let twist = j.column(i) * v[i];
        acceleration += Se3::ad(twist) * velocity;
        velocity += twist;
    }
    acceleration
}

/// Real Newton correction `J δ = log(T(q)⁻¹ T*)` without squaring the condition number.
pub(super) fn polish<S: Scalar>(
    chain: &Chain<S, 6>,
    target: &Se3<S>,
    mut q: Vector<S, 6>,
) -> Option<Vector<S, 6>> {
    let tolerance = pose_tolerance(target);
    for _ in 0..6 {
        let residual = (chain.forward(&q).inverse() * *target).log();
        if residual.norm() <= tolerance {
            return Some(wrap(q));
        }
        q += solve(chain.body_jacobian(&q), residual)?;
    }
    None
}

/// Reuse the tracker's pivoted elimination on the real subspace.
fn solve<S: Scalar, const N: usize>(a: Matrix<S, N, N>, b: Vector<S, N>) -> Option<Vector<S, N>> {
    let (x, _) = solve_linear(&a.0.map(|row| row.map(Complex::real)), &b.0.map(Complex::real))?;
    x.iter().all(|z| z.is_finite()).then(|| Vector(x.map(|z| z.re)))
}

fn pose_tolerance<S: Scalar>(target: &Se3<S>) -> S {
    S::lit(8.0) * S::EPSILON * (S::ONE + target.translation().norm())
}

fn wrap<S: Scalar>(q: Vector<S, 6>) -> Vector<S, 6> {
    q.map(|theta| theta.sin().atan2(theta.cos()))
}
