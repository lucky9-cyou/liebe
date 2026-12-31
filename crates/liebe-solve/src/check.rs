//! Finite-difference verification of analytic Jacobians.

use liebe_core::Scalar;

use crate::factor::{Factor, Jacobians, Keys};
use crate::values::Values;

/// The largest entry of `|J_analytic − J_numeric|` for `factor` at `x`.
///
/// The numeric Jacobian is the central difference on the manifold,
/// `(r(x ⊞ h eₖ) − r(x ⊞ −h eₖ)) / 2h`, one variable at a time, so it checks the
/// same right-perturbation convention the solver uses.
pub fn max_jacobian_error<S, F, const R: usize>(factor: &F, x: &Values<S>, h: S) -> S
where
    S: Scalar,
    F: Factor<S, R>,
{
    let mut keys = Vec::new();
    factor.keys().for_each_key(|key| keys.push(key));
    let mut offsets = vec![0];
    for &key in &keys {
        offsets.push(offsets[offsets.len() - 1] + R * x.dim(key));
    }

    let mut analytic = vec![S::ZERO; offsets[keys.len()]];
    factor.jacobians(x, &mut Jacobians { keys: &keys, offsets: &offsets, blocks: &mut analytic });

    let mut perturbed = x.clone();
    let mut worst = S::ZERO;
    for (k, &key) in keys.iter().enumerate() {
        let d = x.dim(key);
        let mut step = vec![S::ZERO; d];
        for col in 0..d {
            step[col] = h;
            perturbed.retract_one(x, key, &step);
            let plus = factor.residual(&perturbed);
            step[col] = -h;
            perturbed.retract_one(x, key, &step);
            let minus = factor.residual(&perturbed);
            step[col] = S::ZERO;
            perturbed.retract_one(x, key, &step);

            for row in 0..R {
                let numeric = (plus[row] - minus[row]) / (S::TWO * h);
                let error = (analytic[offsets[k] + row * d + col] - numeric).abs();
                worst = worst.max(error);
            }
        }
    }
    worst
}
