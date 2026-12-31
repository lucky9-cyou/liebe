//! Finite-difference verification of analytic Jacobians.

use liebe::numeric::central_difference;
use liebe::{Scalar, Vector};

use crate::factor::{Factor, Jacobians, Keys};
use crate::values::Values;

/// The largest entry of `|J_analytic − J_numeric|` for `factor` at `x`.
///
/// The numeric Jacobian is the central difference on the manifold,
/// `(r(x ⊞ h eₖ) − r(x ⊞ −h eₖ)) / 2h`, one variable at a time, so it checks the
/// same right-perturbation convention the solver uses. A NaN in either Jacobian
/// propagates to the result.
///
/// # Panics
/// If any key belongs to a different problem.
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
            // Factor keys erase the input dimension, so differentiate one axis at a time.
            let residual = |Vector([delta])| {
                step[col] = delta;
                perturbed.retract_one(x, key, &step);
                factor.residual(&perturbed)
            };
            let numeric = central_difference(residual, h).column(0);
            step[col] = S::ZERO;
            for row in 0..R {
                let error = (analytic[offsets[k] + row * d + col] - numeric[row]).abs();
                if error.is_nan() || error > worst {
                    worst = error;
                }
            }
        }
        perturbed.retract_one(x, key, &step);
    }
    worst
}
