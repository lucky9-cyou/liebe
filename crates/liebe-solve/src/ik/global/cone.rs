//! Closest point in the affine box and a supporting direction from the dual cone.

mod clarabel;

use liebe::Vector;

use super::envelope::Envelope;
use super::{Direction, GlobalIkError};

fn inner(a: &Direction, b: &Direction) -> f64 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| x * y).sum()
}

/// One exact coordinate sweep on the affine model. Interior coordinates can be
/// inaccurate to the square root of the gap even on a purely prismatic chain.
fn refine<const N: usize>(a: Direction, b: &[Direction; N], x: &mut Vector<f64, N>) -> Direction {
    let mut residual = (0..N).fold(a, |r, i| r + b[i] * x[i]);
    for i in 0..N {
        let offset = residual - b[i] * x[i];
        let slope = inner(&b[i], &offset);
        let curvature = inner(&b[i], &b[i]);
        x[i] = if slope == 0.0 {
            0.0
        } else if slope.abs() >= curvature {
            -slope.signum()
        } else {
            -slope / curvature
        };
        residual = offset + b[i] * x[i];
    }
    residual
}

impl<const N: usize> Envelope<N> {
    /// `min t` subject to `(t, a + Bx) ∈ Q₁₃`, `1 ± xᵢ ≥ 0`.
    pub(super) fn propose(&self) -> Result<(Vector<f64, N>, Direction, f64), GlobalIkError> {
        let a = self.a.midpoint();
        let b = self.b.map(|column| column.midpoint());
        // Scaling the whole cone preserves its separating directions.
        let largest = liebe::linalg::max_abs(b.iter().map(Direction::max_abs).chain([a.max_abs()]));
        let scale = if largest == 0.0 { 1.0 } else { largest };
        let a = a.map(|x| x / scale);
        let b = b.map(|column| column.map(|x| x / scale));

        // Any finite iterate is a proposal. Only the interval support
        // tests below determine whether either direction gives a bound.
        let (mut x, y) = clarabel::solve(a, &b)?;
        let residual = refine(a, &b, &mut x);
        let dual = self.lower_bound(&y)?;
        let primal = self.lower_bound(&residual)?;
        Ok(if dual > primal { (x, y, dual) } else { (x, residual, primal) })
    }
}
