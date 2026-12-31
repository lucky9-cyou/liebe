//! Closest point in the affine box and a supporting direction from the dual cone.

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettings, DefaultSolver, IPSolver, NonnegativeConeT, SecondOrderConeT,
};
use liebe::{Matrix, Vector};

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

/// One epigraph variable followed by the row-major entries of a 3 × 4 residual.
const CONE: usize = 1 + 3 * 4;

impl<const N: usize> Envelope<N> {
    /// `min t` subject to `(t, a + Bx) ∈ Q₁₃`, `1 ± xᵢ ≥ 0`.
    pub(super) fn propose(&self) -> Result<(Vector<f64, N>, Direction, f64), GlobalIkError> {
        let a = self.a.midpoint();
        let b = self.b.map(|column| column.midpoint());
        // Scaling the whole cone preserves its separating directions.
        let largest = b.iter().fold(a.max_abs(), |s, column| {
            let entry = column.max_abs();
            if entry > s { entry } else { s }
        });
        let scale = if largest == 0.0 { 1.0 } else { largest };
        let a = a.map(|x| x / scale);
        let b = b.map(|column| column.map(|x| x / scale));

        // Clarabel stores the slack as rhs − A [t; x].
        let mut rhs = vec![0.0];
        rhs.extend(a.iter().flatten().copied());
        rhs.resize(CONE + 2 * N, 1.0);
        let mut offsets = vec![0, 1];
        let mut rows = vec![0];
        let mut entries = vec![-1.0];
        for (i, column) in b.iter().enumerate() {
            for (row, &x) in column.iter().flatten().enumerate() {
                if x != 0.0 {
                    rows.push(1 + row);
                    entries.push(-x);
                }
            }
            rows.extend([CONE + 2 * i, CONE + 2 * i + 1]);
            entries.extend([-1.0, 1.0]);
            offsets.push(rows.len());
        }
        let constraints = CscMatrix::new(rhs.len(), N + 1, offsets, rows, entries);
        let cones = [SecondOrderConeT(CONE), NonnegativeConeT(2 * N)];
        let quadratic = CscMatrix::zeros((N + 1, N + 1));
        let mut objective = vec![0.0; N + 1];
        objective[0] = 1.0;
        let settings = DefaultSettings { verbose: false, ..DefaultSettings::default() };
        let mut solver =
            DefaultSolver::new(&quadratic, &objective, &constraints, &rhs, &cones, settings)
                .map_err(|_| GlobalIkError::ConicSolver)?;
        solver.solve();

        // Even a partially converged iterate is usable. The box projection and
        // the interval support test below require no accuracy from the backend.
        let solution = solver.solution;
        if solution.x.iter().chain(&solution.z).any(|x| !x.is_finite()) {
            return Err(GlobalIkError::NonFinite);
        }
        let mut x = Vector::from_fn(|i| solution.x[i + 1].clamp(-1.0, 1.0));
        let y = Matrix::from_fn(|i, j| -solution.z[1 + 4 * i + j]);
        let residual = refine(a, &b, &mut x);
        let dual = self.lower_bound(&y)?;
        let primal = self.lower_bound(&residual)?;
        Ok(if dual > primal { (x, y, dual) } else { (x, residual, primal) })
    }
}
