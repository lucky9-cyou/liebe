//! Validation shared by trajectory evaluation and fitting.

use liebe::Scalar;
use liebe::spline::Knots;
use pyo3::PyResult;
use pyo3::exceptions::PyValueError;

/// Uniform knots in the precision of the control points.
///
/// # Errors
///
/// Raises `ValueError` for fewer than four points, a nonfinite origin,
/// invalid spacing, overflow in the second derivative or an invalid domain.
pub(crate) fn knots<S: Scalar>(start: f64, step: f64, count: usize) -> PyResult<Knots<S>> {
    let (start, step) = (S::lit(start), S::lit(step));
    if count < 4 {
        return Err(PyValueError::new_err("a cubic spline needs at least four control points"));
    }
    if !start.is_finite() {
        return Err(PyValueError::new_err("start must be finite"));
    }
    if !step.is_finite() || step <= S::ZERO {
        return Err(PyValueError::new_err("step must be positive and finite"));
    }
    // The acceleration basis multiplies by this factor even on a stationary path.
    if !(S::ONE / step).squared().is_finite() {
        return Err(PyValueError::new_err("step is too small for finite acceleration weights"));
    }
    let knots = Knots::new(start, step, count);
    if !knots.end().is_finite() || knots.end() <= start {
        return Err(PyValueError::new_err("knot interval is not representable in this dtype"));
    }
    Ok(knots)
}

/// Check each segment once the caller has validated the control array size.
///
/// # Errors
///
/// Raises `ValueError` if adding the origin rounds adjacent knot times together.
pub(crate) fn distinct_times<S: Scalar>(knots: Knots<S>) -> PyResult<()> {
    let mut previous = knots.start();
    // Control k is centered at boundary k - 1. Only the interior boundaries
    // require center(), since the right endpoint is computed directly by end().
    let interior = (2..knots.point_count() - 2).map(|k| knots.center(k));
    for time in interior.chain([knots.end()]) {
        if !time.is_finite() || time <= previous {
            return Err(PyValueError::new_err("knot interval collapses in this dtype"));
        }
        previous = time;
    }
    Ok(())
}
