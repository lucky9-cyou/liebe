//! Python representations of the solver's loss, options and stopping reason.

use liebe::Scalar;
use liebe_solve::{LmOptions, LmSummary, LmTermination, Loss};

use crate::Real;
use crate::batch::InputResult;

/// The fields of Python's `LmOptions`, in declaration order.
pub(crate) type Options = (usize, Option<Real>, Option<Real>, Option<Real>, Real);

/// The fields of Python's `LmSummary`, in declaration order.
pub(crate) type Summary = (f64, f64, usize, usize, &'static str);

/// Use the solver's precision-dependent defaults for omitted tolerances.
///
/// # Errors
/// Returns an error for negative or nonfinite tolerances or damping.
pub(crate) fn options<S: Scalar>(settings: Options) -> InputResult<LmOptions<S>> {
    let (max_iterations, gradient, step, cost, initial_lambda) = settings;
    let defaults = LmOptions::<S>::default();
    let parameter = |Real(value)| {
        // Check the sign before conversion, which can round negative values to -0 in f32.
        let converted = S::lit(value);
        if value < 0.0 || !converted.is_finite() {
            return Err("LM tolerances and initial_lambda must be finite and nonnegative");
        }
        Ok(converted)
    };
    Ok(LmOptions {
        max_iterations,
        gradient_tolerance: gradient.map_or(Ok(defaults.gradient_tolerance), parameter)?,
        step_tolerance: step.map_or(Ok(defaults.step_tolerance), parameter)?,
        cost_tolerance: cost.map_or(Ok(defaults.cost_tolerance), parameter)?,
        initial_lambda: parameter(initial_lambda)?,
    })
}

/// Preserve the exact termination reason, including unsuccessful stops.
pub(crate) fn summary<S: Scalar>(report: LmSummary<S>) -> Summary {
    let termination = match report.termination() {
        LmTermination::GradientTolerance => "gradient_tolerance",
        LmTermination::StepTolerance => "step_tolerance",
        LmTermination::CostTolerance => "cost_tolerance",
        LmTermination::MaxIterations => "max_iterations",
        LmTermination::NoProgress => "no_progress",
        LmTermination::NonFinite => "non_finite",
    };
    (
        report.initial_cost().to_f64(),
        report.final_cost().to_f64(),
        report.iterations(),
        report.successful_steps(),
        termination,
    )
}

/// The robust loss on the squared norm of a whitened residual.
///
/// # Errors
/// Returns an error for unknown kernels or invalid scales at the solver precision.
pub(crate) fn loss<S: Scalar>(kind: &str, scale: f64) -> InputResult<Loss<S>> {
    let loss = match kind {
        "squared" => Loss::Squared,
        "huber" => Loss::Huber(S::lit(scale)),
        "cauchy" => Loss::Cauchy(S::lit(scale)),
        _ => return Err("unknown loss"),
    };
    if !loss.is_valid() {
        return Err("loss scale must be finite and positive");
    }
    Ok(loss)
}
