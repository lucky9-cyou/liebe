"""Levenberg–Marquardt options, stopping reasons and robust losses."""

from __future__ import annotations

import math
import operator
from typing import Literal, NamedTuple, TypeAlias

from ._array import scalar

Loss: TypeAlias = Literal["squared"] | tuple[Literal["huber", "cauchy"], float]
Termination: TypeAlias = Literal[
    "gradient_tolerance", "step_tolerance", "cost_tolerance",
    "max_iterations", "no_progress", "non_finite",
]


class LmOptions(NamedTuple):
    """Iteration budget, stopping tolerances and initial LM damping.

    A tolerance of ``None`` selects the Rust solver's default for the working
    precision. Gradient and step tolerances are absolute. Cost tolerance
    measures the relative decrease after an accepted step. If the model
    gradient still exceeds its tolerance, the solver checks the step or
    cost criterion again with damping removed. If the undamped factorization
    fails, it retries with a diagonal shift at the numerical rank threshold.
    """

    max_iterations: int = 100
    gradient_tolerance: float | None = None
    step_tolerance: float | None = None
    cost_tolerance: float | None = None
    initial_lambda: float = 1e-4


class LmSummary(NamedTuple):
    """Costs, total and accepted step counts, and the LM stopping reason."""

    initial_cost: float
    final_cost: float
    iterations: int
    successful_steps: int
    termination: Termination

    def converged(self) -> bool:
        """Return whether the solver met a stopping tolerance."""
        return self.termination in {"gradient_tolerance", "step_tolerance", "cost_tolerance"}


def _options(options: LmOptions) -> LmOptions:
    """Preserve the precision-dependent defaults and check real scalar inputs."""
    if not isinstance(options, LmOptions):
        raise TypeError("expected LmOptions")
    count = operator.index(options.max_iterations)
    if count < 0:
        raise ValueError("max_iterations must be nonnegative")

    def tolerance(value: float | None) -> float | None:
        return None if value is None else scalar(value, "tolerance")

    return LmOptions(
        count,
        tolerance(options.gradient_tolerance),
        tolerance(options.step_tolerance),
        tolerance(options.cost_tolerance),
        scalar(options.initial_lambda, "initial_lambda"),
    )


def _loss(loss: Loss) -> tuple[str, float]:
    """Split a loss into its name and positive threshold in whitened units."""
    if isinstance(loss, str) and loss == "squared":
        return "squared", 1.0
    if (
        isinstance(loss, tuple) and len(loss) == 2
        and isinstance(loss[0], str) and loss[0] in {"huber", "cauchy"}
    ):
        kind, scale = loss
        scale = scalar(scale, "loss scale")
        if math.isfinite(scale) and scale > 0:
            return kind, scale
        raise ValueError("loss scale must be finite and positive")
    raise ValueError("expected 'squared', ('huber', scale) or ('cauchy', scale)")
