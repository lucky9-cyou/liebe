"""Check the complete path from measurements to a sampled trajectory."""

import numpy as np
import pytest

from liebe import fit, frames, ik, kinematics, se3, spline


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("split", [False, True])
def test_fitted_controls_reproduce_motion_at_new_times(dtype, split):
    # Nonunit spacing and a nonzero origin exercise the knot metadata as well as pose order.
    times = np.linspace(2, 3, 17, dtype=dtype)
    velocity = np.array([1, -0.5, 0.25], dtype=dtype)
    rotation = np.array([1, 0, 0, 0], dtype=dtype)
    observations = se3.new(rotation, (times[:, None] - 2) * velocity)
    if split:
        fitter = fit.SplitSe3Fitter(7, start=2, step=0.25)
        curve = spline.SplitSe3Spline
    else:
        fitter = fit.SplineFitter("se3", 7, start=2, step=0.25)
        curve = spline.Se3Spline
    fitter.add_pose(times, observations)
    result = fitter.solve()
    assert result.summary.converged()
    path = curve(result.points, start=result.start, step=result.step)
    assert (path.start, path.end) == (2, 3)
    queries = (times[:-1] + times[1:]) / 2
    poses = path.evaluate(queries)
    assert poses.dtype == dtype
    # The end controls can amplify the LM stopping tolerance by the inverse endpoint weight (6).
    tolerance = 8 * (1e-5 if dtype is np.float32 else 1e-10)
    expected = se3.new(rotation, (queries[:, None] - 2) * velocity)
    np.testing.assert_allclose(poses, expected, atol=tolerance, rtol=0)


def test_slide_reaches_a_fitted_target_in_a_rotated_base_frame():
    # The base x-axis points along world y and its origin lies one metre above the ground.
    tree = frames.FrameTree()
    world = tree.add_root("world")
    base = tree.add("base", world, [1, 0, 0, 1, 0, 0, 1])
    times = np.linspace(0, 1, 17)
    positions = np.column_stack((np.zeros_like(times), times, np.ones_like(times)))
    fitter = fit.SplitSe3Fitter(5, step=0.5)
    fitter.add_pose(times, se3.new([1, 0, 0, 0], positions))
    options = fit.LmOptions(gradient_tolerance=1e-12, step_tolerance=1e-12)
    result = fitter.solve(options)
    assert result.summary.converged()
    path = spline.SplitSe3Spline(result.points, start=result.start, step=result.step)
    target = tree.act(base, world, se3.translation(path.evaluate(0.4)))

    slide = kinematics.Screw.prismatic([1, 0, 0])
    chain = kinematics.Chain([slide], [1, 0, 0, 0, 0, 0, 0])
    solution = ik.IkProblem(chain).position(chain.end_effector(), target).solve([0], options)
    assert isinstance(solution.summary, fit.LmSummary)
    assert solution.summary.converged()
    reached = se3.translation(chain.forward(solution.q))
    # Allow for the two LM stopping tolerances and the cubic endpoint basis weight.
    np.testing.assert_allclose(tree.act(world, base, reached), [0, 0.4, 1], atol=1e-11, rtol=0)
