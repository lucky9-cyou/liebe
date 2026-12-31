"""Check the complete path from measurements to a sampled trajectory."""

import numpy as np
import pytest

from liebe import fit, se3, spline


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
