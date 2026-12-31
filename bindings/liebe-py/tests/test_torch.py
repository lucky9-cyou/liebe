"""Autograd wrappers: ``gradcheck`` against finite differences, in float64."""

from __future__ import annotations

import os

import numpy as np
import pytest
from conftest import MOTION_TOL, assert_close

# CI sets LIEBE_REQUIRE_TORCH so a missing torch fails instead of silently skipping gradcheck.
if os.environ.get("LIEBE_REQUIRE_TORCH"):
    import torch
else:
    torch = pytest.importorskip("torch")

from liebe import se3, so3  # noqa: E402
from liebe import torch as lt  # noqa: E402


def double(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.float64, generator=generator).requires_grad_()


def test_rot6d_gradcheck():
    assert torch.autograd.gradcheck(lt.rot6d_to_matrix, (double(4, 6),))


def test_rot9d_gradcheck():
    assert torch.autograd.gradcheck(lt.rot9d_to_matrix, (double(4, 3, 3),))


def test_so3_exp_matrix_gradcheck():
    assert torch.autograd.gradcheck(lt.so3_exp_matrix, (double(4, 3),))


def test_so3_log_matrix_gradcheck_on_the_group():
    """``so3_log_matrix``'s gradient is defined along ``SO(3)``, so perturb through a 6D chart."""
    assert torch.autograd.gradcheck(
        lambda a: lt.so3_log_matrix(lt.rot6d_to_matrix(a)), (double(4, 6),)
    )


def test_se3_exp_gradcheck():
    assert torch.autograd.gradcheck(lt.se3_exp, (double(4, 6),))


def homogeneous(a: torch.Tensor) -> torch.Tensor:
    """A chart onto ``SE(3)``: 6D rotation ``a[..., :6]`` and translation ``a[..., 6:]``."""
    top = torch.cat((lt.rot6d_to_matrix(a[..., :6]), a[..., 6:, None]), dim=-1)
    bottom = torch.zeros_like(top[..., :1, :])
    bottom[..., 0, 3] = 1.0
    return torch.cat((top, bottom), dim=-2)


def test_se3_log_gradcheck_on_the_group():
    """``se3_log``'s gradient is defined along ``SE(3)``, so perturb through a chart."""
    assert torch.autograd.gradcheck(lambda a: lt.se3_log(homogeneous(a)), (double(4, 9),))


def test_se3_matrix_exponential_equals_numpy_pose_matrix():
    xi = double(8, 6)
    expected = se3.to_matrix(se3.exp(xi.detach().numpy()))
    assert np.array_equal(lt.se3_exp(xi).detach().numpy(), expected)


def test_se3_matrix_logarithm_agrees_with_numpy_pose_logarithm():
    xi = double(8, 6)
    expected = se3.log(se3.exp(xi.detach().numpy()))
    # PyTorch takes the additional round trip through homogeneous matrices.
    assert_close(lt.se3_log(lt.se3_exp(xi)).detach().numpy(), expected, MOTION_TOL)


def test_so3_matrix_exponential_equals_numpy_rotation_matrix():
    omega = double(8, 3)
    expected = so3.to_matrix(so3.exp(omega.detach().numpy()))
    assert np.array_equal(lt.so3_exp_matrix(omega).detach().numpy(), expected)


def test_float32_stays_float32():
    a = torch.randn(2, 6, requires_grad=True)
    r = lt.rot6d_to_matrix(a)
    r.sum().backward()
    assert r.dtype == a.grad.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.complex128])
def test_rotations_require_real_floating_point_tensors(dtype):
    with pytest.raises(ValueError, match="real"):
        lt.so3_exp_matrix(torch.tensor([1, 0, 0], dtype=dtype))


def test_trains_toward_a_target_rotation():
    """A few steps of gradient descent on a 6D parameter reach a target rotation."""
    target = lt.so3_exp_matrix(torch.tensor([0.3, -2.0, 1.1], dtype=torch.float64)).detach()
    a = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([a], lr=0.05)
    for _ in range(400):
        optimizer.zero_grad()
        loss = lt.so3_log_matrix(lt.rot6d_to_matrix(a).mT @ target).square().sum()
        loss.backward()
        optimizer.step()
    # The loss is squared angular distance. Target less than one milliradian.
    assert loss.item() < 1e-3**2


def test_se3_log_backward_uses_the_rigid_inverse():
    """The backward pass inverts ``T`` in closed form, ``[[Rᵀ, −Rᵀp], [0, 1]]``, which is exact
    for a rigid motion; a general 4 × 4 inverse only matches it to rounding."""
    t = lt.se3_exp(double(5, 6, seed=3)).detach()
    inverse = lt._rigid_inverse(t)
    assert torch.equal(inverse[..., :3, :3], t[..., :3, :3].mT)
    # Both the translation and each three-term rotation product round.
    identity = torch.eye(4, dtype=t.dtype).expand_as(t)
    assert torch.allclose(inverse @ t, identity, atol=32 * torch.finfo(t.dtype).eps, rtol=0)
