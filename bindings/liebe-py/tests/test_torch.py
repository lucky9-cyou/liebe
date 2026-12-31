"""Autograd wrappers: ``gradcheck`` against finite differences, in float64."""

from __future__ import annotations

import os

import numpy as np
import pytest

# CI sets LIEBE_REQUIRE_TORCH so a missing torch fails instead of silently skipping gradcheck.
if os.environ.get("LIEBE_REQUIRE_TORCH"):
    import torch
else:
    torch = pytest.importorskip("torch")

from liebe import so3  # noqa: E402
from liebe import torch as lt  # noqa: E402


def double(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.float64, generator=generator).requires_grad_()


def test_rot6d_gradcheck():
    assert torch.autograd.gradcheck(lt.rot6d_to_matrix, (double(4, 6),))


def test_rot9d_gradcheck():
    assert torch.autograd.gradcheck(lt.rot9d_to_matrix, (double(4, 3, 3),))


def test_so3_exp_gradcheck():
    assert torch.autograd.gradcheck(lt.so3_exp, (double(4, 3),))


def test_so3_log_gradcheck_on_the_group():
    """``so3_log``'s gradient is defined along ``SO(3)``, so perturb through a 6D chart."""
    assert torch.autograd.gradcheck(lambda a: lt.so3_log(lt.rot6d_to_matrix(a)), (double(4, 6),))


def test_forward_matches_numpy():
    omega = double(8, 3)
    expected = so3.to_matrix(so3.exp(omega.detach().numpy()))
    assert np.allclose(lt.so3_exp(omega).detach().numpy(), expected)


def test_float32_stays_float32():
    a = torch.randn(2, 6, requires_grad=True)
    r = lt.rot6d_to_matrix(a)
    r.sum().backward()
    assert r.dtype == a.grad.dtype == torch.float32


def test_trains_toward_a_target_rotation():
    """A few steps of gradient descent on a 6D parameter reach a target rotation."""
    target = lt.so3_exp(torch.tensor([0.3, -2.0, 1.1], dtype=torch.float64)).detach()
    a = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([a], lr=0.05)
    for _ in range(400):
        optimizer.zero_grad()
        loss = lt.so3_log(lt.rot6d_to_matrix(a).mT @ target).square().sum()
        loss.backward()
        optimizer.step()
    assert loss.item() < 1e-6
