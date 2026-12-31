"""PyTorch autograd functions whose forward and backward passes run in Rust.

Tensors are processed on the CPU; inputs on other devices are copied over and
the results copied back, so prefer CPU tensors on hot paths. The backward
passes are analytic and support first-order gradients only.

Rotations cross this boundary as ``3 × 3`` matrices rather than quaternions,
so losses never see the ``q ≡ -q`` ambiguity.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch.autograd.function import FunctionCtx, once_differentiable

from . import rot, so3


def rot6d_to_matrix(a: torch.Tensor) -> torch.Tensor:
    """``[..., 6]`` → ``[..., 3, 3]`` rotation matrices (Gram–Schmidt on the columns)."""
    return _Rot6D.apply(a)


def rot9d_to_matrix(m: torch.Tensor) -> torch.Tensor:
    """The rotation closest to each ``[..., 3, 3]`` matrix, via the SVD."""
    return _Rot9D.apply(m)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """``[..., 3]`` rotation vectors → ``[..., 3, 3]`` rotation matrices."""
    return _So3Exp.apply(omega)


def so3_log(r: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` rotation matrices → ``[..., 3]`` rotation vectors.

    The gradient treats ``r`` as a point on ``SO(3)``: only perturbations
    ``r · [η]×`` tangent to the group are meaningful.
    """
    return _So3Log.apply(r)


class _Rot6D(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, a: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a)
        return _native(rot.rot6d_to_matrix, a)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> torch.Tensor:
        (a,) = ctx.saved_tensors
        return _native(rot.rot6d_vjp, a, grad)


class _Rot9D(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, m: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(m)
        return _native(rot.rot9d_to_matrix, m)

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> torch.Tensor:
        (m,) = ctx.saved_tensors
        return _native(rot.rot9d_vjp, m, grad)


class _So3Exp(torch.autograd.Function):
    """``R = exp(ω)``. With ``δR = R [J_r δω]×``, ``∂L/∂ω = J_rᵀ · 2 vee(Rᵀ G)``."""

    @staticmethod
    def forward(ctx: FunctionCtx, omega: torch.Tensor) -> torch.Tensor:
        r = _native(lambda w: so3.to_matrix(so3.exp(w)), omega)
        ctx.save_for_backward(omega, r)
        return r

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> torch.Tensor:
        omega, r = ctx.saved_tensors
        jr = _native(so3.right_jacobian, omega)
        return _matvec(jr.mT, 2 * _vee(r.mT @ grad))


class _So3Log(torch.autograd.Function):
    """``ω = log R``. With ``δω = J_r⁻¹ vee(Rᵀ δR)``, ``∂L/∂R = ½ R [J_r⁻ᵀ g]×``."""

    @staticmethod
    def forward(ctx: FunctionCtx, r: torch.Tensor) -> torch.Tensor:
        omega = _native(lambda m: so3.log(so3.from_matrix(m)), r)
        ctx.save_for_backward(r, omega)
        return omega

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> torch.Tensor:
        r, omega = ctx.saved_tensors
        jr_inv = _native(so3.right_jacobian_inv, omega)
        return 0.5 * r @ _skew(_matvec(jr_inv.mT, grad))


def _native(kernel: Callable[..., np.ndarray], *tensors: torch.Tensor) -> torch.Tensor:
    """Runs a NumPy kernel on tensors, returning a tensor like the first argument."""
    like = tensors[0]
    out = kernel(*(t.detach().cpu().numpy() for t in tensors))
    return torch.from_numpy(out).to(device=like.device, dtype=like.dtype)


def _matvec(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (m @ v.unsqueeze(-1)).squeeze(-1)


def _vee(a: torch.Tensor) -> torch.Tensor:
    """The axial vector of the antisymmetric part: ``½ (a₃₂ − a₂₃, a₁₃ − a₃₁, a₂₁ − a₁₂)``."""
    return 0.5 * torch.stack(
        (a[..., 2, 1] - a[..., 1, 2], a[..., 0, 2] - a[..., 2, 0], a[..., 1, 0] - a[..., 0, 1]),
        dim=-1,
    )


def _skew(w: torch.Tensor) -> torch.Tensor:
    """``[w]×``, with ``[w]× v = w × v``."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack(
        (torch.stack((o, -z, y), -1), torch.stack((z, o, -x), -1), torch.stack((-y, x, o), -1)),
        dim=-2,
    )
