"""PyTorch autograd functions whose forward and backward passes run in Rust.

Tensors are processed on the CPU; inputs on other devices are copied over and
the results copied back, so prefer CPU tensors on hot paths. The backward
passes are analytic and support first-order gradients only.

Rotations and rigid motions cross this boundary as ``3 × 3`` and ``4 × 4``
matrices rather than quaternions, so losses never see the ``q ≡ -q`` ambiguity.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch.autograd.function import FunctionCtx, once_differentiable

from . import rot, se3, so3


def rot6d_to_matrix(a: torch.Tensor) -> torch.Tensor:
    """``[..., 6]`` → ``[..., 3, 3]`` rotation matrices (Gram–Schmidt on the columns)."""
    return _Rot6D.apply(a)


def rot9d_to_matrix(m: torch.Tensor) -> torch.Tensor:
    """The rotation closest to each ``[..., 3, 3]`` matrix, via the SVD."""
    return _Rot9D.apply(m)


def so3_exp_matrix(omega: torch.Tensor) -> torch.Tensor:
    """``[..., 3]`` rotation vectors → ``[..., 3, 3]`` rotation matrices."""
    return _So3Exp.apply(omega)


def so3_log_matrix(r: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` rotation matrices → ``[..., 3]`` rotation vectors.

    The gradient treats ``r`` as a point on ``SO(3)``: only perturbations
    ``r · [η]×`` tangent to the group are meaningful.
    """
    return _So3Log.apply(r)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 6]`` twists ``[v; ω]`` → ``[..., 4, 4]`` homogeneous matrices."""
    return _Se3Exp.apply(xi)


def se3_log(t: torch.Tensor) -> torch.Tensor:
    """``[..., 4, 4]`` homogeneous matrices → ``[..., 6]`` twists ``[v; ω]``.

    The gradient treats ``t`` as a point on ``SE(3)``: only perturbations
    ``t · [η]^`` tangent to the group are meaningful.
    """
    return _Se3Log.apply(t)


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


class _Se3Exp(torch.autograd.Function):
    """``T = exp(ξ)``. With ``δT = T [J_r δξ]^``, ``∂L/∂ξ = J_rᵀ · vee*(Tᵀ G)``."""

    @staticmethod
    def forward(ctx: FunctionCtx, xi: torch.Tensor) -> torch.Tensor:
        t = _native(lambda x: se3.to_matrix(se3.exp(x)), xi)
        ctx.save_for_backward(xi, t)
        return t

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> torch.Tensor:
        xi, t = ctx.saved_tensors
        jr = _native(se3.right_jacobian, xi)
        return _matvec(jr.mT, _twist_gradient(t.mT @ grad))


class _Se3Log(torch.autograd.Function):
    """``ξ = log T``. With ``δξ = J_r⁻¹ vee(T⁻¹ δT)``, ``∂L/∂T = T⁻ᵀ [J_r⁻ᵀ g]*``."""

    @staticmethod
    def forward(ctx: FunctionCtx, t: torch.Tensor) -> torch.Tensor:
        xi = _native(lambda m: se3.log(se3.from_matrix(m)), t)
        ctx.save_for_backward(t, xi)
        return xi

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> torch.Tensor:
        t, xi = ctx.saved_tensors
        jr_inv = _native(se3.right_jacobian_inv, xi)
        return _rigid_inverse(t).mT @ _twist_covector(_matvec(jr_inv.mT, grad))


def _rigid_inverse(t: torch.Tensor) -> torch.Tensor:
    """``[[R, p], [0, 1]]⁻¹ = [[Rᵀ, −Rᵀp], [0, 1]]``: exact for a rigid motion, unlike a general
    4 × 4 inverse, which also costs an LU factorization per matrix."""
    r_t = t[..., :3, :3].mT
    inv = torch.zeros_like(t)
    inv[..., :3, :3] = r_t
    inv[..., :3, 3] = -_matvec(r_t, t[..., :3, 3])
    inv[..., 3, 3] = 1.0
    return inv


def _native(kernel: Callable[..., np.ndarray], *tensors: torch.Tensor) -> torch.Tensor:
    """Runs a NumPy kernel on tensors, returning a tensor like the first argument."""
    if not all(t.is_floating_point() for t in tensors):
        raise ValueError("expected real floating-point tensors")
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


def _twist_gradient(a: torch.Tensor) -> torch.Tensor:
    """The covector ``[a₀:₃,₃; 2 vee(a₀:₃,₀:₃)]`` with ``⟨a, [η]^⟩ = ⟨it, η⟩`` for twists ``η``."""
    return torch.cat((a[..., :3, 3], 2 * _vee(a[..., :3, :3])), dim=-1)


def _twist_covector(h: torch.Tensor) -> torch.Tensor:
    """``[[½ [h_ω]×, h_v], [0, 0]]``, with ``⟨it, B⟩ = h · vee(B)`` for ``B ∈ se(3)``."""
    top = torch.cat((0.5 * _skew(h[..., 3:]), h[..., :3, None]), dim=-1)
    return torch.cat((top, torch.zeros_like(top[..., :1, :])), dim=-2)


def _skew(w: torch.Tensor) -> torch.Tensor:
    """``[w]×``, with ``[w]× v = w × v``."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack(
        (torch.stack((o, -z, y), -1), torch.stack((z, o, -x), -1), torch.stack((-y, x, o), -1)),
        dim=-2,
    )
