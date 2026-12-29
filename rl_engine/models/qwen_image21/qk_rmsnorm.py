# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen-Image 2.1 Q/K RMSNorm (RFC #1475 row 07).

Each attention head is normalized in FP32, rounded to BF16, multiplied by
the BF16 weight, and rounded again. The implementation is the shared
``TwoRoundingsOp`` introduced for Cosmos3 RFC #1476 row 08(b).
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.norm.rmsnorm import _TRITON_AVAILABLE, TwoRoundingsOp

OPERATOR_NAME = "qk_rmsnorm"
HEAD_WIDTH = 128
EPS = 1e-6
BACKEND_ID = "rlkernel.cuda.triton.two_roundings_rmsnorm.v1"
FORWARD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.norm.rmsnorm._rmsnorm_fwd_kernel"
    "+rl_engine.backends.shared.triton.norm.rmsnorm._WeightProduct"
)
BACKWARD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.norm.rmsnorm._rmsnorm_bwd_dx_kernel"
    "+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
)
KERNEL_ID = FORWARD_KERNEL_ID

_OP = TwoRoundingsOp(operator_name=OPERATOR_NAME)


def qk_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = EPS,
) -> torch.Tensor:
    """Normalize Q or K heads with two BF16 roundings.

    ``x`` must be BF16 ``[..., H, 128]`` and ``weight`` BF16 ``[128]`` on the
    same CUDA device. Q and K are separate calls to this function.
    """
    _validate_inputs(x, weight, eps)
    if not x.is_cuda:
        raise RuntimeError("qk_rmsnorm requires CUDA tensors")
    if not _TRITON_AVAILABLE:
        raise RuntimeError("qk_rmsnorm requires Triton")
    return _OP(x, weight, eps=float(eps))


def _validate_inputs(x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch.Tensor")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"x must be bfloat16, got {x.dtype}")
    if weight.dtype != torch.bfloat16:
        raise TypeError(f"weight must be bfloat16, got {weight.dtype}")
    if x.ndim < 2 or x.shape[-1] != HEAD_WIDTH or x.shape[-2] < 1:
        raise ValueError(
            f"x must have shape [..., H, {HEAD_WIDTH}] with H >= 1, got {tuple(x.shape)}"
        )
    if weight.shape != (HEAD_WIDTH,):
        raise ValueError(f"weight must have shape ({HEAD_WIDTH},), got {tuple(weight.shape)}")
    if x.device != weight.device:
        raise ValueError("x and weight must be on the same device")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not eps > 0:
        raise ValueError(f"eps must be a positive number, got {eps!r}")


__all__ = [
    "BACKEND_ID",
    "BACKWARD_KERNEL_ID",
    "EPS",
    "FORWARD_KERNEL_ID",
    "HEAD_WIDTH",
    "KERNEL_ID",
    "OPERATOR_NAME",
    "QKRMSNormMetadata",
    "qk_rmsnorm",
    "qk_rmsnorm_readback",
]
