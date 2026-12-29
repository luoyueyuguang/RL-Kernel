# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen-Image 2.1 three-axis RoPE positions and CPU-built tables (RFC #1475 row 06).

Positions follow ``QwenImage21Rope.forward`` in Diffusers ``423ab90580b2``:
text advances the shared position on all three axes, each image block uses
the current position on the frame axis and a zero-centred height/width grid,
and the text after an image block continues after ``max(height, width)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from rl_engine.ops.rope.multi_axis_rope import (
    UPSTREAM_REVISION,
    build_multi_axis_cos_sin,
    multi_axis_rope,
    multi_axis_rope_readback,
)

AXES_DIMS = (16, 56, 56)
THETA = 10000
MIN_POSITION = -1024
MAX_POSITION = 8191
HEAD_WIDTH = 128
OPERATOR_TABLE = "rope_table"
OPERATOR_ROPE = "rope"
TABLE_KERNEL_ID = "rl_engine.ops.rope.multi_axis_rope.build_multi_axis_cos_sin"

Segment = tuple[str, int] | tuple[str, int, int]


def rope_positions(segments: Sequence[Segment]) -> torch.Tensor:
    """Return CPU int64 ``[S, 3]`` positions for one text/image sequence.

    A segment is ``("text", length)`` or ``("image", height, width)``. Image
    dimensions are the packed latent token grid without padding slots.
    """
    if isinstance(segments, (str, bytes)) or not isinstance(segments, Sequence):
        raise TypeError("segments must be a sequence of ('text', n) or ('image', h, w)")
    frame: list[int] = []
    height: list[int] = []
    width: list[int] = []
    position = 0
    for segment in segments:
        if not isinstance(segment, (tuple, list)) or not segment:
            raise ValueError(f"invalid RoPE segment: {segment!r}")
        kind = segment[0]
        if kind == "text":
            if len(segment) != 2:
                raise ValueError(f"text segment must be ('text', length), got {segment!r}")
            length = segment[1]
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise ValueError(f"text length must be a nonnegative integer, got {length!r}")
            frame.extend(range(position, position + length))
            height.extend(range(position, position + length))
            width.extend(range(position, position + length))
            position += length
        elif kind == "image":
            if len(segment) != 3:
                raise ValueError(f"image segment must be ('image', height, width), got {segment!r}")
            h, w = segment[1], segment[2]
            if (
                isinstance(h, bool)
                or isinstance(w, bool)
                or not isinstance(h, int)
                or not isinstance(w, int)
                or h < 1
                or w < 1
            ):
                raise ValueError(
                    f"image height and width must be positive integers, got {segment!r}"
                )
            h_coords = range(-(h - h // 2), h // 2)
            w_coords = range(-(w - w // 2), w // 2)
            for hh in h_coords:
                for ww in w_coords:
                    frame.append(position)
                    height.append(hh)
                    width.append(ww)
            position += max(h, w)
        else:
            raise ValueError(f"unknown RoPE segment kind: {kind!r}")
    if not frame:
        return torch.empty((0, 3), dtype=torch.int64, device="cpu")
    return torch.stack(
        (
            torch.tensor(frame, dtype=torch.int64, device="cpu"),
            torch.tensor(height, dtype=torch.int64, device="cpu"),
            torch.tensor(width, dtype=torch.int64, device="cpu"),
        ),
        dim=-1,
    )


def build_rope_table(
    positions: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the CPU FP32 cos/sin table for Qwen-Image 2.1 positions."""
    return build_multi_axis_cos_sin(
        positions,
        axes_dims=AXES_DIMS,
        theta=THETA,
        min_position=MIN_POSITION,
        max_position=MAX_POSITION,
        device=device,
    )


def prepare_rope_table(
    segments: Sequence[Segment],
    *,
    device: torch.device | str | None = None,
) -> Rope3AxisTable:
    """Build a fixed table once for one sequence; reuse it across Q/K and layers."""
    positions = rope_positions(segments)
    cos, sin = build_rope_table(positions, device=device)
    return Rope3AxisTable(cos=cos, sin=sin, positions=positions)


def prepare_rope_table_batch(
    segments_batch: Sequence[Sequence[Segment]],
    *,
    attention_mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> Rope3AxisTable:
    """Build per-sample tables once for a padded or shared-length batch."""
    positions = rope_positions_batch(segments_batch, attention_mask=attention_mask)
    cos, sin = build_rope_table(positions, device=device)
    return Rope3AxisTable(cos=cos, sin=sin, positions=positions)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor | Rope3AxisTable,
    sin: torch.Tensor | None = None,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Rotate already-normalized Q or K ``[B, S, H, 128]`` tensors."""
    if isinstance(cos, Rope3AxisTable):
        if sin is not None:
            raise TypeError("apply_rope takes either a Rope3AxisTable or cos/sin, not both")
        cos_tensor, sin_tensor = cos.cos, cos.sin
    else:
        if sin is None:
            raise TypeError("apply_rope requires sin when cos is a tensor")
        cos_tensor, sin_tensor = cos, sin
    return multi_axis_rope(x, cos_tensor, sin_tensor, backend=backend)


def rope_3axis(
    x: torch.Tensor,
    table: Rope3AxisTable,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Apply a prepared fixed table to ``x`` [B, S, H, 128]."""
    if x.ndim != 4:
        raise ValueError(f"x must be [B, S, H, 128], got {tuple(x.shape)}")
    if not isinstance(table, Rope3AxisTable):
        raise TypeError(
            "rope_3axis expects a prepared Rope3AxisTable; call prepare_rope_table once "
            "and reuse the table instead of rebuilding per call"
        )
    return apply_rope(x, table, backend=backend)


__all__ = [
    "AXES_DIMS",
    "HEAD_WIDTH",
    "MAX_POSITION",
    "MIN_POSITION",
    "OPERATOR_ROPE",
    "OPERATOR_TABLE",
    "Rope3AxisTable",
    "THETA",
    "apply_rope",
    "build_rope_table",
    "prepare_rope_table",
    "prepare_rope_table_batch",
    "rope_3axis",
    "rope_positions",
    "rope_positions_batch",
    "rope_readback",
    "rope_table_readback",
]
