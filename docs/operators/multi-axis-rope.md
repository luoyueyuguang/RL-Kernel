# Multi-axis RoPE

Interleaved adjacent-pair rotary embedding over BSHD query or key tensors. The
operator reads immutable FP32 cos/sin tables; the table builder and the
Qwen-Image 2.1 sequence-position wrapper live in `rl_engine/models/qwen_image21/rope_3axis.py`.

## Entry Point

```python
import torch

from rl_engine.models.qwen_image21.rope_3axis import prepare_rope_table, rope_3axis

segments = [("text", 3), ("image", 4, 4)]
table = prepare_rope_table(segments, device="cpu")  # CPU FP32 [S, 64], moved per device
x = torch.randn(2, table.cos.shape[0], 3, 128, dtype=torch.bfloat16)
y = rope_3axis(x, table, backend="reference")
```

`prepare_rope_table` builds one recorded/fixed `rope_table`; reuse the returned
`Rope3AxisTable` across Q, K, and layers instead of rebuilding it on every call.
`rope_table_readback(positions, cos, sin)` and `table.trace()` expose the
`rope_table` metadata (`architecture="cpu"`, FP32, logical width `(128,)`, storage
shape `(S, 64)`), while `rope_readback(x, ...)` exposes the `rope` operation metadata
including requested/actual backend and fallback state.

The shared rotation operation is also available directly:

```python
from rl_engine.ops.rope.multi_axis_rope import build_multi_axis_cos_sin, get_multi_axis_rope_op

positions = torch.tensor([[0, -1, -1], [1, 0, 0]], dtype=torch.int64)
cos, sin = build_multi_axis_cos_sin(positions)
op = get_multi_axis_rope_op("reference")
y = op(x[:, :2], cos.to(x.device), sin.to(x.device))
```

`backend="auto"` resolves through `kernel_registry`; explicit `"reference"`, `"cuda"`, and
`"triton"` requests never silently fall back.

## Backends

| Backend | Wrapper | Native symbol | Notes |
| --- | --- | --- | --- |
| PyTorch reference | `NativeMultiAxisRoPEOp` | None | FP32 rotation, one output cast; CPU or CUDA tensors. |
| CUDA | `MultiAxisRoPECudaOp` | `torch.ops.rl_kernel_native.multi_axis_rope` | Built into `rl_engine._C` on NVIDIA CUDA; explicit PTX rounding without flush-to-zero. |
| Triton | `MultiAxisRoPETritonOp` | `_flash_attn_rotary.rotary_kernel` | FlashAttention-derived kernel with explicit table strides and sign-bit conjugation. |

The CUDA and Triton backends require a GPU and are not selected as CPU fallbacks.
ROCm qualification remains a separate model row.

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `x` | `[B, S, H, D]` | `float32`, `bfloat16`, `float16` | `H > 0`; `D` positive and even. Qwen-Image 2.1 uses `D=128`. |
| `cos`, `sin` | `[S, D/2]` or `[B, S, D/2]` | `float32` | Same device as `x`; no gradients; fixed tables built once. |
| `positions` | `[S, A]` or `[B, S, A]` | `int32`, `int64` | `A = len(axes_dims)`; coordinates in the configured table range. |
| `attention_mask` | `[B, S]` | `bool` or integer 0/1 | True/1 marks valid tokens; False/0 marks padding. |
| Output | Same as `x` | Same as `x` | Computed in FP32 and rounded once to the input dtype. |

`build_multi_axis_cos_sin` builds axis tables on the CPU with the pinned Diffusers
`torch.pow`/`torch.outer`/`torch.polar` construction. The default `(16, 56, 56)` axes,
theta `10000`, and `[-1024, 8191]` position range match Qwen-Image 2.1. A caller can pass
different even axis widths and a matching range for other layouts.

For Qwen-Image 2.1, `rope_positions` places text on all three axes, freezes an image
block's frame coordinate at the position reached by preceding text, lays out its height
and width grid centred on zero, and advances by `max(height, width)` after the block.
`rope_positions_batch` and `prepare_rope_table_batch` handle per-sample segment lists;
an optional `attention_mask` marks valid tokens (True/1 = valid), leaves padded slots at
neutral `(0, 0, 0)`, and guarantees padding text never advances text or image positions.
Single-sequence and batch position/table factories explicitly create tensors on CPU,
even when `torch.set_default_device` / `torch.device("meta")` is active.

## Accuracy

The reference is FP64 complex algebra on the same tables. The rotation works in FP32 and
casts once to the input dtype; input gradients use the conjugate rotation. The BF16
candidate uses the `elementwise` WS1 tiers. Rotation is row-local and bitwise invariant to
batch order, chunking, padding rows, and strided input/table views. Signed zeros and
subnormal values are preserved.

## Tests

```bash
python -m pytest tests/ops/rope/test_multi_axis_rope.py tests/models/qwen_image21/test_rope_3axis.py -q
python tools/validation/operators/check_operator.py --op multi_axis_rope --candidate pytorch \
  --device cpu --dtype fp32 --batch 1 --seq 7 --n-heads 3 --check-grad
```

CUDA/Triton parity, graph replay, and GPU-only cases skip when no NVIDIA GPU or compiled
extension is present.

## Known Limitations

- CUDA and Triton kernels require NVIDIA CUDA; ROCm is not qualified by this row.
- The Triton kernel requires `D/2` to be a power of two; the CUDA and reference paths accept
  any positive even `D`.
- Table construction is fixed to CPU FP32 by design and takes no gradients.
- Strict-profile row-03 integration uses the exported metadata provider and reports one
  `rope_table` readback with logical width `(128,)` (combined cosine and sine width) and
  FP32 working dtype. The `cos` and `sin` storage shapes `(..., 64)` are exposed only as
  supplementary `table_shape` metadata, not as separate operators.

Adapted from the Qwen-Image `multi_axis_rope` work by `@dandan20031031` on
`test-qwenimage` (`ac17ab87e`), with model-specific Qwen-Image 2.1 positions and tables.
