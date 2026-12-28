"""Phase 4 scaffold: From-scratch weight quantization (INT8 & INT4).

Why does this module exist?
---------------------------
During single-user decode, an LLM spends most of its time **reading weights from
RAM/VRAM** rather than doing arithmetic. Shrinking weights from 16-bit floats to
8-bit or 4-bit integers reduces memory footprint by ~50%–70%:

- **Per-channel symmetric INT8:** One FP16 scale per output row
  (``q = round(w / scale).clamp(-127, 127)``).
- **Group-wise INT4 (e.g. ``group_size=128``):** One FP16 scale per 128 weights
  so a single large outlier never crushes small neighboring weights to zero.
  Two 4-bit values are bit-packed into a single ``uint8`` byte.

The Phase 4 Eager PyTorch Trap (intentional learning lesson!):
    In eager PyTorch, ``dequantize(W_int4) -> temp_fp16 -> matmul(x, temp_fp16)``
    writes a *full-size temporary FP16 tensor* to memory and reads it right back!
    Memory footprint shrinks dramatically, yet decode latency can actually get
    **slower** than native FP16. Fixing that round-trip is the exact reason
    Phase 5 fuses dequantization and matrix multiplication inside Triton SRAM.

Gate (Phase 4):
    Measure exact VRAM drop (~50%–70% smaller linear weights), evaluate
    WikiText-2 perplexity vs. FP16, and explicitly document any eager slowdown
    in ``BENCHMARKS.md``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

_GATE_MSG = "Phase 4 — gated behind Milestone 3 verification."


class QuantizedLinearINT8(nn.Module):
    """Per-channel symmetric INT8 linear layer with eager dequantization."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        raise NotImplementedError(_GATE_MSG)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dequantize INT8 weights per row and compute linear projection."""
        raise NotImplementedError(_GATE_MSG)


class QuantizedLinearINT4(nn.Module):
    """Group-wise symmetric INT4 linear layer (2 weights packed per ``uint8``)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.has_bias = bias
        raise NotImplementedError(_GATE_MSG)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unpack 4-bit weights, apply group scales, and run linear projection."""
        raise NotImplementedError(_GATE_MSG)


def quantize_model(
    model: nn.Module,
    bits: int = 4,
    group_size: int = 128,
) -> nn.Module:
    """Replace eligible ``nn.Linear`` layers with from-scratch INT8 or INT4 layers."""
    raise NotImplementedError(_GATE_MSG)
