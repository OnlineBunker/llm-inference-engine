"""Phase 5: Custom fused Triton GPU kernels (CPU-safe lazy imports).

Why does this package exist?
----------------------------
On a modern GPU, **HBM** (main VRAM) is large but slow, while on-chip **SRAM /
registers** are tiny and orders of magnitude faster. Eager PyTorch launches a
separate kernel for every operation, paying a slow HBM round-trip between each
step (for example: unpack INT4 -> write FP16 temp -> read FP16 temp -> matmul,
which measured **3.50x slower** than FP16 in Phase 4).

Triton fuses chained ops into a single GPU kernel that loads data into SRAM
*once*, runs intermediate math in registers, and writes only the final output
back to HBM:

1. ``fused_rmsnorm`` / ``fused_rmsnorm_rope`` — single-pass FP32 RMSNorm and
   split-half RoPE rotation.
2. ``fused_w4a16_matmul`` / ``fused_w8a16_matmul`` — unpack & scale INT4/INT8
   tiles inside SRAM registers with zero temporary FP16 HBM materialization.
3. ``paged_attention_decode`` — online streaming softmax directly over
   scattered 16-token KV blocks with native GQA head mapping.

Note on CPU-only environments
-----------------------------
Importing this package never requires Triton or a CUDA GPU. Reference helpers
run cleanly on CPU and GPU; Triton launchers raise a clear ``RuntimeError`` if
called without CUDA + Triton.
"""

from __future__ import annotations

import torch

try:
    import triton  # noqa: F401

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only installs without triton
    TRITON_AVAILABLE = False

from llm_engine.kernels.paged_decode import (
    paged_attention_decode,
    paged_attention_decode_reference,
)
from llm_engine.kernels.quant_matmul import (
    fused_w4a16_matmul,
    fused_w8a16_matmul,
)
from llm_engine.kernels.rmsnorm_rope import (
    fused_rmsnorm,
    fused_rmsnorm_rope,
    rmsnorm_reference,
    rmsnorm_rope_reference,
)


def triton_cuda_available() -> bool:
    """Return ``True`` when both Triton and a CUDA GPU are available."""
    return TRITON_AVAILABLE and torch.cuda.is_available()


__all__ = [
    "TRITON_AVAILABLE",
    "fused_rmsnorm",
    "fused_rmsnorm_rope",
    "fused_w4a16_matmul",
    "fused_w8a16_matmul",
    "paged_attention_decode",
    "paged_attention_decode_reference",
    "rmsnorm_reference",
    "rmsnorm_rope_reference",
    "triton_cuda_available",
]
