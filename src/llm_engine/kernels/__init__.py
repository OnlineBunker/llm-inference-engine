"""Phase 5 scaffold: Custom fused Triton GPU kernels.

Why does this package exist?
----------------------------
On a modern GPU, **HBM** (main VRAM) is large but slow, while on-chip **SRAM /
registers** are tiny but orders of magnitude faster. Eager PyTorch launches a
separate kernel for every operation, paying a slow HBM round-trip between each
step (for example: unpack INT4 -> write FP16 temp -> read FP16 temp -> matmul).

Triton lets us fuse chained ops into a single GPU kernel that loads data into
SRAM *once*, runs intermediate math in registers, and writes only the final
output back to HBM.

Planned kernels:
1. ``fused_rmsnorm_rope`` — single-pass RMSNorm + split-half RoPE rotation.
2. ``fused_w4a16_matmul`` — unpack & scale INT4/INT8 tiles in registers during
   matrix-vector decode so compression turns into real speedup.
3. ``paged_attention_decode`` — gather scattered 16-token KV blocks via the
   block table without copying into a contiguous buffer.

Gate (Phase 5, requires CUDA GPU):
    Beat the Phase 4 eager PyTorch baseline in both tokens/sec and achieved
    HBM bandwidth (GB/s vs. theoretical GPU peak) logged in ``BENCHMARKS.md``.
"""

from __future__ import annotations

import torch

_GATE_MSG = "Phase 5 — requires CUDA GPU and Milestone 4 verification."


def fused_rmsnorm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply RMSNorm followed by RoPE rotation in a single fused Triton launch."""
    raise NotImplementedError(_GATE_MSG)


def fused_w4a16_matmul(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Multiply FP16 activations by packed INT4 weights fused in GPU SRAM."""
    raise NotImplementedError(_GATE_MSG)


def paged_attention_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> torch.Tensor:
    """Compute decode attention directly over non-contiguous 16-token KV blocks."""
    raise NotImplementedError(_GATE_MSG)


__all__ = [
    "fused_rmsnorm_rope",
    "fused_w4a16_matmul",
    "paged_attention_decode",
]
