"""Phase 2 scaffold: Pre-allocated KV cache & Prefill/Decode split.

Why does this module exist?
---------------------------
In Phase 1's ``Qwen2Model.generate_naive()``, generating token ``N`` re-runs the
entire prompt *and* all previously generated tokens through all 24 layers.
Because of the causal mask, tokens ``0..N-1`` can never attend to token ``N``—so
their Key (``K``) and Value (``V``) vectors never change!

Recomputing them turns generation into ``O(N^2)`` work. Splitting inference into
two phases fixes that:

1. **Prefill:** Run the whole prompt once in parallel (compute-bound matmuls)
   and write ``K, V`` slices ``[0 : prompt_len]`` into pre-allocated tensors.
   Measured by **TTFT** (*Time To First Token*).
2. **Decode:** Feed only **1 new token** per step (memory-bandwidth-bound),
   append its single ``K, V`` row, and attend over the cached prefix.
   Measured by **TPOT** (*Time Per Output Token*).

Gate (Phase 2):
    Exact token-for-token output parity against Phase 1's ``generate_naive()``
    AND a measured 5x–10x decode speedup logged in ``BENCHMARKS.md``.
"""

from __future__ import annotations

import torch

from llm_engine.config import ModelConfig

_GATE_MSG = "Phase 2 — gated behind Milestone 1 approval & Milestone 2 execution."


class KVCache:
    """Pre-allocated per-layer Key/Value tensor store.

    Expected tensor shape per layer::

        [batch_size, num_key_value_heads, max_seq_len, head_dim]

    On ``Qwen2.5-0.5B`` (24 layers, 2 KV heads, head_dim 64), storing both K and
    V consumes only ``12,288 bytes (12 KB)`` per token in BF16/FP16 thanks to GQA.
    """

    def __init__(
        self,
        config: ModelConfig,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.config = config
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.device = torch.device(device)
        raise NotImplementedError(_GATE_MSG)

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V tokens at ``start_pos`` and return active prefix slices."""
        raise NotImplementedError(_GATE_MSG)

    def reset(self) -> None:
        """Zero cursor state so the pre-allocated buffers can be reused."""
        raise NotImplementedError(_GATE_MSG)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Select the next token ID via greedy argmax or temperature + top-p sampling.

    - ``temperature == 0.0``: deterministic greedy selection (``argmax``).
    - ``temperature > 0.0``: divide logits by ``temperature``, apply softmax,
      retain only the smallest nucleus of tokens whose cumulative probability
      meets ``top_p``, renormalize, and draw with ``torch.multinomial``.
    """
    raise NotImplementedError(_GATE_MSG)
