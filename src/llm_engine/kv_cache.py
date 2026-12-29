"""Phase 2: Pre-allocated KV cache & Prefill/Decode sampling utilities.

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

import math

import torch
import torch.nn.functional as F

from llm_engine.config import ModelConfig

_MIN_TEMPERATURE = 1e-6


class KVCache:
    """Pre-allocated per-layer Key/Value tensor store.

    Tensor layout per layer::

        [batch_size, num_key_value_heads, max_seq_len, head_dim]

    On ``Qwen2.5-0.5B`` (24 layers, 2 KV heads, head_dim 64), storing both K and
    V consumes only ``12,288 bytes (12 KB)`` per token in BF16/FP16 thanks to GQA
    (``24,576 bytes / 24 KB`` per token in FP32).

    Why pre-allocate instead of calling ``torch.cat`` every step?
        Repeated concatenation allocates a brand-new buffer and copies the entire
        prefix on every decode token (``O(N^2)`` memory traffic). Writing into a
        fixed slice ``[:, :, start_pos:end_pos, :]`` and returning a zero-copy
        prefix view ``[:, :, :end_pos, :]`` keeps updates ``O(1)``.
    """

    def __init__(
        self,
        config: ModelConfig,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}.")

        self.config = config
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        cache_shape = (batch_size, self.num_kv_heads, max_seq_len, self.head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.empty(cache_shape, dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty(cache_shape, dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        # Track sequence cursor independently per layer so out-of-order updates,
        # gaps, and accidental overwrites without reset() fail loudly.
        self._layer_seq_lens: list[int] = [0] * self.num_layers

    @property
    def seq_len(self) -> int:
        """Number of contiguous tokens populated across all layers."""
        return min(self._layer_seq_lens)

    @property
    def is_synced(self) -> bool:
        """True when every layer holds the same number of populated tokens."""
        return min(self._layer_seq_lens) == max(self._layer_seq_lens)

    def layer_seq_len(self, layer_idx: int) -> int:
        """Return the number of tokens populated in ``layer_idx``."""
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(
                f"layer_idx out of range: expected [0, {self.num_layers - 1}], got {layer_idx}."
            )
        return self._layer_seq_lens[layer_idx]

    @property
    def memory_bytes(self) -> int:
        """Total pre-allocated bytes held by both K and V buffers."""
        return sum(t.numel() * t.element_size() for t in self.k_cache) + sum(
            t.numel() * t.element_size() for t in self.v_cache
        )

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V tokens contiguously at ``start_pos`` and return prefix views."""
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(
                f"layer_idx out of range: expected [0, {self.num_layers - 1}], got {layer_idx}."
            )
        if k_new.shape != v_new.shape:
            raise ValueError(
                f"k_new shape {tuple(k_new.shape)} != v_new shape {tuple(v_new.shape)}."
            )
        if k_new.ndim != 4:
            raise ValueError(
                f"Expected 4D tensors [B, H_kv, S, D], got {k_new.ndim}D shape {tuple(k_new.shape)}."
            )
        expected_bhd = (self.batch_size, self.num_kv_heads, self.head_dim)
        actual_bhd = (k_new.shape[0], k_new.shape[1], k_new.shape[3])
        if actual_bhd != expected_bhd:
            raise ValueError(
                f"Cache shape mismatch (B, H_kv, D): expected {expected_bhd}, got {actual_bhd}."
            )

        layer_k = self.k_cache[layer_idx]
        layer_v = self.v_cache[layer_idx]
        if k_new.dtype != self.dtype or v_new.dtype != self.dtype:
            raise ValueError(
                f"KV cache dtype mismatch at layer {layer_idx}: cache={self.dtype}, "
                f"k_new={k_new.dtype}, v_new={v_new.dtype}."
            )
        if k_new.device != layer_k.device or v_new.device != layer_v.device:
            raise ValueError(
                f"KV cache device mismatch at layer {layer_idx}: cache={layer_k.device}, "
                f"k_new={k_new.device}, v_new={v_new.device}."
            )

        new_len = k_new.shape[2]
        end_pos = start_pos + new_len
        if start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {start_pos}.")
        expected_start = self._layer_seq_lens[layer_idx]
        if start_pos != expected_start:
            raise ValueError(
                f"Non-contiguous KV cache write at layer {layer_idx}: "
                f"expected start_pos={expected_start}, got {start_pos}. "
                "Call reset() before starting a new sequence."
            )
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow at layer {layer_idx}: start_pos={start_pos} + "
                f"new_len={new_len} = {end_pos} > max_seq_len={self.max_seq_len}."
            )

        layer_k[:, :, start_pos:end_pos, :] = k_new
        layer_v[:, :, start_pos:end_pos, :] = v_new
        self._layer_seq_lens[layer_idx] = end_pos

        return layer_k[:, :, :end_pos, :], layer_v[:, :, :end_pos, :]

    def reset(self, zero_buffers: bool = False) -> None:
        """Reset all layer cursors so the pre-allocated buffers can be reused."""
        self._layer_seq_lens = [0] * self.num_layers
        if zero_buffers:
            for k_buf, v_buf in zip(self.k_cache, self.v_cache):
                k_buf.zero_()
                v_buf.zero_()


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select the next token ID via greedy argmax or temperature + top-p sampling.

    - ``temperature == 0.0`` (or ``< 1e-6``): deterministic greedy ``argmax``
      (collapsing ultra-small temperatures avoids FP32 division overflow).
    - ``temperature >= 1e-6``: subtract per-row max in FP32, compute softmax on
      ``shifted / temperature``, retain only the smallest nucleus of tokens whose
      cumulative probability reaches ``top_p`` (always keeping top-1),
      renormalize, and draw with ``torch.multinomial``.
    """
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    elif logits.ndim != 2:
        raise ValueError(
            f"Expected logits of shape [B, V] or [B, S, V], got {tuple(logits.shape)}."
        )

    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}.")
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be finite and in (0.0, 1.0], got {top_p}.")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain NaN or Inf values.")

    if temperature < _MIN_TEMPERATURE:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits_fp32 = logits.to(torch.float32)
    shifted = logits_fp32 - logits_fp32.max(dim=-1, keepdim=True).values
    probs = F.softmax(shifted / temperature, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Mask tokens strictly *after* cumulative mass reaches top_p so token 0
        # is never dropped even if its probability already exceeds top_p.
        remove_mask = (cumulative_probs - sorted_probs) >= top_p
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled_idx = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return sorted_indices.gather(dim=-1, index=sampled_idx)

    return torch.multinomial(probs, num_samples=1, generator=generator)
