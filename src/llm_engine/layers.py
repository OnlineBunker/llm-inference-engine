"""Pure-PyTorch transformer building blocks for Qwen2.

How to read this file from first principles
------------------------------------------
Every modern decoder-only LLM (Qwen2, Llama 3, Mistral, Gemma) repeats the same
small set of mathematical primitives dozens of times:

1. **``RMSNorm``** — Keeps vector magnitudes steady across 24–80 stacked layers.
   Always squares & averages in FP32 so half-precision activations never overflow.
2. **``RotaryEmbedding`` (RoPE)** — Encodes word order by rotating query/key
   pairs like 2D clock hands. Dot products depend only on *relative* distance.
3. **``GroupedQueryAttention`` (GQA)** — Lets many query heads share fewer K/V
   heads, shrinking KV-cache RAM by ``num_attention_heads / num_key_value_heads``
   (7x on ``Qwen2.5-0.5B``).
4. **``SwiGLU``** — Per-token gated feed-forward network where learned factual
   associations live, expanding ``hidden_size`` to ``intermediate_size`` and back.
5. **``DecoderLayer``** — Combines pre-norm attention and pre-norm SwiGLU along
   a residual highway (``x = x + sublayer(norm(x))``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_engine.config import ModelConfig

if TYPE_CHECKING:
    from llm_engine.kv_cache import KVCache
    from llm_engine.paged_attention import PagedAttentionContext


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with mandatory FP32 upcasting.

    Why upcast to FP32?
        FP16 tops out at ``65,504``. Squaring a hidden activation of just ``256``
        overflows to ``inf`` and turns the entire layer into ``0`` / ``NaN``.
        Computing variance and ``rsqrt`` in FP32 keeps magnitudes numerically safe
        before casting back to the input dtype and applying learned weights.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight * x_normed.to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Apply the 90-degree half-split rotation used by NeoX / Qwen2 RoPE.

    For a head vector split into ``[x1, x2]``, returns ``[-x2, x1]`` so that
    ``x * cos + rotate_half(x) * sin`` performs a standard 2D plane rotation on
    every paired coordinate ``(x1[i], x2[i])``.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate query and key vectors according to their token positions.

    Why are ``V`` vectors *not* rotated? Only the dot product ``Q @ K^T`` needs
    relative-position geometry; Values carry semantic content to be blended.

    Args:
        q: ``[batch, num_heads, seq_len, head_dim]``
        k: ``[batch, num_kv_heads, seq_len, head_dim]``
        cos: ``[batch, seq_len, head_dim]``
        sin: ``[batch, seq_len, head_dim]``
    """
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    """Precomputed FP32 inverse frequencies for split-half RoPE.

    Low dimension pairs spin fast (capturing local syntax like adjacent tokens);
    high dimension pairs spin slowly (capturing long-range document structure).
    """

    def __init__(self, head_dim: int, rope_theta: float = 1000000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        inv_freq = self._build_inv_freq(head_dim, rope_theta)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _build_inv_freq(
        head_dim: int,
        rope_theta: float,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        exponent = torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim
        return 1.0 / (rope_theta ** exponent)

    def _apply(self, fn, recurse: bool = True):
        # Preserve FP32 inverse frequencies even if a caller casts model.to(bf16/fp16).
        # Shrinking inv_freq to 16-bit destroys angle resolution at high positions.
        super()._apply(fn, recurse=recurse)
        self.inv_freq = self._build_inv_freq(
            self.head_dim, self.rope_theta, device=self.inv_freq.device
        )
        return self

    @torch.no_grad()
    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(cos, sin)`` rotation tables for explicit ``position_ids``."""
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = torch.matmul(inv_freq_expanded, position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=dtype)
        sin = emb.sin().to(dtype=dtype)
        return cos, sin


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Broadcast KV heads ``[B, H_kv, S, D] -> [B, H_kv * n_rep, S, D]``.

    Uses ``expand()`` to avoid duplicating data prior to the final contiguous
    reshape needed by matrix multiplication.
    """
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    """Qwen2 Grouped-Query Attention with QKV biases and manual causal SDPA.

    Why compute attention explicitly instead of calling a fused black box?
    Writing out ``q @ k.T * scaling + mask -> fp32 softmax -> @ v`` makes every
    intermediate tensor shape visible for learning and guarantees easy debugging
    when comparing layer-by-layer parity against the test oracle.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.kv_dim, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.kv_dim, bias=True)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Rotate Q and K *before* caching so stored keys already carry their
        # exact absolute positions when future decode steps attend to them.
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            if layer_idx is None:
                raise ValueError("layer_idx must be provided when kv_cache is not None.")
            k, v = kv_cache.update(layer_idx, k, v, start_pos=start_pos)

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # Always compute softmax in FP32 so exponentiating logits stays stable.
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_probs, v)

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.hidden_size)
        return self.o_proj(attn_output)

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        paged_ctx: PagedAttentionContext,
        layer_idx: int,
    ) -> torch.Tensor:
        """Batched paged attention over packed ragged request slices ``[1, T, H]``.

        Linear projections (``Q/K/V/O``) and RoPE run *once* across all packed
        tokens in the iteration, while each request writes and gathers strictly
        its own non-contiguous 16-token KV blocks.
        """
        _, total_tokens, _ = hidden_states.shape
        q = (
            self.q_proj(hidden_states)
            .view(1, total_tokens, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden_states)
            .view(1, total_tokens, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(1, total_tokens, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_out = torch.empty(
            (1, self.num_heads, total_tokens, self.head_dim),
            dtype=q.dtype,
            device=q.device,
        )

        pool = paged_ctx.block_pool
        for req in paged_ctx.requests:
            sl = slice(req.token_offset, req.token_offset + req.query_len)
            pool.write_tokens(
                layer_idx,
                req.block_table,
                req.start_pos,
                k[0, :, sl, :],
                v[0, :, sl, :],
            )
            total_len = req.start_pos + req.query_len
            k_full, v_full = pool.read_prefix(layer_idx, req.block_table, total_len)
            k_full = repeat_kv(k_full, self.num_kv_groups)
            v_full = repeat_kv(v_full, self.num_kv_groups)

            q_r = q[:, :, sl, :]
            scores = torch.matmul(q_r, k_full.transpose(-2, -1)) * self.scaling
            if req.query_len > 1:
                mask = (
                    torch.full(
                        (req.query_len, total_len),
                        float("-inf"),
                        dtype=q_r.dtype,
                        device=q_r.device,
                    )
                    .triu(diagonal=req.start_pos + 1)
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
                scores = scores + mask

            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_r.dtype)
            attn_out[:, :, sl, :] = torch.matmul(probs, v_full)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(1, total_tokens, self.hidden_size)
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network (``down(SiLU(gate(x)) * up(x))``).

    While attention mixes information *across* tokens, SwiGLU acts independently
    on each token—expanding to ``intermediate_size`` so a smooth multiplicative
    gate (``SiLU(gate)``) can selectively activate stored features.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Pre-norm Qwen2 decoder block along a continuous residual highway.

    Normalizing *before* each sublayer (pre-norm) and adding its output back to
    the untouched ``residual`` stream lets information flow cleanly across dozens
    of layers without exploding or vanishing activations.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            position_embeddings,
            attention_mask,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            start_pos=start_pos,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        paged_ctx: PagedAttentionContext,
        layer_idx: int,
    ) -> torch.Tensor:
        """Execute one decoder layer across packed ragged paged-attention tokens."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn.forward_paged(
            hidden_states,
            position_embeddings,
            paged_ctx,
            layer_idx,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states
