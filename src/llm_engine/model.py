"""Full pure-PyTorch Qwen2 decoder model and naive generation baseline.

End-to-end forward flow
-----------------------
::

    input_ids [B, S]
        -> embed_tokens         [B, S, hidden_size]
        -> DecoderLayer x L     [B, S, hidden_size]   (shared RoPE + causal mask)
        -> final RMSNorm        [B, S, hidden_size]
        -> tied lm_head         [B, S, vocab_size]    (unnormalized logits)

Why keep ``generate_naive`` after Phase 1?
------------------------------------------
``generate_naive`` recomputes the entire prefix from token ``0`` on every step
(``O(N^2)`` work). It is intentionally slow—and serves as the rock-solid
token-for-token correctness and speedup baseline for Phase 2's KV cache.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from llm_engine.config import ModelConfig
from llm_engine.kv_cache import KVCache, sample_next_token
from llm_engine.layers import DecoderLayer, RMSNorm, RotaryEmbedding
from llm_engine.weights import load_weights

if TYPE_CHECKING:
    from llm_engine.paged_attention import PagedAttentionContext


def build_causal_mask(
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    start_pos: int = 0,
) -> torch.Tensor:
    """Create an additive causal attention mask ``[1, 1, seq_len, start_pos + seq_len]``.

    Positions strictly above the shifted diagonal ``start_pos + 1`` hold ``-inf``
    so ``softmax`` assigns *exactly* ``0.0`` attention weight to future tokens.
    """
    total_len = start_pos + seq_len
    mask = torch.full((seq_len, total_len), float("-inf"), dtype=dtype, device=device)
    return mask.triu(diagonal=start_pos + 1).unsqueeze(0).unsqueeze(0)


class Qwen2Model(nn.Module):
    """From-scratch Qwen2 causal language model (Phase 1 + Phase 2 KV cache)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, rope_theta=config.rope_theta)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Compute next-token logits ``[batch, seq_len (or 1), vocab_size]``."""
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected input_ids of shape [batch, seq_len], got {tuple(input_ids.shape)}."
            )
        bsz, seq_len = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(
                    start_pos, start_pos + seq_len, device=input_ids.device, dtype=torch.long
                )
                .unsqueeze(0)
                .expand(bsz, -1)
            )

        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(position_ids, dtype=hidden_states.dtype)
        attention_mask = (
            build_causal_mask(
                seq_len,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
                start_pos=start_pos,
            )
            if seq_len > 1
            else None
        )

        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                position_embeddings,
                attention_mask,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                start_pos=start_pos,
            )

        if last_token_only:
            hidden_states = hidden_states[:, -1:, :]

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits

    def load_weights_dict(self, weights: dict[str, torch.Tensor]) -> None:
        """Explicitly bind validated checkpoint tensors with strict 1:1 accounting.

        Why avoid blind ``load_state_dict(..., strict=False)``?
            Popping each key manually guarantees zero silently dropped checkpoint
            tensors and zero uninitialized model weights. Note also the classic
            weight-tying trap: assigning a new ``nn.Parameter`` to
            ``embed_tokens.weight`` leaves ``lm_head.weight`` pointing at the old
            random tensor unless we explicitly re-tie it afterwards.
        """
        remaining = dict(weights)
        loaded_params: set[int] = set()

        def take(key: str, expected_shape: tuple[int, ...]) -> nn.Parameter:
            if key not in remaining:
                raise KeyError(f"Missing expected weight tensor: {key}")
            tensor = remaining.pop(key)
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {tuple(tensor.shape)}, "
                    f"expected {expected_shape}"
                )
            param = nn.Parameter(tensor, requires_grad=False)
            loaded_params.add(id(param))
            return param

        cfg = self.config
        self.embed_tokens.weight = take(
            "model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size)
        )
        self.norm.weight = take("model.norm.weight", (cfg.hidden_size,))

        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}"
            layer.input_layernorm.weight = take(
                f"{prefix}.input_layernorm.weight", (cfg.hidden_size,)
            )
            layer.self_attn.q_proj.weight = take(
                f"{prefix}.self_attn.q_proj.weight", (cfg.hidden_size, cfg.hidden_size)
            )
            layer.self_attn.q_proj.bias = take(
                f"{prefix}.self_attn.q_proj.bias", (cfg.hidden_size,)
            )
            layer.self_attn.k_proj.weight = take(
                f"{prefix}.self_attn.k_proj.weight", (cfg.kv_dim, cfg.hidden_size)
            )
            layer.self_attn.k_proj.bias = take(
                f"{prefix}.self_attn.k_proj.bias", (cfg.kv_dim,)
            )
            layer.self_attn.v_proj.weight = take(
                f"{prefix}.self_attn.v_proj.weight", (cfg.kv_dim, cfg.hidden_size)
            )
            layer.self_attn.v_proj.bias = take(
                f"{prefix}.self_attn.v_proj.bias", (cfg.kv_dim,)
            )
            layer.self_attn.o_proj.weight = take(
                f"{prefix}.self_attn.o_proj.weight", (cfg.hidden_size, cfg.hidden_size)
            )
            layer.post_attention_layernorm.weight = take(
                f"{prefix}.post_attention_layernorm.weight", (cfg.hidden_size,)
            )
            layer.mlp.gate_proj.weight = take(
                f"{prefix}.mlp.gate_proj.weight", (cfg.intermediate_size, cfg.hidden_size)
            )
            layer.mlp.up_proj.weight = take(
                f"{prefix}.mlp.up_proj.weight", (cfg.intermediate_size, cfg.hidden_size)
            )
            layer.mlp.down_proj.weight = take(
                f"{prefix}.mlp.down_proj.weight", (cfg.hidden_size, cfg.intermediate_size)
            )

        if "lm_head.weight" in remaining:
            self.lm_head.weight = take(
                "lm_head.weight", (cfg.vocab_size, cfg.hidden_size)
            )
        elif cfg.tie_word_embeddings:
            # Re-tie after replacing embed_tokens.weight so lm_head never keeps random init.
            self.lm_head.weight = self.embed_tokens.weight
        else:
            raise KeyError("Missing required 'lm_head.weight' (tie_word_embeddings=False).")

        if remaining:
            raise ValueError(f"Unconsumed checkpoint keys: {sorted(remaining)}")

        uninitialized = [
            name for name, param in self.named_parameters() if id(param) not in loaded_params
        ]
        if uninitialized:
            raise RuntimeError(f"Model parameters were not loaded: {uninitialized}")

    @classmethod
    def from_pretrained_dir(
        cls,
        model_dir: str | Path,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> "Qwen2Model":
        """Construct ``Qwen2Model`` and load validated weights from ``model_dir``."""
        config = ModelConfig.from_json(model_dir)
        weights = load_weights(model_dir, config, dtype=dtype, device=device)
        model = cls(config)
        # Move rotary buffer to target device while keeping inv_freq strictly FP32.
        model.rotary_emb.to(device=device)
        model.load_weights_dict(weights)
        model.eval()
        return model

    @torch.inference_mode()
    def generate_naive(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy full-recompute generation baseline (zero KV cache, ``O(N^2)``)."""
        generated = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(generated)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
        return generated

    def _validate_kv_cache(
        self,
        kv_cache: KVCache,
        batch_size: int,
        required_len: int,
        input_device: torch.device,
    ) -> None:
        model_dtype = self.embed_tokens.weight.dtype
        model_device = self.embed_tokens.weight.device
        cache_device = kv_cache.k_cache[0].device

        if input_device != model_device:
            raise ValueError(
                f"input device ({input_device}) does not match model device ({model_device})."
            )
        if kv_cache.dtype != model_dtype:
            raise ValueError(
                f"KVCache dtype mismatch: cache has {kv_cache.dtype}, model uses {model_dtype}."
            )
        if cache_device != model_device:
            raise ValueError(
                f"KVCache device mismatch: cache is on {cache_device}, model is on {model_device}."
            )
        if kv_cache.batch_size != batch_size or kv_cache.max_seq_len < required_len:
            raise ValueError(
                f"Provided kv_cache (batch={kv_cache.batch_size}, max_seq_len={kv_cache.max_seq_len}) "
                f"cannot hold (batch={batch_size}, total_len={required_len})."
            )

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        kv_cache: KVCache,
    ) -> torch.Tensor:
        """Phase 2 Prefill: process the full prompt once and populate ``kv_cache``."""
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError(
                f"Expected non-empty input_ids of shape [batch, seq_len], got {tuple(input_ids.shape)}."
            )
        self._validate_kv_cache(
            kv_cache, input_ids.shape[0], input_ids.shape[1], input_ids.device
        )
        kv_cache.reset()
        return self.forward(
            input_ids,
            kv_cache=kv_cache,
            start_pos=0,
            last_token_only=True,
        )

    @torch.inference_mode()
    def decode_step(
        self,
        next_token_id: torch.Tensor,
        kv_cache: KVCache,
    ) -> torch.Tensor:
        """Phase 2 Decode: advance generation by exactly 1 token using ``kv_cache``."""
        if next_token_id.ndim != 2 or next_token_id.shape[1] != 1:
            raise ValueError(
                f"Expected next_token_id of shape [batch, 1], got {tuple(next_token_id.shape)}."
            )
        if not kv_cache.is_synced:
            raise ValueError(
                f"KVCache layers are out of sync: {kv_cache._layer_seq_lens}."
            )
        if kv_cache.seq_len == 0:
            raise ValueError(
                "Cannot call decode_step() on an empty KVCache (seq_len == 0). "
                "Call prefill() first."
            )
        self._validate_kv_cache(
            kv_cache, next_token_id.shape[0], kv_cache.seq_len + 1, next_token_id.device
        )
        return self.forward(
            next_token_id,
            kv_cache=kv_cache,
            start_pos=kv_cache.seq_len,
            last_token_only=True,
        )

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Generate tokens with Prefill/Decode split, KV caching, and sampling."""
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected input_ids of shape [batch, seq_len], got {tuple(input_ids.shape)}."
            )
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
        if max_new_tokens == 0:
            return input_ids.clone()

        bsz, prompt_len = input_ids.shape
        total_len = prompt_len + max_new_tokens
        if kv_cache is None:
            kv_cache = KVCache(
                self.config,
                batch_size=bsz,
                max_seq_len=total_len,
                dtype=self.embed_tokens.weight.dtype,
                device=input_ids.device,
            )
        else:
            self._validate_kv_cache(kv_cache, bsz, total_len, input_ids.device)

        logits = self.prefill(input_ids, kv_cache)
        next_token = sample_next_token(
            logits, temperature=temperature, top_p=top_p, generator=generator
        )
        generated_tokens: list[torch.Tensor] = [next_token]

        if not (eos_token_id is not None and torch.all(next_token == eos_token_id)):
            for _ in range(max_new_tokens - 1):
                logits = self.decode_step(next_token, kv_cache)
                next_token = sample_next_token(
                    logits, temperature=temperature, top_p=top_p, generator=generator
                )
                generated_tokens.append(next_token)
                if eos_token_id is not None and torch.all(next_token == eos_token_id):
                    break

        return torch.cat([input_ids, *generated_tokens], dim=1)

    @torch.inference_mode()
    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        paged_ctx: PagedAttentionContext,
    ) -> torch.Tensor:
        """Phase 3 batched forward pass over packed ragged requests ``[1, T]``.

        Returns one logit row per active request: ``[num_requests, vocab_size]``.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"Expected packed input_ids of shape [1, total_tokens], got {tuple(input_ids.shape)}."
            )
        if position_ids.shape != input_ids.shape:
            raise ValueError(
                f"position_ids shape {tuple(position_ids.shape)} != input_ids shape {tuple(input_ids.shape)}."
            )

        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(position_ids, dtype=hidden_states.dtype)

        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer.forward_paged(
                hidden_states, position_embeddings, paged_ctx, layer_idx
            )

        last_indices = [req.token_offset + req.query_len - 1 for req in paged_ctx.requests]
        last_hidden = hidden_states[0, last_indices, :]
        last_hidden = self.norm(last_hidden)
        return self.lm_head(last_hidden)
