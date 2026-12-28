"""Educational from-scratch LLM inference & quantization engine.

Phase 1 (verified):
    - ``ModelConfig`` — validated dataclass parsed from ``config.json``.
    - ``inspect_checkpoint`` / ``load_weights`` — raw ``.safetensors`` auditing.
    - ``RMSNorm``, ``RotaryEmbedding``, ``GroupedQueryAttention``, ``SwiGLU``,
      ``DecoderLayer``, and ``Qwen2Model`` — pure-PyTorch decoder with
      ``0.000e+00`` FP32 logit parity on ``Qwen/Qwen2.5-0.5B``.

Phases 2–5 (interface scaffolds gated behind verification milestones):
    - ``llm_engine.kv_cache`` — pre-allocated KV cache & Prefill/Decode split.
    - ``llm_engine.paged_attention`` — 16-token virtual KV blocks & scheduler.
    - ``llm_engine.quantize`` — per-channel INT8 & group-wise INT4 weights.
    - ``llm_engine.kernels`` — custom fused Triton GPU kernels.
"""

from llm_engine.config import ModelConfig
from llm_engine.layers import (
    DecoderLayer,
    GroupedQueryAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
)
from llm_engine.model import Qwen2Model
from llm_engine.weights import inspect_checkpoint, load_weights

__all__ = [
    "DecoderLayer",
    "GroupedQueryAttention",
    "ModelConfig",
    "Qwen2Model",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLU",
    "inspect_checkpoint",
    "load_weights",
]
