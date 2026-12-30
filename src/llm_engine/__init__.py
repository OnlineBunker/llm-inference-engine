"""Educational from-scratch LLM inference & quantization engine.

Phases 1–4 (implemented):
    - ``ModelConfig`` — validated dataclass parsed from ``config.json``.
    - ``inspect_checkpoint`` / ``load_weights`` — raw ``.safetensors`` auditing.
    - ``RMSNorm``, ``RotaryEmbedding``, ``GroupedQueryAttention``, ``SwiGLU``,
      ``DecoderLayer``, and ``Qwen2Model`` — pure-PyTorch decoder with
      ``0.000e+00`` FP32 logit parity on ``Qwen/Qwen2.5-0.5B``.
    - ``KVCache`` and ``sample_next_token`` — pre-allocated KV cache,
      Prefill/Decode split, and greedy / temperature / top-p sampling.
    - ``BlockTable``, ``KVBlockPool``, ``ContinuousBatchingScheduler``,
      ``PagedAttentionContext``, ``ServingStats``, and ``run_static_batching``
      — 16-token virtual KV paging & iteration-level continuous batching.
    - ``QuantizedLinearINT8``, ``QuantizedLinearINT4``, ``quantize_model``,
      ``measure_model_memory``, ``MemoryReport``, and ``compute_perplexity``
      — from-scratch per-channel INT8 & packed group-wise INT4 quantization.

Phase 5 (interface scaffold gated behind Milestone 4 verification):
    - ``llm_engine.kernels`` — custom fused Triton GPU kernels.
"""

from llm_engine.config import ModelConfig
from llm_engine.kv_cache import KVCache, sample_next_token
from llm_engine.layers import (
    DecoderLayer,
    GroupedQueryAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
)
from llm_engine.model import Qwen2Model
from llm_engine.paged_attention import (
    BlockTable,
    ContinuousBatchingScheduler,
    KVBlockPool,
    PagedAttentionContext,
    ServingStats,
    run_static_batching,
)
from llm_engine.quantize import (
    MemoryReport,
    QuantizedLinearINT4,
    QuantizedLinearINT8,
    compute_perplexity,
    dequantize_groupwise_int4,
    dequantize_per_channel_int8,
    measure_model_memory,
    pack_int4,
    quantize_groupwise_int4,
    quantize_model,
    quantize_per_channel_int8,
    set_triton_enabled,
    unpack_int4,
)
from llm_engine.weights import inspect_checkpoint, load_weights

__all__ = [
    "BlockTable",
    "ContinuousBatchingScheduler",
    "DecoderLayer",
    "GroupedQueryAttention",
    "KVBlockPool",
    "KVCache",
    "MemoryReport",
    "ModelConfig",
    "PagedAttentionContext",
    "QuantizedLinearINT4",
    "QuantizedLinearINT8",
    "Qwen2Model",
    "RMSNorm",
    "RotaryEmbedding",
    "ServingStats",
    "SwiGLU",
    "compute_perplexity",
    "dequantize_groupwise_int4",
    "dequantize_per_channel_int8",
    "inspect_checkpoint",
    "load_weights",
    "measure_model_memory",
    "pack_int4",
    "quantize_groupwise_int4",
    "quantize_model",
    "quantize_per_channel_int8",
    "run_static_batching",
    "sample_next_token",
    "set_triton_enabled",
    "unpack_int4",
]
