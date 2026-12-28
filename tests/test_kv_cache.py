"""Milestone 2 verification suite: KVCache unit tests, exact parity, and >=5x speedup gate."""

from __future__ import annotations

from pathlib import Path
import time

import pytest
import torch

from llm_engine.config import ModelConfig
from llm_engine.kv_cache import KVCache, sample_next_token
from llm_engine.model import Qwen2Model

MODEL_REPO_ID = "Qwen/Qwen2.5-0.5B"
PARITY_TOL = 1e-4

PARITY_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "Explain in one sentence why 2 + 2 = 4:",
]

SPEEDUP_SEED_TEXT = (
    "Modern autoregressive language models generate text one token at a time. "
    "Without a key-value cache, each decode step recomputes attention keys and "
    "values for every preceding token across every transformer layer, resulting "
    "in quadratic work as sequence length grows. By splitting inference into a "
    "parallel prefill phase and a single-token decode phase backed by a "
    "pre-allocated KV cache, previously computed keys and values are reused "
    "directly from memory. "
)


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        model_type="qwen2",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )


def test_kv_cache_allocation_bounds_and_reset() -> None:
    cfg = _tiny_config()
    cache = KVCache(cfg, batch_size=2, max_seq_len=12, dtype=torch.float32, device="cpu")

    # 2 (K, V) * 2 layers * 2 batch * 2 kv_heads * 12 max_len * 8 head_dim * 4 bytes
    expected_bytes = 2 * 2 * 2 * 2 * 12 * 8 * 4
    assert cache.memory_bytes == expected_bytes
    assert cache.seq_len == 0

    k0 = torch.randn(2, 2, 4, 8)
    v0 = torch.randn(2, 2, 4, 8)
    k_view, v_view = cache.update(0, k0, v0, start_pos=0)
    assert k_view.shape == (2, 2, 4, 8)
    assert v_view.shape == (2, 2, 4, 8)
    assert torch.equal(k_view, k0)
    assert cache.seq_len == 0  # advances only after the final layer updates

    cache.update(1, k0, v0, start_pos=0)
    assert cache.seq_len == 4

    # Returned slices are zero-copy views into the pre-allocated storage.
    assert k_view.data_ptr() == cache.k_cache[0].data_ptr()

    with pytest.raises(ValueError, match="layer_idx out of range"):
        cache.update(2, k0, v0, start_pos=0)
    with pytest.raises(ValueError, match="overflow"):
        cache.update(0, torch.randn(2, 2, 9, 8), torch.randn(2, 2, 9, 8), start_pos=4)
    with pytest.raises(ValueError, match="start_pos must be non-negative"):
        cache.update(0, k0, v0, start_pos=-1)
    with pytest.raises(ValueError, match="shape mismatch"):
        cache.update(0, torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8), start_pos=0)

    cache.reset(zero_buffers=True)
    assert cache.seq_len == 0
    assert torch.count_nonzero(cache.k_cache[0]).item() == 0


@torch.inference_mode()
def test_kv_cache_prefill_decode_and_chunked_parity_tiny() -> None:
    torch.manual_seed(42)
    cfg = _tiny_config()
    model = Qwen2Model(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))

    full_logits = model(tokens)

    # (a) Prefill [0:5] + single-token decode [5], [6], [7]
    cache = KVCache(cfg, batch_size=2, max_seq_len=16, dtype=torch.float32)
    prefill_logits = model.prefill(tokens[:, :5], cache)
    assert cache.seq_len == 5
    diff_prefill = (prefill_logits - full_logits[:, 4:5, :]).abs().max().item()
    assert diff_prefill < 1e-5

    for pos in range(5, 8):
        step_logits = model.decode_step(tokens[:, pos : pos + 1], cache)
        assert cache.seq_len == pos + 1
        step_diff = (step_logits - full_logits[:, pos : pos + 1, :]).abs().max().item()
        assert step_diff < 1e-5

    # (b) Multi-turn chunked prefill [0:4] then [4:7] then decode [7]
    chunk_cache = KVCache(cfg, batch_size=2, max_seq_len=16, dtype=torch.float32)
    c1 = model.forward(tokens[:, :4], kv_cache=chunk_cache, start_pos=0)
    assert (c1 - full_logits[:, :4, :]).abs().max().item() < 1e-5
    c2 = model.forward(tokens[:, 4:7], kv_cache=chunk_cache, start_pos=4)
    assert (c2 - full_logits[:, 4:7, :]).abs().max().item() < 1e-5
    c3 = model.decode_step(tokens[:, 7:8], chunk_cache)
    assert (c3 - full_logits[:, 7:8, :]).abs().max().item() < 1e-5


def test_sample_next_token_greedy_temperature_and_top_p() -> None:
    logits = torch.tensor([[1.0, 5.0, 2.0, -3.0]])
    assert sample_next_token(logits, temperature=0.0).item() == 1
    assert sample_next_token(logits.unsqueeze(1), temperature=0.0).item() == 1

    with pytest.raises(ValueError, match="temperature"):
        sample_next_token(logits, temperature=-0.5)
    with pytest.raises(ValueError, match="top_p"):
        sample_next_token(logits, temperature=1.0, top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        sample_next_token(logits, temperature=1.0, top_p=1.2)

    # Seeded reproducibility
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    s1 = [sample_next_token(logits, temperature=1.0, top_p=0.95, generator=g1).item() for _ in range(10)]
    s2 = [sample_next_token(logits, temperature=1.0, top_p=0.95, generator=g2).item() for _ in range(10)]
    assert s1 == s2

    # Top-p=0.5 on peaked logits must exclude low-probability tail tokens.
    peaked = torch.tensor([[0.0, 4.0, 3.0, -10.0, -10.0]])
    gen = torch.Generator().manual_seed(7)
    draws = [
        sample_next_token(peaked, temperature=1.0, top_p=0.5, generator=gen).item()
        for _ in range(500)
    ]
    assert set(draws) == {1}  # token 1 alone has >70% probability

    # Even tiny top_p=0.01 must still retain top-1 token without crashing.
    assert sample_next_token(peaked, temperature=1.0, top_p=0.01, generator=gen).item() == 1

    # Higher temperature yields strictly higher diversity than low temperature.
    spread_logits = torch.tensor([[3.0, 2.2, 1.5, 0.8]])
    gen_low = torch.Generator().manual_seed(9)
    gen_high = torch.Generator().manual_seed(9)
    low_draws = [sample_next_token(spread_logits, temperature=0.3, generator=gen_low).item() for _ in range(400)]
    high_draws = [sample_next_token(spread_logits, temperature=2.5, generator=gen_high).item() for _ in range(400)]
    assert len(set(high_draws)) >= len(set(low_draws))
    assert high_draws.count(0) < low_draws.count(0)


@torch.inference_mode()
def test_qwen25_05b_kv_cache_exact_token_and_logit_parity() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model_dir = Path(snapshot_download(repo_id=MODEL_REPO_ID))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = Qwen2Model.from_pretrained_dir(model_dir, dtype=torch.float32, device="cpu")

    print("\n=== Milestone 2 Exact Token Parity (Qwen/Qwen2.5-0.5B, FP32) ===")
    for prompt in PARITY_PROMPTS:
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
        naive_out = model.generate_naive(input_ids, max_new_tokens=16)
        cached_out = model.generate(input_ids, max_new_tokens=16, temperature=0.0)
        label = prompt.replace("\n", "\\n")
        print(f"Prompt {label!r}: exact_match={torch.equal(naive_out, cached_out)}")
        assert torch.equal(naive_out, cached_out), (
            f"Token mismatch for {prompt!r}:\n"
            f"  naive ={naive_out[0].tolist()}\n"
            f"  cached={cached_out[0].tolist()}"
        )

    # Per-step logit parity across 5 decode steps on Prompt 1
    p1_ids = tokenizer(PARITY_PROMPTS[0], return_tensors="pt")["input_ids"]
    cache = KVCache(model.config, batch_size=1, max_seq_len=p1_ids.shape[1] + 6, dtype=torch.float32)
    cur_ids = p1_ids.clone()
    logits_cached = model.prefill(cur_ids, cache)
    logits_naive = model(cur_ids)[:, -1:, :]
    prefill_diff = (logits_cached - logits_naive).abs().max().item()
    assert prefill_diff < PARITY_TOL

    max_step_diff = prefill_diff
    for step in range(1, 6):
        next_tok = torch.argmax(logits_cached[:, -1, :], dim=-1, keepdim=True)
        cur_ids = torch.cat([cur_ids, next_tok], dim=1)
        logits_cached = model.decode_step(next_tok, cache)
        logits_naive = model(cur_ids)[:, -1:, :]
        step_diff = (logits_cached - logits_naive).abs().max().item()
        max_step_diff = max(max_step_diff, step_diff)
        print(f"  Decode step {step}: max_abs_diff={step_diff:.3e}")
        assert step_diff < PARITY_TOL

    print(f"Max per-step logit diff across prefill + 5 decode steps: {max_step_diff:.3e}")


@torch.inference_mode()
def test_qwen25_05b_kv_cache_speedup_gate() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model_dir = Path(snapshot_download(repo_id=MODEL_REPO_ID))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = Qwen2Model.from_pretrained_dir(model_dir, dtype=torch.float32, device="cpu")

    prompt_len = 256
    new_tokens = 24
    seed_ids = tokenizer(SPEEDUP_SEED_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"]
    repeats = (prompt_len + seed_ids.shape[1] - 1) // seed_ids.shape[1]
    input_ids = seed_ids.repeat(1, repeats)[:, :prompt_len].contiguous()

    # Warmup
    warm_cache = KVCache(model.config, batch_size=1, max_seq_len=prompt_len + 2, dtype=torch.float32)
    _ = model.generate(input_ids, max_new_tokens=2, kv_cache=warm_cache)
    _ = model.generate_naive(input_ids, max_new_tokens=2)

    # Phase 1 naive baseline
    t0 = time.perf_counter()
    naive_out = model.generate_naive(input_ids, max_new_tokens=new_tokens)
    naive_total_s = time.perf_counter() - t0
    naive_ms_per_tok = (naive_total_s / new_tokens) * 1000.0

    # Phase 2 KV-cached Prefill / Decode split
    cache = KVCache(model.config, batch_size=1, max_seq_len=prompt_len + new_tokens, dtype=torch.float32)
    t_pre = time.perf_counter()
    logits = model.prefill(input_ids, cache)
    next_tok = sample_next_token(logits, temperature=0.0)
    ttft_s = time.perf_counter() - t_pre

    generated = [next_tok]
    t_dec = time.perf_counter()
    for _ in range(new_tokens - 1):
        logits = model.decode_step(next_tok, cache)
        next_tok = sample_next_token(logits, temperature=0.0)
        generated.append(next_tok)
    decode_s = time.perf_counter() - t_dec

    cached_out = torch.cat([input_ids, *generated], dim=1)
    cached_total_s = ttft_s + decode_s
    tpot_ms = (decode_s / (new_tokens - 1)) * 1000.0
    decode_speedup = naive_ms_per_tok / tpot_ms
    total_speedup = naive_total_s / cached_total_s

    print("\n=== Milestone 2 Speedup Gate (Qwen/Qwen2.5-0.5B, FP32, CPU) ===")
    print(f"Prompt tokens   : {prompt_len}")
    print(f"New tokens      : {new_tokens}")
    print(f"KV cache size   : {cache.memory_bytes / 1e6:.2f} MB")
    print(f"Naive total     : {naive_total_s:.3f} s ({naive_ms_per_tok:.2f} ms/tok)")
    print(f"Cached TTFT     : {ttft_s * 1000.0:.2f} ms")
    print(f"Cached TPOT     : {tpot_ms:.2f} ms/tok ({(new_tokens - 1) / decode_s:.2f} tok/s)")
    print(f"Cached total    : {cached_total_s:.3f} s")
    print(f"Decode speedup  : {decode_speedup:.2f}x (gate >= 5.00x)")
    print(f"Total speedup   : {total_speedup:.2f}x")
    print(f"Exact match     : {torch.equal(naive_out, cached_out)}")

    assert torch.equal(naive_out, cached_out), "Speedup gate outputs diverged from naive baseline"
    assert decode_speedup >= 5.0, (
        f"Decode speedup {decode_speedup:.2f}x fell below 5.00x gate threshold"
    )
