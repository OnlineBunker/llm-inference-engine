"""Milestone 3 verification suite: PagedAttention, continuous batching, parity & throughput."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from llm_engine.config import ModelConfig
from llm_engine.model import Qwen2Model
from llm_engine.paged_attention import (
    DEFAULT_BLOCK_SIZE,
    BlockTable,
    ContinuousBatchingScheduler,
    KVBlockPool,
    run_static_batching,
)

MODEL_REPO_ID = os.environ.get("LLM_ENGINE_REPO_ID", "Qwen/Qwen2.5-0.5B")
MODEL_DIR_OVERRIDE = os.environ.get("LLM_ENGINE_MODEL_DIR")


def _resolve_model_dir() -> Path:
    if MODEL_DIR_OVERRIDE:
        return Path(MODEL_DIR_OVERRIDE)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=MODEL_REPO_ID))


def _model_label() -> str:
    return MODEL_DIR_OVERRIDE or MODEL_REPO_ID

CONCURRENT_PROMPTS: list[tuple[str, int]] = [
    ("The capital of France is", 4),
    ("Explain why modern CPUs use L1, L2, and L3 caches:", 28),
    ("2 + 2 =", 5),
    ("def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n", 30),
    ("Water boils at", 4),
    ("In operating systems, virtual memory paging works by", 32),
    ("The largest planet in our solar system is", 6),
    ("Write a short paragraph about why KV caching speeds up transformers:", 28),
]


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


def test_kv_block_pool_alloc_free_oom_and_double_free() -> None:
    cfg = _tiny_config()
    pool = KVBlockPool(cfg, num_blocks=4, block_size=16, dtype=torch.float32)

    assert pool.num_free_blocks == 4
    assert pool.num_used_blocks == 0
    assert pool.bytes_per_block == 2 * 2 * 2 * 16 * 8 * 4

    b1 = pool.allocate(3)
    assert len(b1) == 3
    assert pool.num_free_blocks == 1
    assert pool.peak_used_blocks == 3

    with pytest.raises(MemoryError, match="OOM"):
        pool.allocate(2)

    pool.free(b1)
    assert pool.num_free_blocks == 4
    assert pool.num_used_blocks == 0

    with pytest.raises(ValueError, match="Double-free"):
        pool.free([b1[0]])
    with pytest.raises(ValueError, match="Invalid block index"):
        pool.free([99])


def test_kv_block_pool_non_contiguous_scatter_gather() -> None:
    torch.manual_seed(0)
    cfg = _tiny_config()
    pool = KVBlockPool(cfg, num_blocks=10, block_size=16, dtype=torch.float32)

    # Fragment the allocator so the target request receives scrambled physical IDs.
    noise_a = pool.allocate(1)
    keep_1 = pool.allocate(1)
    noise_b = pool.allocate(3)
    keep_2 = pool.allocate(1)
    noise_c = pool.allocate(2)
    keep_3 = pool.allocate(1)
    pool.free(noise_a + noise_b + noise_c)

    table = BlockTable(request_id=7, block_indices=keep_1 + keep_2 + keep_3)
    assert len(set(table.block_indices)) == 3
    assert table.block_indices != sorted(table.block_indices) or (
        table.block_indices[1] - table.block_indices[0] > 1
    )

    k_gt = torch.randn(cfg.num_key_value_heads, 40, cfg.head_dim)
    v_gt = torch.randn(cfg.num_key_value_heads, 40, cfg.head_dim)

    # Write first 35 tokens across 3 block boundaries, then 5 tokens one-by-one.
    pool.write_tokens(0, table, 0, k_gt[:, :35, :], v_gt[:, :35, :])
    for pos in range(35, 40):
        pool.write_tokens(0, table, pos, k_gt[:, pos : pos + 1, :], v_gt[:, pos : pos + 1, :])

    k_out, v_out = pool.read_prefix(0, table, 40)
    assert torch.equal(k_out[0], k_gt)
    assert torch.equal(v_out[0], v_gt)

    pool.free(table.block_indices)
    assert pool.num_used_blocks == 0


@torch.inference_mode()
def test_continuous_batching_eviction_and_mid_batch_admission_tiny() -> None:
    torch.manual_seed(11)
    cfg = _tiny_config()
    model = Qwen2Model(cfg).eval()

    requests = [
        (torch.randint(0, cfg.vocab_size, (5,)).tolist(), 2),
        (torch.randint(0, cfg.vocab_size, (7,)).tolist(), 10),
        (torch.randint(0, cfg.vocab_size, (4,)).tolist(), 3),
        (torch.randint(0, cfg.vocab_size, (6,)).tolist(), 12),
        (torch.randint(0, cfg.vocab_size, (8,)).tolist(), 2),
        (torch.randint(0, cfg.vocab_size, (5,)).tolist(), 8),
    ]

    ref_outputs = {
        i: model.generate(torch.tensor([p], dtype=torch.long), max_new_tokens=g)[0].tolist()
        for i, (p, g) in enumerate(requests)
    }

    pool = KVBlockPool(cfg, num_blocks=24, block_size=DEFAULT_BLOCK_SIZE, dtype=torch.float32)
    sched = ContinuousBatchingScheduler(model, pool, max_batch_size=3)
    for p, g in requests:
        sched.enqueue(p, g)

    cont_outputs, cont_stats = sched.run_all()
    static_outputs, static_stats = run_static_batching(
        model, requests, max_batch_size=3, max_seq_len_reservation=32, dtype=torch.float32
    )

    assert pool.num_used_blocks == 0
    assert cont_stats.max_wasted_slots_per_req < DEFAULT_BLOCK_SIZE
    assert cont_stats.total_iterations < static_stats.total_iterations
    for i in range(len(requests)):
        assert cont_outputs[i] == ref_outputs[i]
        assert static_outputs[i] == ref_outputs[i]


@torch.inference_mode()
def test_scheduler_preemption_under_tight_block_pool() -> None:
    torch.manual_seed(19)
    cfg = _tiny_config()
    model = Qwen2Model(cfg).eval()

    # Each request grows past 16 tokens (needs 2 blocks), so 3 blocks forces
    # preemption when 2 requests run concurrently.
    requests = [
        (torch.randint(0, cfg.vocab_size, (12,)).tolist(), 8),
        (torch.randint(0, cfg.vocab_size, (12,)).tolist(), 8),
    ]
    ref_outputs = {
        i: model.generate(torch.tensor([p], dtype=torch.long), max_new_tokens=g)[0].tolist()
        for i, (p, g) in enumerate(requests)
    }

    pool = KVBlockPool(cfg, num_blocks=3, block_size=16, dtype=torch.float32)
    sched = ContinuousBatchingScheduler(model, pool, max_batch_size=2)
    for p, g in requests:
        sched.enqueue(p, g)

    outputs, _ = sched.run_all()
    assert pool.num_used_blocks == 0
    for i in range(len(requests)):
        assert outputs[i] == ref_outputs[i]


@torch.inference_mode()
def test_qwen25_05b_paged_parity_waste_and_throughput_gate() -> None:
    from transformers import AutoTokenizer

    model_dir = _resolve_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = Qwen2Model.from_pretrained_dir(model_dir, dtype=torch.float32, device="cpu")

    requests: list[tuple[list[int], int]] = [
        (tokenizer(prompt, add_special_tokens=False)["input_ids"], max_new)
        for prompt, max_new in CONCURRENT_PROMPTS
    ]

    # Warmup
    warm_ids = torch.tensor([requests[0][0]], dtype=torch.long)
    _ = model.generate(warm_ids, max_new_tokens=2, temperature=0.0)

    # Single-request Phase 2 ground-truth reference
    ref_outputs: dict[int, list[int]] = {}
    for req_id, (prompt_ids, max_new) in enumerate(requests):
        ids_t = torch.tensor([prompt_ids], dtype=torch.long)
        ref_outputs[req_id] = model.generate(ids_t, max_new_tokens=max_new, temperature=0.0)[0].tolist()

    max_batch_size = 4
    pool = KVBlockPool(model.config, num_blocks=64, block_size=DEFAULT_BLOCK_SIZE, dtype=torch.float32)
    scheduler = ContinuousBatchingScheduler(model, pool, max_batch_size=max_batch_size)
    for prompt_ids, max_new in requests:
        scheduler.enqueue(prompt_ids, max_new, temperature=0.0)

    cont_outputs, cont_stats = scheduler.run_all()
    static_outputs, static_stats = run_static_batching(
        model,
        requests,
        max_batch_size=max_batch_size,
        max_seq_len_reservation=128,
        dtype=torch.float32,
    )

    mismatches = [
        req_id for req_id in range(len(requests)) if cont_outputs[req_id] != ref_outputs[req_id]
    ]
    static_mismatches = [
        req_id for req_id in range(len(requests)) if static_outputs[req_id] != ref_outputs[req_id]
    ]

    throughput_gain = cont_stats.requests_per_sec / static_stats.requests_per_sec
    tok_gain = cont_stats.tokens_per_sec / static_stats.tokens_per_sec

    print(f"\n=== Milestone 3 PagedAttention & Continuous Batching Gate ({_model_label()}, FP32) ===")
    print(f"Workload           : {len(requests)} variable-length requests, max_batch_size={max_batch_size}, block_size={DEFAULT_BLOCK_SIZE}")
    print(f"Single-req parity  : {len(requests) - len(mismatches)}/{len(requests)} EXACT MATCH (static: {len(requests) - len(static_mismatches)}/{len(requests)})")
    print(f"Leaked blocks      : {pool.num_used_blocks}")
    print(
        f"Continuous (Paged) : iters={cont_stats.total_iterations}, time={cont_stats.wall_time_s:.3f}s, "
        f"{cont_stats.requests_per_sec:.3f} req/s, {cont_stats.tokens_per_sec:.2f} tok/s, "
        f"peak_KV={cont_stats.peak_kv_bytes / 1e6:.2f} MB ({cont_stats.peak_used_blocks} blocks), "
        f"max_waste={cont_stats.max_wasted_slots_per_req} tok/req, avg_waste={cont_stats.avg_waste_pct:.1f}%"
    )
    print(
        f"Static (Contiguous): iters={static_stats.total_iterations}, time={static_stats.wall_time_s:.3f}s, "
        f"{static_stats.requests_per_sec:.3f} req/s, {static_stats.tokens_per_sec:.2f} tok/s, "
        f"peak_KV={static_stats.peak_kv_bytes / 1e6:.2f} MB (reserved 128 tok/slot), "
        f"max_waste={static_stats.max_wasted_slots_per_req} tok/req, avg_waste={static_stats.avg_waste_pct:.1f}%"
    )
    print(f"Throughput gain    : {throughput_gain:.2f}x req/s ({tok_gain:.2f}x tok/s)")

    assert not mismatches, f"Continuous batching diverged on requests: {mismatches}"
    assert not static_mismatches, f"Static batching diverged on requests: {static_mismatches}"
    assert pool.num_used_blocks == 0, f"Leaked {pool.num_used_blocks} blocks!"
    assert cont_stats.max_wasted_slots_per_req < DEFAULT_BLOCK_SIZE
    assert cont_stats.peak_kv_bytes < static_stats.peak_kv_bytes * 0.5
    assert cont_stats.total_iterations < static_stats.total_iterations
    assert cont_stats.requests_per_sec > static_stats.requests_per_sec
