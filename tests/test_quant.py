"""Milestone 4 verification suite: INT8 & INT4 quantization, memory, WikiText-2 PPL, and eager latency."""

from __future__ import annotations

import math
import os
from pathlib import Path
import time

import pytest
import torch
import torch.nn as nn

from llm_engine.config import ModelConfig
from llm_engine.kv_cache import KVCache
from llm_engine.model import Qwen2Model
from llm_engine.quantize import (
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
    unpack_int4,
)

MODEL_REPO_ID = os.environ.get("LLM_ENGINE_REPO_ID", "Qwen/Qwen2.5-0.5B")
MODEL_DIR_OVERRIDE = os.environ.get("LLM_ENGINE_MODEL_DIR")
WIKITEXT2_PATH_OVERRIDE = os.environ.get("LLM_ENGINE_WIKITEXT2_PATH")
PPL_TOKENS = int(os.environ.get("LLM_ENGINE_PPL_TOKENS", "4096"))
PPL_MAX_LENGTH = 256
PPL_STRIDE = 256

PREVIEW_PROMPT = "The capital of France is"
LATENCY_SEED_TEXT = (
    "Modern autoregressive language models spend most of single-user decode time "
    "streaming model weights from main memory rather than performing arithmetic. "
    "Quantizing linear layers to INT8 or packed INT4 dramatically lowers static "
    "memory usage, yet naive eager dequantization in PyTorch materializes a "
    "temporary full-size float weight tensor on every forward pass. "
)


def _resolve_model_dir() -> Path:
    if MODEL_DIR_OVERRIDE:
        return Path(MODEL_DIR_OVERRIDE)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=MODEL_REPO_ID))


def _model_label() -> str:
    return MODEL_DIR_OVERRIDE or MODEL_REPO_ID


def _load_wikitext2_test_text() -> tuple[str, str]:
    if WIKITEXT2_PATH_OVERRIDE:
        path = Path(WIKITEXT2_PATH_OVERRIDE)
        source = str(path)
    else:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                repo_id="Salesforce/wikitext",
                filename="wikitext-2-raw-v1/test-00000-of-00001.parquet",
                repo_type="dataset",
            )
        )
        source = "Salesforce/wikitext:wikitext-2-raw-v1/test"

    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["text"])
        return "\n\n".join(table["text"].to_pylist()), source
    return path.read_text(encoding="utf-8"), source


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        model_type="qwen2",
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )


def _layer_bytes(layer: nn.Module) -> int:
    return sum(
        t.numel() * t.element_size()
        for t in list(layer.parameters()) + list(layer.buffers())
    )


def test_int8_per_channel_roundtrip_and_zero_rows() -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 128, dtype=torch.float16)
    # Row 0: exact zeros; Row 1: sub-FP16-normal scale underflow case.
    w[0].zero_()
    w[1].fill_(1e-7)

    qweight, scales = quantize_per_channel_int8(w, scale_dtype=torch.float16)
    assert qweight.dtype == torch.int8
    assert qweight.shape == w.shape
    assert scales.dtype == torch.float16
    assert scales.shape == (32, 1)
    assert torch.isfinite(scales).all()
    assert (scales > 0).all()

    w_hat = dequantize_per_channel_int8(qweight, scales, dtype=torch.float16)
    assert w_hat.shape == w.shape
    assert torch.isfinite(w_hat).all()
    assert torch.all(w_hat[0] == 0)
    assert torch.all(w_hat[1] == 0)

    # Normal rows should reconstruct accurately within symmetric rounding error.
    max_err = (w[2:] - w_hat[2:]).abs().max().item()
    assert max_err < 0.05, f"INT8 max roundtrip error unexpectedly large: {max_err}"

    for use_bias in (False, True):
        lin = nn.Linear(128, 32, bias=use_bias, dtype=torch.float16)
        lin.weight.data.copy_(w)
        qlin = QuantizedLinearINT8.from_linear(lin, scale_dtype=torch.float16)
        assert qlin.has_bias is use_bias
        x = torch.randn(2, 5, 128, dtype=torch.float16)
        y_ref = lin(x)
        y_q = qlin(x)
        assert y_q.dtype == torch.float16
        assert torch.isfinite(y_q).all()
        rel_l2 = (y_q - y_ref).float().norm() / y_ref.float().norm()
        assert rel_l2.item() < 0.01, f"INT8 relative L2 error too high: {rel_l2.item():.5f}"
        assert (y_q - y_ref).abs().max().item() < 0.35

    # Check ~50% linear byte drop on a realistic projection shape (bias-free).
    lin_big = nn.Linear(896, 4864, bias=False, dtype=torch.float16)
    q_big = QuantizedLinearINT8.from_linear(lin_big, scale_dtype=torch.float16)
    drop_pct = (1.0 - _layer_bytes(q_big) / _layer_bytes(lin_big)) * 100.0
    assert 49.5 <= drop_pct <= 50.1, f"Unexpected INT8 byte drop: {drop_pct:.2f}%"


def test_int4_bit_packing_exact_roundtrip() -> None:
    vals = torch.arange(-8, 8, dtype=torch.int8)
    packed = pack_int4(vals)
    assert packed.dtype == torch.uint8
    assert packed.shape == (8,)
    assert torch.equal(unpack_int4(packed), vals)

    # Test 2D matrix covering all 16x16 nibble pair combinations.
    grid_low, grid_high = torch.meshgrid(vals, vals, indexing="ij")
    pairs = torch.stack((grid_low, grid_high), dim=-1).reshape(16, 32)
    assert torch.equal(unpack_int4(pack_int4(pairs)), pairs)

    with pytest.raises(ValueError, match=r"\[-8, 7\]"):
        pack_int4(torch.tensor([-9, 0], dtype=torch.int8))
    with pytest.raises(ValueError, match=r"\[-8, 7\]"):
        pack_int4(torch.tensor([0, 8], dtype=torch.int8))
    with pytest.raises(ValueError, match="even"):
        pack_int4(torch.tensor([0, 1, 2], dtype=torch.int8))
    with pytest.raises(ValueError, match="int8"):
        pack_int4(torch.tensor([0, 1], dtype=torch.int32))
    with pytest.raises(ValueError, match="uint8"):
        unpack_int4(torch.tensor([0, 1], dtype=torch.int8))


def test_int4_groupwise_outlier_isolation_and_memory() -> None:
    torch.manual_seed(7)
    # Construct weights with magnitude ~0.1 except a huge outlier in group 0.
    w = torch.randn(16, 256, dtype=torch.float32) * 0.1
    w[:, 0] = 50.0
    # Add exact zero group and tiny group to verify safe scaling.
    w[0, 128:160] = 0.0
    w[1, 128:160] = 1e-7

    q_grp, s_grp = quantize_groupwise_int4(w, group_size=32, scale_dtype=torch.float16)
    w_grp = dequantize_groupwise_int4(q_grp, s_grp, group_size=32, dtype=torch.float32)
    assert torch.isfinite(w_grp).all()
    assert torch.all(w_grp[0, 128:160] == 0)
    assert torch.all(w_grp[1, 128:160] == 0)

    q_ch, s_ch = quantize_groupwise_int4(w, group_size=256, scale_dtype=torch.float16)
    w_ch = dequantize_groupwise_int4(q_ch, s_ch, group_size=256, dtype=torch.float32)

    # Non-outlier groups (columns 32:) should be dramatically better preserved.
    mse_grp = (w[:, 32:] - w_grp[:, 32:]).pow(2).mean().item()
    mse_ch = (w[:, 32:] - w_ch[:, 32:]).pow(2).mean().item()
    assert mse_grp < mse_ch * 0.01, (
        f"Expected group-wise INT4 to isolate outlier (grp MSE={mse_grp:.3e}, ch MSE={mse_ch:.3e})"
    )

    # Verify ~74.2% byte drop at group_size=128 (4 bits weight + 16/128 = 0.125 bits scale).
    lin = nn.Linear(512, 256, bias=False, dtype=torch.float16)
    qlin = QuantizedLinearINT4.from_linear(lin, group_size=128, scale_dtype=torch.float16)
    drop_pct = (1.0 - _layer_bytes(qlin) / _layer_bytes(lin)) * 100.0
    assert 74.0 <= drop_pct <= 74.5, f"Unexpected INT4 byte drop: {drop_pct:.2f}%"

    with pytest.raises(ValueError, match="divisible"):
        quantize_groupwise_int4(torch.randn(8, 100), group_size=128)


def test_quantize_model_tied_weights_memory_and_kv_cache() -> None:
    torch.manual_seed(42)
    cfg = _tiny_config()
    model = Qwen2Model(cfg).to(torch.float16)
    model.eval()
    mem_fp16 = measure_model_memory(model)
    assert mem_fp16.fp_linear_layers == cfg.num_hidden_layers * 7
    assert mem_fp16.quantized_layers == 0
    # Tied embed_tokens and lm_head must be counted only once.
    expected_emb = cfg.vocab_size * cfg.hidden_size * 2
    assert mem_fp16.embedding_bytes == expected_emb

    m8 = quantize_model(model, bits=8, scale_dtype=torch.float16, inplace=False)
    m4 = quantize_model(model, bits=4, group_size=64, scale_dtype=torch.float16, inplace=False)

    assert isinstance(m8.layers[0].self_attn.q_proj, QuantizedLinearINT8)
    assert isinstance(m4.layers[0].mlp.down_proj, QuantizedLinearINT4)
    assert isinstance(m8.lm_head, nn.Linear)
    assert isinstance(m4.lm_head, nn.Linear)
    assert m8.lm_head.weight is m8.embed_tokens.weight
    assert m4.lm_head.weight is m4.embed_tokens.weight
    # Original FP16 model remains untouched when inplace=False.
    assert isinstance(model.layers[0].self_attn.q_proj, nn.Linear)

    mem_8 = measure_model_memory(m8)
    mem_4 = measure_model_memory(m4)
    assert mem_8.quantized_layers == 14 and mem_8.fp_linear_layers == 0
    assert mem_4.quantized_layers == 14 and mem_4.fp_linear_layers == 0
    assert mem_8.linear_bytes < mem_fp16.linear_bytes * 0.52
    assert mem_4.linear_bytes < mem_fp16.linear_bytes * 0.28

    prompt = torch.randint(0, cfg.vocab_size, (1, 6), dtype=torch.long)
    for qm in (m8, m4):
        cache = KVCache(cfg, batch_size=1, max_seq_len=12, dtype=torch.float16, device="cpu")
        out = qm.generate(prompt, max_new_tokens=4, temperature=0.0, kv_cache=cache)
        assert out.shape == (1, 10)
        assert cache.seq_len == 9

    # Verify sliding-window perplexity against exact analytical uniform distribution.
    class UniformDummyLM(nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            bsz, seq_len = input_ids.shape
            return torch.zeros((bsz, seq_len, self.vocab_size), dtype=torch.float32)

    dummy = UniformDummyLM(vocab_size=17)
    seq = torch.arange(20, dtype=torch.long) % 17
    for stride in (6, 3, 1):
        ppl = compute_perplexity(dummy, seq, max_length=6, stride=stride)
        assert math.isclose(ppl, 17.0, rel_tol=1e-5), f"stride={stride} got ppl={ppl}"

    with pytest.raises(ValueError, match="bits must be 4 or 8"):
        quantize_model(model, bits=3)


def test_qwen_quantization_memory_perplexity_and_latency_gate() -> None:
    from transformers import AutoTokenizer

    model_dir = _resolve_model_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n[Milestone 4 Gate] model={_model_label()} | device={device}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    raw_text, wt_source = _load_wikitext2_test_text()
    if PPL_TOKENS > 0:
        text_slice = raw_text[: max(65536, PPL_TOKENS * 10)]
        all_ids = tokenizer.encode(text_slice, add_special_tokens=False)
        if len(all_ids) < PPL_TOKENS:
            all_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        token_ids = torch.tensor(all_ids[:PPL_TOKENS], dtype=torch.long)
    else:
        all_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        token_ids = torch.tensor(all_ids, dtype=torch.long)
    print(
        f"WikiText-2 source={wt_source} | encoded_tokens={len(all_ids)} | "
        f"eval_tokens={token_ids.numel()} | max_length={PPL_MAX_LENGTH} | stride={PPL_STRIDE}"
    )

    model_fp16 = Qwen2Model.from_pretrained_dir(
        model_dir, dtype=torch.float16, device=device
    )
    model_int8 = quantize_model(
        model_fp16, bits=8, scale_dtype=torch.float16, inplace=False
    )
    model_int4_g128 = quantize_model(
        model_fp16, bits=4, group_size=128, scale_dtype=torch.float16, inplace=False
    )
    model_int4_g64 = quantize_model(
        model_fp16, bits=4, group_size=64, scale_dtype=torch.float16, inplace=False
    )

    expected_linear_layers = model_fp16.config.num_hidden_layers * 7
    variants: list[tuple[str, Qwen2Model]] = [
        ("FP16 (baseline)", model_fp16),
        ("INT8 (per-channel)", model_int8),
        ("INT4 (group-128)", model_int4_g128),
        ("INT4 (group-64)", model_int4_g64),
    ]

    for name, qm in variants:
        assert qm.lm_head.weight is qm.embed_tokens.weight, f"{name} broke weight tying"

    mem_reports = {name: measure_model_memory(qm) for name, qm in variants}
    base_mem = mem_reports["FP16 (baseline)"]

    print("\n--- Weight Memory Footprint (deduplicated persistent tensors, decimal MB) ---")
    print(
        f"{'Precision':<20} {'Linear MB':>11} {'Linear Drop':>12} "
        f"{'Embed MB':>10} {'Other MB':>10} {'Total MB':>10} {'Total Drop':>11} {'Q/FP Lin':>10}"
    )
    for name, _ in variants:
        rep = mem_reports[name]
        lin_drop = (1.0 - rep.linear_bytes / base_mem.linear_bytes) * 100.0
        tot_drop = (1.0 - rep.total_bytes / base_mem.total_bytes) * 100.0
        print(
            f"{name:<20} {rep.linear_mb:>11.2f} {lin_drop:>11.2f}% "
            f"{rep.embedding_bytes / 1e6:>10.2f} {rep.other_bytes / 1e6:>10.2f} "
            f"{rep.total_mb:>10.2f} {tot_drop:>10.2f}% {rep.quantized_layers:>4}/{rep.fp_linear_layers:<5}"
        )

    for name in ("INT8 (per-channel)", "INT4 (group-128)", "INT4 (group-64)"):
        assert mem_reports[name].quantized_layers == expected_linear_layers
        assert mem_reports[name].fp_linear_layers == 0

    int8_lin_drop = (
        1.0 - mem_reports["INT8 (per-channel)"].linear_bytes / base_mem.linear_bytes
    ) * 100.0
    int8_tot_drop = (
        1.0 - mem_reports["INT8 (per-channel)"].total_bytes / base_mem.total_bytes
    ) * 100.0
    int4_g128_lin_drop = (
        1.0 - mem_reports["INT4 (group-128)"].linear_bytes / base_mem.linear_bytes
    ) * 100.0
    int4_g128_tot_drop = (
        1.0 - mem_reports["INT4 (group-128)"].total_bytes / base_mem.total_bytes
    ) * 100.0
    int4_g64_lin_drop = (
        1.0 - mem_reports["INT4 (group-64)"].linear_bytes / base_mem.linear_bytes
    ) * 100.0
    int4_g64_tot_drop = (
        1.0 - mem_reports["INT4 (group-64)"].total_bytes / base_mem.total_bytes
    ) * 100.0

    assert int8_lin_drop >= 49.0, f"INT8 linear drop {int8_lin_drop:.2f}% < 49.0%"
    assert int8_tot_drop >= 35.0, f"INT8 total drop {int8_tot_drop:.2f}% < 35.0%"
    assert int4_g128_lin_drop >= 73.0, f"INT4 g128 linear drop {int4_g128_lin_drop:.2f}% < 73.0%"
    assert int4_g128_tot_drop >= 52.0, f"INT4 g128 total drop {int4_g128_tot_drop:.2f}% < 52.0%"
    assert int4_g64_lin_drop >= 72.0, f"INT4 g64 linear drop {int4_g64_lin_drop:.2f}% < 72.0%"
    assert int4_g64_tot_drop >= 51.0, f"INT4 g64 total drop {int4_g64_tot_drop:.2f}% < 51.0%"

    if device.type == "cuda":
        print("\n--- CUDA memory_allocated() per isolated model ---")
        for name, qm in variants:
            qm.to("cpu")
        torch.cuda.empty_cache()
        for name, qm in variants:
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
            qm.to(device)
            _sync_device(device)
            used_mb = (torch.cuda.memory_allocated(device) - base_alloc) / 1e6
            print(f"{name:<20}: {used_mb:.2f} MB")
            qm.to("cpu")
        torch.cuda.empty_cache()
        for _, qm in variants:
            qm.to(device)

    # WikiText-2 sliding-window perplexity.
    ppls: dict[str, float] = {}
    ppl_times: dict[str, float] = {}
    print("\n--- WikiText-2 Perplexity (FP32 cross-entropy accumulation) ---")
    for name, qm in variants:
        t0 = time.perf_counter()
        ppl = compute_perplexity(
            qm, token_ids, max_length=PPL_MAX_LENGTH, stride=PPL_STRIDE
        )
        _sync_device(device)
        elapsed_s = time.perf_counter() - t0
        ppls[name] = ppl
        ppl_times[name] = elapsed_s
        ratio = ppl / ppls["FP16 (baseline)"] if "FP16 (baseline)" in ppls else 1.0
        print(f"{name:<20}: ppl={ppl:>8.4f}  (ratio vs FP16: {ratio:.4f}x)  [{elapsed_s:.2f}s]")

    ppl_fp16 = ppls["FP16 (baseline)"]
    ppl_int8 = ppls["INT8 (per-channel)"]
    ppl_int4_g128 = ppls["INT4 (group-128)"]
    ppl_int4_g64 = ppls["INT4 (group-64)"]
    for name, ppl in ppls.items():
        assert math.isfinite(ppl) and ppl > 1.0, f"{name} produced invalid ppl={ppl}"
    assert ppl_int8 <= ppl_fp16 * 1.05, (
        f"INT8 ppl ({ppl_int8:.4f}) exceeded 1.05x FP16 ({ppl_fp16:.4f})"
    )
    assert ppl_int4_g64 <= ppl_fp16 * 1.30, (
        f"INT4 g64 ppl ({ppl_int4_g64:.4f}) exceeded 1.30x FP16 ({ppl_fp16:.4f})"
    )
    assert ppl_int4_g128 <= ppl_fp16 * 1.45, (
        f"INT4 g128 ppl ({ppl_int4_g128:.4f}) exceeded 1.45x FP16 ({ppl_fp16:.4f})"
    )
    assert ppl_int4_g64 < ppl_int4_g128, (
        f"Expected finer group_size=64 ({ppl_int4_g64:.4f}) to beat group_size=128 ({ppl_int4_g128:.4f})"
    )

    # Eager decode latency benchmark (P=64, G=16 with KVCache).
    lat_ids = tokenizer.encode(LATENCY_SEED_TEXT, return_tensors="pt").to(device)
    while lat_ids.shape[1] < 64:
        lat_ids = torch.cat([lat_ids, lat_ids], dim=1)
    lat_ids = lat_ids[:, :64]
    gen_steps = 16

    print(f"\n--- Eager PyTorch Prefill/Decode Latency (P=64, G={gen_steps}, FP16 activations) ---")
    print(
        f"{'Precision':<20} {'TTFT (ms)':>11} {'TPOT (ms)':>11} "
        f"{'Decode tok/s':>13} {'vs FP16 TPOT':>14}"
    )
    base_tpot = 0.0
    for name, qm in variants:
        cache = KVCache(
            qm.config,
            batch_size=1,
            max_seq_len=64 + gen_steps,
            dtype=torch.float16,
            device=device,
        )
        # Warmup pass (1 prefill + 2 decode steps).
        w_logits = qm.prefill(lat_ids, cache)
        w_tok = torch.argmax(w_logits[:, -1, :], dim=-1, keepdim=True)
        for _ in range(2):
            w_logits = qm.decode_step(w_tok, cache)
            w_tok = torch.argmax(w_logits[:, -1, :], dim=-1, keepdim=True)
        _sync_device(device)

        # Timed run.
        t0 = time.perf_counter()
        logits = qm.prefill(lat_ids, cache)
        _sync_device(device)
        t_prefill = time.perf_counter()
        tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

        t_dec0 = time.perf_counter()
        for _ in range(gen_steps):
            logits = qm.decode_step(tok, cache)
            tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        _sync_device(device)
        t_dec1 = time.perf_counter()

        ttft_ms = (t_prefill - t0) * 1000.0
        tpot_ms = ((t_dec1 - t_dec0) * 1000.0) / gen_steps
        tok_s = 1000.0 / tpot_ms
        if base_tpot == 0.0:
            base_tpot = tpot_ms
        slowdown = tpot_ms / base_tpot
        print(
            f"{name:<20} {ttft_ms:>11.2f} {tpot_ms:>11.2f} "
            f"{tok_s:>13.2f} {slowdown:>13.2f}x"
        )

    # Short greedy generation preview across precisions.
    preview_ids = tokenizer.encode(PREVIEW_PROMPT, return_tensors="pt").to(device)
    print(f"\n--- Greedy Preview ({PREVIEW_PROMPT!r}, 16 new tokens) ---")
    for name, qm in variants:
        out_ids = qm.generate(preview_ids, max_new_tokens=16, temperature=0.0)
        text = tokenizer.decode(out_ids[0].tolist())
        print(f"{name:<20}: {text!r}")
