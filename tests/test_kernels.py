"""Milestone 5 verification suite: CPU safety/reference contracts & CUDA Triton GPU parity."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from llm_engine.config import ModelConfig
from llm_engine.kernels import (
    TRITON_AVAILABLE,
    fused_rmsnorm,
    fused_rmsnorm_rope,
    fused_w4a16_matmul,
    fused_w8a16_matmul,
    paged_attention_decode,
    paged_attention_decode_reference,
    rmsnorm_reference,
    rmsnorm_rope_reference,
    triton_cuda_available,
)
from llm_engine.layers import RMSNorm, RotaryEmbedding, apply_rotary_pos_emb, repeat_kv
from llm_engine.model import Qwen2Model
from llm_engine.paged_attention import BlockTable, KVBlockPool
from llm_engine.quantize import (
    QuantizedLinearINT4,
    QuantizedLinearINT8,
    quantize_model,
    set_triton_enabled,
)

MODEL_REPO_ID = os.environ.get("LLM_ENGINE_REPO_ID", "Qwen/Qwen2.5-0.5B")
MODEL_DIR_OVERRIDE = os.environ.get("LLM_ENGINE_MODEL_DIR")


def _resolve_model_dir() -> Path:
    if MODEL_DIR_OVERRIDE:
        return Path(MODEL_DIR_OVERRIDE)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=MODEL_REPO_ID))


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


def test_kernels_module_exports_and_cpu_safety() -> None:
    assert isinstance(TRITON_AVAILABLE, bool)
    assert isinstance(triton_cuda_available(), bool)

    x = torch.randn(1, 4, 64, dtype=torch.float16)
    w = torch.ones(64, dtype=torch.float16)
    cos = torch.ones(1, 4, 64, dtype=torch.float16)
    sin = torch.zeros(1, 4, 64, dtype=torch.float16)

    with pytest.raises(RuntimeError, match="CUDA|Triton"):
        fused_rmsnorm(x, w)
    with pytest.raises(RuntimeError, match="CUDA|Triton"):
        fused_rmsnorm_rope(x, w, cos, sin)

    qw4 = torch.zeros((16, 32), dtype=torch.uint8)
    s4 = torch.ones((16, 2), dtype=torch.float16)
    with pytest.raises(RuntimeError, match="CUDA|Triton"):
        fused_w4a16_matmul(torch.randn(1, 64, dtype=torch.float16), qw4, s4, group_size=32)

    qw8 = torch.zeros((16, 64), dtype=torch.int8)
    s8 = torch.ones((16, 1), dtype=torch.float16)
    with pytest.raises(RuntimeError, match="CUDA|Triton"):
        fused_w8a16_matmul(torch.randn(1, 64, dtype=torch.float16), qw8, s8)

    q = torch.randn(1, 4, 64, dtype=torch.float16)
    kp = torch.randn(2, 2, 16, 64, dtype=torch.float16)
    vp = torch.randn(2, 2, 16, 64, dtype=torch.float16)
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    ctx = torch.tensor([20], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="CUDA|Triton"):
        paged_attention_decode(q, kp, vp, bt, ctx)


def test_rmsnorm_rope_reference_matches_layers() -> None:
    torch.manual_seed(0)
    bsz, heads, seq_len, head_dim = 2, 4, 7, 64
    norm = RMSNorm(head_dim, eps=1e-6)
    rope = RotaryEmbedding(head_dim, rope_theta=1000000.0)
    pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    cos, sin = rope(pos, dtype=torch.float32)

    # 3D [B, S, D]
    x3 = torch.randn(bsz, seq_len, head_dim, dtype=torch.float32)
    y_norm_ref = rmsnorm_reference(x3, norm.weight, eps=1e-6)
    assert torch.equal(y_norm_ref, norm(x3))

    y3_ref = rmsnorm_rope_reference(x3, norm.weight, cos, sin, eps=1e-6)
    q_dummy = norm(x3).unsqueeze(1)
    q_rot, _ = apply_rotary_pos_emb(q_dummy, q_dummy, cos, sin)
    assert torch.equal(y3_ref, q_rot.squeeze(1))

    # 4D [B, H, S, D] with both [B, S, D] and [B, 1, S, D] cos/sin shapes.
    x4 = torch.randn(bsz, heads, seq_len, head_dim, dtype=torch.float32)
    y4_ref = rmsnorm_rope_reference(x4, norm.weight, cos, sin, eps=1e-6)
    y4_ref_b = rmsnorm_rope_reference(
        x4, norm.weight, cos.unsqueeze(1), sin.unsqueeze(1), eps=1e-6
    )
    q4_rot, _ = apply_rotary_pos_emb(norm(x4), norm(x4), cos, sin)
    assert torch.equal(y4_ref, q4_rot)
    assert torch.equal(y4_ref_b, q4_rot)


def test_paged_decode_reference_matches_kv_block_pool() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig(
        model_type="qwen2",
        vocab_size=64,
        hidden_size=4 * 16,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    pool = KVBlockPool(cfg, num_blocks=10, block_size=16, dtype=torch.float32, device="cpu")
    # Allocate scrambled physical block order.
    ctx_lens = [35, 16, 1]
    tables: list[BlockTable] = []
    for req_id, length in enumerate(ctx_lens):
        bt = BlockTable(request_id=req_id)
        pool.ensure_capacity(bt, length)
        tables.append(bt)

    for req_id, (bt, length) in enumerate(zip(tables, ctx_lens)):
        k = torch.randn(cfg.num_key_value_heads, length, cfg.head_dim)
        v = torch.randn(cfg.num_key_value_heads, length, cfg.head_dim)
        pool.write_tokens(0, bt, 0, k, v)

    max_blks = max(len(bt.block_indices) for bt in tables)
    bt_tensor = torch.zeros((len(tables), max_blks), dtype=torch.int32)
    for i, bt in enumerate(tables):
        bt_tensor[i, : len(bt.block_indices)] = torch.tensor(bt.block_indices, dtype=torch.int32)
    ctx_tensor = torch.tensor(ctx_lens, dtype=torch.int32)

    q = torch.randn(len(tables), cfg.num_attention_heads, cfg.head_dim)
    out_ref = paged_attention_decode_reference(
        q, pool.k_pool[0], pool.v_pool[0], bt_tensor, ctx_tensor
    )

    scale = cfg.head_dim**-0.5
    for i, (bt, length) in enumerate(zip(tables, ctx_lens)):
        k_full, v_full = pool.read_prefix(0, bt, length)
        k_rep = repeat_kv(k_full, cfg.num_key_value_groups)
        v_rep = repeat_kv(v_full, cfg.num_key_value_groups)
        scores = torch.matmul(q[i : i + 1].unsqueeze(2), k_rep.transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        expected = torch.matmul(probs, v_rep)[0, :, 0, :]
        assert (out_ref[i] - expected).abs().max().item() < 1e-5


def test_quant_use_triton_toggle_and_cpu_fallback() -> None:
    torch.manual_seed(2)
    cfg = _tiny_config()
    model = Qwen2Model(cfg).to(torch.float16)
    m4 = quantize_model(model, bits=4, group_size=64, use_triton=False, inplace=False)
    m8 = quantize_model(model, bits=8, use_triton=False, inplace=False)

    assert set_triton_enabled(m4, True) == cfg.num_hidden_layers * 7
    assert set_triton_enabled(m8, True) == cfg.num_hidden_layers * 7
    assert m4.layers[0].self_attn.q_proj.use_triton is True
    assert m8.layers[0].mlp.down_proj.use_triton is True

    # CPU inputs safely stay on the eager PyTorch fallback even with use_triton=True.
    x = torch.randint(0, cfg.vocab_size, (1, 5), dtype=torch.long)
    out4 = m4(x)
    out8 = m8(x)
    assert torch.isfinite(out4).all() and torch.isfinite(out8).all()

    assert set_triton_enabled(m4, False) == cfg.num_hidden_layers * 7
    assert m4.layers[0].self_attn.q_proj.use_triton is False


def test_kernel_input_validation() -> None:
    with pytest.raises(ValueError, match="even"):
        rmsnorm_rope_reference(
            torch.randn(1, 2, 15),
            torch.ones(15),
            torch.ones(1, 2, 15),
            torch.zeros(1, 2, 15),
        )
    with pytest.raises(ValueError, match="divisible by group_size"):
        fused_w4a16_matmul(
            torch.randn(1, 64, dtype=torch.float16),
            torch.zeros((8, 32), dtype=torch.uint8),
            torch.ones((8, 1), dtype=torch.float16),
            group_size=128,
        )
    with pytest.raises(ValueError, match="uint8"):
        fused_w4a16_matmul(
            torch.randn(1, 64, dtype=torch.float16),
            torch.zeros((8, 32), dtype=torch.int8),
            torch.ones((8, 1), dtype=torch.float16),
            group_size=64,
        )
    with pytest.raises(ValueError, match="int8"):
        fused_w8a16_matmul(
            torch.randn(1, 64, dtype=torch.float16),
            torch.zeros((8, 64), dtype=torch.uint8),
            torch.ones((8, 1), dtype=torch.float16),
        )
    with pytest.raises(ValueError, match="divisible by num_kv_heads"):
        paged_attention_decode_reference(
            torch.randn(1, 5, 64),
            torch.randn(2, 2, 16, 64),
            torch.randn(2, 2, 16, 64),
            torch.tensor([[0, 1]], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
        )


# ---------------------------------------------------------------------------
# CUDA + Triton GPU Parity Gate Tests (run on Google Colab Pro / NVIDIA GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not triton_cuda_available(), reason="Requires CUDA GPU + Triton")
def test_triton_rmsnorm_and_rmsnorm_rope_parity() -> None:
    torch.manual_seed(10)
    # Keeping intermediate RMSNorm values in FP32 registers inside Triton avoids
    # eager PyTorch's intermediate FP16 rounding, causing up to ~1 FP16 ULP
    # (0.0078125 at magnitude ~8-15) difference vs. the 2-step FP16 reference.
    for dim in (64, 128, 896, 1536):
        x = torch.randn(2, 13, dim, dtype=torch.float16, device="cuda")
        w = torch.randn(dim, dtype=torch.float16, device="cuda")
        out_t = fused_rmsnorm(x, w, eps=1e-6)
        out_r = rmsnorm_reference(x, w, eps=1e-6)
        torch.testing.assert_close(out_t, out_r, atol=1e-2, rtol=1e-2)

        cos = torch.cos(torch.randn(2, 13, dim, dtype=torch.float16, device="cuda"))
        sin = torch.sin(torch.randn(2, 13, dim, dtype=torch.float16, device="cuda"))
        rope_t = fused_rmsnorm_rope(x, w, cos, sin, eps=1e-6)
        rope_r = rmsnorm_rope_reference(x, w, cos, sin, eps=1e-6)
        torch.testing.assert_close(rope_t, rope_r, atol=1e-2, rtol=1e-2)

    # 4D Qwen2 head layout [B, H_q, S, head_dim]
    for heads, dim in ((14, 64), (12, 128)):
        x4 = torch.randn(2, heads, 17, dim, dtype=torch.float16, device="cuda")
        w = torch.randn(dim, dtype=torch.float16, device="cuda")
        cos = torch.cos(torch.randn(2, 17, dim, dtype=torch.float16, device="cuda"))
        sin = torch.sin(torch.randn(2, 17, dim, dtype=torch.float16, device="cuda"))
        out_t = fused_rmsnorm_rope(x4, w, cos, sin, eps=1e-6)
        out_r = rmsnorm_rope_reference(x4, w, cos, sin, eps=1e-6)
        torch.testing.assert_close(out_t, out_r, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not triton_cuda_available(), reason="Requires CUDA GPU + Triton")
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [(896, 896), (4864, 896), (896, 4864), (128, 896)],
)
@pytest.mark.parametrize("m_rows", [1, 37])
@pytest.mark.parametrize("use_bias", [False, True])
def test_triton_w8a16_matmul_parity(
    out_features: int, in_features: int, m_rows: int, use_bias: bool
) -> None:
    torch.manual_seed(20)
    lin = nn.Linear(in_features, out_features, bias=use_bias, dtype=torch.float16, device="cuda")
    q_eager = QuantizedLinearINT8.from_linear(lin, scale_dtype=torch.float16, use_triton=False)
    q_triton = QuantizedLinearINT8.from_linear(lin, scale_dtype=torch.float16, use_triton=True)

    x = torch.randn(m_rows, in_features, dtype=torch.float16, device="cuda") * 0.2
    y_eager = q_eager(x)
    y_triton = q_triton(x)
    diff = (y_triton - y_eager).abs().max().item()
    assert diff < 2e-2, f"W8A16 ({out_features}x{in_features}, M={m_rows}, bias={use_bias}) diff={diff}"


@pytest.mark.skipif(not triton_cuda_available(), reason="Requires CUDA GPU + Triton")
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [(896, 896), (4864, 896), (896, 4864), (128, 896)],
)
@pytest.mark.parametrize("group_size", [128, 64])
@pytest.mark.parametrize("m_rows", [1, 37])
@pytest.mark.parametrize("use_bias", [False, True])
def test_triton_w4a16_matmul_parity(
    out_features: int,
    in_features: int,
    group_size: int,
    m_rows: int,
    use_bias: bool,
) -> None:
    torch.manual_seed(30)
    lin = nn.Linear(in_features, out_features, bias=use_bias, dtype=torch.float16, device="cuda")
    q_eager = QuantizedLinearINT4.from_linear(
        lin, group_size=group_size, scale_dtype=torch.float16, use_triton=False
    )
    q_triton = QuantizedLinearINT4.from_linear(
        lin, group_size=group_size, scale_dtype=torch.float16, use_triton=True
    )

    x = torch.randn(m_rows, in_features, dtype=torch.float16, device="cuda") * 0.2
    y_eager = q_eager(x)
    y_triton = q_triton(x)
    diff = (y_triton - y_eager).abs().max().item()
    assert diff < 2e-2, (
        f"W4A16 ({out_features}x{in_features}, g={group_size}, M={m_rows}, bias={use_bias}) diff={diff}"
    )


@pytest.mark.skipif(not triton_cuda_available(), reason="Requires CUDA GPU + Triton")
def test_triton_paged_attention_decode_parity() -> None:
    torch.manual_seed(40)
    ctx_lens = [1, 15, 16, 17, 63, 129, 256]
    num_seqs = len(ctx_lens)
    num_q_heads = 14
    num_kv_heads = 2
    head_dim = 64
    block_size = 16
    max_blks = (max(ctx_lens) + block_size - 1) // block_size
    total_blks = max_blks * num_seqs + 8

    k_pool = torch.randn(total_blks, num_kv_heads, block_size, head_dim, dtype=torch.float16, device="cuda")
    v_pool = torch.randn(total_blks, num_kv_heads, block_size, head_dim, dtype=torch.float16, device="cuda")
    perm = torch.randperm(total_blks, dtype=torch.int32, device="cuda")
    block_table = torch.zeros((num_seqs, max_blks), dtype=torch.int32, device="cuda")
    cursor = 0
    for i, ctx in enumerate(ctx_lens):
        n_b = (ctx + block_size - 1) // block_size
        block_table[i, :n_b] = perm[cursor : cursor + n_b]
        cursor += n_b
    ctx_tensor = torch.tensor(ctx_lens, dtype=torch.int32, device="cuda")
    q = torch.randn(num_seqs, num_q_heads, head_dim, dtype=torch.float16, device="cuda")

    out_triton = paged_attention_decode(q, k_pool, v_pool, block_table, ctx_tensor)
    out_ref = paged_attention_decode_reference(q, k_pool, v_pool, block_table, ctx_tensor)
    diff = (out_triton - out_ref).abs().max().item()
    assert diff < 5e-3, f"PagedAttention decode Triton max diff={diff}"


@pytest.mark.skipif(not triton_cuda_available(), reason="Requires CUDA GPU + Triton")
def test_triton_qwen2_end_to_end_quantized_decode_parity() -> None:
    from transformers import AutoTokenizer

    model_dir = _resolve_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    prompt = tokenizer.encode("The capital of France is", return_tensors="pt").cuda()

    model_fp16 = Qwen2Model.from_pretrained_dir(model_dir, dtype=torch.float16, device="cuda")
    for label, bits in (("INT8", 8), ("INT4 g=128", 4)):
        qm = quantize_model(model_fp16, bits=bits, group_size=128, scale_dtype=torch.float16, inplace=False)
        qm.to("cuda")

        set_triton_enabled(qm, False)
        logits_eager = qm(prompt)[:, -1, :]
        out_eager = qm.generate(prompt, max_new_tokens=16, temperature=0.0)

        set_triton_enabled(qm, True)
        logits_triton = qm(prompt)[:, -1, :]
        out_triton = qm.generate(prompt, max_new_tokens=16, temperature=0.0)

        assert torch.isfinite(logits_triton).all(), f"{label} Triton produced NaN/Inf"
        diff = (logits_triton - logits_eager).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        exact_tokens = torch.equal(out_triton, out_eager)
        print(
            f"\n[{label} GPU Parity] final logit max_diff={max_diff:.4e} | "
            f"mean_diff={mean_diff:.4e} | exact_16tok={exact_tokens}"
        )
        print(f"  eager : {tokenizer.decode(out_eager[0].tolist())!r}")
        print(f"  triton: {tokenizer.decode(out_triton[0].tolist())!r}")
        assert torch.argmax(logits_triton, dim=-1).item() == torch.argmax(logits_eager, dim=-1).item(), (
            f"{label} top-1 next token mismatch between eager and Triton"
        )
        assert mean_diff < 2e-2, f"{label} end-to-end logit mean diff too large: {mean_diff}"
        # Across 24 stacked FP16 layers (1 FP16 ULP ~= 0.015625 at logit ~20).
        assert max_diff < 0.25, f"{label} end-to-end logit max diff too large: {max_diff}"
