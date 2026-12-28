"""Phase 1 verification suite: static constraints, unit tests, and FP32 HF parity."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from llm_engine.config import ModelConfig
from llm_engine.layers import RMSNorm, RotaryEmbedding, apply_rotary_pos_emb
from llm_engine.model import Qwen2Model
from llm_engine.weights import expected_weight_specs, inspect_checkpoint, load_weights

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO_ID = os.environ.get("LLM_ENGINE_REPO_ID", "Qwen/Qwen2.5-0.5B")
MODEL_DIR_OVERRIDE = os.environ.get("LLM_ENGINE_MODEL_DIR")
PARITY_TOL = 1e-4

PARITY_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "Explain in one sentence why 2 + 2 = 4 and how computers represent floating-point numbers:",
]


def _iter_imported_names(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module)
                names.add(node.module.split(".")[0])
            for alias in node.names:
                names.add(alias.name)
    return names


def test_no_forbidden_imports() -> None:
    forbidden_everywhere = {
        "AutoModelForCausalLM",
        "accelerate",
        "vllm",
        "bitsandbytes",
    }
    runtime_files = sorted((REPO_ROOT / "src").rglob("*.py"))
    script_files = sorted((REPO_ROOT / "scripts").rglob("*.py"))
    assert runtime_files, "Expected runtime Python files under src/"

    for path in runtime_files + script_files:
        imported = _iter_imported_names(path)
        bad = imported & forbidden_everywhere
        assert not bad, f"Forbidden imports {bad} found in {path}"

    for path in runtime_files:
        imported = _iter_imported_names(path)
        assert "transformers" not in imported, (
            f"transformers must not be imported in runtime module {path}"
        )


def test_model_config_validation() -> None:
    cfg = ModelConfig(
        model_type="qwen2",
        vocab_size=151936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
    )
    assert cfg.head_dim == 64
    assert cfg.num_key_value_groups == 7
    assert cfg.kv_dim == 128

    with pytest.raises(ValueError, match="model_type"):
        ModelConfig(
            model_type="llama",
            vocab_size=100,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )

    with pytest.raises(ValueError, match="divisible by num_key_value_heads"):
        ModelConfig(
            model_type="qwen2",
            vocab_size=100,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=3,
        )

    with pytest.raises(ValueError, match="divisible by num_attention_heads"):
        ModelConfig(
            model_type="qwen2",
            vocab_size=100,
            hidden_size=30,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )


def test_rmsnorm_fp32_upcast() -> None:
    norm_fp32 = RMSNorm(hidden_size=8, eps=1e-6)
    norm_fp16 = RMSNorm(hidden_size=8, eps=1e-6).to(torch.float16)
    x_fp16 = torch.tensor(
        [[1000.0, -1000.0, 500.0, -500.0, 1200.0, -800.0, 300.0, -200.0]],
        dtype=torch.float16,
    )
    # Without FP32 upcasting, x^2 exceeds FP16 max (65504) and overflows to inf/nan.
    out_fp16 = norm_fp16(x_fp16)
    assert out_fp16.dtype == torch.float16
    assert torch.isfinite(out_fp16).all()

    ref_fp32 = norm_fp32(x_fp16.float()).to(torch.float16)
    assert torch.allclose(out_fp16, ref_fp32, atol=1e-3, rtol=1e-3)


def test_rope_properties() -> None:
    torch.manual_seed(0)
    head_dim = 16
    rope = RotaryEmbedding(head_dim=head_dim, rope_theta=10000.0)

    q_vec = torch.randn(1, 1, 1, head_dim)
    k_vec = torch.randn(1, 1, 1, head_dim)

    pos_a = torch.tensor([[3]], dtype=torch.long)
    pos_b = torch.tensor([[9]], dtype=torch.long)
    shift = 17
    pos_a_shifted = pos_a + shift
    pos_b_shifted = pos_b + shift

    cos_a, sin_a = rope(pos_a, dtype=torch.float32)
    cos_b, sin_b = rope(pos_b, dtype=torch.float32)
    q_a, _ = apply_rotary_pos_emb(q_vec, k_vec, cos_a, sin_a)
    _, k_b = apply_rotary_pos_emb(q_vec, k_vec, cos_b, sin_b)

    cos_as, sin_as = rope(pos_a_shifted, dtype=torch.float32)
    cos_bs, sin_bs = rope(pos_b_shifted, dtype=torch.float32)
    q_as, _ = apply_rotary_pos_emb(q_vec, k_vec, cos_as, sin_as)
    _, k_bs = apply_rotary_pos_emb(q_vec, k_vec, cos_bs, sin_bs)

    assert torch.allclose(q_a.norm(), q_vec.norm(), atol=1e-5)
    assert torch.allclose(k_b.norm(), k_vec.norm(), atol=1e-5)

    dot_orig = (q_a * k_b).sum()
    dot_shifted = (q_as * k_bs).sum()
    assert torch.allclose(dot_orig, dot_shifted, atol=1e-5)

    # Confirm dtype casts on parent preserve FP32 inv_freq.
    rope.to(dtype=torch.bfloat16)
    assert rope.inv_freq.dtype == torch.float32


def test_weight_audit_catches_schema_errors(tmp_path: Path) -> None:
    cfg = ModelConfig(
        model_type="qwen2",
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    specs = expected_weight_specs(cfg)
    base_weights = {k: torch.zeros(shape, dtype=torch.float32) for k, shape in specs.items()}

    def write_case(name: str, tensors: dict[str, torch.Tensor]) -> Path:
        case_dir = tmp_path / name
        case_dir.mkdir()
        (case_dir / "config.json").write_text(
            json.dumps(cfg.__dict__), encoding="utf-8"
        )
        save_file(tensors, str(case_dir / "model.safetensors"))
        return case_dir

    valid_dir = write_case("valid", base_weights)
    assert inspect_checkpoint(valid_dir, cfg).ok
    loaded = load_weights(valid_dir, cfg)
    assert set(loaded) == set(specs)

    missing_tensors = dict(base_weights)
    missing_tensors.pop("model.layers.0.self_attn.q_proj.bias")
    missing_dir = write_case("missing", missing_tensors)
    missing_audit = inspect_checkpoint(missing_dir, cfg)
    assert not missing_audit.ok
    assert "model.layers.0.self_attn.q_proj.bias" in missing_audit.missing_keys
    with pytest.raises(ValueError, match="missing_keys"):
        load_weights(missing_dir, cfg)

    extra_tensors = dict(base_weights)
    extra_tensors["model.layers.0.mlp.unexpected_bias"] = torch.zeros(24)
    extra_dir = write_case("extra", extra_tensors)
    extra_audit = inspect_checkpoint(extra_dir, cfg)
    assert not extra_audit.ok
    assert "model.layers.0.mlp.unexpected_bias" in extra_audit.unexpected_keys
    with pytest.raises(ValueError, match="unexpected_keys"):
        load_weights(extra_dir, cfg)

    bad_shape_tensors = dict(base_weights)
    bad_shape_tensors["model.layers.0.self_attn.k_proj.weight"] = torch.zeros((4, 16))
    bad_shape_dir = write_case("bad_shape", bad_shape_tensors)
    bad_shape_audit = inspect_checkpoint(bad_shape_dir, cfg)
    assert not bad_shape_audit.ok
    assert "model.layers.0.self_attn.k_proj.weight" in bad_shape_audit.shape_mismatches
    with pytest.raises(ValueError, match="shape_mismatches"):
        load_weights(bad_shape_dir, cfg)


def _load_hf_oracle(model_dir: Path):
    from transformers import AutoModelForCausalLM

    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.float32,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
    model.eval()
    return model


@torch.inference_mode()
def test_qwen25_05b_fp32_logit_parity() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if MODEL_DIR_OVERRIDE:
        model_dir = Path(MODEL_DIR_OVERRIDE)
    else:
        model_dir = Path(snapshot_download(repo_id=MODEL_REPO_ID))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    engine_model = Qwen2Model.from_pretrained_dir(
        model_dir, dtype=torch.float32, device="cpu"
    )
    hf_model = _load_hf_oracle(model_dir)

    print(f"\n=== Phase 1 FP32 Logit Parity ({MODEL_REPO_ID}) ===")
    print(
        f"{'Prompt':<42} {'Len':>4} {'LastMaxDiff':>12} {'FullMaxDiff':>12} "
        f"{'LastMeanDiff':>13} {'Top1(Eng/HF)'}"
    )
    print("-" * 105)

    for prompt in PARITY_PROMPTS:
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
        engine_logits = engine_model(input_ids)
        hf_logits = hf_model(input_ids=input_ids, use_cache=False).logits

        full_diff = (engine_logits - hf_logits).abs()
        last_diff = full_diff[:, -1, :]

        full_max_diff = full_diff.max().item()
        last_max_diff = last_diff.max().item()
        last_mean_diff = last_diff.mean().item()

        eng_top1 = int(torch.argmax(engine_logits[0, -1]).item())
        hf_top1 = int(torch.argmax(hf_logits[0, -1]).item())
        eng_tok = repr(tokenizer.decode([eng_top1]))
        hf_tok = repr(tokenizer.decode([hf_top1]))

        label = prompt.replace("\n", "\\n")
        if len(label) > 39:
            label = label[:36] + "..."
        print(
            f"{label:<42} {input_ids.shape[1]:>4} {last_max_diff:>12.3e} "
            f"{full_max_diff:>12.3e} {last_mean_diff:>13.3e} {eng_top1}({eng_tok}) / {hf_top1}({hf_tok})"
        )

        assert last_max_diff < PARITY_TOL, (
            f"Final-token max_abs_diff {last_max_diff:.3e} >= {PARITY_TOL:.1e} "
            f"for prompt {prompt!r}"
        )
        assert full_max_diff < PARITY_TOL, (
            f"Full-sequence max_abs_diff {full_max_diff:.3e} >= {PARITY_TOL:.1e} "
            f"for prompt {prompt!r}"
        )
        assert eng_top1 == hf_top1, (
            f"Top-1 token mismatch for prompt {prompt!r}: engine={eng_top1}, hf={hf_top1}"
        )

    p1_ids = tokenizer(PARITY_PROMPTS[0], return_tensors="pt")["input_ids"]
    eng_gen = engine_model.generate_naive(p1_ids, max_new_tokens=5)
    hf_gen = p1_ids.clone()
    for _ in range(5):
        hf_logits = hf_model(input_ids=hf_gen, use_cache=False).logits
        next_tok = torch.argmax(hf_logits[:, -1, :], dim=-1, keepdim=True)
        hf_gen = torch.cat([hf_gen, next_tok], dim=1)

    print(
        f"5-token greedy match on Prompt 1: engine={eng_gen[0, p1_ids.shape[1]:].tolist()} "
        f"hf={hf_gen[0, p1_ids.shape[1]:].tolist()} -> {repr(tokenizer.decode(eng_gen[0]))}"
    )
    assert torch.equal(eng_gen, hf_gen), "5-token greedy naive generation diverged from HF oracle"
