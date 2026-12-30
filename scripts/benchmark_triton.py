"""Phase 5 GPU benchmark & HBM bandwidth profiler (Triton vs. Eager PyTorch).

Usage on a CUDA GPU (e.g., Google Colab Pro T4 / L4 / A100):
    python scripts/benchmark_triton.py --repo-id Qwen/Qwen2.5-0.5B
    python scripts/benchmark_triton.py --repo-id Qwen/Qwen2.5-1.5B
    python scripts/benchmark_triton.py --skip-model

Notes:
    Runtime never imports AutoModelForCausalLM, accelerate, vllm, or bitsandbytes.
    Prints a copy-ready Markdown summary block formatted for BENCHMARKS.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from llm_engine.kernels import (
    fused_rmsnorm_rope,
    fused_w4a16_matmul,
    fused_w8a16_matmul,
    paged_attention_decode,
    paged_attention_decode_reference,
    rmsnorm_rope_reference,
    triton_cuda_available,
)
from llm_engine.kv_cache import KVCache
from llm_engine.model import Qwen2Model
from llm_engine.quantize import (
    QuantizedLinearINT4,
    QuantizedLinearINT8,
    measure_model_memory,
    quantize_model,
    set_triton_enabled,
)

# Approximate theoretical peak HBM / GDDR bandwidth (GB/s) for common GPUs.
_PEAK_BW_TABLE: list[tuple[str, float]] = [
    ("H100 SXM", 3350.0),
    ("H100", 2000.0),
    ("A100-SXM4-80GB", 2039.0),
    ("A100 80GB", 2039.0),
    ("A100-PCIE-40GB", 1555.0),
    ("A100 40GB", 1555.0),
    ("A100", 1555.0),
    ("RTX 4090", 1008.0),
    ("RTX 3090", 936.0),
    ("V100", 900.0),
    ("P100", 732.0),
    ("RTX 4080", 717.0),
    ("L40", 864.0),
    ("T4", 320.0),
    ("L4", 300.0),
]

SEED_TEXT = (
    "Modern autoregressive language models spend most of single-user decode time "
    "streaming weights from GPU HBM rather than performing arithmetic. Custom "
    "Triton kernels fuse dequantization, normalization, RoPE, and paged KV reads "
    "inside on-chip SRAM so memory compression translates into real throughput. "
)


def _detect_peak_bw_gbs(gpu_name: str, override: float | None) -> float | None:
    if override is not None:
        return override
    upper = gpu_name.upper()
    for token, gbs in _PEAK_BW_TABLE:
        if token.upper() in upper:
            return gbs
    return None


def _fmt_bw(achieved_gbs: float, peak_gbs: float | None) -> str:
    if peak_gbs is None or peak_gbs <= 0:
        return f"{achieved_gbs:.1f} GB/s"
    return f"{achieved_gbs:.1f} GB/s ({achieved_gbs / peak_gbs * 100.0:.1f}%)"


def _resolve_model_dir(repo_id: str, model_dir: str | None) -> Path:
    if model_dir:
        return Path(model_dir)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_id))


def _bench_ms(fn, warmup: int = 25, rep: int = 100) -> float:
    import triton.testing

    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


def _measure_model_decode(
    model: Qwen2Model,
    prompt_ids: torch.Tensor,
    gen_tokens: int,
    *,
    device: torch.device,
) -> tuple[float, float, float, float]:
    cache = KVCache(
        model.config,
        batch_size=1,
        max_seq_len=prompt_ids.shape[1] + gen_tokens,
        dtype=torch.float16,
        device=device,
    )
    # Warmup (compiles Triton kernels before timing).
    logits = model.prefill(prompt_ids, cache)
    tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    for _ in range(4):
        logits = model.decode_step(tok, cache)
        tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    torch.cuda.synchronize(device)

    # Timed run.
    t0 = time.perf_counter()
    logits = model.prefill(prompt_ids, cache)
    torch.cuda.synchronize(device)
    t_prefill = time.perf_counter()
    tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

    t_dec0 = time.perf_counter()
    for _ in range(gen_tokens):
        logits = model.decode_step(tok, cache)
        tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    torch.cuda.synchronize(device)
    t_dec1 = time.perf_counter()

    ttft_ms = (t_prefill - t0) * 1000.0
    tpot_ms = ((t_dec1 - t_dec0) * 1000.0) / gen_tokens
    tok_s = 1000.0 / tpot_ms
    mem = measure_model_memory(model)
    # Estimate minimum bytes streamed per decode token (weights + average KV read).
    avg_ctx = prompt_ids.shape[1] + gen_tokens / 2.0
    kv_read_bytes = (
        2
        * model.config.num_hidden_layers
        * model.config.num_key_value_heads
        * avg_ctx
        * model.config.head_dim
        * 2
    )
    bw_gbs = (mem.total_bytes + kv_read_bytes) / (tpot_ms / 1000.0) / 1e9
    return ttft_ms, tpot_ms, tok_s, bw_gbs


def run_microbenchmarks(peak_bw_gbs: float | None) -> list[str]:
    lines: list[str] = []
    lines.append("### Kernel Microbenchmarks (`triton.testing.do_bench`, FP16)")
    lines.append("")
    lines.append("| Kernel / Shape | Eager PyTorch (ms) | Triton Fused (ms) | Speedup | Effective HBM BW |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")

    # 1. RMSNorm + RoPE
    for shape_label, x_shape in (
        ("RMSNorm+RoPE `[1, 14, 1, 64]`", (1, 14, 1, 64)),
        ("RMSNorm+RoPE `[1, 14, 128, 64]`", (1, 14, 128, 64)),
    ):
        x = torch.randn(*x_shape, dtype=torch.float16, device="cuda")
        w = torch.randn(x_shape[-1], dtype=torch.float16, device="cuda")
        cos = torch.cos(torch.randn(x_shape[0], x_shape[2], x_shape[3], dtype=torch.float16, device="cuda"))
        sin = torch.sin(torch.randn(x_shape[0], x_shape[2], x_shape[3], dtype=torch.float16, device="cuda"))
        ms_eager = _bench_ms(lambda: rmsnorm_rope_reference(x, w, cos, sin))
        ms_triton = _bench_ms(lambda: fused_rmsnorm_rope(x, w, cos, sin))
        bytes_rw = (2 * x.numel() + w.numel() + 2 * cos.numel()) * 2
        bw = bytes_rw / (ms_triton / 1000.0) / 1e9
        lines.append(
            f"| {shape_label} | {ms_eager:.4f} | {ms_triton:.4f} | {ms_eager / ms_triton:.2f}x | {_fmt_bw(bw, peak_bw_gbs)} |"
        )

    # 2. W8A16 & W4A16 GEMV (M=1) on Qwen2.5-0.5B MLP shapes
    for out_f, in_f in ((4864, 896), (896, 4864)):
        x = torch.randn(1, in_f, dtype=torch.float16, device="cuda")
        lin = torch.nn.Linear(in_f, out_f, bias=False, dtype=torch.float16, device="cuda")
        fp16_ms = _bench_ms(lambda: lin(x))
        fp16_bytes = (out_f * in_f + in_f + out_f) * 2
        fp16_bw = fp16_bytes / (fp16_ms / 1000.0) / 1e9
        lines.append(
            f"| Linear FP16 `{out_f}×{in_f}` (ref) | {fp16_ms:.4f} | — | — | {_fmt_bw(fp16_bw, peak_bw_gbs)} |"
        )

        q8_e = QuantizedLinearINT8.from_linear(lin, scale_dtype=torch.float16, use_triton=False).cuda()
        ms_8e = _bench_ms(lambda: q8_e(x))
        ms_8t = _bench_ms(lambda: fused_w8a16_matmul(x, q8_e.qweight, q8_e.scales))
        w8_bytes = out_f * in_f + out_f * 2 + (in_f + out_f) * 2
        bw_8 = w8_bytes / (ms_8t / 1000.0) / 1e9
        lines.append(
            f"| W8A16 `{out_f}×{in_f}` (M=1) | {ms_8e:.4f} | {ms_8t:.4f} | {ms_8e / ms_8t:.2f}x | {_fmt_bw(bw_8, peak_bw_gbs)} |"
        )

        for gs in (128, 64):
            q4_e = QuantizedLinearINT4.from_linear(
                lin, group_size=gs, scale_dtype=torch.float16, use_triton=False
            ).cuda()
            ms_4e = _bench_ms(lambda: q4_e(x))
            ms_4t = _bench_ms(
                lambda: fused_w4a16_matmul(x, q4_e.qweight, q4_e.scales, group_size=gs)
            )
            w4_bytes = out_f * (in_f // 2) + out_f * (in_f // gs) * 2 + (in_f + out_f) * 2
            bw_4 = w4_bytes / (ms_4t / 1000.0) / 1e9
            lines.append(
                f"| W4A16 `g={gs}` `{out_f}×{in_f}` (M=1) | {ms_4e:.4f} | {ms_4t:.4f} | {ms_4e / ms_4t:.2f}x | {_fmt_bw(bw_4, peak_bw_gbs)} |"
            )

    # 3. PagedAttention Decode (batch=8, ctx=512, 14Q / 2KV, head_dim=64, block=16)
    bsz, ctx_len, nq, nkv, hd, bs = 8, 512, 14, 2, 64, 16
    n_blks = ctx_len // bs
    total_blks = bsz * n_blks
    kp = torch.randn(total_blks, nkv, bs, hd, dtype=torch.float16, device="cuda")
    vp = torch.randn(total_blks, nkv, bs, hd, dtype=torch.float16, device="cuda")
    bt = torch.randperm(total_blks, dtype=torch.int32, device="cuda").reshape(bsz, n_blks)
    cl = torch.full((bsz,), ctx_len, dtype=torch.int32, device="cuda")
    q = torch.randn(bsz, nq, hd, dtype=torch.float16, device="cuda")
    ms_pa_e = _bench_ms(lambda: paged_attention_decode_reference(q, kp, vp, bt, cl))
    ms_pa_t = _bench_ms(lambda: paged_attention_decode(q, kp, vp, bt, cl))
    pa_bytes = (2 * bsz * nkv * ctx_len * hd + bsz * nq * hd * 2) * 2
    pa_bw = pa_bytes / (ms_pa_t / 1000.0) / 1e9
    lines.append(
        f"| PagedAttn Decode `B=8, ctx=512, 14Q/2KV` | {ms_pa_e:.4f} | {ms_pa_t:.4f} | {ms_pa_e / ms_pa_t:.2f}x | {_fmt_bw(pa_bw, peak_bw_gbs)} |"
    )
    return lines


def run_end_to_end(
    repo_id: str,
    model_dir_override: str | None,
    prompt_len: int,
    gen_tokens: int,
    peak_bw_gbs: float | None,
) -> list[str]:
    from transformers import AutoTokenizer

    model_dir = _resolve_model_dir(repo_id, model_dir_override)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    ids = tokenizer.encode(SEED_TEXT, return_tensors="pt").to(device)
    while ids.shape[1] < prompt_len:
        ids = torch.cat([ids, ids], dim=1)
    ids = ids[:, :prompt_len]

    lines: list[str] = []
    lines.append(
        f"### End-to-End Model Decode (`{repo_id}`, FP16 activations, `P={prompt_len}, G={gen_tokens}`)"
    )
    lines.append("")
    lines.append(
        "| Mode | Model MB | TTFT (ms) | TPOT (ms) | Decode tok/s | vs. Eager | vs. FP16 | Est. HBM BW |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    model_fp16 = Qwen2Model.from_pretrained_dir(model_dir, dtype=torch.float16, device=device)
    fp16_mb = measure_model_memory(model_fp16).total_mb
    fp16_ttft, fp16_tpot, fp16_tps, fp16_bw = _measure_model_decode(
        model_fp16, ids, gen_tokens, device=device
    )
    lines.append(
        f"| FP16 (baseline) | {fp16_mb:.2f} | {fp16_ttft:.2f} | {fp16_tpot:.2f} | {fp16_tps:.2f} | — | 1.00x | {_fmt_bw(fp16_bw, peak_bw_gbs)} |"
    )

    for label, bits, gs in (("INT8 (per-channel)", 8, 128), ("INT4 (group-128)", 4, 128)):
        qm = quantize_model(model_fp16, bits=bits, group_size=gs, scale_dtype=torch.float16, inplace=False)
        qm.to(device)
        q_mb = measure_model_memory(qm).total_mb

        set_triton_enabled(qm, False)
        e_ttft, e_tpot, e_tps, e_bw = _measure_model_decode(qm, ids, gen_tokens, device=device)
        lines.append(
            f"| {label} Eager (P4) | {q_mb:.2f} | {e_ttft:.2f} | {e_tpot:.2f} | {e_tps:.2f} | 1.00x | {fp16_tpot / e_tpot:.2f}x | {_fmt_bw(e_bw, peak_bw_gbs)} |"
        )

        set_triton_enabled(qm, True)
        t_ttft, t_tpot, t_tps, t_bw = _measure_model_decode(qm, ids, gen_tokens, device=device)
        lines.append(
            f"| **{label} Triton (P5)** | **{q_mb:.2f}** | **{t_ttft:.2f}** | **{t_tpot:.2f}** | **{t_tps:.2f}** | **{e_tpot / t_tpot:.2f}x** | **{fp16_tpot / t_tpot:.2f}x** | **{_fmt_bw(t_bw, peak_bw_gbs)}** |"
        )
        del qm
        torch.cuda.empty_cache()

    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 5 Triton kernels on a CUDA GPU.")
    parser.add_argument("--repo-id", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--peak-bw-gbs", type=float, default=None)
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    if not triton_cuda_available():
        raise SystemExit(
            "CUDA GPU + Triton not detected. Run this script on Google Colab Pro (T4/L4/A100) "
            "or a Linux machine with an NVIDIA GPU and Triton installed."
        )

    import triton

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    peak_bw = _detect_peak_bw_gbs(gpu_name, args.peak_bw_gbs)

    report: list[str] = [
        "## Milestone 5: Custom Triton Kernels & Profiling (CUDA GPU)",
        f"- **GPU:** `{gpu_name}` ({vram_gb:.1f} GB VRAM)",
        f"- **Theoretical Peak BW:** `{f'{peak_bw:.0f} GB/s' if peak_bw else 'unknown (pass --peak-bw-gbs)'}`",
        f"- **PyTorch:** `{torch.__version__}` · **Triton:** `{triton.__version__}`",
        "",
    ]

    report.extend(run_microbenchmarks(peak_bw))
    if not args.skip_model:
        report.append("")
        report.extend(
            run_end_to_end(args.repo_id, args.model_dir, args.prompt_len, args.gen_tokens, peak_bw)
        )

    print("\n" + "=" * 72)
    print("COPY-READY BENCHMARKS.md OUTPUT")
    print("=" * 72 + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
