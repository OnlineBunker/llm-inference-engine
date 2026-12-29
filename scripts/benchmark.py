"""Standardized benchmark runner comparing Phase 1 naive vs. Phase 2 KV-cache decode.

Hard constraint note:
    This script uses ``transformers.AutoTokenizer`` for text <-> token IDs only.
    It never imports ``AutoModelForCausalLM`` or any high-level model wrapper.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import statistics
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_engine.kv_cache import KVCache, sample_next_token
from llm_engine.model import Qwen2Model

LONG_SEED_TEXT = (
    "Modern autoregressive language models generate text one token at a time. "
    "Without a key-value cache, each decode step recomputes attention keys and "
    "values for every preceding token across every transformer layer, resulting "
    "in quadratic work as sequence length grows. By splitting inference into a "
    "parallel prefill phase and a single-token decode phase backed by a "
    "pre-allocated KV cache, previously computed keys and values are reused "
    "directly from memory. "
)

SHORT_PROMPT = "The capital of France is"

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass(frozen=True)
class BenchmarkResult:
    """Observed timing, memory, and parity metrics for one (prompt_len, new_tokens) run."""

    label: str
    prompt_len: int
    new_tokens: int
    runs: int
    naive_total_s: float
    naive_ms_per_tok: float
    naive_tok_per_s: float
    ttft_ms: float
    decode_total_ms: float
    tpot_ms: float
    decode_tok_per_s: float
    cached_total_s: float
    kv_cache_mb: float
    total_speedup: float
    decode_speedup: float
    exact_match: bool


def _sync_device(device: str) -> None:
    """Synchronize CUDA streams so GPU kernel time is measured accurately."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def resolve_model_dir(model_dir: str | None, repo_id: str) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_id))


def build_prompt_ids(tokenizer, target_len: int) -> torch.Tensor:
    """Build a deterministic prompt tensor of exact length ``target_len`` tokens."""
    seed_ids = tokenizer(LONG_SEED_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"]
    repeats = (target_len + seed_ids.shape[1] - 1) // seed_ids.shape[1]
    return seed_ids.repeat(1, repeats)[:, :target_len].contiguous()


@torch.inference_mode()
def run_case(
    model: Qwen2Model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    label: str,
    dtype: torch.dtype,
    device: str,
    runs: int = 1,
) -> BenchmarkResult:
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}.")

    bsz, prompt_len = input_ids.shape
    total_len = prompt_len + max_new_tokens

    # Warmup both code paths so one-time kernel setup does not skew timings.
    warm_cache = KVCache(
        model.config, batch_size=bsz, max_seq_len=prompt_len + 2, dtype=dtype, device=device
    )
    _ = model.generate(input_ids, max_new_tokens=2, kv_cache=warm_cache)
    _ = model.generate_naive(input_ids, max_new_tokens=2)
    _sync_device(device)

    naive_times: list[float] = []
    ttft_times: list[float] = []
    decode_times: list[float] = []
    all_exact = True

    kv_cache = KVCache(
        model.config,
        batch_size=bsz,
        max_seq_len=total_len,
        dtype=dtype,
        device=device,
    )

    for _ in range(runs):
        # Phase 1 baseline: full prefix recompute per token
        _sync_device(device)
        t0 = time.perf_counter()
        naive_out = model.generate_naive(input_ids, max_new_tokens=max_new_tokens)
        _sync_device(device)
        naive_times.append(time.perf_counter() - t0)

        # Phase 2 KV cache: prefill + decode split
        _sync_device(device)
        t_prefill_start = time.perf_counter()
        logits = model.prefill(input_ids, kv_cache)
        next_token = sample_next_token(logits, temperature=0.0)
        _sync_device(device)
        ttft_times.append(time.perf_counter() - t_prefill_start)

        generated = [next_token]
        _sync_device(device)
        t_decode_start = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            logits = model.decode_step(next_token, kv_cache)
            next_token = sample_next_token(logits, temperature=0.0)
            generated.append(next_token)
        _sync_device(device)
        decode_times.append(time.perf_counter() - t_decode_start)

        cached_out = torch.cat([input_ids, *generated], dim=1)
        if not torch.equal(naive_out, cached_out):
            all_exact = False

    naive_total_s = statistics.median(naive_times)
    ttft_s = statistics.median(ttft_times)
    decode_total_s = statistics.median(decode_times)

    naive_ms_per_tok = (naive_total_s / max_new_tokens) * 1000.0
    naive_tok_per_s = max_new_tokens / naive_total_s
    cached_total_s = ttft_s + decode_total_s
    decode_steps = max(1, max_new_tokens - 1)
    tpot_ms = (decode_total_s / decode_steps) * 1000.0
    decode_tok_per_s = decode_steps / decode_total_s if decode_total_s > 0 else float("inf")

    return BenchmarkResult(
        label=label,
        prompt_len=prompt_len,
        new_tokens=max_new_tokens,
        runs=runs,
        naive_total_s=naive_total_s,
        naive_ms_per_tok=naive_ms_per_tok,
        naive_tok_per_s=naive_tok_per_s,
        ttft_ms=ttft_s * 1000.0,
        decode_total_ms=decode_total_s * 1000.0,
        tpot_ms=tpot_ms,
        decode_tok_per_s=decode_tok_per_s,
        cached_total_s=cached_total_s,
        kv_cache_mb=kv_cache.memory_bytes / 1e6,
        total_speedup=naive_total_s / cached_total_s,
        decode_speedup=naive_ms_per_tok / tpot_ms,
        exact_match=all_exact,
    )


def print_results(results: list[BenchmarkResult]) -> None:
    runs_suffix = f" (median of {results[0].runs} runs)" if results and results[0].runs > 1 else ""
    print(f"\n=== Phase 1 Naive vs. Phase 2 KV Cache Benchmark{runs_suffix} ===")
    print(
        "| Case | Prompt (P) | New (G) | Naive ms/tok | TTFT (ms) | TPOT (ms) "
        "| Decode tok/s | Total Speedup | Decode Speedup | KV Cache | Parity |"
    )
    print(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    )
    for r in results:
        parity = "EXACT MATCH" if r.exact_match else "MISMATCH"
        print(
            f"| {r.label} | {r.prompt_len} | {r.new_tokens} | "
            f"{r.naive_ms_per_tok:.2f} | {r.ttft_ms:.2f} | {r.tpot_ms:.2f} | "
            f"{r.decode_tok_per_s:.2f} | {r.total_speedup:.2f}x | {r.decode_speedup:.2f}x | "
            f"{r.kv_cache_mb:.2f} MB | {parity} |"
        )
    print("")
    for r in results:
        print(
            f"[{r.label}] naive_total={r.naive_total_s:.3f}s ({r.naive_tok_per_s:.2f} tok/s), "
            f"cached_total={r.cached_total_s:.3f}s (decode={r.decode_total_ms:.1f} ms), "
            f"exact_match={r.exact_match}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Phase 1 naive generation vs. Phase 2 KV-cached Prefill/Decode."
    )
    parser.add_argument("--repo-id", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="float32")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of timed iterations per case; reports median timings.",
    )
    parser.add_argument(
        "--include-short",
        action="store_true",
        help="Also benchmark the Phase 1 short prompt (P=5, G=20).",
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    from transformers import AutoTokenizer

    model_dir = resolve_model_dir(args.model_dir, args.repo_id)
    dtype = DTYPE_MAP[args.dtype]
    print(
        f"Loading {args.repo_id} from {model_dir} "
        f"(dtype={args.dtype}, device={args.device}, runs={args.runs})..."
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = Qwen2Model.from_pretrained_dir(model_dir, dtype=dtype, device=args.device)

    results: list[BenchmarkResult] = []
    if args.include_short:
        short_ids = tokenizer(SHORT_PROMPT, return_tensors="pt")["input_ids"].to(args.device)
        results.append(
            run_case(
                model,
                short_ids,
                max_new_tokens=20,
                label="Short (Phase 1 baseline)",
                dtype=dtype,
                device=args.device,
                runs=args.runs,
            )
        )

    long_ids = build_prompt_ids(tokenizer, args.prompt_tokens).to(args.device)
    results.append(
        run_case(
            model,
            long_ids,
            max_new_tokens=args.max_new_tokens,
            label=f"Long (P={args.prompt_tokens})",
            dtype=dtype,
            device=args.device,
            runs=args.runs,
        )
    )

    print_results(results)
    return 0 if all(r.exact_match for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
