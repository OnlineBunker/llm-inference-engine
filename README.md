# From-Scratch LLM Inference & Quantization Engine

A clean, inspectable, gate-driven LLM inference engine built from raw PyTorch tensor math targeting **`Qwen/Qwen2.5-0.5B`** (and scaling cleanly to **`Qwen/Qwen2.5-1.5B`**) — paired with a zero-build, interactive visual textbook explaining every concept from first principles.

**Live Interactive Visual Explainer:** [https://OnlineBunker.github.io/llm-inference-engine/](https://OnlineBunker.github.io/llm-inference-engine/)

> **No black boxes in the engine runtime.** `transformers.AutoModelForCausalLM`, `model.generate()`, `accelerate`, `vllm`, and `bitsandbytes` are strictly forbidden inside `src/llm_engine/`. Hugging Face's model is allowed **only inside `tests/`** as a read-only mathematical oracle—and Phase 1 achieves **`0.000e+00`** max logit difference across three distinct prompts.

---

## Architecture Overview

```mermaid
flowchart LR
    Disk["config.json +<br/>model.safetensors"] --> Config["llm_engine.config<br/>ModelConfig"]
    Disk --> Weights["llm_engine.weights<br/>Safe Slice Audit & Load"]
    Config --> Weights
    Weights --> Model["llm_engine.model<br/>Qwen2Model (FP32 Parity)"]
    Config --> Layers["llm_engine.layers<br/>RMSNorm · RoPE · GQA · SwiGLU"]
    Layers --> Model
    Model --> Gate["tests/test_parity.py<br/>0.000e+00 vs HF Oracle"]
    Model -. "Phase 2" .-> KV["kv_cache.py<br/>Prefill / Decode Split"]
    KV -. "Phase 3" .-> Paged["paged_attention.py<br/>16-Tok Block Pool"]
    Model -. "Phase 4" .-> Quant["quantize.py<br/>INT8 / INT4 Packing"]
    Quant -. "Phase 5 (GPU)" .-> Triton["kernels/<br/>Fused Triton SRAM"]
```

```text
input_ids [B, S]
   └─► embed_tokens                 [B, S, hidden_size]
   └─► 24 × DecoderLayer            (RMSNorm → GQA+RoPE → +res → RMSNorm → SwiGLU → +res)
   └─► final RMSNorm                [B, S, hidden_size]
   └─► tied lm_head                 [B, S, vocab_size=151,936]  ──► next-token logits
```

---

## What's Inside the Interactive Site (`docs/`)

Zero bundler, zero framework—pure HTML, CSS, and vanilla JS served directly via GitHub Pages:

1. **Autoregressive Loop & KV Cache Playground:** Step through `"The cat sat on the"` comparing *Naive Re-read* (`O(N²)`) vs. *KV Cached* (`Prefill + 1-tok Decode`) with live token-op counts and work-saved metrics.
2. **Tensor Shape & GQA Visualizer:** Adjust `B`, `S`, `H_q`, and `H_kv` (or click `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, and `Llama-3 8B` presets) to inspect live tensor shapes, head-sharing graphs, and FP16 KV-cache savings.
3. **Quantization Precision & Memory Sandbox:** Toggle `FP32`, `FP16`, `INT8`, and `INT4` for a `1.5B` or `0.5B` model, inject outliers into a live float array to watch rounding error and INT4 nibble packing, and see why eager PyTorch INT4 can run slower before Phase 5 Triton SRAM fusion.
4. **Interactive 5-Phase Roadmap & Gates:** Expandable milestone cards detailing every input, output, hard verification gate, and serving metric.
5. **Layer-by-Layer Error Amplification Demo:** Inject a tiny bug at Layer `1–28` and compare blind final-output debugging against teacher-forced binary search (`≤ 5` probes).

---

## 5-Phase Roadmap & Verification Gates

| Phase | Focus | Key Concept | Serving Metric | Gate | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Weight Loader & Raw Decoder | Safetensors, RMSNorm, RoPE, GQA, SwiGLU | Max logit diff | `max \|diff\| < 1e-4` in FP32 | **Verified (`0.000e+00`)** |
| **2** | KV Cache & Prefill/Decode | Memoization, temperature / top-p sampling | TTFT, TPOT | Exact token match + 5×–10× speedup | **Verified (`12.75×` decode)** |
| **3** | PagedAttention & Batching | 16-token OS-style blocks, iteration scheduler | KV waste %, `req/sec` | Match single-req + throughput gain | **Verified (`1.59× req/s`)** |
| **4** | Quantization (INT8 & INT4) | Per-channel INT8, group-wise INT4 packing | VRAM, WikiText-2 PPL | ~50–70% drop + eager slowdown logged | **Verified (`-49.9% / -74.2% lin`)** |
| **5** | Triton Kernels (CUDA GPU) | Fused RMSNorm+RoPE, W4A16, paged decode | `tok/s`, HBM GB/s | Faster than Phase 4 eager baseline | Implemented — [Pending Colab GPU Run](https://colab.research.google.com/github/OnlineBunker/llm-inference-engine/blob/main/notebooks/milestone5_colab_gpu.ipynb) |

### Measured Phase 1 Results (`BENCHMARKS.md`)

Run on CPU (`Intel Xeon Platinum 8581C`, 4 vCPUs, 15 GiB RAM, `PyTorch 2.16.0+cpu`, `Qwen/Qwen2.5-0.5B`):

| Metric | Observed Value |
| :--- | :--- |
| Checkpoint audit (`model.safetensors`) | `290` BF16 tensors · `494,032,768` params · `988.07 MB` (`PASS`) |
| FP32 Logit Parity (3 distinct prompts) | **`0.000e+00`** final-token & full-sequence max abs diff |
| 5-token greedy match (`"The capital of France is"`) | Exact match: `[12095, 13, 1084, 374, 279]` → `' Paris. It is the'` |
| Warmed single forward pass (5 tok / 22 tok) | `95.81 ms` / `142.98 ms` |
| 20-token `generate_naive()` baseline | `2.541 s` total · `127.03 ms/tok` · `7.87 tok/s` |
| FP32 unique parameter RAM | `1.976 GB` |

### Measured Phase 2 Results (`scripts/benchmark.py`, `BENCHMARKS.md`)

| Case | Prompt (P) | New (G) | Naive ms/tok | TTFT (ms) | TPOT (ms) | Decode tok/s | Total Speedup | Decode Speedup | KV Cache | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short (Phase 1 baseline) | 5 | 20 | 148.75 | 144.22 | 64.44 | 15.52 | 2.17x | 2.31x | 0.61 MB | EXACT MATCH |
| Long (`P=256`) | 256 | 32 | 809.16 | 507.91 | 63.48 | 15.75 | 10.46x | 12.75x | 7.08 MB | EXACT MATCH |

- `tests/test_kv_cache.py`: `exact_match=True` on all 3 prompts, max per-step logit diff `2.193e-05`, `11.29x`–`12.23x` decode speedup at `P=256, G=24`.

### Measured Phase 3 Results (`tests/test_paged.py`, `BENCHMARKS.md`)

Workload: `8` concurrent variable-length prompts (`4`–`32` generated tokens), `max_batch_size=4`, `block_size=16`, FP32 CPU (`8/8 EXACT MATCH` vs. single-request `model.generate()`, **`0` leaked blocks**):

| Mode | Iterations | Wall Time | Throughput (`req/s`) | Gen `tok/s` | Peak KV RAM | Max Waste / Req | Avg KV Waste |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Batching (contiguous, 128 tok/slot) | 62 | 6.698 s | 1.194 | 20.45 | 12.58 MB | 124 tok/req | 84.2% |
| **Continuous Batching (Paged, 16-tok blocks)** | **42** | **4.214 s** | **1.898** | **32.51** | **4.33 MB (11 blocks)** | **15 tok/req** | **23.6%** |

- **Throughput gain:** **`1.59x req/s`** (`1.59x tok/s`) · **Peak KV drop:** **`65.6%` smaller** (`12.58 MB → 4.33 MB`).

### Measured Phase 4 Results (`tests/test_quant.py`, `BENCHMARKS.md`)

Evaluated on `Qwen/Qwen2.5-0.5B` (CPU, FP16 baseline, `168` quantized decoder linears, tied `embed_tokens`/`lm_head` kept FP16), WikiText-2 test split (`4,096` tokens, `max_length=256`, `stride=256`, FP32 CE), and eager latency (`P=64, G=16`):

| Precision | Linear MB | Linear Drop | Total MB | Total Drop | WikiText-2 PPL | TTFT (ms) | TPOT (ms) | vs. FP16 TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 (baseline) | 715.71 | 0.00% | 988.07 | 0.00% | 22.2668 (`1.000x`) | 203.88 | 76.03 | `1.00x` |
| **INT8 (per-channel)** | **358.49** | **49.91%** | **630.85** | **36.15%** | **22.3861** (`1.005x`) | 344.48 | 177.80 | **`2.34x` slower** |
| **INT4 (group-128)** | **184.56** | **74.21%** | **456.92** | **53.76%** | **30.6385** (`1.376x`) | 439.67 | 266.29 | **`3.50x` slower** |
| **INT4 (group-64)** | **190.15** | **73.43%** | **462.51** | **53.19%** | **27.5308** (`1.236x`) | 453.53 | 268.30 | **`3.53x` slower** |

- **The Phase 4 eager trap measured live:** Compressing weights cuts decoder linear RAM by **`49.91%`–`74.21%`**, yet unpacking nibbles and materializing temporary full-size FP16 matrices before every `F.linear` makes eager PyTorch decode **`2.34x–3.53x` slower**—motivating Phase 5's fused Triton kernels.

---

## Quickstart

```bash
git clone https://github.com/OnlineBunker/llm-inference-engine.git
cd llm-inference-engine

# Create venv and install dependencies (CPU wheel example)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Audit raw .safetensors metadata without loading weights into RAM
.venv/bin/python scripts/inspect_weights.py --repo-id Qwen/Qwen2.5-0.5B

# 2. Verify Phases 1–4 gates (honors LLM_ENGINE_REPO_ID, LLM_ENGINE_MODEL_DIR,
#    LLM_ENGINE_WIKITEXT2_PATH, and LLM_ENGINE_PPL_TOKENS overrides)
.venv/bin/pytest -v -s tests/test_parity.py tests/test_kv_cache.py tests/test_paged.py tests/test_quant.py

# 3. Run standardized Phase 1 vs. Phase 2 benchmark (CUDA-synced on GPU; --runs N takes median)
.venv/bin/python scripts/benchmark.py --repo-id Qwen/Qwen2.5-0.5B --include-short --runs 3
```

To preview the interactive website locally:

```bash
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000
```

---

## How to Read This Repo (Student Guide)

If this is your first inference engine, read files in this exact order—each module explains *why* it exists in its docstring before showing *how* it works:

1. [`src/llm_engine/config.py`](src/llm_engine/config.py) — Immutable `ModelConfig` parsed from `config.json` (why we never hardcode `896` or `14`).
2. [`src/llm_engine/weights.py`](src/llm_engine/weights.py) — Binary `.safetensors` header parsing, Qwen2 QKV bias checks, and zero-copy auditing.
3. [`src/llm_engine/layers.py`](src/llm_engine/layers.py) — `RMSNorm` (FP32 upcasting), `RotaryEmbedding` (clock-hand positions), `GroupedQueryAttention` (KV cache + paged), `SwiGLU`, and `DecoderLayer`.
4. [`src/llm_engine/model.py`](src/llm_engine/model.py) — Full forward pass, strict 1:1 weight accounting, tied-embedding re-bind protection, Prefill/Decode split, `forward_paged()`, and the intentionally slow `generate_naive()` baseline.
5. [`tests/test_parity.py`](tests/test_parity.py) — Automated proof that `src/` never imports wrappers and matches the oracle to `0.000e+00`.
6. [`src/llm_engine/kv_cache.py`](src/llm_engine/kv_cache.py) & [`tests/test_kv_cache.py`](tests/test_kv_cache.py) — Hardened per-layer `KVCache`, NaN/Inf-guarded sampling, edge-case coverage, and the `11.29x`–`12.75x` decode speedup proof.
7. [`src/llm_engine/paged_attention.py`](src/llm_engine/paged_attention.py) & [`tests/test_paged.py`](tests/test_paged.py) — 16-token virtual KV block pool, preemption, continuous batching scheduler, and `1.59x req/s` / `65.6%` KV savings proof.
8. [`src/llm_engine/quantize.py`](src/llm_engine/quantize.py) & [`tests/test_quant.py`](tests/test_quant.py) — Per-channel INT8, packed group-wise INT4 (`group_size=128` & `64`), deduplicated memory accounting, WikiText-2 perplexity, and the measured `2.34x–3.53x` eager dequantization slowdown proof.
9. [`src/llm_engine/kernels/`](src/llm_engine/kernels/__init__.py) (`rmsnorm_rope.py`, `quant_matmul.py`, `paged_decode.py`), [`tests/test_kernels.py`](tests/test_kernels.py), [`scripts/benchmark_triton.py`](scripts/benchmark_triton.py), and [`notebooks/milestone5_colab_gpu.ipynb`](notebooks/milestone5_colab_gpu.ipynb) — Phase 5 fused Triton kernels, CPU-safe reference contracts, and turnkey Google Colab Pro GPU benchmark notebook.

---

## License & Constraints

This codebase follows strict educational transparency rules captured in [`AGENTS.md`](AGENTS.md) and real terminal logging in [`BENCHMARKS.md`](BENCHMARKS.md).
