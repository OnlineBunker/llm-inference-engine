# Project Specification: From-Scratch LLM Inference & Quantization Engine

## 1. Project Mission
Build a clean, inspectable, from-scratch LLM inference and quantization engine in Python/PyTorch (and Triton for Phase 5) that executes a modern open-weight decoder model (**Qwen2.5-0.5B** for fast local dev, scaling to **Qwen2.5-1.5B**).

The repository also serves as a **living textbook for students**, paired with a zero-build interactive visual explainer in `docs/` deployed automatically to GitHub Pages.

### Hard Constraints (Non-Negotiable)
1. **No High-Level Model Wrappers:** Never use `transformers.AutoModelForCausalLM`, `model.generate()`, `accelerate`, `vllm`, or `bitsandbytes` in the engine runtime (`src/`).
2. **Permitted External Dependencies:**
   - `safetensors` (raw weight loading)
   - `torch` (tensor ops, manual math)
   - `triton` (Phase 5 custom GPU kernels)
   - `transformers.AutoTokenizer` (text <-> token IDs only)
   - `transformers.AutoModelForCausalLM` is **strictly restricted to `tests/`** as a read-only reference oracle for numerical parity checks.
3. **Gate-Driven Execution:** Work **one milestone at a time**. Do not implement Milestone N+1 logic until Milestone N's verification gate passes with printed terminal proof. (Phase 2–5 files under `src/llm_engine/` are intentionally typed educational interface scaffolds raising `NotImplementedError` until their gate opens.)

---

## 2. Repository Structure
```text
llm-inference-engine/
├── AGENTS.md                        # Master 5-phase engineering specification
├── BENCHMARKS.md                    # Real logged metrics (parity, TTFT, TPOT, VRAM, PPL, GB/s)
├── README.md                        # Student-friendly landing page & reading guide
├── pyproject.toml                   # Editable package config (src/ layout)
├── .github/workflows/pages.yml      # Automated GitHub Pages deployment for docs/
├── docs/                            # Zero-build interactive visual explainer (GitHub Pages root)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── src/llm_engine/
│   ├── __init__.py                  # Public Phase 1–4 exports
│   ├── config.py                    # Phase 1: ModelConfig dataclass parsed from config.json
│   ├── weights.py                   # Phase 1: .safetensors auditor & loader
│   ├── layers.py                    # Phase 1–3: RMSNorm, RoPE, GQA (KV cache + paged), SwiGLU
│   ├── model.py                     # Phase 1–3: Full decoder, Prefill/Decode, forward_paged & naive baseline
│   ├── kv_cache.py                  # Phase 2: Pre-allocated KV cache & hardened sampling loop
│   ├── paged_attention.py           # Phase 3: 16-token block pool & continuous batching scheduler
│   ├── quantize.py                  # Phase 4: Per-channel INT8, packed group-wise INT4, memory & perplexity
│   └── kernels/
│       ├── __init__.py              # Phase 5: CPU-safe lazy Triton kernel exports
│       ├── rmsnorm_rope.py          # Phase 5: Fused RMSNorm & RMSNorm+RoPE Triton kernels
│       ├── quant_matmul.py          # Phase 5: Fused W4A16 & W8A16 GEMV/matmul Triton kernels
│       └── paged_decode.py          # Phase 5: Fused PagedAttention online-softmax decode kernel
├── tests/
│   ├── __init__.py
│   ├── test_parity.py               # Phase 1: AST import audit, unit tests & HF oracle parity
│   ├── test_kv_cache.py             # Phase 2: KVCache hardening, edge cases, parity & >=5x speedup gate
│   ├── test_paged.py                # Phase 3: Block pool, preemption, parity, waste & req/s gate
│   ├── test_quant.py                # Phase 4: INT8/INT4 unit checks, memory drop, WikiText-2 PPL & eager latency gate
│   └── test_kernels.py              # Phase 5: CPU contracts/refs + CUDA Triton parity tests
├── notebooks/
│   └── milestone5_colab_gpu.ipynb   # Turnkey Google Colab Pro GPU parity & benchmark notebook
└── scripts/
    ├── inspect_weights.py           # CLI to audit .safetensors keys, shapes, and dtypes
    ├── verify_parity.py             # CLI wrapper running tests/test_parity.py
    ├── benchmark.py                 # Phase 2: CUDA-aware TTFT/TPOT/speedup runner (--runs median)
    └── benchmark_triton.py          # Phase 5: Triton kernel & HBM GB/s GPU profiler
```

---

## 3. Milestone Roadmap & Verification Gates

### Phase 1: Weight Loader & Raw Decoder Parity *(Verified)*
- **Scope:**
  - Build `scripts/inspect_weights.py` to audit `.safetensors` keys, shapes, and dtypes against `config.json`.
  - Implement `RMSNorm` (with FP32 upcasting), `RoPE`, `Grouped-Query Attention (GQA)`, `SwiGLU`, and the full decoder stack in pure PyTorch under `src/llm_engine/`.
- **Verification Gate:**
  - Run `python scripts/verify_parity.py` (or `pytest -v -s tests/test_parity.py`) on at least 3 distinct prompts in FP32.
  - **Pass Criteria:** `max(abs(engine_logits - hf_logits)) < 1e-4` on the final token logits. *(Observed: `0.000e+00` across all 3 prompts.)*

### Phase 2: KV Cache & Prefill/Decode Split *(Verified)*
- **Scope:**
  - Separate execution into **Prefill** (process full prompt in parallel) and **Decode** (generate 1 token at a time using pre-allocated K/V tensors).
  - Implement a clean greedy + temperature/top-p sampling loop.
- **Verification Gate:**
  - Run `tests/test_kv_cache.py`.
  - **Pass Criteria:** Exact token-for-token output match against Phase 1's naive loop AND a measured **5x–10x decode speedup** logged in `BENCHMARKS.md`. *(Observed: `EXACT MATCH` on all prompts, max per-step logit diff `2.193e-05`, `11.29x`–`12.75x` decode speedup at `P=256`, `63.48 ms/tok` TPOT.)*

### Phase 3: PagedAttention & Continuous Batching *(Verified)*
- **Scope:**
  - Implement an OS-style virtual memory block table allocating fixed **16-token KV blocks** on demand.
  - Build an iteration-level scheduler that dynamically admits new requests and evicts finished ones mid-batch.
- **Verification Gate:**
  - Run `tests/test_paged.py` with concurrent variable-length prompts.
  - **Pass Criteria:** Outputs match single-request execution, near-zero KV memory waste, and measured throughput gain (`req/sec`) over static batching logged in `BENCHMARKS.md`. *(Observed: `8/8 EXACT MATCH`, `0` leaked blocks, `1.59x req/s`, peak KV `4.33 MB` vs `12.58 MB` static = `65.6%` smaller, max waste `15 tok/req`.)*

### Phase 4: From-Scratch Quantization (INT8 & INT4) *(Verified)*
- **Scope:**
  - Implement per-channel symmetric INT8 and group-wise INT4 weight quantization/dequantization from scratch.
- **Verification Gate:**
  - Run `tests/test_quant.py`.
  - **Pass Criteria:** Measure exact VRAM drop (target ~50–70% smaller linear weights), evaluate WikiText-2 perplexity vs. FP16, and **explicitly document any PyTorch eager dequantization slowdown** in `BENCHMARKS.md`. *(Observed on `Qwen/Qwen2.5-0.5B`, CPU, FP16 baseline `22.2668` PPL / `76.03 ms/tok`: INT8 `-49.91%` linear / `-36.15%` total, PPL `22.3861` (`1.0054x`), `2.34x` eager slowdown (`177.80 ms/tok`); INT4 `g=128` `-74.21%` linear / `-53.76%` total, PPL `30.6385` (`1.3760x`), `3.50x` eager slowdown (`266.29 ms/tok`); INT4 `g=64` `-73.43%` linear / `-53.19%` total, PPL `27.5308` (`1.2364x`), `3.53x` eager slowdown (`268.30 ms/tok`).)*

### Phase 5: Custom Triton Kernels & Profiling (CUDA GPU) *(Verified on NVIDIA L4)*
- **Scope:**
  - Write targeted Triton kernels: (1) Fused RMSNorm + RoPE, (2) Fused W4A16/W8A16 dequant-matmul, (3) PagedAttention decode kernel.
- **Verification Gate:**
  - Run `pytest -v -s tests/test_kernels.py` and `python scripts/benchmark_triton.py --repo-id Qwen/Qwen2.5-0.5B` via `notebooks/milestone5_colab_gpu.ipynb` on a CUDA GPU.
  - **Pass Criteria:** Higher tokens/sec and higher achieved HBM bandwidth (GB/s vs. theoretical GPU peak) logged in `BENCHMARKS.md`. *(Observed on `NVIDIA L4` (`300 GB/s` peak, `PyTorch 2.14.1+cu130`, `Triton 3.8.0`): `56 passed in 17.13s`; microbenchmarks vs. eager: `RMSNorm+RoPE` `8.49x`, `W8A16` `4.22x` (`135.1 GB/s`, `45.0%` peak), `W4A16` `6.82x`–`7.03x` (`2.73x` vs. FP16), `PagedAttn Decode` `47.03x`; end-to-end `Qwen2.5-0.5B` INT4 `1.55x` (`16.13 → 24.92 tok/s`, `7.4 → 11.4 GB/s`), with `0.5B` INT8 launch-bound by Python dispatch.)*

---

## 4. Agent Execution Protocol
1. **Plan First:** Before editing files for any milestone, output a concise implementation plan listing the files you will create/modify and how you will test them. Wait for user approval.
2. **Small, Atomic Steps:** Implement one module, test it, then move to the next.
3. **Never Fake Benchmarks:** Always run real scripts in the terminal and paste the actual observed numbers into `BENCHMARKS.md`.
4. **Stop at the Gate:** Once a milestone's verification gate passes, summarize what was built, show the test output, and ask the user for permission to begin the next milestone.
