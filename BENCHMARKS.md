# Benchmarks Log

All numbers in this file are measured directly in the terminal—never estimated or mocked.

## Environment
- **CPU:** Intel(R) Xeon(R) Platinum 8581C CPU @ 2.10GHz (4 vCPUs)
- **GPU:** None (CPU-only VM)
- **RAM:** 15 GiB
- **OS:** Linux (Ubuntu 24.04)
- **Python:** `3.12.16`
- **PyTorch:** `2.16.0+cpu`
- **safetensors:** `0.8.0`
- **transformers:** `5.27.1` (oracle/tokenizer only)
- **pytest:** `9.2.0`
- **Target Model:** `Qwen/Qwen2.5-0.5B` (290 BF16 tensors, 494,032,768 unique params, 988,065,536 bytes tensor payload on disk; 1,976,131,072 bytes / 1.976 GB in FP32 RAM)

---

## Milestone 1: Weight Loader & Raw Decoder Parity
**Status:** PASS (`6 passed in 19.27s`)

### Checkpoint Audit (`scripts/inspect_weights.py --repo-id Qwen/Qwen2.5-0.5B`)
- **Files audited:** `['model.safetensors']`
- **Total tensors:** `290` (`BF16`: 290 tensors, `988.07 MB`)
- **Total params:** `494,032,768`
- **Schema validation:** `PASS`

### FP32 Logit Parity vs. HuggingFace `AutoModelForCausalLM` (`attn_implementation="eager"`)
Pass threshold: `max(abs(engine_logits - hf_logits)) < 1e-4`

| Prompt | Seq Len | Final-Token Max Diff | Full-Seq Max Diff | Final-Token Mean Diff | Top-1 Token (Engine / HF) |
| --- | ---: | ---: | ---: | ---: | --- |
| `"The capital of France is"` | 5 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `12095 (' Paris') / 12095 (' Paris')` |
| `"def fibonacci(n):\n    if n <= 1:\n        return n\n    return"` | 17 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `75698 (' fibonacci') / 75698 (' fibonacci')` |
| `"Explain in one sentence why 2 + 2 = 4 and how computers represent floating-point numbers:"` | 22 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `220 (' ') / 220 (' ')` |

- **5-token greedy match (Prompt 1):** `engine=[12095, 13, 1084, 374, 279]` == `hf=[12095, 13, 1084, 374, 279]` (`'The capital of France is Paris. It is the'`)

### CPU Baseline Latency (FP32, No KV Cache)
- **Model load & FP32 cast time:** `13.069 s`
- **Parameter memory (unique FP32 params):** `1,976,131,072` bytes (`1.976 GB`)
- **Single forward pass (5-token prompt, warmed):** `95.81 ms`
- **Single forward pass (22-token prompt, warmed):** `142.98 ms`
- **20-token `generate_naive` (from 5-token prompt):** `2.541 s` total, `127.03 ms/token`, `7.87 tokens/sec`
- **Generated text:** `'The capital of France is Paris. It is the largest city in Europe and the second largest in the world. It is also'`

---

## Milestone 2: KV Cache & Prefill/Decode Split
**Status:** PASS (`tests/test_kv_cache.py`: `5 passed in 66.54s`; `tests/test_parity.py` regression: `6 passed in 36.19s`, `0.000e+00`)

### Token-for-Token & Per-Step Logit Parity (`Qwen/Qwen2.5-0.5B`, FP32)
- **3-prompt 16-token greedy match (`generate()` vs `generate_naive()`):** `exact_match=True` on all 3 prompts:
  - `"The capital of France is"` → `True`
  - `"def fibonacci(n):\n    if n <= 1:\n        return n\n    return"` → `True`
  - `"Explain in one sentence why 2 + 2 = 4:"` → `True`
- **Per-step logit parity on Prompt 1 (prefill + 5 decode steps):**
  - Decode step 1: `2.193e-05`
  - Decode step 2: `2.050e-05`
  - Decode step 3: `1.383e-05`
  - Decode step 4: `1.907e-05`
  - Decode step 5: `1.717e-05`
  - **Max diff:** `2.193e-05` (`< 1e-4`; tiny FP32 GEMM vs. GEMV reduction-order difference)

### Speedup Gate (`tests/test_kv_cache.py`, FP32, CPU, `P=256, G=24`)
- **KV cache size (FP32, `max_seq_len=280`):** `6.88 MB`
- **Naive total:** `17.852 s` (`743.83 ms/tok`)
- **Cached TTFT:** `493.47 ms`
- **Cached TPOT:** `65.86 ms/tok` (`15.18 tok/s`)
- **Cached total:** `2.008 s`
- **Decode speedup:** **`11.29x`** (gate `>= 5.00x`) · **Total speedup:** **`8.89x`** · **Exact match:** `True`

### Standardized Benchmark (`scripts/benchmark.py --repo-id Qwen/Qwen2.5-0.5B --include-short`)

| Case | Prompt (P) | New (G) | Naive ms/tok | TTFT (ms) | TPOT (ms) | Decode tok/s | Total Speedup | Decode Speedup | KV Cache | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short (Phase 1 baseline) | 5 | 20 | 148.75 | 144.22 | 64.44 | 15.52 | 2.17x | 2.31x | 0.61 MB | EXACT MATCH |
| Long (P=256) | 256 | 32 | 809.16 | 507.91 | 63.48 | 15.75 | 10.46x | 12.75x | 7.08 MB | EXACT MATCH |

- **Short totals:** `naive_total=2.975s (6.72 tok/s)`, `cached_total=1.369s (decode=1224.4 ms)`
- **Long totals:** `naive_total=25.893s (1.24 tok/s)`, `cached_total=2.476s (decode=1968.0 ms)`
- **Takeaway:** TPOT stays flat at `~63–66 ms/tok` (`~15.5 tok/s`) from `P=5` to `P=256` because single-token decode is memory-bandwidth-bound streaming `1.976 GB` of FP32 weights on every token.

---

## Milestone 3: PagedAttention & Continuous Batching
**Status:** PASS (`tests/test_paged.py`: `5 passed`; full suite `test_parity.py` + `test_kv_cache.py` + `test_paged.py`: `16 passed in 111.17s`)

### Concurrent Variable-Length Stress Test (`Qwen/Qwen2.5-0.5B`, FP32, CPU)
- **Workload:** `8` interleaved short/long prompts (`4`–`32` generated tokens), `max_batch_size=4`, `block_size=16`, `num_blocks=64`
- **Single-request parity (`model.generate()` reference):** **`8/8 EXACT MATCH`** (static: `8/8`)
- **Leaked blocks after completion:** **`0`**
- **Unit tests:** O(1) alloc/free/OOM/double-free guards, non-contiguous scrambled scatter-gather (`40` tokens across 3 blocks), mid-batch admission/eviction, and preemption under a tight `3`-block pool all passed.

| Mode | Iterations | Wall Time | Throughput (`req/s`) | Gen `tok/s` | Peak KV RAM | Max Waste / Req | Avg KV Waste |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Batching (contiguous, 128 tok/slot) | 62 | 6.698 s | 1.194 | 20.45 | 12.58 MB | 124 tok/req | 84.2% |
| **Continuous Batching (Paged, 16-tok blocks)** | **42** | **4.214 s** | **1.898** | **32.51** | **4.33 MB (11 blocks)** | **15 tok/req** | **23.6%** |

- **Throughput gain:** **`1.59x req/s`** (`1.59x tok/s`) over static batching
- **Peak KV reduction:** **`65.6%` smaller** (`12.58 MB → 4.33 MB`), with internal fragmentation strictly bounded below 1 block (`15 < 16` tokens/request).

---

## Milestone 4: From-Scratch Quantization (INT8 & INT4)
**Status:** PASS (`tests/test_quant.py`: `5 passed in 106.36s`)

### Weight Memory Footprint (`Qwen/Qwen2.5-0.5B`, deduplicated persistent tensors, decimal MB)
- `embed_tokens` and `lm_head` remain tied and unquantized (`272.27 MB` FP16, counted once); all `168` decoder `nn.Linear` layers (`24 × 7`) are quantized.
- Scale dtype: `torch.float16` (per-channel for INT8; per-group along `in_features` for packed 2-weights/byte `uint8` INT4).

| Precision | Linear MB | Linear Drop | Embed MB | Other MB | Total MB | Total Drop | Q/FP Linear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 (baseline) | 715.71 | 0.00% | 272.27 | 0.09 | 988.07 | 0.00% | 0/168 |
| **INT8 (per-channel)** | **358.49** | **49.91%** | 272.27 | 0.09 | **630.85** | **36.15%** | 168/0 |
| **INT4 (group-128)** | **184.56** | **74.21%** | 272.27 | 0.09 | **456.92** | **53.76%** | 168/0 |
| **INT4 (group-64)** | **190.15** | **73.43%** | 272.27 | 0.09 | **462.51** | **53.19%** | 168/0 |

### WikiText-2 Perplexity (`Salesforce/wikitext:wikitext-2-raw-v1/test`, `4,096` tokens, `max_length=256`, `stride=256`, FP32 CE)

| Precision | Perplexity | Ratio vs. FP16 | Eval Time (CPU) | Notes |
| --- | ---: | ---: | ---: | --- |
| FP32 (diagnostic check) | 22.2614 | 0.9998x | — | Measured separately to verify FP16 baseline accuracy |
| FP16 (baseline) | 22.2668 | 1.0000x | 11.28 s | Finite logits, matches FP32 within `0.0054` PPL |
| **INT8 (per-channel)** | **22.3861** | **1.0054x** | 13.87 s | Near-lossless (`+0.54%` PPL) |
| **INT4 (group-128)** | **30.6385** | **1.3760x** | 14.99 s | Expected RTN 4-bit gap on compact 0.5B model |
| **INT4 (group-64)** | **27.5308** | **1.2364x** | 14.99 s | `+5.59 MB` scales cuts INT4 PPL increase by `>37%` |
| INT4 (group-32, diagnostic) | 26.5520 | 1.1924x | — | Linear `201.33 MB` (`-71.87%`) |

### Eager PyTorch Prefill/Decode Latency & Dequantization Slowdown (`P=64, G=16`, CPU, FP16 activations)

| Precision | TTFT (ms) | TPOT (ms) | Decode tok/s | vs. FP16 TPOT |
| --- | ---: | ---: | ---: | ---: |
| FP16 (baseline) | 203.88 | 76.03 | 13.15 | 1.00x |
| INT8 (per-channel) | 344.48 | 177.80 | 5.62 | **2.34x slower** |
| INT4 (group-128) | 439.67 | 266.29 | 3.76 | **3.50x slower** |
| INT4 (group-64) | 453.53 | 268.30 | 3.73 | **3.53x slower** |

- **Why eager quantized decode is slower here (the Phase 4 trap):** Although static weight storage drops by **`49.91%`–`74.21%`**, eager PyTorch runs `unpack_int4() -> cast -> multiply scales -> materialize full-size temp FP16 tensor -> F.linear()` on every single forward pass across all `168` decoder linears. On CPU (and on GPU without fusion), the extra unpacking/allocation/memory-traffic passes outweigh the smaller weight storage—resulting in a **`2.34x` (INT8)** to **`3.53x` (INT4)** decode slowdown. Eliminating this intermediate materialization by fusing dequantization and matrix multiplication inside on-chip SRAM is the exact goal of **Milestone 5 (Triton kernels)**.

### Greedy Generation Preview (`"The capital of France is"`, 16 new tokens)
- **FP16 (baseline):** `'The capital of France is Paris. It is the largest city in Europe and the second largest in the world'`
- **INT8 (per-channel):** `'The capital of France is Paris. It is the largest city in Europe and the third largest in the world'`
- **INT4 (group-128):** `'The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.'`
- **INT4 (group-64):** `"The capital of France is Paris. It is the seat of the country's government and the country's political"`

---

## Milestone 5: Custom Triton Kernels & Profiling (CUDA GPU)
**Status:** PASS (`tests/test_kernels.py`: `56 passed in 17.13s`; full Phases 1–5 GPU suite: **`81 passed in 119.75s`** on Google Colab Pro NVIDIA L4)

- **GPU:** `NVIDIA L4` (23.7 GB VRAM)
- **Theoretical Peak BW:** `300 GB/s`
- **Python:** `3.13.18` · **PyTorch:** `2.14.1+cu130` · **Triton:** `3.8.0`

### Kernel Microbenchmarks (`triton.testing.do_bench`, FP16)

| Kernel / Shape | Eager PyTorch (ms) | Triton Fused (ms) | Speedup | Effective HBM BW |
| --- | ---: | ---: | ---: | ---: |
| RMSNorm+RoPE `[1, 14, 1, 64]` | 0.0364 | 0.0043 | 8.49x | 0.9 GB/s (0.3%) |
| RMSNorm+RoPE `[1, 14, 128, 64]` | 0.0509 | 0.0091 | 5.57x | 53.8 GB/s (17.9%) |
| Linear FP16 `4864×896` (ref) | 0.0611 | — | — | 142.9 GB/s (47.6%) |
| W8A16 `4864×896` (M=1) | 0.1368 | 0.0324 | 4.22x | 135.1 GB/s (45.0%) |
| W4A16 `g=128` `4864×896` (M=1) | 0.1575 | 0.0231 | 6.82x | 97.8 GB/s (32.6%) |
| W4A16 `g=64` `4864×896` (M=1) | 0.1574 | 0.0224 | 7.03x | 104.0 GB/s (34.7%) |
| Linear FP16 `896×4864` (ref) | 0.0555 | — | — | 157.2 GB/s (52.4%) |
| W8A16 `896×4864` (M=1) | 0.1378 | 0.0503 | 2.74x | 86.9 GB/s (29.0%) |
| W4A16 `g=128` `896×4864` (M=1) | 0.1632 | 0.0454 | 3.59x | 49.7 GB/s (16.6%) |
| W4A16 `g=64` `896×4864` (M=1) | 0.1468 | 0.0461 | 3.18x | 50.5 GB/s (16.8%) |
| PagedAttn Decode `B=8, ctx=512, 14Q/2KV` | 9.6893 | 0.2060 | 47.03x | 10.3 GB/s (3.4%) |

### End-to-End Model Decode (`Qwen/Qwen2.5-0.5B`, FP16 activations, `P=128, G=64`)

| Mode | Model MB | TTFT (ms) | TPOT (ms) | Decode tok/s | vs. Eager | vs. FP16 | Est. HBM BW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 (baseline) | 988.07 | 32.95 | 28.05 | 35.65 | — | 1.00x | 35.3 GB/s (11.8%) |
| INT8 (per-channel) Eager (P4) | 630.85 | 38.64 | 35.56 | 28.12 | 1.00x | 0.79x | 17.8 GB/s (5.9%) |
| **INT8 (per-channel) Triton (P5)** | **630.85** | **43.63** | **41.20** | **24.27** | **0.86x** | **0.68x** | **15.4 GB/s (5.1%)** |
| INT4 (group-128) Eager (P4) | 456.92 | 65.34 | 61.99 | 16.13 | 1.00x | 0.45x | 7.4 GB/s (2.5%) |
| **INT4 (group-128) Triton (P5)** | **456.92** | **43.35** | **40.12** | **24.92** | **1.55x** | **0.70x** | **11.4 GB/s (3.8%)** |

### End-to-End Model Decode (`Qwen/Qwen2.5-1.5B`, FP16 activations, `P=128, G=64`)

| Mode | Model MB | TTFT (ms) | TPOT (ms) | Decode tok/s | vs. Eager | vs. FP16 | Est. HBM BW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 (baseline) | 3087.43 | 37.43 | 31.75 | 31.50 | — | 1.00x | 97.4 GB/s (32.5%) |
| INT8 (per-channel) Eager (P4) | 1778.52 | 45.55 | 39.57 | 25.27 | 1.00x | 0.80x | 45.1 GB/s (15.0%) |
| **INT8 (per-channel) Triton (P5)** | **1778.52** | **50.02** | **46.51** | **21.50** | **0.85x** | **0.68x** | **38.3 GB/s (12.8%)** |
| INT4 (group-128) Eager (P4) | 1142.61 | 74.51 | 71.05 | 14.08 | 1.00x | 0.45x | 16.1 GB/s (5.4%) |
| **INT4 (group-128) Triton (P5)** | **1142.61** | **50.33** | **46.13** | **21.68** | **1.54x** | **0.69x** | **24.9 GB/s (8.3%)** |

### Key Profiling Takeaway (Kernel Speed vs. Python Launch Overhead)
- **At the kernel level:** Every custom Triton kernel beats both Phase 4 eager (**`2.74x`–`47.03x`**) AND native cuBLAS FP16 on `M=1` GEMV (**`1.10x`–`2.73x`**, e.g. `4864×896`: FP16 `0.0611 ms` vs. W8A16 `0.0324 ms` at `135.1 GB/s` / `45.0%` peak, W4A16 `g=64` `0.0224 ms` at `104.0 GB/s` / `34.7%` peak). `PagedAttn Decode` is **`47.03x`** faster (`9.6893 → 0.2060 ms`).
- **End-to-end on `Qwen2.5-0.5B`:** Triton lifts `INT4 (group-128)` decode **`1.55x`** (`16.13 → 24.92 tok/s`) and raises effective HBM bandwidth from **`7.4 → 11.4 GB/s`** (`1.54x`). However, because total GPU GEMV time across 168 compact `0.5B` layers is only `~4 ms`, `~720` eager Python ops plus `168` Python Triton launch wrappers per token add `~25–35 ms` of CPU host dispatch overhead—which explains why `INT8` Triton (`41.20 ms`) trailed C++ ATen eager (`35.56 ms`) despite its `4.22x` faster GPU kernel.
- **Scaling confirmation on `Qwen2.5-1.5B`:** Quantization cuts total model footprint from **`3,087.43 MB` → `1,778.52 MB`** (`-42.4%`, INT8) and **`1,142.61 MB`** (**`-63.0%`**, INT4), and Triton speeds up INT4 decode **`1.54x`** (`14.08 → 21.68 tok/s`, `16.1 → 24.9 GB/s`). Notably, `INT8` Triton (`46.51 ms`) and `INT4` Triton (`46.13 ms`) converge to nearly the exact same TPOT across `196` linear layers (`~235 µs`/call) — directly isolating Python Triton launch overhead and showing why **CUDA Graphs** are the next natural optimization.
