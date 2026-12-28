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
_Not started._

---

## Milestone 3: PagedAttention & Continuous Batching
_Not started._

---

## Milestone 4: From-Scratch Quantization (INT8 & INT4)
_Not started._

---

## Milestone 5: Custom Triton Kernels & Profiling (CUDA GPU)
_Not started (requires CUDA GPU)._
