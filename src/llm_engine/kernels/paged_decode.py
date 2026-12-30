"""Phase 5 Kernel 3: Fused PagedAttention Decode with Online Streaming Softmax.

Why does this kernel matter?
----------------------------
In Phase 3's pure-PyTorch ``forward_paged()``, decoding one token gathers every
request's scattered 16-token blocks into a **temporary contiguous K/V buffer**
and expands KV heads via ``repeat_kv()`` before calling softmax attention.

This Triton kernel walks each request's ``block_table`` directly inside SRAM
using FlashAttention-style online softmax (``m_i``, ``l_i``, FP32 accumulator)
and native Grouped-Query Attention head mapping (``kv_head = q_head // G``):

- Zero contiguous KV copy
- Zero ``repeat_kv()`` materialization
- Exact FP32 softmax stability across arbitrarily long contexts

Physical pool layout matches ``llm_engine.paged_attention.KVBlockPool``::

    k_pool, v_pool: [num_blocks, num_kv_heads, block_size, head_dim]
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only installs without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def _require_cuda_triton(x: torch.Tensor, op_name: str) -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError(
            f"{op_name} requires Triton (`pip install triton` on a CUDA Linux GPU)."
        )
    if not x.is_cuda:
        raise RuntimeError(
            f"{op_name} requires CUDA tensors, got device={x.device}."
        )


def _validate_paged_decode_inputs(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None,
) -> tuple[int, int, int, int, int, int, float]:
    if q.ndim != 3:
        raise ValueError(
            f"Expected q of shape [num_seqs, num_q_heads, head_dim], got {tuple(q.shape)}."
        )
    if k_pool.ndim != 4 or v_pool.ndim != 4:
        raise ValueError(
            f"Expected 4D k_pool/v_pool [num_blocks, num_kv_heads, block_size, head_dim], "
            f"got {tuple(k_pool.shape)} and {tuple(v_pool.shape)}."
        )
    if k_pool.shape != v_pool.shape:
        raise ValueError(
            f"k_pool shape {tuple(k_pool.shape)} must match v_pool shape {tuple(v_pool.shape)}."
        )
    if block_table.ndim != 2:
        raise ValueError(
            f"Expected 2D block_table [num_seqs, max_blocks_per_seq], got {tuple(block_table.shape)}."
        )
    if context_lens.ndim != 1:
        raise ValueError(
            f"Expected 1D context_lens [num_seqs], got {tuple(context_lens.shape)}."
        )
    if block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"block_table must be int32 or int64, got {block_table.dtype}."
        )
    if context_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"context_lens must be int32 or int64, got {context_lens.dtype}."
        )

    num_seqs, num_q_heads, head_dim = (int(v) for v in q.shape)
    num_blocks, num_kv_heads, block_size, pool_head_dim = (int(v) for v in k_pool.shape)

    if num_seqs <= 0 or num_blocks <= 0 or block_size <= 0:
        raise ValueError(
            f"num_seqs ({num_seqs}), num_blocks ({num_blocks}), and block_size ({block_size}) must be > 0."
        )
    if pool_head_dim != head_dim:
        raise ValueError(
            f"q head_dim ({head_dim}) != KV pool head_dim ({pool_head_dim})."
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        )
    if int(block_table.shape[0]) != num_seqs or int(context_lens.shape[0]) != num_seqs:
        raise ValueError(
            f"num_seqs mismatch: q={num_seqs}, block_table={block_table.shape[0]}, "
            f"context_lens={context_lens.shape[0]}."
        )
    max_cap = int(block_table.shape[1]) * block_size
    if int(context_lens.min().item()) < 1:
        raise ValueError("All context_lens entries must be >= 1.")
    if int(context_lens.max().item()) > max_cap:
        raise ValueError(
            f"context_lens max ({int(context_lens.max().item())}) exceeds block_table capacity ({max_cap})."
        )

    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    num_kv_groups = num_q_heads // num_kv_heads
    return num_seqs, num_q_heads, num_kv_heads, num_kv_groups, block_size, head_dim, sm_scale


def paged_attention_decode_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Pure-PyTorch reference matching ``KVBlockPool`` layout and GQA mapping."""
    num_seqs, _, num_kv_heads, num_kv_groups, block_size, head_dim, sm_scale = (
        _validate_paged_decode_inputs(q, k_pool, v_pool, block_table, context_lens, scale)
    )
    out = torch.empty_like(q)

    for seq_idx in range(num_seqs):
        ctx_len = int(context_lens[seq_idx].item())
        num_blks = (ctx_len + block_size - 1) // block_size
        phys_ids = [int(block_table[seq_idx, b].item()) for b in range(num_blks)]

        # Gather non-contiguous physical blocks into [num_kv_heads, ctx_len, head_dim].
        k_gathered = torch.cat([k_pool[b] for b in phys_ids], dim=1)[:, :ctx_len, :]
        v_gathered = torch.cat([v_pool[b] for b in phys_ids], dim=1)[:, :ctx_len, :]

        if num_kv_groups > 1:
            k_gathered = k_gathered[:, None, :, :].expand(
                num_kv_heads, num_kv_groups, ctx_len, head_dim
            ).reshape(num_kv_heads * num_kv_groups, ctx_len, head_dim)
            v_gathered = v_gathered[:, None, :, :].expand(
                num_kv_heads, num_kv_groups, ctx_len, head_dim
            ).reshape(num_kv_heads * num_kv_groups, ctx_len, head_dim)

        q_seq = q[seq_idx].to(torch.float32)  # [H_q, D]
        scores = torch.einsum("hd,htd->ht", q_seq, k_gathered.to(torch.float32)) * sm_scale
        probs = F.softmax(scores, dim=-1)
        out[seq_idx] = torch.einsum("ht,htd->hd", probs, v_gathered.to(torch.float32)).to(q.dtype)

    return out


if _TRITON_AVAILABLE:

    @triton.jit
    def _paged_attention_decode_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        bt_ptr,
        ctx_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_bt_b,
        stride_bt_blk,
        stride_ob,
        stride_oh,
        stride_od,
        NUM_KV_GROUPS,
        sm_scale,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PADDED: tl.constexpr,
    ) -> None:
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)
        kv_head_idx = q_head_idx // NUM_KV_GROUPS

        ctx_len = tl.load(ctx_ptr + seq_idx)
        num_logical_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)

        offs_d = tl.arange(0, HEAD_DIM_PADDED)
        offs_t = tl.arange(0, BLOCK_T)
        d_mask = offs_d < HEAD_DIM

        q_vec = tl.load(
            q_ptr + seq_idx * stride_qb + q_head_idx * stride_qh + offs_d * stride_qd,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM_PADDED,), dtype=tl.float32)

        for logical_blk in range(0, num_logical_blocks):
            phys_blk = tl.load(
                bt_ptr + seq_idx * stride_bt_b + logical_blk * stride_bt_blk
            ).to(tl.int64)
            tok_pos = logical_blk * BLOCK_SIZE + offs_t
            t_mask = (offs_t < BLOCK_SIZE) & (tok_pos < ctx_len)
            kv_mask = t_mask[:, None] & d_mask[None, :]

            k_base = k_ptr + phys_blk * stride_kb + kv_head_idx * stride_kh
            v_base = v_ptr + phys_blk * stride_vb + kv_head_idx * stride_vh

            k_tile = tl.load(
                k_base + offs_t[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q_vec[None, :], axis=1) * sm_scale
            scores = tl.where(t_mask, scores, -float("inf"))

            block_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_tile = tl.load(
                v_base + offs_t[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            l_i = l_new

        out_vec = acc / l_i
        tl.store(
            out_ptr + seq_idx * stride_ob + q_head_idx * stride_oh + offs_d * stride_od,
            out_vec.to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )


def paged_attention_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute GQA decode attention directly over scattered KV blocks (CUDA only)."""
    num_seqs, num_q_heads, _, num_kv_groups, block_size, head_dim, sm_scale = (
        _validate_paged_decode_inputs(q, k_pool, v_pool, block_table, context_lens, scale)
    )
    if not (q.device == k_pool.device == v_pool.device == block_table.device == context_lens.device):
        raise ValueError("All inputs to paged_attention_decode must live on the same device.")
    _require_cuda_triton(q, "paged_attention_decode")

    q_c = q.contiguous()
    bt_c = block_table.contiguous()
    ctx_c = context_lens.contiguous()
    out = torch.empty_like(q_c)

    block_t = triton.next_power_of_2(block_size)
    head_dim_padded = triton.next_power_of_2(head_dim)
    grid = (num_seqs, num_q_heads)

    _paged_attention_decode_kernel[grid](
        q_c,
        k_pool,
        v_pool,
        bt_c,
        ctx_c,
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        v_pool.stride(3),
        bt_c.stride(0),
        bt_c.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_kv_groups,
        sm_scale,
        BLOCK_SIZE=block_size,
        BLOCK_T=block_t,
        HEAD_DIM=head_dim,
        HEAD_DIM_PADDED=head_dim_padded,
        num_warps=4,
    )
    return out
