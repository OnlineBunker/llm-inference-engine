"""Phase 5 Kernel 1: Fused RMSNorm and Fused RMSNorm + Split-Half RoPE.

Why fuse RMSNorm and RoPE?
---------------------------
In eager PyTorch, ``RMSNorm`` launches multiple memory-bound kernels (cast to
FP32, square, mean, rsqrt, cast back, multiply weight), and NeoX split-half
``RoPE`` launches several more (slice halves, negate, cat, multiply cos/sin,
add). Each step writes intermediate tensors out to GPU HBM and reads them right
back.

This Triton kernel loads each vector row into on-chip SRAM registers **once**,
performs FP32 variance / ``rsqrt`` normalization and split-half 2D rotation in
registers, and writes only the final rotated vector back to HBM.

References
----------
Both ``rmsnorm_reference`` and ``rmsnorm_rope_reference`` run on CPU and GPU in
pure PyTorch so tests can verify numerical parity against ``llm_engine.layers``.
"""

from __future__ import annotations

import torch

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


def _validate_rmsnorm_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> int:
    if x.ndim < 1:
        raise ValueError(f"Expected x with ndim >= 1, got shape {tuple(x.shape)}.")
    if weight.ndim != 1:
        raise ValueError(f"Expected 1D weight, got shape {tuple(weight.shape)}.")
    d = int(x.shape[-1])
    if d <= 0:
        raise ValueError(f"Last dimension of x must be positive, got {d}.")
    if int(weight.shape[0]) != d:
        raise ValueError(
            f"weight length ({weight.shape[0]}) must match x.shape[-1] ({d})."
        )
    return d


def _normalize_rope_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[int, int, int, int, torch.Tensor, torch.Tensor]:
    if x.ndim not in (3, 4):
        raise ValueError(
            f"Expected 3D [B, S, D] or 4D [B, H, S, D] x tensor, got shape {tuple(x.shape)}."
        )
    if cos.shape != sin.shape:
        raise ValueError(
            f"cos shape {tuple(cos.shape)} must match sin shape {tuple(sin.shape)}."
        )
    if x.ndim == 3:
        bsz, seq_len, dim = (int(v) for v in x.shape)
        heads = 1
        if tuple(cos.shape) != (bsz, seq_len, dim):
            raise ValueError(
                f"For 3D x {tuple(x.shape)}, expected cos/sin shape {(bsz, seq_len, dim)}, "
                f"got {tuple(cos.shape)}."
            )
        cos_3d, sin_3d = cos, sin
    else:
        bsz, heads, seq_len, dim = (int(v) for v in x.shape)
        if cos.ndim == 3 and tuple(cos.shape) == (bsz, seq_len, dim):
            cos_3d, sin_3d = cos, sin
        elif cos.ndim == 4 and tuple(cos.shape) == (bsz, 1, seq_len, dim):
            cos_3d, sin_3d = cos.squeeze(1), sin.squeeze(1)
        else:
            raise ValueError(
                f"For 4D x {tuple(x.shape)}, expected cos/sin shape "
                f"{(bsz, seq_len, dim)} or {(bsz, 1, seq_len, dim)}, got {tuple(cos.shape)}."
            )
    if dim % 2 != 0:
        raise ValueError(
            f"Last dimension D must be even for split-half RoPE, got {dim}."
        )
    return bsz, heads, seq_len, dim, cos_3d, sin_3d


def rmsnorm_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pure-PyTorch FP32-upcast RMSNorm matching ``llm_engine.layers.RMSNorm``."""
    _validate_rmsnorm_inputs(x, weight)
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_normed = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_normed.to(input_dtype)


def rmsnorm_rope_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pure-PyTorch RMSNorm followed by NeoX split-half RoPE rotation."""
    _validate_rmsnorm_inputs(x, weight)
    _, _, _, dim, cos_3d, sin_3d = _normalize_rope_cos_sin(x, cos, sin)
    y = rmsnorm_reference(x, weight, eps=eps)
    half = dim // 2
    rot = torch.cat((-y[..., half:], y[..., :half]), dim=-1)
    if x.ndim == 4:
        cos_b = cos_3d.unsqueeze(1)
        sin_b = sin_3d.unsqueeze(1)
    else:
        cos_b = cos_3d
        sin_b = sin_3d
    return (y * cos_b) + (rot * sin_b)


if _TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_x,
        stride_o,
        N_cols,
        eps,
        BLOCK_D: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < N_cols

        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        var = tl.sum(x * x, axis=0) / N_cols
        inv_rms = tl.rsqrt(var + eps)
        y = (x * inv_rms) * w
        tl.store(out_ptr + row * stride_o + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def _rmsnorm_rope_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        stride_xr,
        stride_cr,
        stride_sr,
        stride_or,
        H,
        S,
        D,
        HALF,
        eps,
        BLOCK_HALF: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        b_idx = pid // (H * S)
        s_idx = pid % S
        cos_row = b_idx * S + s_idx

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF

        x_base = x_ptr + pid * stride_xr
        x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF + offs, mask=mask, other=0.0).to(tl.float32)

        w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + HALF + offs, mask=mask, other=0.0).to(tl.float32)

        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
        inv_rms = tl.rsqrt(var + eps)
        y1 = (x1 * inv_rms) * w1
        y2 = (x2 * inv_rms) * w2

        c_base = cos_ptr + cos_row * stride_cr
        s_base = sin_ptr + cos_row * stride_sr
        c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(c_base + HALF + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + HALF + offs, mask=mask, other=0.0).to(tl.float32)

        out1 = y1 * c1 - y2 * s1
        out2 = y2 * c2 + y1 * s2

        o_base = out_ptr + pid * stride_or
        tl.store(o_base + offs, out1.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(o_base + HALF + offs, out2.to(out_ptr.dtype.element_ty), mask=mask)


def fused_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply RMSNorm in a single fused Triton kernel launch (CUDA only)."""
    dim = _validate_rmsnorm_inputs(x, weight)
    if weight.device != x.device:
        raise ValueError(
            f"Device mismatch: x on {x.device}, weight on {weight.device}."
        )
    _require_cuda_triton(x, "fused_rmsnorm")

    x_2d = x.reshape(-1, dim).contiguous()
    w_c = weight.contiguous()
    out = torch.empty_like(x_2d)

    num_rows = x_2d.shape[0]
    block_d = triton.next_power_of_2(dim)
    num_warps = 4 if block_d <= 1024 else 8
    _rmsnorm_kernel[(num_rows,)](
        x_2d,
        w_c,
        out,
        x_2d.stride(0),
        out.stride(0),
        dim,
        eps,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out.reshape(x.shape)


def fused_rmsnorm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply RMSNorm + NeoX split-half RoPE in one fused Triton launch (CUDA only).

    Supports both 3D ``x`` (``[B, S, D]`` with ``cos/sin [B, S, D]``) and 4D
    ``x`` (``[B, H, S, D]`` with ``cos/sin [B, S, D]`` or ``[B, 1, S, D]``).
    """
    dim = _validate_rmsnorm_inputs(x, weight)
    bsz, heads, seq_len, dim, cos_3d, sin_3d = _normalize_rope_cos_sin(x, cos, sin)
    if not (weight.device == x.device == cos.device == sin.device):
        raise ValueError(
            f"Device mismatch across inputs: x={x.device}, weight={weight.device}, "
            f"cos={cos.device}, sin={sin.device}."
        )
    _require_cuda_triton(x, "fused_rmsnorm_rope")

    x_2d = x.contiguous().reshape(bsz * heads * seq_len, dim)
    w_c = weight.contiguous()
    cos_2d = cos_3d.contiguous().reshape(bsz * seq_len, dim)
    sin_2d = sin_3d.contiguous().reshape(bsz * seq_len, dim)
    out = torch.empty_like(x_2d)

    half = dim // 2
    block_half = triton.next_power_of_2(half)
    num_rows = bsz * heads * seq_len
    num_warps = 2 if block_half <= 64 else (4 if block_half <= 512 else 8)
    _rmsnorm_rope_kernel[(num_rows,)](
        x_2d,
        w_c,
        cos_2d,
        sin_2d,
        out,
        x_2d.stride(0),
        cos_2d.stride(0),
        sin_2d.stride(0),
        out.stride(0),
        heads,
        seq_len,
        dim,
        half,
        eps,
        BLOCK_HALF=block_half,
        num_warps=num_warps,
    )
    return out.reshape(x.shape)
