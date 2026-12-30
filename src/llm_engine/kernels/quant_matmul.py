"""Phase 5 Kernel 2: Fused W4A16 & W8A16 Dequant-Matmul in Triton SRAM.

Why does this fix the Phase 4 eager slowdown?
---------------------------------------------
In Phase 4 eager PyTorch, ``QuantizedLinearINT4.forward`` does::

    read packed INT4 -> unpack -> scale -> WRITE full FP16 weight -> READ FP16 weight -> F.linear

On ``Qwen/Qwen2.5-0.5B``, that temporary HBM/RAM round-trip made eager INT4
**3.50x slower** than native FP16 despite shrinking linear weights by **74.21%**.

These kernels load packed ``uint8`` INT4 nibbles (or ``int8`` weights) into
on-chip SRAM registers tile by tile, unpack and scale inside registers, and
accumulate the dot product directly in FP32. The full-size FP16 weight matrix
is **never materialized in HBM**.

Version-safe INT4 unpacking (Triton 2.x & 3.x)
----------------------------------------------
Instead of using ``tl.interleave`` / ``tl.join`` (which vary across Triton
releases), we split the dot product algebraically along even and odd input
columns::

    sum_k w[k] * x[k] == sum_j (w_low[j] * x[2j] + w_high[j] * x[2j+1]) * scale[g(j)]

Because ``group_size`` is always even, weights ``2j`` and ``2j+1`` packed inside
byte ``j`` *always* share the exact same scale group ``j // (group_size // 2)``.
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

_GEMV_MAX_M = 8


def _require_cuda_triton(x: torch.Tensor, op_name: str) -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError(
            f"{op_name} requires Triton (`pip install triton` on a CUDA Linux GPU)."
        )
    if not x.is_cuda:
        raise RuntimeError(
            f"{op_name} requires CUDA tensors, got device={x.device}."
        )


def _validate_w4a16_inputs(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    bias: torch.Tensor | None,
) -> tuple[int, int, int]:
    if x.ndim < 1:
        raise ValueError(f"Expected x with ndim >= 1, got shape {tuple(x.shape)}.")
    if qweight_packed.ndim != 2:
        raise ValueError(
            f"Expected 2D qweight_packed [N, K//2], got shape {tuple(qweight_packed.shape)}."
        )
    if qweight_packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 qweight_packed, got {qweight_packed.dtype}."
        )
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(
            f"group_size must be a positive even integer, got {group_size}."
        )
    out_features, k_packed = (int(v) for v in qweight_packed.shape)
    in_features = k_packed * 2
    if int(x.shape[-1]) != in_features:
        raise ValueError(
            f"x.shape[-1] ({x.shape[-1]}) must match unpacked in_features ({in_features})."
        )
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size})."
        )
    expected_scales = (out_features, in_features // group_size)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            f"Expected scales shape {expected_scales}, got {tuple(scales.shape)}."
        )
    if bias is not None and tuple(bias.shape) != (out_features,):
        raise ValueError(
            f"Expected bias shape {(out_features,)}, got {tuple(bias.shape)}."
        )
    return out_features, in_features, k_packed


def _validate_w8a16_inputs(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[int, int, torch.Tensor]:
    if x.ndim < 1:
        raise ValueError(f"Expected x with ndim >= 1, got shape {tuple(x.shape)}.")
    if qweight.ndim != 2:
        raise ValueError(
            f"Expected 2D qweight [N, K], got shape {tuple(qweight.shape)}."
        )
    if qweight.dtype != torch.int8:
        raise ValueError(f"Expected int8 qweight, got {qweight.dtype}.")
    out_features, in_features = (int(v) for v in qweight.shape)
    if int(x.shape[-1]) != in_features:
        raise ValueError(
            f"x.shape[-1] ({x.shape[-1]}) must match qweight.shape[1] ({in_features})."
        )
    if scales.ndim == 2 and tuple(scales.shape) == (out_features, 1):
        scales_1d = scales.squeeze(1)
    elif scales.ndim == 1 and tuple(scales.shape) == (out_features,):
        scales_1d = scales
    else:
        raise ValueError(
            f"Expected scales shape {(out_features, 1)} or {(out_features,)}, "
            f"got {tuple(scales.shape)}."
        )
    if bias is not None and tuple(bias.shape) != (out_features,):
        raise ValueError(
            f"Expected bias shape {(out_features,)}, got {tuple(bias.shape)}."
        )
    return out_features, in_features, scales_1d


if _TRITON_AVAILABLE:

    @triton.jit
    def _w4a16_gemv_kernel(
        x_ptr,
        qw_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K_packed,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        HALF_GROUP: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_PACKED: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row = x_ptr + pid_m * stride_xm

        for k_base in range(0, K_packed, BLOCK_K_PACKED):
            k_offs = k_base + tl.arange(0, BLOCK_K_PACKED)
            k_mask = k_offs < K_packed
            g_idx = tl.where(k_mask, k_offs // HALF_GROUP, 0)

            x_even = tl.load(
                x_row + (2 * k_offs) * stride_xk, mask=k_mask, other=0.0
            ).to(tl.float32)
            x_odd = tl.load(
                x_row + (2 * k_offs + 1) * stride_xk, mask=k_mask, other=0.0
            ).to(tl.float32)

            qw_mask = n_mask[:, None] & k_mask[None, :]
            packed = tl.load(
                qw_ptr + n_offs[:, None] * stride_qwn + k_offs[None, :] * stride_qwk,
                mask=qw_mask,
                other=0,
            )
            low_f = (packed & 0x0F).to(tl.float32) - 8.0
            high_f = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0

            s = tl.load(
                scales_ptr + n_offs[:, None] * stride_sn + g_idx[None, :] * stride_sg,
                mask=qw_mask,
                other=0.0,
            ).to(tl.float32)

            dot_tile = (low_f * x_even[None, :] + high_f * x_odd[None, :]) * s
            acc += tl.sum(dot_tile, axis=1)

        if HAS_BIAS:
            acc += tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        tl.store(
            out_ptr + pid_m * stride_om + n_offs * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )


    @triton.jit
    def _w4a16_matmul_kernel(
        x_ptr,
        qw_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K_packed,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        HALF_GROUP: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_PACKED: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_base in range(0, K_packed, BLOCK_K_PACKED):
            k_offs = k_base + tl.arange(0, BLOCK_K_PACKED)
            k_mask = k_offs < K_packed
            g_idx = tl.where(k_mask, k_offs // HALF_GROUP, 0)

            x_mask = m_mask[:, None] & k_mask[None, :]
            x_even = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + (2 * k_offs)[None, :] * stride_xk,
                mask=x_mask,
                other=0.0,
            )
            x_odd = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + (2 * k_offs + 1)[None, :] * stride_xk,
                mask=x_mask,
                other=0.0,
            )

            qw_mask = n_mask[:, None] & k_mask[None, :]
            packed = tl.load(
                qw_ptr + n_offs[:, None] * stride_qwn + k_offs[None, :] * stride_qwk,
                mask=qw_mask,
                other=0,
            )
            s = tl.load(
                scales_ptr + n_offs[:, None] * stride_sn + g_idx[None, :] * stride_sg,
                mask=qw_mask,
                other=0.0,
            ).to(tl.float32)

            w_low = (((packed & 0x0F).to(tl.float32) - 8.0) * s).to(x_even.dtype)
            w_high = ((((packed >> 4) & 0x0F).to(tl.float32) - 8.0) * s).to(x_odd.dtype)

            acc = tl.dot(x_even, tl.trans(w_low), acc)
            acc = tl.dot(x_odd, tl.trans(w_high), acc)

        if HAS_BIAS:
            b = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
            acc += b[None, :]

        o_mask = m_mask[:, None] & n_mask[None, :]
        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=o_mask,
        )


    @triton.jit
    def _w8a16_gemv_kernel(
        x_ptr,
        qw_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_sn,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row = x_ptr + pid_m * stride_xm

        for k_base in range(0, K, BLOCK_K):
            k_offs = k_base + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K

            x_vec = tl.load(x_row + k_offs * stride_xk, mask=k_mask, other=0.0).to(
                tl.float32
            )
            qw_mask = n_mask[:, None] & k_mask[None, :]
            qw = tl.load(
                qw_ptr + n_offs[:, None] * stride_qwn + k_offs[None, :] * stride_qwk,
                mask=qw_mask,
                other=0,
            ).to(tl.float32)
            acc += tl.sum(qw * x_vec[None, :], axis=1)

        # Per-channel scale multiplies once after the entire K-loop reduction.
        scales = tl.load(scales_ptr + n_offs * stride_sn, mask=n_mask, other=0.0).to(
            tl.float32
        )
        acc = acc * scales
        if HAS_BIAS:
            acc += tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        tl.store(
            out_ptr + pid_m * stride_om + n_offs * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )


    @triton.jit
    def _w8a16_matmul_kernel(
        x_ptr,
        qw_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_sn,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_base in range(0, K, BLOCK_K):
            k_offs = k_base + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K

            x_mask = m_mask[:, None] & k_mask[None, :]
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=x_mask,
                other=0.0,
            )

            qw_mask = n_mask[:, None] & k_mask[None, :]
            qw = tl.load(
                qw_ptr + n_offs[:, None] * stride_qwn + k_offs[None, :] * stride_qwk,
                mask=qw_mask,
                other=0,
            ).to(x_tile.dtype)

            acc = tl.dot(x_tile, tl.trans(qw), acc)

        scales = tl.load(scales_ptr + n_offs * stride_sn, mask=n_mask, other=0.0).to(
            tl.float32
        )
        acc = acc * scales[None, :]
        if HAS_BIAS:
            b = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
            acc += b[None, :]

        o_mask = m_mask[:, None] & n_mask[None, :]
        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=o_mask,
        )


def fused_w4a16_matmul(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply float activations by packed group-wise INT4 weights in SRAM."""
    out_features, in_features, k_packed = _validate_w4a16_inputs(
        x, qweight_packed, scales, group_size, bias
    )
    if not (x.device == qweight_packed.device == scales.device):
        raise ValueError(
            f"Device mismatch: x={x.device}, qweight={qweight_packed.device}, "
            f"scales={scales.device}."
        )
    if bias is not None and bias.device != x.device:
        raise ValueError(f"Bias device ({bias.device}) != x device ({x.device}).")
    _require_cuda_triton(x, "fused_w4a16_matmul")

    x_2d = x.reshape(-1, in_features).contiguous()
    qw_c = qweight_packed.contiguous()
    s_c = scales.contiguous()
    b_c = bias.contiguous() if bias is not None else x_2d  # unused when HAS_BIAS=False

    m_rows = x_2d.shape[0]
    out = torch.empty((m_rows, out_features), dtype=x.dtype, device=x.device)
    half_group = group_size // 2
    has_bias = bias is not None

    if m_rows <= _GEMV_MAX_M:
        block_n = 4 if out_features <= 256 else 8
        block_k_packed = 64
        grid = (triton.cdiv(out_features, block_n), m_rows)
        _w4a16_gemv_kernel[grid](
            x_2d,
            qw_c,
            s_c,
            b_c,
            out,
            m_rows,
            out_features,
            k_packed,
            x_2d.stride(0),
            x_2d.stride(1),
            qw_c.stride(0),
            qw_c.stride(1),
            s_c.stride(0),
            s_c.stride(1),
            out.stride(0),
            out.stride(1),
            HALF_GROUP=half_group,
            HAS_BIAS=has_bias,
            BLOCK_N=block_n,
            BLOCK_K_PACKED=block_k_packed,
            num_warps=4,
        )
    else:
        block_m = 32
        block_n = 32
        block_k_packed = 32
        grid = (triton.cdiv(m_rows, block_m), triton.cdiv(out_features, block_n))
        _w4a16_matmul_kernel[grid](
            x_2d,
            qw_c,
            s_c,
            b_c,
            out,
            m_rows,
            out_features,
            k_packed,
            x_2d.stride(0),
            x_2d.stride(1),
            qw_c.stride(0),
            qw_c.stride(1),
            s_c.stride(0),
            s_c.stride(1),
            out.stride(0),
            out.stride(1),
            HALF_GROUP=half_group,
            HAS_BIAS=has_bias,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K_PACKED=block_k_packed,
            num_warps=4,
        )

    return out.reshape(*x.shape[:-1], out_features)


def fused_w8a16_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply float activations by per-channel INT8 weights in SRAM."""
    out_features, in_features, scales_1d = _validate_w8a16_inputs(
        x, qweight, scales, bias
    )
    if not (x.device == qweight.device == scales.device):
        raise ValueError(
            f"Device mismatch: x={x.device}, qweight={qweight.device}, scales={scales.device}."
        )
    if bias is not None and bias.device != x.device:
        raise ValueError(f"Bias device ({bias.device}) != x device ({x.device}).")
    _require_cuda_triton(x, "fused_w8a16_matmul")

    x_2d = x.reshape(-1, in_features).contiguous()
    qw_c = qweight.contiguous()
    s_c = scales_1d.contiguous()
    b_c = bias.contiguous() if bias is not None else x_2d  # unused when HAS_BIAS=False

    m_rows = x_2d.shape[0]
    out = torch.empty((m_rows, out_features), dtype=x.dtype, device=x.device)
    has_bias = bias is not None

    if m_rows <= _GEMV_MAX_M:
        block_n = 4 if out_features <= 256 else 8
        block_k = 128
        grid = (triton.cdiv(out_features, block_n), m_rows)
        _w8a16_gemv_kernel[grid](
            x_2d,
            qw_c,
            s_c,
            b_c,
            out,
            m_rows,
            out_features,
            in_features,
            x_2d.stride(0),
            x_2d.stride(1),
            qw_c.stride(0),
            qw_c.stride(1),
            s_c.stride(0),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
    else:
        block_m = 32
        block_n = 32
        block_k = 64
        grid = (triton.cdiv(m_rows, block_m), triton.cdiv(out_features, block_n))
        _w8a16_matmul_kernel[grid](
            x_2d,
            qw_c,
            s_c,
            b_c,
            out,
            m_rows,
            out_features,
            in_features,
            x_2d.stride(0),
            x_2d.stride(1),
            qw_c.stride(0),
            qw_c.stride(1),
            s_c.stride(0),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )

    return out.reshape(*x.shape[:-1], out_features)
