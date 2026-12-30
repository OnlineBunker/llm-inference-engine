"""Phase 4: From-scratch weight quantization (INT8 & INT4) in pure PyTorch.

Why does this module exist?
---------------------------
During single-user decode, an LLM spends most of its time **reading weights from
RAM/VRAM** rather than doing arithmetic. Shrinking linear-layer weights from
16-bit floats to 8-bit or 4-bit integers reduces memory footprint by ~50%–74%:

- **Per-channel symmetric INT8:** One floating-point scale per output row
  (``q = round(w / scale).clamp(-127, 127)``). Storing one byte per weight plus
  one FP16 scale per row cuts decoder linear weights nearly in half (~50.0%).
- **Group-wise symmetric INT4 (default ``group_size=128``):** One FP16 scale per
  128 contiguous input weights so a single large outlier never crushes small
  neighboring weights to zero. Each signed 4-bit value in ``[-7, 7]`` is shifted
  by ``+8`` into ``[0, 15]`` and bit-packed **two weights per ``uint8`` byte**
  (``low | (high << 4)``), shrinking decoder linear weights by ~74.2%.

The Phase 4 Eager PyTorch Trap (intentional learning lesson!)
-------------------------------------------------------------
In eager PyTorch::

    W_int4  --(unpack + scale)-->  temp_fp16  --(F.linear)-->  y

Writing a *full-size temporary float tensor* to memory and reading it right back
saves **static weight RAM/VRAM**, yet decode latency can actually get **slower**
than native FP16 because of the extra unpack, cast, scale, and memory-traffic
passes. Eliminating that round-trip by fusing dequantization inside on-chip SRAM
is the exact motivation for Phase 5's custom Triton kernels.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

INT8_MAX = 127
INT4_MAX = 7


def _safe_symmetric_scale(
    max_abs_fp32: torch.Tensor,
    qmax: int,
    scale_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute non-zero, underflow-safe symmetric quantization scales.

    Why guard both exact zeros and tiny magnitudes?
    - An all-zero row or group would yield ``scale = 0.0``, turning ``w / scale``
      into ``NaN``. Substituting ``1.0`` maps zeros cleanly to ``0`` and back.
    - Very small non-zero rows (e.g. ``1e-7``) underflow to ``0.0`` when cast to
      FP16 (``torch.finfo(float16).tiny ~= 6.1e-5``). Clamping to ``tiny``
      prevents ``inf`` / ``NaN`` during quantization division while rounding
      effectively zero magnitudes to integer ``0``.
    """
    if not scale_dtype.is_floating_point:
        raise ValueError(f"scale_dtype must be floating-point, got {scale_dtype}.")
    raw = max_abs_fp32 / float(qmax)
    safe = torch.where(max_abs_fp32 == 0, torch.ones_like(raw), raw).to(scale_dtype)
    return safe.clamp(min=torch.finfo(scale_dtype).tiny)


def quantize_per_channel_int8(
    weight: torch.Tensor,
    scale_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix ``[out, in]`` to per-row symmetric INT8.

    Quantization divides by the **stored** rounded ``scale_dtype`` scale (in
    FP32) rather than an unrounded temporary scale so integers match what
    dequantization will reconstruct at inference time.
    """
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor [out_features, in_features], got {tuple(weight.shape)}."
        )
    w_fp32 = weight.detach().to(torch.float32)
    max_abs = w_fp32.abs().amax(dim=1, keepdim=True)
    scales = _safe_symmetric_scale(max_abs, INT8_MAX, scale_dtype)
    qweight = (
        torch.round(w_fp32 / scales.to(torch.float32))
        .clamp(-INT8_MAX, INT8_MAX)
        .to(torch.int8)
    )
    return qweight.contiguous(), scales.contiguous()


def dequantize_per_channel_int8(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reconstruct a floating-point weight matrix from per-row INT8 + scales."""
    if qweight.dtype != torch.int8:
        raise ValueError(f"Expected int8 qweight, got {qweight.dtype}.")
    if qweight.ndim != 2:
        raise ValueError(f"Expected 2D qweight, got {tuple(qweight.shape)}.")
    expected_scales = (qweight.shape[0], 1)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            f"Expected scales shape {expected_scales}, got {tuple(scales.shape)}."
        )
    return qweight.to(dtype) * scales.to(dtype)


class QuantizedLinearINT8(nn.Module):
    """Per-channel symmetric INT8 linear layer with eager dequantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        scale_dtype: torch.dtype = torch.float16,
        use_triton: bool = False,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"in_features and out_features must be > 0, got ({in_features}, {out_features})."
            )
        if not scale_dtype.is_floating_point:
            raise ValueError(f"scale_dtype must be floating-point, got {scale_dtype}.")
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.scale_dtype = scale_dtype
        self.use_triton = use_triton

        # Persistent buffers move with .to(device) while keeping integer qweight
        # immune to floating-point dtype casts.
        self.register_buffer(
            "qweight",
            torch.zeros((out_features, in_features), dtype=torch.int8),
        )
        self.register_buffer(
            "scales",
            torch.ones((out_features, 1), dtype=scale_dtype),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(out_features, dtype=scale_dtype),
            )
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        scale_dtype: torch.dtype = torch.float16,
        use_triton: bool = False,
    ) -> "QuantizedLinearINT8":
        """Create a quantized INT8 layer from an existing ``nn.Linear``."""
        qweight, scales = quantize_per_channel_int8(
            linear.weight, scale_dtype=scale_dtype
        )
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            scale_dtype=scale_dtype,
            use_triton=use_triton,
        )
        layer.register_buffer("qweight", qweight)
        layer.register_buffer("scales", scales)
        if linear.bias is not None:
            layer.register_buffer("bias", linear.bias.detach().clone())
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute INT8 linear projection (fused Triton on CUDA if enabled, else eager)."""
        if self.use_triton and x.is_cuda:
            from llm_engine.kernels.quant_matmul import fused_w8a16_matmul

            return fused_w8a16_matmul(
                x, self.qweight, self.scales, bias=self.bias
            )
        # Intentional Phase 4 eager materialization: creates a temporary full-size
        # float matrix before F.linear (fixed by fused W8A16 kernels in Phase 5).
        weight = dequantize_per_channel_int8(self.qweight, self.scales, dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.has_bias}, scale_dtype={self.scale_dtype}, "
            f"use_triton={self.use_triton}"
        )


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Bit-pack signed INT4 values in ``[-8, 7]`` two per ``uint8`` byte.

    Layout along the last dimension:
        Even index ``2k``   -> low nibble  (bits ``0..3``)
        Odd index  ``2k+1`` -> high nibble (bits ``4..7``)

    Shifting by ``+8`` maps signed ``[-8, 7]`` bijectively onto unsigned
    ``[0, 15]`` so bit packing needs no two's-complement sign extension tricks.
    """
    if q.dtype != torch.int8:
        raise ValueError(f"Expected int8 tensor for INT4 packing, got {q.dtype}.")
    if q.ndim < 1:
        raise ValueError("Expected tensor with at least 1 dimension for INT4 packing.")
    if q.shape[-1] % 2 != 0:
        raise ValueError(
            f"Last dimension must be even to pack 2 INT4 values per byte, got {q.shape[-1]}."
        )
    if q.numel() > 0 and (bool((q < -8).any()) or bool((q > 7).any())):
        raise ValueError("INT4 values must lie in signed range [-8, 7].")

    q_u8 = (q + 8).to(torch.uint8)
    low = q_u8[..., 0::2]
    high = q_u8[..., 1::2]
    return (low | (high << 4)).contiguous()


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``uint8`` nibble-packed tensor back to signed ``int8`` in ``[-8, 7]``."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed tensor, got {packed.dtype}.")
    if packed.ndim < 1:
        raise ValueError("Expected packed tensor with at least 1 dimension.")

    low = (packed & 0x0F).to(torch.int8) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    return torch.stack((low, high), dim=-1).flatten(-2)


def quantize_groupwise_int4(
    weight: torch.Tensor,
    group_size: int = 128,
    scale_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[out, in]`` weights to packed group-wise symmetric INT4.

    Each row is split into ``in // group_size`` contiguous blocks that share one
    FP16 scale. Small groups isolate outlier weights so they cannot wash out
    precision across the rest of the channel.
    """
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor [out_features, in_features], got {tuple(weight.shape)}."
        )
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}.")
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size})."
        )

    num_groups = in_features // group_size
    w_groups = weight.detach().to(torch.float32).reshape(out_features, num_groups, group_size)
    max_abs = w_groups.abs().amax(dim=-1, keepdim=True)
    scales = _safe_symmetric_scale(max_abs, INT4_MAX, scale_dtype)
    q_groups = (
        torch.round(w_groups / scales.to(torch.float32))
        .clamp(-INT4_MAX, INT4_MAX)
        .to(torch.int8)
    )
    qweight = pack_int4(q_groups.reshape(out_features, in_features))
    return qweight, scales.squeeze(-1).contiguous()


def dequantize_groupwise_int4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Unpack and rescale group-wise INT4 weights back to ``[out, in]`` floats."""
    if qweight.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 qweight, got {qweight.dtype}.")
    if qweight.ndim != 2:
        raise ValueError(f"Expected 2D qweight, got {tuple(qweight.shape)}.")
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}.")

    out_features, packed_in = qweight.shape
    in_features = packed_in * 2
    if in_features % group_size != 0:
        raise ValueError(
            f"Unpacked in_features ({in_features}) must be divisible by group_size ({group_size})."
        )
    num_groups = in_features // group_size
    expected_scales = (out_features, num_groups)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            f"Expected scales shape {expected_scales}, got {tuple(scales.shape)}."
        )

    unpacked = unpack_int4(qweight).to(dtype).reshape(out_features, num_groups, group_size)
    return (unpacked * scales.to(dtype).unsqueeze(-1)).reshape(out_features, in_features)


class QuantizedLinearINT4(nn.Module):
    """Group-wise symmetric INT4 linear layer (2 weights packed per ``uint8``)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
        scale_dtype: torch.dtype = torch.float16,
        use_triton: bool = False,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"in_features and out_features must be > 0, got ({in_features}, {out_features})."
            )
        if group_size <= 0 or group_size % 2 != 0:
            raise ValueError(f"group_size must be a positive even integer, got {group_size}.")
        if in_features % group_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by group_size ({group_size})."
            )
        if not scale_dtype.is_floating_point:
            raise ValueError(f"scale_dtype must be floating-point, got {scale_dtype}.")

        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.has_bias = bias
        self.scale_dtype = scale_dtype
        self.use_triton = use_triton

        self.register_buffer(
            "qweight",
            torch.zeros((out_features, in_features // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((out_features, in_features // group_size), dtype=scale_dtype),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(out_features, dtype=scale_dtype),
            )
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 128,
        scale_dtype: torch.dtype = torch.float16,
        use_triton: bool = False,
    ) -> "QuantizedLinearINT4":
        """Create a packed group-wise INT4 layer from an existing ``nn.Linear``."""
        qweight, scales = quantize_groupwise_int4(
            linear.weight, group_size=group_size, scale_dtype=scale_dtype
        )
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            group_size=group_size,
            bias=linear.bias is not None,
            scale_dtype=scale_dtype,
            use_triton=use_triton,
        )
        layer.register_buffer("qweight", qweight)
        layer.register_buffer("scales", scales)
        if linear.bias is not None:
            layer.register_buffer("bias", linear.bias.detach().clone())
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute packed INT4 linear projection (fused Triton on CUDA if enabled, else eager)."""
        if self.use_triton and x.is_cuda:
            from llm_engine.kernels.quant_matmul import fused_w4a16_matmul

            return fused_w4a16_matmul(
                x,
                self.qweight,
                self.scales,
                group_size=self.group_size,
                bias=self.bias,
            )
        # Intentional Phase 4 eager materialization: unpacks nibbles and builds a
        # full temporary float tensor in memory before F.linear (fused in Phase 5).
        weight = dequantize_groupwise_int4(
            self.qweight,
            self.scales,
            group_size=self.group_size,
            dtype=x.dtype,
        )
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, bias={self.has_bias}, "
            f"scale_dtype={self.scale_dtype}, use_triton={self.use_triton}"
        )


def quantize_model(
    model: nn.Module,
    bits: int = 4,
    group_size: int = 128,
    *,
    skip_modules: tuple[str, ...] = ("lm_head",),
    scale_dtype: torch.dtype = torch.float16,
    use_triton: bool = False,
    inplace: bool = False,
) -> nn.Module:
    """Replace eligible ``nn.Linear`` layers with from-scratch INT8 or INT4 layers.

    By default ``lm_head`` is skipped so tied ``embed_tokens`` / ``lm_head``
    storage stays intact and the output vocabulary projection keeps full precision.
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}.")

    target = model if inplace else copy.deepcopy(model)
    skip_set = set(skip_modules)
    replaced = 0

    def _replace(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if child_name in skip_set or full_name in skip_set:
                continue
            if isinstance(child, nn.Linear):
                if bits == 8:
                    qmod: nn.Module = QuantizedLinearINT8.from_linear(
                        child,
                        scale_dtype=scale_dtype,
                        use_triton=use_triton,
                    )
                else:
                    qmod = QuantizedLinearINT4.from_linear(
                        child,
                        group_size=group_size,
                        scale_dtype=scale_dtype,
                        use_triton=use_triton,
                    )
                setattr(parent, child_name, qmod)
                replaced += 1
            else:
                _replace(child, full_name)

    _replace(target)
    if replaced == 0:
        raise ValueError("No eligible nn.Linear layers were found to quantize.")
    return target


def set_triton_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle ``use_triton`` on every quantized linear layer in ``model``."""
    count = 0
    for module in model.modules():
        if isinstance(module, (QuantizedLinearINT8, QuantizedLinearINT4)):
            module.use_triton = bool(enabled)
            count += 1
    return count


@dataclass(frozen=True)
class MemoryReport:
    """Deduplicated persistent weight & buffer byte accounting for a model."""

    linear_bytes: int
    embedding_bytes: int
    other_bytes: int
    total_bytes: int
    quantized_layers: int
    fp_linear_layers: int

    @property
    def linear_mb(self) -> float:
        """Decoder linear-layer bytes in decimal megabytes (``1e6`` bytes)."""
        return self.linear_bytes / 1e6

    @property
    def total_mb(self) -> float:
        """Total persistent unique model bytes in decimal megabytes (``1e6`` bytes)."""
        return self.total_bytes / 1e6


def measure_model_memory(model: nn.Module) -> MemoryReport:
    """Measure exact unique persistent parameter/buffer bytes in ``model``.

    Shared tensor storages (such as tied ``embed_tokens.weight`` and
    ``lm_head.weight``) are counted **once**, and non-persistent runtime
    buffers (such as ``RotaryEmbedding.inv_freq``) are excluded so numbers
    compare fairly against checkpoint tensor payloads.
    """
    seen: set[tuple[int, int, int, int]] = set()
    linear_bytes = 0
    embedding_bytes = 0
    other_bytes = 0
    quantized_layers = 0
    fp_linear_layers = 0

    for full_name, module in model.named_modules():
        leaf_name = full_name.rsplit(".", 1)[-1]
        is_embedding_or_head = isinstance(module, nn.Embedding) or leaf_name == "lm_head"
        is_quant_linear = isinstance(module, (QuantizedLinearINT8, QuantizedLinearINT4))
        is_fp_linear = isinstance(module, nn.Linear) and not is_embedding_or_head

        if is_quant_linear:
            quantized_layers += 1
        elif is_fp_linear:
            fp_linear_layers += 1

        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        tensors: list[torch.Tensor] = [
            p for _, p in module.named_parameters(recurse=False)
        ]
        tensors.extend(
            buf
            for name, buf in module.named_buffers(recurse=False)
            if name not in non_persistent and buf is not None
        )

        for tensor in tensors:
            key = (
                tensor.untyped_storage().data_ptr(),
                tensor.storage_offset(),
                tensor.numel(),
                tensor.element_size(),
            )
            if key in seen:
                continue
            seen.add(key)
            nbytes = tensor.numel() * tensor.element_size()
            if is_embedding_or_head:
                embedding_bytes += nbytes
            elif is_quant_linear or is_fp_linear:
                linear_bytes += nbytes
            else:
                other_bytes += nbytes

    total_bytes = linear_bytes + embedding_bytes + other_bytes
    return MemoryReport(
        linear_bytes=linear_bytes,
        embedding_bytes=embedding_bytes,
        other_bytes=other_bytes,
        total_bytes=total_bytes,
        quantized_layers=quantized_layers,
        fp_linear_layers=fp_linear_layers,
    )


@torch.inference_mode()
def compute_perplexity(
    model: nn.Module,
    token_ids: torch.Tensor,
    *,
    max_length: int = 256,
    stride: int = 256,
) -> float:
    """Compute sliding-window causal LM perplexity (``exp(mean_nll)``).

    Cross-entropy is accumulated strictly in FP32 so half-precision logits never
    suffer rounding drift across thousands of tokens. When ``stride < max_length``,
    overlapping target positions already scored by the previous window are masked
    with ``-100`` so every token contributes at most once.
    """
    if token_ids.ndim != 1:
        raise ValueError(
            f"Expected 1D token_ids tensor, got shape {tuple(token_ids.shape)}."
        )
    seq_len = int(token_ids.numel())
    if seq_len < 2:
        raise ValueError(f"Need at least 2 tokens for perplexity, got {seq_len}.")
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}.")
    if not (1 <= stride <= max_length):
        raise ValueError(
            f"stride must satisfy 1 <= stride <= max_length ({max_length}), got {stride}."
        )

    param = next(model.parameters(), None)
    if param is not None:
        device = param.device
    else:
        buf = next(model.buffers(), None)
        device = buf.device if buf is not None else token_ids.device

    tokens = token_ids.to(device=device, dtype=torch.long)
    total_nll = 0.0
    total_tokens = 0
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        window = tokens[begin_loc:end_loc].unsqueeze(0)
        if window.shape[1] < 2:
            break

        logits = model(window[:, :-1])
        targets = window[:, 1:].clone()

        overlap = max(0, prev_end_loc - (begin_loc + 1))
        if overlap > 0:
            targets[:, :overlap] = -100

        valid_count = int((targets != -100).sum().item())
        if valid_count > 0:
            loss_sum = F.cross_entropy(
                logits.to(torch.float32).reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_tokens += valid_count

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    if total_tokens == 0:
        raise ValueError("No target tokens were scored during perplexity evaluation.")
    return math.exp(total_nll / total_tokens)
