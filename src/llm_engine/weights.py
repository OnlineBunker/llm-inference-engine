"""Raw ``.safetensors`` weight inspection, schema validation, and loading.

Why does this module exist?
---------------------------
Legacy PyTorch checkpoints (``.pt`` / ``.bin``) rely on Python's ``pickle``,
which can execute arbitrary code during deserialization and offers no fast way
to inspect tensor shapes without loading gigabytes into RAM.

The ``.safetensors`` binary format solves both problems with a minimal layout::

    [8 bytes: uint64 header_len] [header_len bytes: JSON metadata] [raw tensor bytes]

Using ``safetensors.safe_open(...).get_slice(key)`` lets us audit every tensor
name, shape, dtype, and byte footprint by reading *only* the JSON header—zero
tensor payloads copied into memory!

Qwen2-specific quirks checked by this schema:
- ``q_proj.bias``, ``k_proj.bias``, and ``v_proj.bias`` **exist** (unlike Llama).
- ``o_proj``, ``gate_proj``, ``up_proj``, and ``down_proj`` have **no bias**.
- When ``tie_word_embeddings=True``, ``lm_head.weight`` is normally absent from
  the file and shares memory with ``model.embed_tokens.weight``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

from llm_engine.config import ModelConfig

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


@dataclass(frozen=True)
class TensorMeta:
    """Header metadata for a single tensor inside a ``.safetensors`` file."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    file_path: Path
    numel: int
    nbytes: int


@dataclass(frozen=True)
class CheckpointAudit:
    """Schema validation report and footprint summary for a checkpoint folder."""

    model_dir: Path
    files: tuple[Path, ...]
    tensors: dict[str, TensorMeta]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    shape_mismatches: dict[str, tuple[tuple[int, ...], tuple[int, ...]]]
    duplicate_keys: tuple[str, ...]
    dtype_counts: dict[str, int]
    dtype_bytes: dict[str, int]
    total_params: int
    total_bytes: int

    @property
    def ok(self) -> bool:
        """Return ``True`` only when every expected tensor matches exactly."""
        return (
            not self.missing_keys
            and not self.unexpected_keys
            and not self.shape_mismatches
            and not self.duplicate_keys
        )

    def format_errors(self) -> str:
        """Format schema discrepancies into a single diagnostic message."""
        parts: list[str] = []
        if self.missing_keys:
            parts.append(f"missing_keys ({len(self.missing_keys)}): {list(self.missing_keys)}")
        if self.unexpected_keys:
            parts.append(
                f"unexpected_keys ({len(self.unexpected_keys)}): {list(self.unexpected_keys)}"
            )
        if self.shape_mismatches:
            details = [
                f"{k}: actual={actual} expected={expected}"
                for k, (actual, expected) in sorted(self.shape_mismatches.items())
            ]
            parts.append(f"shape_mismatches ({len(details)}): {details}")
        if self.duplicate_keys:
            parts.append(
                f"duplicate_keys ({len(self.duplicate_keys)}): {list(self.duplicate_keys)}"
            )
        return "; ".join(parts)


def discover_safetensors_files(model_dir: str | Path) -> list[Path]:
    """Discover single or sharded ``.safetensors`` files inside ``model_dir``.

    Large models (7B+) split weights across multiple shards indexed by
    ``model.safetensors.index.json``. Checking for the index first keeps this
    loader working seamlessly as models scale up.
    """
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory not found: {root}")

    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        weight_map = index_data.get("weight_map", {})
        if not weight_map:
            raise ValueError(f"Empty weight_map in shard index: {index_path}")
        shard_names = sorted(set(weight_map.values()))
        shard_paths = [root / name for name in shard_names]
        for shard_path in shard_paths:
            if not shard_path.is_file():
                raise FileNotFoundError(f"Referenced shard not found: {shard_path}")
        return shard_paths

    single_path = root / "model.safetensors"
    if single_path.is_file():
        return [single_path]

    candidates = sorted(root.glob("*.safetensors"))
    if candidates:
        return candidates

    raise FileNotFoundError(f"No .safetensors files found in: {root}")


def expected_weight_specs(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Build the exact expected ``tensor_name -> shape`` schema for Qwen2.

    For ``Qwen2.5-0.5B`` (24 layers, tied embeddings), this produces 290 keys:
    2 global tensors (``embed_tokens``, ``norm``) + 24 * 12 per-layer tensors.
    """
    h = config.hidden_size
    inter = config.intermediate_size
    kv = config.kv_dim

    specs: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (config.vocab_size, h),
        "model.norm.weight": (h,),
    }

    for i in range(config.num_hidden_layers):
        prefix = f"model.layers.{i}"
        specs[f"{prefix}.input_layernorm.weight"] = (h,)
        specs[f"{prefix}.self_attn.q_proj.weight"] = (h, h)
        specs[f"{prefix}.self_attn.q_proj.bias"] = (h,)
        specs[f"{prefix}.self_attn.k_proj.weight"] = (kv, h)
        specs[f"{prefix}.self_attn.k_proj.bias"] = (kv,)
        specs[f"{prefix}.self_attn.v_proj.weight"] = (kv, h)
        specs[f"{prefix}.self_attn.v_proj.bias"] = (kv,)
        specs[f"{prefix}.self_attn.o_proj.weight"] = (h, h)
        specs[f"{prefix}.post_attention_layernorm.weight"] = (h,)
        specs[f"{prefix}.mlp.gate_proj.weight"] = (inter, h)
        specs[f"{prefix}.mlp.up_proj.weight"] = (inter, h)
        specs[f"{prefix}.mlp.down_proj.weight"] = (h, inter)

    if not config.tie_word_embeddings:
        specs["lm_head.weight"] = (config.vocab_size, h)

    return specs


def inspect_checkpoint(
    model_dir: str | Path, config: ModelConfig
) -> CheckpointAudit:
    """Audit ``.safetensors`` headers against ``ModelConfig`` without loading RAM."""
    root = Path(model_dir)
    files = discover_safetensors_files(root)
    expected = expected_weight_specs(config)

    # When tie_word_embeddings=True, checkpoints may omit lm_head.weight (normal
    # for Qwen2.5) or include it; validate its shape if present without flagging
    # it as unexpected or missing.
    optional_tied_lm_head_shape = (config.vocab_size, config.hidden_size)

    tensors: dict[str, TensorMeta] = {}
    duplicate_keys: list[str] = []
    dtype_counts: dict[str, int] = {}
    dtype_bytes: dict[str, int] = {}
    total_params = 0
    total_bytes = 0

    for file_path in files:
        with safe_open(str(file_path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in tensors:
                    duplicate_keys.append(key)
                    continue
                sl = handle.get_slice(key)
                shape = tuple(sl.get_shape())
                dtype = sl.get_dtype()
                numel = math.prod(shape) if shape else 1
                itemsize = SAFETENSORS_DTYPE_BYTES.get(dtype, 0)
                nbytes = numel * itemsize
                tensors[key] = TensorMeta(
                    name=key,
                    shape=shape,
                    dtype=dtype,
                    file_path=file_path,
                    numel=numel,
                    nbytes=nbytes,
                )
                dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
                dtype_bytes[dtype] = dtype_bytes.get(dtype, 0) + nbytes
                total_params += numel
                total_bytes += nbytes

    missing_keys = sorted(k for k in expected if k not in tensors)
    unexpected_keys: list[str] = []
    shape_mismatches: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}

    for key, meta in sorted(tensors.items()):
        if key in expected:
            exp_shape = expected[key]
            if meta.shape != exp_shape:
                shape_mismatches[key] = (meta.shape, exp_shape)
        elif config.tie_word_embeddings and key == "lm_head.weight":
            if meta.shape != optional_tied_lm_head_shape:
                shape_mismatches[key] = (meta.shape, optional_tied_lm_head_shape)
        else:
            unexpected_keys.append(key)

    return CheckpointAudit(
        model_dir=root,
        files=tuple(files),
        tensors=tensors,
        missing_keys=tuple(missing_keys),
        unexpected_keys=tuple(unexpected_keys),
        shape_mismatches=shape_mismatches,
        duplicate_keys=tuple(sorted(set(duplicate_keys))),
        dtype_counts=dtype_counts,
        dtype_bytes=dtype_bytes,
        total_params=total_params,
        total_bytes=total_bytes,
    )


def load_weights(
    model_dir: str | Path,
    config: ModelConfig,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Validate schema first, then load all tensors cast to ``(device, dtype)``."""
    audit = inspect_checkpoint(model_dir, config)
    if not audit.ok:
        raise ValueError(
            f"Checkpoint schema validation failed for {audit.model_dir}: "
            f"{audit.format_errors()}"
        )

    weights: dict[str, torch.Tensor] = {}
    for file_path in audit.files:
        with safe_open(str(file_path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                weights[key] = handle.get_tensor(key).to(device=device, dtype=dtype)
    return weights
