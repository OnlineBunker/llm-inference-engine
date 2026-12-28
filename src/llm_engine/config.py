"""Model configuration dataclass parsed directly from ``config.json``.

Why does this module exist?
---------------------------
A transformer checkpoint is just a bag of flat weight tensors—nothing inside a
``.safetensors`` matrix tells you whether 896 columns means ``14`` attention heads
of size ``64`` or ``8`` heads of size ``112``. Hardcoding those numbers inside
layers would lock the engine to one checkpoint (e.g. ``Qwen2.5-0.5B``).

Instead, we parse ``config.json`` into an immutable, self-validating dataclass
*before* allocating any memory or loading weights. That way:

1. **Fail fast:** Invalid geometry (such as ``hidden_size`` not divisible by
   ``num_attention_heads``) raises a clear ``ValueError`` immediately instead of
   producing a cryptic matrix-multiplication shape error deep inside layer 17.
2. **Model portability:** Switching from ``Qwen2.5-0.5B`` (24 layers, 896 hidden)
   to ``Qwen2.5-1.5B`` (28 layers, 1536 hidden) requires zero code changes.
3. **Single source of truth:** Weight auditing, attention shapes, RoPE, and
   future KV-cache sizing all read derived properties (``head_dim``, ``kv_dim``,
   ``num_key_value_groups``) from this one object.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Immutable architecture geometry for a Qwen2 decoder-only transformer.

    Setting ``frozen=True`` guarantees that model dimensions cannot accidentally
    be mutated while building layers, caching KV tensors, or running benchmarks.
    """

    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = True
    torch_dtype: str = "bfloat16"
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    use_sliding_window: bool = False
    sliding_window: int | None = None
    max_window_layers: int | None = None

    def __post_init__(self) -> None:
        if self.model_type != "qwen2":
            raise ValueError(
                f"Unsupported model_type {self.model_type!r}; expected 'qwen2'."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"Unsupported hidden_act {self.hidden_act!r}; expected 'silu'."
            )

        positive_ints = (
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("max_position_embeddings", self.max_position_embeddings),
        )
        for name, value in positive_ints:
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")

        if self.rms_norm_eps <= 0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}.")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}.")

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )

        if (
            self.use_sliding_window
            and self.sliding_window is not None
            and self.sliding_window < self.max_position_embeddings
        ):
            raise NotImplementedError(
                "Sliding window attention is not implemented yet "
                f"(sliding_window={self.sliding_window}, "
                f"max_position_embeddings={self.max_position_embeddings})."
            )

    @property
    def head_dim(self) -> int:
        """Width of each individual attention head (e.g. ``896 // 14 = 64``)."""
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        """How many query heads share each key/value head in GQA (e.g. ``14 // 2 = 7``)."""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def kv_dim(self) -> int:
        """Total projected width for K and V tensors (``num_key_value_heads * head_dim``)."""
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        """Load ``ModelConfig`` from a ``config.json`` file or model directory.

        Unknown HuggingFace metadata keys (such as ``architectures`` or
        ``transformers_version``) are filtered out cleanly so checkpoints from
        newer library releases still parse without modification.
        """
        config_path = Path(path)
        if config_path.is_dir():
            config_path = config_path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with config_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        valid_fields = {field.name for field in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)
