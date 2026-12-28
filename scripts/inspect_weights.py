"""CLI to audit ``.safetensors`` keys, shapes, and dtypes against ``config.json``."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_engine.config import ModelConfig
from llm_engine.weights import inspect_checkpoint


def format_bytes(nbytes: int) -> str:
    """Render raw byte counts using human-readable SI units."""
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(nbytes)
    for unit in units:
        if size < 1000.0 or unit == units[-1]:
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1000.0
    return f"{nbytes} B"


def resolve_model_dir(model_dir: str | None, repo_id: str | None) -> Path:
    """Resolve either a local directory or a Hugging Face snapshot cache path."""
    if model_dir is not None:
        return Path(model_dir)
    from huggingface_hub import snapshot_download

    target_repo = repo_id or "Qwen/Qwen2.5-0.5B"
    resolved = snapshot_download(repo_id=target_repo)
    return Path(resolved)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit .safetensors keys, shapes, and dtypes against config.json."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Path to local checkpoint directory containing config.json and *.safetensors.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Hugging Face repo ID to resolve via snapshot_download (default: Qwen/Qwen2.5-0.5B).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Print every tensor key instead of global + layer 0 + last layer.",
    )
    args = parser.parse_args(argv)

    model_dir = resolve_model_dir(args.model_dir, args.repo_id)
    config = ModelConfig.from_json(model_dir)
    audit = inspect_checkpoint(model_dir, config)

    print(f"Model directory : {audit.model_dir}")
    print(f"Files audited   : {[p.name for p in audit.files]}")
    print(
        f"Config geometry : model_type={config.model_type}, "
        f"layers={config.num_hidden_layers}, hidden={config.hidden_size}, "
        f"inter={config.intermediate_size}, heads={config.num_attention_heads}, "
        f"kv_heads={config.num_key_value_heads}, head_dim={config.head_dim}, "
        f"vocab={config.vocab_size}, tie_word_embeddings={config.tie_word_embeddings}"
    )
    print(f"Total tensors   : {len(audit.tensors)}")
    print(f"Total params    : {audit.total_params:,}")
    print(f"Total bytes     : {audit.total_bytes:,} ({format_bytes(audit.total_bytes)})")
    print("Dtype breakdown :")
    for dtype in sorted(audit.dtype_counts):
        print(
            f"  - {dtype}: {audit.dtype_counts[dtype]} tensors, "
            f"{format_bytes(audit.dtype_bytes[dtype])}"
        )

    last_layer_prefix = f"model.layers.{config.num_hidden_layers - 1}."
    if args.all:
        print("\nAll tensors:")
    else:
        print(
            f"\nSample tensors (global + layer 0 + layer {config.num_hidden_layers - 1}; "
            "use --all for full list):"
        )

    for key in sorted(audit.tensors):
        show = (
            args.all
            or "model.layers." not in key
            or key.startswith("model.layers.0.")
            or key.startswith(last_layer_prefix)
        )
        if show:
            meta = audit.tensors[key]
            print(f"  {meta.name:<52} shape={list(meta.shape)!s:<16} dtype={meta.dtype}")

    print("")
    if audit.ok:
        print("Schema validation: PASS")
        return 0

    print(f"Schema validation: FAIL ({audit.format_errors()})")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
