"""Standalone CLI entrypoint to run the Phase 1 FP32 parity verification gate.

Why delegate to ``pytest tests/test_parity.py``?
    Hard Constraint #2 requires ``transformers.AutoModelForCausalLM`` to stay
    strictly inside ``tests/`` as a read-only oracle. Running the test suite via
    ``subprocess`` keeps ``scripts/`` clean of model wrappers while still giving
    students a single memorable command: ``python scripts/verify_parity.py``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Phase 1 FP32 parity gate against the HuggingFace oracle."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Optional Hugging Face repo ID override passed to tests (default: Qwen/Qwen2.5-0.5B).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Optional local checkpoint directory override passed to tests.",
    )
    args = parser.parse_args(argv)

    env = dict(os.environ)
    if args.repo_id:
        env["LLM_ENGINE_REPO_ID"] = args.repo_id
    if args.model_dir:
        env["LLM_ENGINE_MODEL_DIR"] = args.model_dir

    test_file = REPO_ROOT / "tests" / "test_parity.py"
    cmd = [sys.executable, "-m", "pytest", "-v", "-s", str(test_file)]
    return subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
