"""Phase 2: Download and convert Qwen2.5-Coder-1.5B-Instruct into MLX format.

Preserves the original base model in `models/base/` as an immutable artifact
for subsequent LoRA fine-tuning and side-by-side base vs. fine-tuned evaluation.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    ensure_no_conflicting_processes,
    ensure_non_destructive_dir,
    env_bool,
    env_int,
    load_env_file,
    resolve_project_path,
)


def build_convert_command(args: argparse.Namespace) -> list[str]:
    """Build the verified `python -m mlx_lm convert` subprocess invocation."""
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "convert",
        "--hf-path",
        args.hf_model,
        "--mlx-path",
        str(args.mlx_dir),
    ]
    if args.quantize:
        cmd.extend(["-q", "--q-bits", str(args.q_bits), "--q-group-size", str(args.q_group_size)])
    return cmd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options with environment variable defaults."""
    load_env_file()
    default_hf = os.environ.get("HF_BASE_MODEL_ID", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
    default_mlx_dir = resolve_project_path(
        os.environ.get("MLX_BASE_MODEL_DIR", "models/base/qwen2.5-coder-1.5b-instruct-4bit")
    )

    parser = argparse.ArgumentParser(
        description="Download and convert a Hugging Face model into Apple MLX format."
    )
    parser.add_argument("--hf-model", default=default_hf, help="Hugging Face model repository ID")
    parser.add_argument("--mlx-dir", type=Path, default=default_mlx_dir, help="Output MLX base model directory")
    parser.add_argument(
        "--quantize",
        action=argparse.BooleanOptionalAction,
        default=env_bool("MLX_QUANTIZE", True),
        help="Quantize weights during conversion (4-bit recommended for 8GB/16GB RAM)",
    )
    parser.add_argument("--q-bits", type=int, default=env_int("MLX_Q_BITS", 4), choices=(4, 8))
    parser.add_argument("--q-group-size", type=int, default=env_int("MLX_Q_GROUP_SIZE", 64))
    parser.add_argument("--dry-run", action="store_true", help="Print command without downloading/converting")
    parser.add_argument("--force", action="store_true", help="Overwrite existing converted base model directory")
    parser.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="Allow running even if Ollama/MLX-LM/Qdrant processes are active",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute model conversion with non-destructive safety checks."""
    args = parse_args(argv)
    args.mlx_dir = resolve_project_path(args.mlx_dir)

    ensure_no_conflicting_processes(
        allow_concurrent=args.allow_concurrent,
        dry_run=args.dry_run,
        phase_label="MLX model conversion",
    )
    ensure_non_destructive_dir(args.mlx_dir, force=args.force, description="MLX base model directory")
    cmd = build_convert_command(args)

    print("Planned MLX conversion command:")
    print(f"  {shlex.join(cmd)}")
    print(f"Preserved target directory: {args.mlx_dir}")

    if args.dry_run:
        print("[DRY-RUN] Skipping download and conversion.")
        return 0

    args.mlx_dir.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[ERROR] mlx_lm convert exited with status {result.returncode}.", file=sys.stderr)
        return result.returncode

    print(f"[OK] Base MLX model ready at: {args.mlx_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
