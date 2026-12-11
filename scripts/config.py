"""Shared configuration and non-destructive filesystem helpers.

Uses environment variables (loaded from `.env` when present) so scripts
never hardcode secrets, machine paths, or memory hyperparameters.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from `.env` into os.environ if unset."""
    target = env_path or (PROJECT_ROOT / ".env")
    if not target.is_file():
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=target, override=False)
        return
    except ImportError:
        pass

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve a relative project path against PROJECT_ROOT safely."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def env_bool(name: str, default: bool) -> bool:
    """Parse boolean environment variable."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    """Parse integer environment variable."""
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() else default


def env_float(name: str, default: float) -> float:
    """Parse float environment variable."""
    raw = os.environ.get(name)
    return float(raw) if raw is not None and raw.strip() else default


def env_optional_int(name: str) -> Optional[int]:
    """Return integer environment variable if explicitly set and non-empty."""
    raw = os.environ.get(name)
    return int(raw.strip()) if raw is not None and raw.strip() else None


def env_optional_float(name: str) -> Optional[float]:
    """Return float environment variable if explicitly set and non-empty."""
    raw = os.environ.get(name)
    return float(raw.strip()) if raw is not None and raw.strip() else None


def env_optional_bool(name: str) -> Optional[bool]:
    """Return boolean environment variable if explicitly set and non-empty."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MemoryProfileDefaults:
    """Hardware-tuned MLX LoRA defaults per Apple Silicon RAM tier."""

    batch_size: int
    grad_accumulation_steps: int
    max_seq_length: int
    num_layers: int
    rank: int
    grad_checkpoint: bool


MEMORY_PROFILES: Dict[str, MemoryProfileDefaults] = {
    "8gb": MemoryProfileDefaults(
        batch_size=1,
        grad_accumulation_steps=4,
        max_seq_length=512,
        num_layers=8,
        rank=8,
        grad_checkpoint=True,
    ),
    "16gb": MemoryProfileDefaults(
        batch_size=2,
        grad_accumulation_steps=4,
        max_seq_length=2048,
        num_layers=16,
        rank=16,
        grad_checkpoint=True,
    ),
}


def get_memory_profile(profile_name: str | None = None) -> tuple[str, MemoryProfileDefaults]:
    """Return validated memory profile name and tuned defaults."""
    load_env_file()
    chosen = (profile_name or os.environ.get("MEMORY_PROFILE", "8gb")).strip().lower()
    if chosen not in MEMORY_PROFILES:
        valid = ", ".join(sorted(MEMORY_PROFILES))
        raise ValueError(f"Unsupported memory profile '{chosen}'. Valid choices: {valid}")
    return chosen, MEMORY_PROFILES[chosen]


def ensure_non_destructive_dir(path: Path, force: bool, description: str) -> None:
    """Abort before overwriting non-empty artifacts unless `--force` is given."""
    if not path.exists():
        return
    non_gitkeep = [item for item in path.iterdir() if item.name != ".gitkeep"]
    if non_gitkeep and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing {description} at '{path}'. "
            "Pass --force or specify a new output path to preserve existing artifacts."
        )


def ensure_non_destructive_file(path: Path, force: bool, description: str) -> None:
    """Abort before overwriting an existing file unless `--force` is given."""
    if path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing {description} at '{path}'. "
            "Pass --force or choose a different output directory."
        )


CONFLICT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("Ollama server/inference", re.compile(r"(?:^|/|\s)ollama(?:\s+(?:serve|run|runner|create)|\s*$)")),
    (
        "MLX-LM job",
        re.compile(
            r"(?:-m\s+mlx_lm(?:\s+(?:lora|convert|fuse|generate|server)|\.(?:lora|convert|fuse|generate|server))\b"
            r"|(?:^|/|\s)mlx_lm\.(?:lora|convert|fuse|generate|server)\b)"
        ),
    ),
    ("Qdrant vector DB", re.compile(r"(?:^|/|\s)qdrant(?:\s|$)")),
)


def parse_conflicting_processes(
    ps_output: str,
    exclude_pids: Optional[set[int]] = None,
) -> List[Tuple[int, str, str]]:
    """Inspect `ps -axo pid=,command=` output and return active conflicting processes."""
    excluded = exclude_pids if exclude_pids is not None else {os.getpid(), os.getppid()}
    conflicts: List[Tuple[int, str, str]] = []
    for raw_line in ps_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid in excluded:
            continue
        command = parts[1]
        lowered = command.lower()
        for label, pattern in CONFLICT_PATTERNS:
            if pattern.search(lowered):
                conflicts.append((pid, label, command))
                break
    return conflicts


def detect_conflicting_processes() -> List[Tuple[int, str, str]]:
    """Query active OS processes for concurrent Ollama, MLX-LM, or Qdrant workloads."""
    try:
        proc = subprocess.run(
            ["ps", "-axo", "pid=,command="],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return parse_conflicting_processes(proc.stdout)


def ensure_no_conflicting_processes(
    allow_concurrent: bool,
    dry_run: bool,
    phase_label: str,
) -> List[Tuple[int, str, str]]:
    """Enforce single-phase execution on 8 GB unified memory unless overridden."""
    conflicts = detect_conflicting_processes()
    if not conflicts:
        return []

    formatted = "; ".join(f"{label} (pid={pid})" for pid, label, _ in conflicts)
    guidance = (
        f"Detected active memory-intensive processes during {phase_label}: {formatted}. "
        "On an 8 GB unified-memory Mac, keep training, evaluation, and Ollama inference as "
        "separate phases. Stop those processes first or pass --allow-concurrent to override."
    )
    if dry_run or allow_concurrent:
        print(f"[WARN] {guidance}")
        return conflicts
    raise RuntimeError(guidance)
