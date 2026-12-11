"""Phases 6-7: Execute MLX-LM LoRA fine-tuning and capture checkpoints & metrics.

Runs actual adapter weight updates using `mlx-lm` on Apple Silicon Metal
unified memory while keeping the original base model directory untouched.
Captures structured metrics via an MLX `TrainingCallback` wrapper plus
MLX-LM 0.32.2 Rich-table / legacy stdout log parsing into `metrics.jsonl`
and `summary.json`. Missing metrics are explicitly stored as `null`.

Precedence order:
  CLI flag > (`.env` or explicit `--config` YAML) > hardware profile default.
  (Passing `--profile <tier>` explicitly on CLI switches hardware memory
   parameters unless overridden by `.env`, explicit `--config`, or CLI flags.)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TypeVar

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    ensure_no_conflicting_processes,
    ensure_non_destructive_dir,
    env_optional_bool,
    env_optional_float,
    env_optional_int,
    get_memory_profile,
    load_env_file,
    resolve_project_path,
)

T = TypeVar("T")

DEFAULT_CONFIG_PATH = "configs/lora_qwen2.5_coder_1.5b.yaml"
DEFAULT_ADAPTER_DIR = "models/adapters/qwen2.5-coder-1.5b-lora-v1"
DEFAULT_SMOKE_ADAPTER_DIR = "models/adapters/smoke_test_v2"

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Legacy MLX-LM plain-text log patterns
TRAIN_LOG_RE = re.compile(
    r"Iter\s+(?P<iter>\d+):\s+Train loss\s+(?P<train_loss>[0-9.eE+-]+)"
    r"(?:,\s+Learning Rate\s+(?P<lr>[0-9.eE+-]+))?"
    r"(?:,\s+It/sec\s+(?P<it_sec>[0-9.eE+-]+))?"
    r"(?:,\s+Tokens/sec\s+(?P<tok_sec>[0-9.eE+-]+))?"
    r"(?:,\s+Trained Tokens\s+(?P<trained_tokens>\d+))?"
    r"(?:,\s+Peak mem\s+(?P<peak_mem_gb>[0-9.eE+-]+)\s*GB)?",
    re.IGNORECASE,
)

VAL_LOG_RE = re.compile(
    r"Iter\s+(?P<iter>\d+):\s+Val loss\s+(?P<val_loss>[0-9.eE+-]+)"
    r"(?:,\s+Val took\s+(?P<val_took_s>[0-9.eE+-]+)s)?",
    re.IGNORECASE,
)

# MLX-LM 0.32.2 Rich TrainUI table patterns
RICH_VAL_RE = re.compile(
    r"^\s*(?P<iter>\d+)\s+val\s+(?P<val_loss>[0-9]+\.[0-9]+)\s+(?P<val_took_s>[0-9]+(?:\.[0-9]+)?)s\s*$",
    re.IGNORECASE,
)

RICH_TRAIN_RE = re.compile(
    r"^\s*(?P<iter>\d+)\s+(?P<train_loss>[0-9]+\.[0-9]+)\s*(?:[▼▲v^])?\s+"
    r"(?P<tok_sec>[0-9][0-9,]*(?:\.[0-9]+)?)\s+"
    r"(?P<trained_tokens>[0-9][0-9,]*(?:\.[0-9]+)?)(?P<tok_unit>[kKmM])\s*$"
)


def _strip_ansi(text: str) -> str:
    """Remove ANSI color/cursor escapes from terminal output."""
    return ANSI_ESCAPE_RE.sub("", text)


def _parse_token_count(raw_value: str, unit: Optional[str]) -> int:
    """Convert formatted token counts such as `0.1k` or `1.2M` to integer tokens."""
    base = float(raw_value.replace(",", ""))
    if unit:
        suffix = unit.lower()
        if suffix == "k":
            base *= 1_000.0
        elif suffix == "m":
            base *= 1_000_000.0
    return int(round(base))


def parse_mlx_log_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse MLX-LM 0.32.2 Rich table lines or legacy `Iter ...` lines into structured metrics.

    Unobserved fields are recorded explicitly as `None` (`null` in JSON) and never fabricated.
    """
    clean = _strip_ansi(line).rstrip("\r\n")
    now_iso = datetime.now(timezone.utc).isoformat()

    rich_val = RICH_VAL_RE.match(clean)
    if rich_val:
        return {
            "event": "val",
            "source": "stdout",
            "iter": int(rich_val.group("iter")),
            "val_loss": float(rich_val.group("val_loss")),
            "val_took_s": float(rich_val.group("val_took_s")),
            "peak_mem_gb": None,
            "timestamp": now_iso,
        }

    rich_train = RICH_TRAIN_RE.match(clean)
    if rich_train:
        return {
            "event": "train",
            "source": "stdout",
            "iter": int(rich_train.group("iter")),
            "train_loss": float(rich_train.group("train_loss")),
            "lr": None,
            "it_sec": None,
            "tok_sec": float(rich_train.group("tok_sec").replace(",", "")),
            "trained_tokens": _parse_token_count(
                rich_train.group("trained_tokens"),
                rich_train.group("tok_unit"),
            ),
            "peak_mem_gb": None,
            "timestamp": now_iso,
        }

    train_match = TRAIN_LOG_RE.search(clean)
    if train_match:
        return {
            "event": "train",
            "source": "stdout",
            "iter": int(train_match.group("iter")),
            "train_loss": float(train_match.group("train_loss")),
            "lr": float(train_match.group("lr")) if train_match.group("lr") is not None else None,
            "it_sec": float(train_match.group("it_sec")) if train_match.group("it_sec") is not None else None,
            "tok_sec": float(train_match.group("tok_sec")) if train_match.group("tok_sec") is not None else None,
            "trained_tokens": (
                int(train_match.group("trained_tokens"))
                if train_match.group("trained_tokens") is not None
                else None
            ),
            "peak_mem_gb": (
                float(train_match.group("peak_mem_gb"))
                if train_match.group("peak_mem_gb") is not None
                else None
            ),
            "timestamp": now_iso,
        }

    val_match = VAL_LOG_RE.search(clean)
    if val_match:
        return {
            "event": "val",
            "source": "stdout",
            "iter": int(val_match.group("iter")),
            "val_loss": float(val_match.group("val_loss")),
            "val_took_s": float(val_match.group("val_took_s")) if val_match.group("val_took_s") is not None else None,
            "peak_mem_gb": None,
            "timestamp": now_iso,
        }

    return None


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load YAML config file (requires PyYAML for full fidelity, falls back cleanly)."""
    if not path.is_file():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        return {}


def _dump_yaml(data: Dict[str, Any]) -> str:
    """Serialize resolved config dictionary to YAML string."""
    try:
        import yaml

        return yaml.safe_dump(data, sort_keys=False)
    except ImportError:
        lines: List[str] = []
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append(f"{key}:")
                for sub_k, sub_v in value.items():
                    lines.append(f"  {sub_k}: {json.dumps(sub_v)}")
            else:
                lines.append(f"{key}: {json.dumps(value)}")
        return "\n".join(lines) + "\n"


def _count_jsonl_rows(path: Path) -> int:
    """Count non-empty lines inside a JSONL dataset file."""
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _resolve_param(
    cli_val: Optional[T],
    env_name: Optional[str],
    env_getter: Optional[Callable[[str], Optional[T]]],
    yaml_val: Optional[T],
    fallback_val: T,
    prefer_fallback_over_yaml: bool = False,
    prefer_yaml_over_env: bool = False,
) -> T:
    """Resolve parameter with precedence: CLI > (.env or explicit YAML) > fallback."""
    if cli_val is not None:
        return cli_val
    if prefer_yaml_over_env and yaml_val is not None:
        return yaml_val
    if env_name and env_getter is not None:
        env_val = env_getter(env_name)
        if env_val is not None:
            return env_val
    if prefer_fallback_over_yaml:
        return fallback_val
    if yaml_val is not None:
        return yaml_val
    return fallback_val


def _env_str(name: str) -> Optional[str]:
    """Return stripped env string if non-empty."""
    raw = os.environ.get(name)
    return raw.strip() if raw is not None and raw.strip() else None


def _get_mlx_peak_memory_gb() -> Optional[float]:
    """Read current MLX peak memory in GB (decimal 1e9 matching mlx_lm trainer) or None."""
    try:
        import mlx.core as mx

        if hasattr(mx, "get_peak_memory"):
            return round(float(mx.get_peak_memory()) / 1e9, 4)
        if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
            return round(float(mx.metal.get_peak_memory()) / 1e9, 4)
    except ImportError:
        return None
    return None


def _execute_callback_training_subprocess(
    config_path: Path,
    callback_metrics_path: Path,
    peak_mem_file: Path,
) -> int:
    """Run `mlx_lm.lora.train_model` in-process with a `TrainingCallback` capturing exact metrics."""
    import mlx.core as mx
    import numpy as np
    import yaml
    from mlx_lm import lora as mlx_lora
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.datasets import load_dataset
    from mlx_lm.utils import load

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    loaded_cfg = yaml.load(config_path.read_text(encoding="utf-8"), mlx_lora.yaml_loader) or {}
    merged = dict(mlx_lora.CONFIG_DEFAULTS)
    merged.update(loaded_cfg)
    merged["config"] = str(config_path)
    args_ns = types.SimpleNamespace(**merged)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
        mx.metal.reset_peak_memory()

    class JsonlMetricsCallback(TrainingCallback):
        """Capture structured train/validation metrics and peak Metal memory from MLX-LM."""

        def __init__(self, out_path: Path) -> None:
            self._out_path = out_path
            self._out_path.parent.mkdir(parents=True, exist_ok=True)
            self._out_path.write_text("", encoding="utf-8")

        def _append(self, payload: Dict[str, Any]) -> None:
            with self._out_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload) + "\n")
                handle.flush()

        def on_train_loss_report(self, train_info: dict) -> None:
            peak_val = train_info.get("peak_memory")
            peak_gb = round(float(peak_val), 4) if peak_val is not None else _get_mlx_peak_memory_gb()
            self._append(
                {
                    "event": "train",
                    "source": "callback",
                    "iter": int(train_info["iteration"]) if train_info.get("iteration") is not None else None,
                    "train_loss": round(float(train_info["train_loss"]), 6)
                    if train_info.get("train_loss") is not None
                    else None,
                    "lr": float(train_info["learning_rate"]) if train_info.get("learning_rate") is not None else None,
                    "it_sec": (
                        round(float(train_info["iterations_per_second"]), 4)
                        if train_info.get("iterations_per_second") is not None
                        else None
                    ),
                    "tok_sec": (
                        round(float(train_info["tokens_per_second"]), 2)
                        if train_info.get("tokens_per_second") is not None
                        else None
                    ),
                    "trained_tokens": (
                        int(train_info["trained_tokens"]) if train_info.get("trained_tokens") is not None else None
                    ),
                    "peak_mem_gb": peak_gb,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

        def on_val_loss_report(self, val_info: dict) -> None:
            self._append(
                {
                    "event": "val",
                    "source": "callback",
                    "iter": int(val_info["iteration"]) if val_info.get("iteration") is not None else None,
                    "val_loss": (
                        round(float(val_info["val_loss"]), 6) if val_info.get("val_loss") is not None else None
                    ),
                    "val_took_s": (
                        round(float(val_info["val_time"]), 4) if val_info.get("val_time") is not None else None
                    ),
                    "peak_mem_gb": _get_mlx_peak_memory_gb(),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

    np.random.seed(args_ns.seed)
    callback = JsonlMetricsCallback(callback_metrics_path)
    try:
        print("Loading pretrained model", flush=True)
        model, tokenizer = load(
            args_ns.model,
            tokenizer_config={"trust_remote_code": args_ns.trust_remote_code},
            trust_remote_code=args_ns.trust_remote_code,
        )
        print("Loading datasets", flush=True)
        train_set, valid_set, _ = load_dataset(args_ns, tokenizer)
        print("Training", flush=True)
        mlx_lora.train_model(args_ns, model, train_set, valid_set, training_callback=callback)
        return 0
    finally:
        peak_gb = _get_mlx_peak_memory_gb()
        peak_mem_file.parent.mkdir(parents=True, exist_ok=True)
        peak_mem_file.write_text(json.dumps({"peak_mem_gb": peak_gb}) + "\n", encoding="utf-8")


def validate_training_prerequisites(resolved: Dict[str, Any], dry_run: bool, force: bool) -> None:
    """Ensure base model, datasets, dependencies, and adapter safety checks pass."""
    model_path = Path(resolved["model"])
    data_dir = Path(resolved["data"])
    adapter_path = Path(resolved["adapter_path"])
    resume_file = resolved.get("resume_adapter_file")

    if not dry_run:
        for pkg in ("mlx", "mlx_lm"):
            if importlib.util.find_spec(pkg) is None:
                raise RuntimeError(
                    f"Required Apple Silicon package '{pkg}' is not installed in {sys.executable}. "
                    "Activate your Python 3.11/3.12 venv and run `pip install -r requirements.txt`."
                )

    if not model_path.exists():
        msg = (
            f"MLX base model directory does not exist: '{model_path}'. "
            "Run `python scripts/convert_model.py` first (Phase 2)."
        )
        if dry_run:
            print(f"[DRY-RUN WARN] {msg}")
        else:
            raise FileNotFoundError(msg)

    train_file = data_dir / "train.jsonl"
    if not train_file.is_file():
        msg = (
            f"Processed training dataset not found: '{train_file}'. "
            "Run `python scripts/prepare_dataset.py` first (Phases 3-5)."
        )
        if dry_run:
            print(f"[DRY-RUN WARN] {msg}")
        else:
            raise FileNotFoundError(msg)
    elif _count_jsonl_rows(train_file) == 0:
        raise ValueError(f"Training dataset '{train_file}' is empty.")

    if resume_file:
        resume_path = Path(resume_file)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume adapter file not found: '{resume_path}'")
    elif not dry_run:
        ensure_non_destructive_dir(adapter_path, force=force, description="LoRA adapter directory")


def build_resolved_config(args: argparse.Namespace) -> tuple[str, Dict[str, Any]]:
    """Combine CLI, `.env`, YAML template, memory profile, and optional `--smoke-test` preset."""
    load_env_file()
    config_path_str = args.config or _env_str("LORA_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    base_yaml = _load_yaml(resolve_project_path(config_path_str))

    profile_explicit = args.profile is not None
    custom_config_explicit = args.config is not None
    profile_name, profile_defaults = get_memory_profile(args.profile)

    prefer_profile = profile_explicit and not custom_config_explicit
    prefer_yaml = custom_config_explicit

    yaml_lora = dict(base_yaml.get("lora_parameters") or {})
    lora_params: Dict[str, Any] = {
        "keys": yaml_lora.get(
            "keys",
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
        ),
        "rank": int(
            _resolve_param(
                args.rank,
                "LORA_RANK",
                env_optional_int,
                yaml_lora.get("rank"),
                profile_defaults.rank,
                prefer_fallback_over_yaml=prefer_profile,
                prefer_yaml_over_env=prefer_yaml,
            )
        ),
        "scale": float(
            _resolve_param(
                args.scale,
                "LORA_SCALE",
                env_optional_float,
                yaml_lora.get("scale"),
                20.0,
                prefer_yaml_over_env=prefer_yaml,
            )
        ),
        "dropout": float(
            _resolve_param(
                args.dropout,
                "LORA_DROPOUT",
                env_optional_float,
                yaml_lora.get("dropout"),
                0.05,
                prefer_yaml_over_env=prefer_yaml,
            )
        ),
    }

    model_str = _resolve_param(
        args.model,
        "MLX_BASE_MODEL_DIR",
        _env_str,
        base_yaml.get("model"),
        "models/base/qwen2.5-coder-1.5b-instruct-4bit",
        prefer_yaml_over_env=prefer_yaml,
    )
    data_str = _resolve_param(
        args.data,
        "DATA_PROCESSED_DIR",
        _env_str,
        base_yaml.get("data"),
        "data/processed",
        prefer_yaml_over_env=prefer_yaml,
    )

    if args.smoke_test:
        smoke_default_adapter = _env_str("SMOKE_TEST_ADAPTER_DIR") or DEFAULT_SMOKE_ADAPTER_DIR
        adapter_str = args.adapter_path if args.adapter_path is not None else smoke_default_adapter
    else:
        adapter_str = _resolve_param(
            args.adapter_path,
            "LORA_ADAPTER_OUTPUT_DIR",
            _env_str,
            base_yaml.get("adapter_path"),
            DEFAULT_ADAPTER_DIR,
            prefer_yaml_over_env=prefer_yaml,
        )

    batch_size = int(
        _resolve_param(
            args.batch_size,
            "LORA_BATCH_SIZE",
            env_optional_int,
            base_yaml.get("batch_size"),
            profile_defaults.batch_size,
            prefer_fallback_over_yaml=prefer_profile,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    grad_accum = int(
        _resolve_param(
            args.grad_accum_steps,
            "LORA_GRAD_ACCUM_STEPS",
            env_optional_int,
            base_yaml.get("grad_accumulation_steps"),
            profile_defaults.grad_accumulation_steps,
            prefer_fallback_over_yaml=prefer_profile,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    grad_checkpoint = bool(
        _resolve_param(
            args.grad_checkpoint,
            "LORA_GRAD_CHECKPOINT",
            env_optional_bool,
            base_yaml.get("grad_checkpoint"),
            profile_defaults.grad_checkpoint,
            prefer_fallback_over_yaml=prefer_profile,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    max_seq_length = int(
        _resolve_param(
            args.max_seq_length,
            "LORA_MAX_SEQ_LENGTH",
            env_optional_int,
            base_yaml.get("max_seq_length"),
            profile_defaults.max_seq_length,
            prefer_fallback_over_yaml=prefer_profile,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    num_layers = int(
        _resolve_param(
            args.num_layers,
            "LORA_NUM_LAYERS",
            env_optional_int,
            base_yaml.get("num_layers"),
            profile_defaults.num_layers,
            prefer_fallback_over_yaml=prefer_profile,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    iters = int(
        _resolve_param(
            args.iters,
            "LORA_ITERS",
            env_optional_int,
            base_yaml.get("iters"),
            504,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    learning_rate = float(
        _resolve_param(
            args.learning_rate,
            "LORA_LEARNING_RATE",
            env_optional_float,
            base_yaml.get("learning_rate"),
            1e-4,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    val_batches = int(
        _resolve_param(
            args.val_batches,
            None,
            None,
            base_yaml.get("val_batches"),
            -1,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    steps_per_report = int(
        _resolve_param(
            args.steps_per_report,
            None,
            None,
            base_yaml.get("steps_per_report"),
            10,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    steps_per_eval = int(
        _resolve_param(
            args.steps_per_eval,
            None,
            None,
            base_yaml.get("steps_per_eval"),
            150,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    save_every = int(
        _resolve_param(
            args.save_every,
            None,
            None,
            base_yaml.get("save_every"),
            100,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    seed = int(
        _resolve_param(
            args.seed,
            "LORA_SEED",
            env_optional_int,
            base_yaml.get("seed"),
            42,
            prefer_yaml_over_env=prefer_yaml,
        )
    )
    mask_prompt = bool(
        _resolve_param(
            args.mask_prompt,
            "LORA_MASK_PROMPT",
            env_optional_bool,
            base_yaml.get("mask_prompt"),
            True,
            prefer_yaml_over_env=prefer_yaml,
        )
    )

    if args.smoke_test:
        if args.iters is None:
            iters = 1
        # Smoke test must execute optimizer.update() (`it % grad_accum_steps == 0`), so default to 1
        if args.grad_accum_steps is None:
            grad_accum = 1
        if args.save_every is None:
            save_every = 1
        if args.steps_per_report is None:
            steps_per_report = 1
        if args.steps_per_eval is None:
            steps_per_eval = 1
        if args.val_batches is None:
            val_batches = 2
        if args.max_seq_length is None:
            max_seq_length = min(max_seq_length, 512)

    resolved: Dict[str, Any] = {
        "model": str(resolve_project_path(model_str)),
        "train": True,
        "fine_tune_type": str(base_yaml.get("fine_tune_type", "lora")),
        "data": str(resolve_project_path(data_str)),
        "seed": seed,
        "batch_size": batch_size,
        "grad_accumulation_steps": grad_accum,
        "grad_checkpoint": grad_checkpoint,
        "max_seq_length": max_seq_length,
        "iters": iters,
        "learning_rate": learning_rate,
        "val_batches": val_batches,
        "steps_per_report": steps_per_report,
        "steps_per_eval": steps_per_eval,
        "save_every": save_every,
        "mask_prompt": mask_prompt,
        "num_layers": num_layers,
        "adapter_path": str(resolve_project_path(adapter_str)),
        "lora_parameters": lora_params,
    }
    if args.resume_adapter_file:
        resolved["resume_adapter_file"] = str(resolve_project_path(args.resume_adapter_file))
    return profile_name, resolved


def _read_jsonl_events(path: Path) -> List[Dict[str, Any]]:
    """Read structured JSONL metric records if present."""
    if not path.is_file():
        return []
    events: List[Dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped:
            events.append(json.loads(stripped))
    return events


def build_training_summary(
    run_name: str,
    profile_name: str,
    smoke_test: bool,
    exit_code: int,
    duration_seconds: float,
    resolved: Dict[str, Any],
    resolved_config_path: Path,
    raw_log_path: Path,
    metrics_jsonl_path: Path,
    events: Sequence[Dict[str, Any]],
    fallback_peak_mem_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble honest training summary from real parsed callback/stdout events (null if absent)."""
    train_events = [e for e in events if e.get("event") == "train"]
    val_events = [e for e in events if e.get("event") == "val"]

    val_with_loss = [e for e in val_events if e.get("val_loss") is not None]
    best_val = min(val_with_loss, key=lambda item: float(item["val_loss"]), default=None)

    mem_samples = [float(e["peak_mem_gb"]) for e in events if e.get("peak_mem_gb") is not None]
    if fallback_peak_mem_gb is not None:
        mem_samples.append(float(fallback_peak_mem_gb))
    peak_mem_gb = round(max(mem_samples), 4) if mem_samples else None

    tok_rates = [float(e["tok_sec"]) for e in train_events if e.get("tok_sec") is not None]
    avg_tok_sec = round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else None

    sources = sorted({str(e.get("source")) for e in events if e.get("source")})
    return {
        "run_name": run_name,
        "profile": profile_name,
        "smoke_test": smoke_test,
        "status": "completed" if exit_code == 0 else "failed",
        "exit_code": exit_code,
        "duration_seconds": duration_seconds,
        "metrics_sources": sources,
        "base_model_path": resolved["model"],
        "adapter_path": resolved["adapter_path"],
        "resolved_config_path": str(resolved_config_path),
        "raw_log_path": str(raw_log_path),
        "metrics_jsonl_path": str(metrics_jsonl_path),
        "num_train_reports": len(train_events),
        "num_val_reports": len(val_events),
        "initial_train_loss": train_events[0].get("train_loss") if train_events else None,
        "final_train_loss": train_events[-1].get("train_loss") if train_events else None,
        "initial_val_loss": val_events[0].get("val_loss") if val_events else None,
        "final_val_loss": val_events[-1].get("val_loss") if val_events else None,
        "best_val_loss": best_val.get("val_loss") if best_val else None,
        "best_val_iter": best_val.get("iter") if best_val else None,
        "avg_tokens_per_sec": avg_tok_sec,
        "peak_mem_gb": peak_mem_gb,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse training CLI arguments (leaving optional overrides `None` for clean precedence)."""
    load_env_file()
    parser = argparse.ArgumentParser(
        description="Execute MLX-LM LoRA fine-tuning on Apple Silicon unified memory."
    )
    parser.add_argument("--config", default=None, help="Base YAML config file")
    parser.add_argument(
        "--profile",
        choices=("8gb", "16gb"),
        default=None,
        help="Hardware unified-memory tuning profile (default from MEMORY_PROFILE or 8gb)",
    )
    parser.add_argument("--model", default=None, help="Local converted MLX base model path (never overwritten)")
    parser.add_argument("--data", default=None, help="Directory containing train.jsonl and valid.jsonl")
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Output directory for trained LoRA weights & checkpoints",
    )
    parser.add_argument(
        "--logs-dir",
        default=os.environ.get("LOGS_TRAINING_DIR", "logs/training"),
        help="Directory for training logs and loss metrics",
    )
    parser.add_argument("--run-name", default=None, help="Optional run identifier for log subfolder")
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--val-batches", type=int, default=None)
    parser.add_argument("--steps-per-report", type=int, default=None)
    parser.add_argument("--steps-per-eval", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable activation gradient checkpointing",
    )
    parser.add_argument(
        "--mask-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compute loss strictly on assistant completion tokens",
    )
    parser.add_argument("--resume-adapter-file", default=None, help="Existing .safetensors checkpoint to resume")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run isolated 1-iter smoke test with grad_accum=1 saving to models/adapters/smoke_test_v2",
    )
    parser.add_argument("--force", action="store_true", help="Allow writing into non-empty adapter directory")
    parser.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="Bypass conflict check if Ollama/MLX-LM/Qdrant processes are active",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate & print resolved config without training")
    # Internal subprocess execution flags for isolated TrainingCallback metric capture
    parser.add_argument("--_exec-callback-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_callback-metrics", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_peak-mem-file", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run MLX-LM LoRA training with TrainingCallback + Rich/legacy stdout metric capture."""
    args = parse_args(argv)

    if args._exec_callback_run:
        if not args.config or not args._callback_metrics or not args._peak_mem_file:
            raise ValueError("Internal --_exec-callback-run requires --config, --_callback-metrics, and --_peak-mem-file")
        return _execute_callback_training_subprocess(
            config_path=Path(args.config),
            callback_metrics_path=args._callback_metrics,
            peak_mem_file=args._peak_mem_file,
        )

    profile_name, resolved = build_resolved_config(args)

    ensure_no_conflicting_processes(
        allow_concurrent=args.allow_concurrent,
        dry_run=args.dry_run,
        phase_label="MLX LoRA training",
    )
    validate_training_prerequisites(resolved, dry_run=args.dry_run, force=args.force)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = "smoke_test" if args.smoke_test else f"lora_{profile_name}"
    run_name = args.run_name or f"{prefix}_{timestamp}"
    logs_root = resolve_project_path(args.logs_dir)
    run_log_dir = logs_root / run_name
    resolved_config_path = run_log_dir / "resolved_config.yaml"
    callback_metrics_path = run_log_dir / "callback_metrics.jsonl"
    peak_mem_file = run_log_dir / "peak_memory.json"

    mode_label = "SMOKE-TEST" if args.smoke_test else f"Profile: {profile_name}"
    print("=" * 72)
    print(f"MLX-LM LoRA Fine-Tuning Plan ({mode_label})")
    print("=" * 72)
    print(f"Base Model (read-only) : {resolved['model']}")
    print(f"Processed Data         : {resolved['data']}")
    print(f"Adapter Output         : {resolved['adapter_path']}")
    print(f"Run Logs Directory     : {run_log_dir}")
    print(
        f"Memory Settings        : batch_size={resolved['batch_size']}, "
        f"grad_accum={resolved['grad_accumulation_steps']}, "
        f"max_seq_length={resolved['max_seq_length']}, "
        f"grad_checkpoint={resolved['grad_checkpoint']}"
    )
    print(
        f"LoRA Geometry          : num_layers={resolved['num_layers']}, "
        f"rank={resolved['lora_parameters']['rank']}, "
        f"scale={resolved['lora_parameters']['scale']}, "
        f"iters={resolved['iters']}, val_batches={resolved['val_batches']}, lr={resolved['learning_rate']}"
    )

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_exec-callback-run",
        "--config",
        str(resolved_config_path),
        "--_callback-metrics",
        str(callback_metrics_path),
        "--_peak-mem-file",
        str(peak_mem_file),
    ]
    print(f"MLX Runner             : mlx_lm.lora.train_model (via callback wrapper)")
    print(f"Subprocess Command     : {shlex.join(cmd)}")

    if args.dry_run:
        print("\nResolved YAML preview:\n" + _dump_yaml(resolved))
        print("[DRY-RUN] Training was NOT started.")
        return 0

    run_log_dir.mkdir(parents=True, exist_ok=True)
    Path(resolved["adapter_path"]).mkdir(parents=True, exist_ok=True)
    resolved_config_path.write_text(_dump_yaml(resolved), encoding="utf-8")

    raw_log_path = run_log_dir / "train.log"
    metrics_jsonl_path = run_log_dir / "metrics.jsonl"
    summary_path = run_log_dir / "summary.json"

    stdout_events: List[Dict[str, Any]] = []
    start_time = time.monotonic()

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    with raw_log_path.open("w", encoding="utf-8") as log_f:
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            parsed = parse_mlx_log_line(line)
            if parsed is not None:
                stdout_events.append(parsed)

    exit_code = process.wait()
    duration_seconds = round(time.monotonic() - start_time, 2)

    callback_events = _read_jsonl_events(callback_metrics_path)
    # Prefer rich TrainingCallback events when captured; otherwise fall back to stdout-parsed events
    final_events = callback_events if callback_events else stdout_events

    with metrics_jsonl_path.open("w", encoding="utf-8") as met_f:
        for item in final_events:
            met_f.write(json.dumps(item) + "\n")

    fallback_peak_gb: Optional[float] = None
    if peak_mem_file.is_file():
        try:
            fallback_peak_gb = json.loads(peak_mem_file.read_text(encoding="utf-8")).get("peak_mem_gb")
        except json.JSONDecodeError:
            fallback_peak_gb = None

    summary = build_training_summary(
        run_name=run_name,
        profile_name=profile_name,
        smoke_test=args.smoke_test,
        exit_code=exit_code,
        duration_seconds=duration_seconds,
        resolved=resolved,
        resolved_config_path=resolved_config_path,
        raw_log_path=raw_log_path,
        metrics_jsonl_path=metrics_jsonl_path,
        events=final_events,
        fallback_peak_mem_gb=fallback_peak_gb,
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n[SUMMARY] exit_code={exit_code}, duration={duration_seconds}s -> {summary_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
