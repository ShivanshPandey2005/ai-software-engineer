"""Phase 8: Side-by-side evaluation of Base MLX vs. Fine-Tuned LoRA MLX models.

Evaluates the untouched base model and the LoRA-adapted model on identical
held-out prompts using deterministic decoding (`temp=0.0`), sequential model
loading (to stay safe inside 8 GB / 16 GB unified RAM), AST syntax checks,
keyword recall, latency/tokens-per-sec, peak Metal memory, and optional
held-out `test.jsonl` loss/perplexity via `python -m mlx_lm lora --test`.
"""

from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    ensure_no_conflicting_processes,
    ensure_non_destructive_file,
    env_float,
    env_int,
    env_optional_int,
    get_memory_profile,
    load_env_file,
    resolve_project_path,
)

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
TEST_LOSS_RE = re.compile(r"Test loss\s+([0-9.eE+-]+),\s*Test ppl\s+([0-9.eE+-]+)", re.IGNORECASE)


@dataclass
class EvalPrompt:
    """Single standardized evaluation item."""

    eval_id: str
    task_type: str
    language: str
    messages: List[Dict[str, str]]
    check_python_syntax: bool = False
    expected_keywords: List[str] | None = None
    reference_answer: str = ""


def load_eval_prompts(prompts_path: Path, max_prompts: int) -> List[EvalPrompt]:
    """Load evaluation prompts from `eval_suite.jsonl` or `test.jsonl`."""
    if not prompts_path.is_file():
        raise FileNotFoundError(
            f"Evaluation prompt file not found: '{prompts_path}'. "
            "Run `python scripts/prepare_dataset.py` first."
        )

    items: List[EvalPrompt] = []
    with prompts_path.open("r", encoding="utf-8") as handle:
        for idx, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            messages = list(row["messages"])
            # If reading directly from test.jsonl, drop final assistant reference before inference
            reference_answer = str(row.get("reference_answer") or "")
            if messages and messages[-1].get("role") == "assistant":
                if not reference_answer:
                    reference_answer = str(messages[-1].get("content") or "")
                messages = messages[:-1]

            if not messages:
                continue

            items.append(
                EvalPrompt(
                    eval_id=str(row.get("id") or f"prompt_{idx:04d}"),
                    task_type=str(row.get("task_type") or "general"),
                    language=str(row.get("language") or "general"),
                    messages=messages,
                    check_python_syntax=bool(row.get("check_python_syntax", False)),
                    expected_keywords=list(row.get("expected_keywords") or []),
                    reference_answer=reference_answer,
                )
            )
            if max_prompts > 0 and len(items) >= max_prompts:
                break

    if not items:
        raise ValueError(f"No evaluation prompts found in '{prompts_path}'")
    return items


def extract_python_blocks(text: str) -> List[str]:
    """Extract fenced Python code blocks (or raw Python fallback if none fenced)."""
    blocks = [match.group(1).strip() for match in CODE_BLOCK_RE.finditer(text) if match.group(1).strip()]
    return blocks


def check_python_syntax(response_text: str) -> Optional[bool]:
    """Return True if extracted Python blocks parse cleanly, False on SyntaxError, None if no code block."""
    blocks = extract_python_blocks(response_text)
    if not blocks:
        return None
    for block in blocks:
        try:
            ast.parse(block)
        except SyntaxError:
            return False
    return True


def compute_keyword_recall(response_text: str, expected_keywords: Sequence[str]) -> Optional[float]:
    """Return fraction of expected domain keywords matched case-insensitively."""
    if not expected_keywords:
        return None
    lowered = response_text.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return round(hits / len(expected_keywords), 4)


def _release_mlx_memory() -> None:
    """Release Python & Metal unified memory caches between sequential model passes."""
    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except ImportError:
        pass


def _peak_memory_gb() -> Optional[float]:
    """Read current MLX peak memory in GB if supported."""
    try:
        import mlx.core as mx

        if hasattr(mx, "get_peak_memory"):
            return round(mx.get_peak_memory() / (1024 ** 3), 4)
        if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
            return round(mx.metal.get_peak_memory() / (1024 ** 3), 4)
    except ImportError:
        return None
    return None


def _reset_peak_memory() -> None:
    """Reset MLX peak memory counter before loading a model."""
    try:
        import mlx.core as mx

        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
            mx.metal.reset_peak_memory()
    except ImportError:
        pass


def _format_chat_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """Format messages using the model's ChatML template."""
    if hasattr(tokenizer, "apply_chat_template"):
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def run_mlx_generation_pass(
    label: str,
    base_model_dir: Path,
    adapter_path: Optional[Path],
    prompts: Sequence[EvalPrompt],
    max_tokens: int,
    temp: float,
    top_p: float,
) -> Dict[str, Any]:
    """Load one MLX model (base or base+adapter), run identical prompts, and unload."""
    from mlx_lm import generate, load

    sampler = None
    try:
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temp, top_p=top_p)
    except ImportError:
        sampler = None

    _reset_peak_memory()
    load_start = time.monotonic()
    load_kwargs: Dict[str, Any] = {}
    if adapter_path is not None:
        load_kwargs["adapter_path"] = str(adapter_path)

    model, tokenizer = load(str(base_model_dir), **load_kwargs)
    load_seconds = round(time.monotonic() - load_start, 3)

    results: List[Dict[str, Any]] = []
    try:
        for item in prompts:
            formatted_prompt = _format_chat_prompt(tokenizer, item.messages)
            gen_start = time.monotonic()
            gen_kwargs: Dict[str, Any] = {
                "prompt": formatted_prompt,
                "max_tokens": max_tokens,
                "verbose": False,
            }
            if sampler is not None:
                gen_kwargs["sampler"] = sampler
            else:
                gen_kwargs["temp"] = temp

            response_text = str(generate(model, tokenizer, **gen_kwargs))
            elapsed_s = max(time.monotonic() - gen_start, 1e-6)

            output_tokens = (
                len(tokenizer.encode(response_text))
                if hasattr(tokenizer, "encode")
                else max(1, len(response_text.split()))
            )
            syntax_ok = check_python_syntax(response_text) if item.check_python_syntax else None
            keyword_recall = compute_keyword_recall(response_text, item.expected_keywords or [])

            results.append(
                {
                    "eval_id": item.eval_id,
                    "task_type": item.task_type,
                    "response": response_text,
                    "latency_ms": round(elapsed_s * 1000.0, 2),
                    "output_tokens": output_tokens,
                    "tokens_per_sec": round(output_tokens / elapsed_s, 2),
                    "python_syntax_valid": syntax_ok,
                    "keyword_recall": keyword_recall,
                }
            )
    finally:
        peak_gb = _peak_memory_gb()
        del model, tokenizer
        _release_mlx_memory()

    return {
        "label": label,
        "load_seconds": load_seconds,
        "peak_memory_gb": peak_gb,
        "results": results,
    }


def build_test_loss_command(
    base_model_dir: Path,
    adapter_path: Optional[Path],
    data_dir: Path,
    batch_size: int = 1,
    max_seq_length: int = 512,
    test_batches: int = -1,
) -> List[str]:
    """Build the verified `python -m mlx_lm lora --test` command."""
    return [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        str(base_model_dir),
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_path) if adapter_path is not None else "",
        "--batch-size",
        str(batch_size),
        "--max-seq-length",
        str(max_seq_length),
        "--test-batches",
        str(test_batches),
        "--test",
    ]


def run_test_set_loss(
    base_model_dir: Path,
    adapter_path: Optional[Path],
    data_dir: Path,
    batch_size: int = 1,
    max_seq_length: int = 512,
    test_batches: int = -1,
) -> Dict[str, Optional[float]]:
    """Run `python -m mlx_lm lora --test` to compute exact held-out test loss & perplexity."""
    cmd = build_test_loss_command(
        base_model_dir=base_model_dir,
        adapter_path=adapter_path,
        data_dir=data_dir,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        test_batches=test_batches,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0:
        raise RuntimeError(f"mlx_lm lora --test failed (rc={proc.returncode}):\n{combined}")

    match = TEST_LOSS_RE.search(combined)
    if not match:
        return {"test_loss": None, "test_ppl": None}
    return {"test_loss": float(match.group(1)), "test_ppl": float(match.group(2))}


def summarize_pass(pass_data: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate latency, throughput, syntax validity, and keyword recall."""
    rows = pass_data["results"]
    latencies = [r["latency_ms"] for r in rows]
    tps = [r["tokens_per_sec"] for r in rows]
    syntax_checks = [r["python_syntax_valid"] for r in rows if r["python_syntax_valid"] is not None]
    kw_scores = [r["keyword_recall"] for r in rows if r["keyword_recall"] is not None]

    return {
        "label": pass_data["label"],
        "load_seconds": pass_data["load_seconds"],
        "peak_memory_gb": pass_data["peak_memory_gb"],
        "prompt_count": len(rows),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "avg_tokens_per_sec": round(sum(tps) / len(tps), 2) if tps else None,
        "python_syntax_pass_rate": (
            round(sum(1 for ok in syntax_checks if ok) / len(syntax_checks), 4)
            if syntax_checks
            else None
        ),
        "python_syntax_checked": len(syntax_checks),
        "avg_keyword_recall": round(sum(kw_scores) / len(kw_scores), 4) if kw_scores else None,
        "keyword_checked": len(kw_scores),
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Format side-by-side comparison metrics and sample outputs as Markdown."""
    base_s = report["summary"]["base"]
    ft_s = report["summary"]["finetuned"]
    lines = [
        "# Base vs. Fine-Tuned Model Evaluation Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}`",
        f"- **Base Model:** `{report['base_model_dir']}`",
        f"- **LoRA Adapter:** `{report['adapter_path']}`",
        f"- **Prompts File:** `{report['prompts_file']}` (`{base_s['prompt_count']}` prompts)",
        f"- **Decoding:** `temp={report['decoding']['temp']}`, `top_p={report['decoding']['top_p']}`, `max_tokens={report['decoding']['max_tokens']}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Base Model | Fine-Tuned (LoRA) |",
        "| :--- | ---: | ---: |",
        f"| Model Load Time (s) | {base_s['load_seconds']} | {ft_s['load_seconds']} |",
        f"| Peak Metal Memory (GB) | {base_s['peak_memory_gb']} | {ft_s['peak_memory_gb']} |",
        f"| Avg Latency (ms) | {base_s['avg_latency_ms']} | {ft_s['avg_latency_ms']} |",
        f"| Avg Throughput (tok/s) | {base_s['avg_tokens_per_sec']} | {ft_s['avg_tokens_per_sec']} |",
        f"| Python AST Syntax Pass Rate | {base_s['python_syntax_pass_rate']} | {ft_s['python_syntax_pass_rate']} |",
        f"| Expected Keyword Recall | {base_s['avg_keyword_recall']} | {ft_s['avg_keyword_recall']} |",
    ]

    if report.get("test_loss"):
        base_tl = report["test_loss"]["base"]
        ft_tl = report["test_loss"]["finetuned"]
        lines.extend(
            [
                f"| Held-Out Test Loss | {base_tl['test_loss']} | {ft_tl['test_loss']} |",
                f"| Held-Out Test Perplexity | {base_tl['test_ppl']} | {ft_tl['test_ppl']} |",
            ]
        )

    lines.extend(["", "## Side-by-Side Prompt Comparisons", ""])
    for item in report["comparisons"]:
        user_msg = next((m["content"] for m in reversed(item["messages"]) if m["role"] == "user"), "")
        lines.extend(
            [
                f"### `{item['eval_id']}` ({item['task_type']})",
                "",
                f"**Prompt:** {user_msg}",
                "",
                f"**Base Output** (`{item['base']['latency_ms']} ms`, `{item['base']['tokens_per_sec']} tok/s`, syntax=`{item['base']['python_syntax_valid']}`, kw=`{item['base']['keyword_recall']}`):",
                "",
                item["base"]["response"],
                "",
                f"**Fine-Tuned Output** (`{item['finetuned']['latency_ms']} ms`, `{item['finetuned']['tokens_per_sec']} tok/s`, syntax=`{item['finetuned']['python_syntax_valid']}`, kw=`{item['finetuned']['keyword_recall']}`):",
                "",
                item["finetuned"]["response"],
                "",
                "---",
                "",
            ]
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse evaluation CLI options."""
    load_env_file()
    default_eval_file = resolve_project_path(os.environ.get("DATA_EVAL_DIR", "data/eval")) / "eval_suite.jsonl"

    parser = argparse.ArgumentParser(
        description="Compare base MLX model vs. fine-tuned LoRA adapter on identical prompts."
    )
    parser.add_argument(
        "--base-model",
        default=os.environ.get("MLX_BASE_MODEL_DIR", "models/base/qwen2.5-coder-1.5b-instruct-4bit"),
        help="Path to preserved MLX base model",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Path to trained LoRA adapter directory",
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=default_eval_file,
        help="JSONL prompt suite (defaults to data/eval/eval_suite.jsonl)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=resolve_project_path(os.environ.get("DATA_PROCESSED_DIR", "data/processed")),
        help="Processed dataset directory containing test.jsonl for --run-test-loss",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=resolve_project_path(os.environ.get("LOGS_EVAL_DIR", "logs/eval")),
        help="Directory to write JSON and Markdown evaluation reports",
    )
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Sequence length bound for --run-test-loss (defaults to profile/env, 512 on 8gb)",
    )
    parser.add_argument("--temp", type=float, default=env_float("EVAL_TEMP", 0.0))
    parser.add_argument("--top-p", type=float, default=env_float("EVAL_TOP_P", 1.0))
    parser.add_argument("--run-test-loss", action="store_true", help="Also compute held-out test loss/perplexity")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Evaluate smoke-test adapter (models/adapters/smoke_test_v2) on 1 prompt (128 tokens)",
    )
    parser.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="Allow running even if Ollama/MLX-LM/Qdrant processes are active",
    )
    parser.add_argument("--force", action="store_true", help="Allow overwriting report files if name collides")
    parser.add_argument("--dry-run", action="store_true", help="Validate prompts & config without running inference")
    return parser.parse_args(argv)


def resolve_eval_settings(args: argparse.Namespace) -> Dict[str, Any]:
    """Resolve adapter path, decoding bounds, and memory-safe test sequence length."""
    load_env_file()
    _, profile_defaults = get_memory_profile()

    if args.smoke_test:
        default_adapter = os.environ.get("SMOKE_TEST_ADAPTER_DIR", "models/adapters/smoke_test_v2")
        max_prompts = args.max_prompts if args.max_prompts is not None else 1
        max_tokens = args.max_tokens if args.max_tokens is not None else 128
    else:
        default_adapter = os.environ.get("LORA_ADAPTER_OUTPUT_DIR", "models/adapters/qwen2.5-coder-1.5b-lora-v1")
        max_prompts = args.max_prompts if args.max_prompts is not None else env_int("EVAL_MAX_PROMPTS", 20)
        max_tokens = args.max_tokens if args.max_tokens is not None else env_int("EVAL_MAX_TOKENS", 512)

    adapter_raw = args.adapter_path if args.adapter_path is not None else default_adapter
    env_seq = env_optional_int("LORA_MAX_SEQ_LENGTH")
    max_seq_length = (
        args.max_seq_length
        if args.max_seq_length is not None
        else (env_seq if env_seq is not None else profile_defaults.max_seq_length)
    )
    return {
        "adapter_dir": resolve_project_path(adapter_raw),
        "max_prompts": max_prompts,
        "max_tokens": max_tokens,
        "max_seq_length": max_seq_length,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run paired evaluation on identical test prompts and emit side-by-side reports."""
    args = parse_args(argv)
    resolved_eval = resolve_eval_settings(args)
    base_model_dir = resolve_project_path(args.base_model)
    adapter_dir = resolved_eval["adapter_dir"]
    prompts_file = resolve_project_path(args.prompts_file)
    data_dir = resolve_project_path(args.data_dir)
    output_dir = resolve_project_path(args.output_dir)
    max_prompts = resolved_eval["max_prompts"]
    max_tokens = resolved_eval["max_tokens"]
    max_seq_length = resolved_eval["max_seq_length"]

    ensure_no_conflicting_processes(
        allow_concurrent=args.allow_concurrent,
        dry_run=args.dry_run,
        phase_label="MLX model evaluation",
    )
    prompts = load_eval_prompts(prompts_file, max_prompts=max_prompts)

    print("=" * 72)
    print("Base vs. Fine-Tuned Evaluation Plan")
    print("=" * 72)
    print(f"Base Model    : {base_model_dir}")
    print(f"LoRA Adapter  : {adapter_dir}")
    print(f"Prompts File  : {prompts_file} ({len(prompts)} prompts)")
    print(
        f"Decoding      : temp={args.temp}, top_p={args.top_p}, "
        f"max_tokens={max_tokens}, test_max_seq={max_seq_length}"
    )
    print(f"Test Loss Run : {args.run_test_loss}")

    if args.dry_run:
        print("[DRY-RUN] Prompt suite loaded cleanly; inference skipped.")
        return 0

    for pkg in ("mlx", "mlx_lm"):
        if importlib.util.find_spec(pkg) is None:
            raise RuntimeError(
                f"Required Apple Silicon package '{pkg}' is not installed in {sys.executable}."
            )
    if not base_model_dir.exists():
        raise FileNotFoundError(f"Base model directory not found: '{base_model_dir}'")
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory not found: '{adapter_dir}'. Run `python scripts/train_lora.py` first."
        )

    base_pass = run_mlx_generation_pass(
        label="base",
        base_model_dir=base_model_dir,
        adapter_path=None,
        prompts=prompts,
        max_tokens=max_tokens,
        temp=args.temp,
        top_p=args.top_p,
    )
    ft_pass = run_mlx_generation_pass(
        label="finetuned",
        base_model_dir=base_model_dir,
        adapter_path=adapter_dir,
        prompts=prompts,
        max_tokens=max_tokens,
        temp=args.temp,
        top_p=args.top_p,
    )

    test_loss_section = None
    if args.run_test_loss:
        base_tl = run_test_set_loss(
            base_model_dir=base_model_dir,
            adapter_path=None,
            data_dir=data_dir,
            max_seq_length=max_seq_length,
        )
        ft_tl = run_test_set_loss(
            base_model_dir=base_model_dir,
            adapter_path=adapter_dir,
            data_dir=data_dir,
            max_seq_length=max_seq_length,
        )
        test_loss_section = {"base": base_tl, "finetuned": ft_tl}

    comparisons = []
    for prompt_obj, base_row, ft_row in zip(prompts, base_pass["results"], ft_pass["results"]):
        comparisons.append(
            {
                "eval_id": prompt_obj.eval_id,
                "task_type": prompt_obj.task_type,
                "language": prompt_obj.language,
                "messages": prompt_obj.messages,
                "reference_answer": prompt_obj.reference_answer,
                "base": base_row,
                "finetuned": ft_row,
            }
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = "smoke_eval" if args.smoke_test else "eval"
    json_report_path = output_dir / f"{prefix}_{timestamp}.json"
    md_report_path = output_dir / f"{prefix}_{timestamp}.md"
    ensure_non_destructive_file(json_report_path, force=args.force, description="evaluation JSON report")
    ensure_non_destructive_file(md_report_path, force=args.force, description="evaluation Markdown report")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_model_dir": str(base_model_dir),
        "adapter_path": str(adapter_dir),
        "prompts_file": str(prompts_file),
        "decoding": {"temp": args.temp, "top_p": args.top_p, "max_tokens": max_tokens},
        "summary": {
            "base": summarize_pass(base_pass),
            "finetuned": summarize_pass(ft_pass),
        },
        "test_loss": test_loss_section,
        "comparisons": comparisons,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_report_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"\n[OK] Saved evaluation JSON     : {json_report_path}")
    print(f"[OK] Saved evaluation Markdown : {md_report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
