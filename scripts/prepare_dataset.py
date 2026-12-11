"""Phases 3-5: Prepare, validate, deduplicate, and split conversational datasets.

Converts raw programming examples into Apple MLX-LM conversational JSONL
(`messages` format) across `train.jsonl`, `valid.jsonl`, and `test.jsonl`,
enforces anti-leakage deduplication & split isolation, preserves existing
held-out test sets when `--preserve-test-file` is passed, validates code syntax,
and emits `dataset_manifest.json` + `eval_suite.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.config import (
    ensure_non_destructive_file,
    env_float,
    env_int,
    load_env_file,
    resolve_project_path,
)
from scripts.validate_dataset import validate_assistant_code

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert AI software engineer. Provide clean, production-grade code "
    "and concise technical explanations."
)
VALID_ROLES = {"system", "user", "assistant"}


@dataclass
class PreparedExample:
    """Validated conversational example plus metadata for stratification and audit."""

    messages: List[Dict[str, str]]
    task_type: str
    language: str
    difficulty: str
    source: str
    source_file: str
    source_line: int
    verification_status: str = "unverified_manual_review"
    verification_notes: str = ""
    check_python_syntax: bool = False
    expected_keywords: List[str] = field(default_factory=list)
    eval_id: str = ""
    user_hash: str = ""
    pair_hash: str = ""
    assistant_hash: str = ""
    shingles: frozenset[str] = field(default_factory=frozenset)


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing for leakage fingerprinting."""
    return re.sub(r"\s+", " ", text.strip().lower())


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of normalized text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_shingles(text: str, k: int = 5) -> frozenset[str]:
    """Create character k-gram shingles over normalized text for near-dup checks."""
    norm = normalize_text(text)
    if not norm:
        return frozenset()
    if len(norm) <= k:
        return frozenset({norm})
    return frozenset(norm[i : i + k] for i in range(len(norm) - k + 1))


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Compute exact Jaccard similarity between two shingle sets."""
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if intersection == 0:
        return 0.0
    return intersection / (len(left) + len(right) - intersection)


def _coerce_to_messages(raw: Dict[str, Any]) -> List[Dict[str, str]]:
    """Normalize `messages`, `instruction`/`output`, or `prompt`/`completion` schemas."""
    if "messages" in raw:
        raw_msgs = raw["messages"]
        if not isinstance(raw_msgs, list):
            raise ValueError("'messages' must be a list")
        cleaned: List[Dict[str, str]] = []
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                raise ValueError("each message must be an object")
            role = str(msg.get("role", "")).strip().lower()
            content = msg.get("content")
            if not isinstance(content, str):
                raise ValueError("message 'content' must be a string")
            cleaned.append({"role": role, "content": content.strip()})
        return cleaned

    system_msg = str(raw.get("system") or DEFAULT_SYSTEM_PROMPT).strip()
    if "instruction" in raw and "output" in raw:
        instruction = str(raw["instruction"]).strip()
        extra_input = str(raw.get("input") or "").strip()
        user_content = f"{instruction}\n\n{extra_input}".strip() if extra_input else instruction
        assistant_content = str(raw["output"]).strip()
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]

    if "prompt" in raw and "completion" in raw:
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": str(raw["prompt"]).strip()},
            {"role": "assistant", "content": str(raw["completion"]).strip()},
        ]

    raise ValueError("record must contain 'messages', ('instruction','output'), or ('prompt','completion')")


def validate_and_build_example(
    raw: Dict[str, Any],
    source_file: str,
    source_line: int,
    min_assistant_chars: int,
    max_conversation_chars: int,
    run_syntax_validation: bool = True,
    reject_syntax_failures: bool = True,
) -> PreparedExample:
    """Validate structure, role sequence, length constraints, and code syntax."""
    messages = _coerce_to_messages(raw)
    if len(messages) < 2:
        raise ValueError("conversation must include at least user and assistant turns")

    for msg in messages:
        if msg["role"] not in VALID_ROLES:
            raise ValueError(f"invalid role '{msg['role']}'")
        if not msg["content"]:
            raise ValueError(f"empty content in '{msg['role']}' message")

    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, *messages]

    if messages[-1]["role"] != "assistant":
        raise ValueError("final message must have role 'assistant'")

    user_parts = [m["content"] for m in messages if m["role"] == "user"]
    assistant_parts = [m["content"] for m in messages if m["role"] == "assistant"]
    if not user_parts:
        raise ValueError("conversation must contain at least one 'user' turn")

    final_assistant = assistant_parts[-1]
    if len(final_assistant) < min_assistant_chars:
        raise ValueError(f"assistant response shorter than {min_assistant_chars} chars")

    total_chars = sum(len(m["content"]) for m in messages)
    if total_chars > max_conversation_chars:
        raise ValueError(f"conversation length {total_chars} exceeds max {max_conversation_chars} chars")

    task_type = str(raw.get("task_type") or raw.get("task_category") or "general").strip().lower()
    language = str(raw.get("language") or "general").strip().lower()
    difficulty = str(raw.get("difficulty") or "intermediate").strip().lower()
    source = str(raw.get("source") or f"raw:{source_file}").strip()

    verification_status = str(raw.get("verification_status") or "unverified_manual_review")
    verification_notes = str(raw.get("verification_notes") or "")
    if run_syntax_validation:
        val_info = validate_assistant_code(final_assistant, language)
        verification_status = val_info["verification_status"]
        verification_notes = val_info["verification_notes"]
        if reject_syntax_failures and verification_status == "failed":
            raise ValueError(f"syntax validation failed: {verification_notes}")

    joined_user = "\n".join(user_parts)
    joined_assistant = "\n".join(assistant_parts)
    user_norm = normalize_text(joined_user)
    assistant_norm = normalize_text(joined_assistant)

    raw_keywords = raw.get("expected_keywords") or []
    keywords = [str(k).strip() for k in raw_keywords if str(k).strip()] if isinstance(raw_keywords, list) else []

    check_py = bool(raw.get("check_python_syntax", language == "python" and "```python" in final_assistant.lower()))

    return PreparedExample(
        messages=messages,
        task_type=task_type,
        language=language,
        difficulty=difficulty,
        source=source,
        source_file=source_file,
        source_line=source_line,
        verification_status=verification_status,
        verification_notes=verification_notes,
        check_python_syntax=check_py,
        expected_keywords=keywords,
        user_hash=sha256_text(user_norm),
        assistant_hash=sha256_text(assistant_norm),
        pair_hash=sha256_text(f"{user_norm}\n---\n{assistant_norm}"),
        shingles=build_shingles(joined_user),
    )


def deduplicate_examples(
    examples: Sequence[PreparedExample],
    near_dup_threshold: float,
    excluded_examples: Sequence[PreparedExample] = (),
) -> tuple[List[PreparedExample], Dict[str, int]]:
    """Remove exact/near duplicates within `examples` AND against `excluded_examples`."""
    seen_pairs: set[str] = {ex.pair_hash for ex in excluded_examples}
    seen_users: set[str] = {ex.user_hash for ex in excluded_examples}
    seen_assistants: set[str] = {ex.assistant_hash for ex in excluded_examples}
    kept: List[PreparedExample] = []
    stats = {
        "exact_pair_dups": 0,
        "exact_user_dups": 0,
        "near_dups": 0,
        "excluded_by_preserved_test": 0,
    }

    for ex in examples:
        if ex.pair_hash in seen_pairs or ex.user_hash in seen_users or ex.assistant_hash in seen_assistants:
            if any(
                ex.pair_hash == t.pair_hash or ex.user_hash == t.user_hash or ex.assistant_hash == t.assistant_hash
                for t in excluded_examples
            ):
                stats["excluded_by_preserved_test"] += 1
            elif ex.pair_hash in seen_pairs:
                stats["exact_pair_dups"] += 1
            else:
                stats["exact_user_dups"] += 1
            continue

        if any(jaccard_similarity(ex.shingles, t.shingles) >= near_dup_threshold for t in excluded_examples):
            stats["excluded_by_preserved_test"] += 1
            continue

        is_near_dup = any(
            jaccard_similarity(ex.shingles, existing.shingles) >= near_dup_threshold
            for existing in kept
        )
        if is_near_dup:
            stats["near_dups"] += 1
            continue

        seen_pairs.add(ex.pair_hash)
        seen_users.add(ex.user_hash)
        seen_assistants.add(ex.assistant_hash)
        kept.append(ex)

    return kept, stats


def stratified_split(
    examples: Sequence[PreparedExample],
    train_ratio: float,
    valid_ratio: float,
    test_ratio: float,
    seed: int,
    allow_empty_test: bool = False,
) -> tuple[List[PreparedExample], List[PreparedExample], List[PreparedExample]]:
    """Deterministically split examples by `task_type` while guaranteeing non-empty eval splits."""
    total_ratio = train_ratio + valid_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")
    if len(examples) < 3:
        raise ValueError(f"Need at least 3 valid unique examples to split, got {len(examples)}")

    rng = random.Random(seed)
    by_task: Dict[str, List[PreparedExample]] = defaultdict(list)
    for ex in examples:
        by_task[ex.task_type].append(ex)

    train: List[PreparedExample] = []
    valid: List[PreparedExample] = []
    test: List[PreparedExample] = []

    for task_name in sorted(by_task):
        bucket = list(by_task[task_name])
        rng.shuffle(bucket)
        n = len(bucket)
        if n == 1:
            train.extend(bucket)
            continue
        if n == 2:
            train.append(bucket[0])
            if test_ratio > 0:
                test.append(bucket[1])
            else:
                valid.append(bucket[1])
            continue

        n_valid = max(1, round(n * valid_ratio)) if valid_ratio > 0 else 0
        n_test = max(1, round(n * test_ratio)) if test_ratio > 0 else 0
        while n_valid + n_test >= n:
            if n_valid >= n_test and n_valid > 1:
                n_valid -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

        n_train = n - n_valid - n_test
        train.extend(bucket[:n_train])
        valid.extend(bucket[n_train : n_train + n_valid])
        test.extend(bucket[n_train + n_valid :])

    if not valid and len(train) > 2:
        rng.shuffle(train)
        valid.append(train.pop())
    if not allow_empty_test and not test and len(train) > 2:
        rng.shuffle(train)
        test.append(train.pop())

    rng.shuffle(train)
    rng.shuffle(valid)
    rng.shuffle(test)
    return train, valid, test


def audit_zero_leakage(
    train: Sequence[PreparedExample],
    valid: Sequence[PreparedExample],
    test: Sequence[PreparedExample],
    near_dup_threshold: float,
) -> Dict[str, Any]:
    """Verify strictly zero prompt, answer, or near-duplicate leakage across splits."""
    splits = {"train": train, "valid": valid, "test": test}
    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    report: Dict[str, Any] = {"passed": True, "checks": {}}

    for left_name, right_name in pairs:
        left_rows, right_rows = splits[left_name], splits[right_name]
        user_overlap = len({r.user_hash for r in left_rows} & {r.user_hash for r in right_rows})
        assistant_overlap = len({r.assistant_hash for r in left_rows} & {r.assistant_hash for r in right_rows})
        near_overlap = sum(
            1
            for lr in left_rows
            for rr in right_rows
            if jaccard_similarity(lr.shingles, rr.shingles) >= near_dup_threshold
        )
        key = f"{left_name}_vs_{right_name}"
        report["checks"][key] = {
            "user_prompt_overlap": user_overlap,
            "assistant_overlap": assistant_overlap,
            "near_duplicate_overlap": near_overlap,
        }
        if user_overlap or assistant_overlap or near_overlap:
            report["passed"] = False

    if not report["passed"]:
        raise RuntimeError(f"Data leakage detected across splits: {json.dumps(report)}")
    return report


def load_preserved_test_examples(
    test_path: Path,
    eval_suite_path: Optional[Path] = None,
) -> List[PreparedExample]:
    """Load an existing held-out `test.jsonl` (and optional `eval_suite.jsonl` metadata)."""
    if not test_path.is_file():
        raise FileNotFoundError(f"Preserved test set file not found: '{test_path}'")

    eval_meta_by_user: Dict[str, Dict[str, Any]] = {}
    if eval_suite_path is not None and eval_suite_path.is_file():
        for raw_line in eval_suite_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            user_text = "\n".join(m["content"] for m in item.get("messages", []) if m.get("role") == "user")
            eval_meta_by_user[sha256_text(normalize_text(user_text))] = item

    preserved: List[PreparedExample] = []
    for line_no, raw_line in enumerate(test_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        ex = validate_and_build_example(
            raw=parsed,
            source_file=test_path.name,
            source_line=line_no,
            min_assistant_chars=1,
            max_conversation_chars=100_000,
            run_syntax_validation=False,
            reject_syntax_failures=False,
        )
        meta = eval_meta_by_user.get(ex.user_hash)
        if meta:
            ex.eval_id = str(meta.get("id") or "")
            ex.task_type = str(meta.get("task_type") or ex.task_type)
            ex.language = str(meta.get("language") or ex.language)
            ex.difficulty = str(meta.get("difficulty") or ex.difficulty)
            ex.source = str(meta.get("source") or f"preserved:{test_path.name}")
            ex.check_python_syntax = bool(meta.get("check_python_syntax", ex.check_python_syntax))
            ex.expected_keywords = list(meta.get("expected_keywords") or ex.expected_keywords)
        else:
            ex.source = f"preserved:{test_path.name}"
        val_info = validate_assistant_code(ex.messages[-1]["content"], ex.language)
        ex.verification_status = val_info["verification_status"]
        ex.verification_notes = val_info["verification_notes"]
        preserved.append(ex)
    return preserved


def load_raw_examples(
    raw_dir: Path,
    min_assistant_chars: int,
    max_conversation_chars: int,
    run_syntax_validation: bool = True,
    reject_syntax_failures: bool = True,
) -> tuple[List[PreparedExample], List[str]]:
    """Read and validate every `*.jsonl` file inside `raw_dir`."""
    jsonl_files = sorted(raw_dir.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in raw dataset directory: {raw_dir}")

    valid_examples: List[PreparedExample] = []
    rejected_reasons: List[str] = []

    for jsonl_path in jsonl_files:
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                    if not isinstance(parsed, dict):
                        raise ValueError("JSON line must be an object")
                    example = validate_and_build_example(
                        raw=parsed,
                        source_file=jsonl_path.name,
                        source_line=line_no,
                        min_assistant_chars=min_assistant_chars,
                        max_conversation_chars=max_conversation_chars,
                        run_syntax_validation=run_syntax_validation,
                        reject_syntax_failures=reject_syntax_failures,
                    )
                    valid_examples.append(example)
                except (json.JSONDecodeError, ValueError) as exc:
                    rejected_reasons.append(f"{jsonl_path.name}:{line_no}: {exc}")

    return valid_examples, rejected_reasons


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> str:
    """Write compact single-line JSONL records and return file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _counter_dict(items: Sequence[PreparedExample], attr: str) -> Dict[str, int]:
    """Count examples by attribute."""
    return dict(sorted(Counter(getattr(ex, attr) for ex in items).items()))


def _verification_summary(items: Sequence[PreparedExample]) -> Dict[str, Any]:
    """Summarize syntax verification status overall and by language."""
    by_status = Counter(ex.verification_status for ex in items)
    by_lang: Dict[str, Counter[str]] = defaultdict(Counter)
    for ex in items:
        by_lang[ex.language][ex.verification_status] += 1
    return {
        "by_status": dict(sorted(by_status.items())),
        "by_language": {lang: dict(sorted(cnt.items())) for lang, cnt in sorted(by_lang.items())},
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse dataset preparation CLI options."""
    load_env_file()
    parser = argparse.ArgumentParser(
        description="Prepare, syntax-validate, deduplicate, and split coding datasets for MLX-LM LoRA."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=resolve_project_path(os.environ.get("DATA_RAW_DIR", "data/raw")),
        help="Directory containing raw *.jsonl dataset files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=resolve_project_path(os.environ.get("DATA_PROCESSED_DIR", "data/processed")),
        help="Directory to write train.jsonl, valid.jsonl, test.jsonl, and manifest",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=resolve_project_path(os.environ.get("DATA_EVAL_DIR", "data/eval")),
        help="Directory to write held-out eval_suite.jsonl",
    )
    parser.add_argument(
        "--preserve-test-file",
        type=Path,
        default=None,
        help="Existing test.jsonl to preserve intact and exclude from train/valid splits",
    )
    parser.add_argument(
        "--preserve-eval-file",
        type=Path,
        default=None,
        help="Optional existing eval_suite.jsonl providing metadata for --preserve-test-file",
    )
    parser.add_argument("--train-ratio", type=float, default=env_float("TRAIN_SPLIT_RATIO", 0.80))
    parser.add_argument("--valid-ratio", type=float, default=env_float("VALID_SPLIT_RATIO", 0.10))
    parser.add_argument("--test-ratio", type=float, default=env_float("TEST_SPLIT_RATIO", 0.10))
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=env_float("NEAR_DUP_JACCARD_THRESHOLD", 0.85),
    )
    parser.add_argument("--min-assistant-chars", type=int, default=env_int("MIN_ASSISTANT_CHARS", 24))
    parser.add_argument("--max-conversation-chars", type=int, default=env_int("MAX_CONVERSATION_CHARS", 12000))
    parser.add_argument("--seed", type=int, default=env_int("LORA_SEED", 42))
    parser.add_argument("--skip-syntax-check", action="store_true", help="Skip external compiler syntax checks")
    parser.add_argument("--force", action="store_true", help="Allow overwriting existing processed splits")
    parser.add_argument("--dry-run", action="store_true", help="Validate & audit without writing output files")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute dataset preparation, syntax validation, deduplication, and leakage audit."""
    args = parse_args(argv)
    input_dir = resolve_project_path(args.input_dir)
    output_dir = resolve_project_path(args.output_dir)
    eval_dir = resolve_project_path(args.eval_dir)

    preserved_test: List[PreparedExample] = []
    if args.preserve_test_file is not None:
        p_test_path = resolve_project_path(args.preserve_test_file)
        p_eval_path = resolve_project_path(args.preserve_eval_file) if args.preserve_eval_file else (eval_dir / "eval_suite.jsonl")
        preserved_test = load_preserved_test_examples(p_test_path, p_eval_path)

    raw_examples, rejected = load_raw_examples(
        raw_dir=input_dir,
        min_assistant_chars=args.min_assistant_chars,
        max_conversation_chars=args.max_conversation_chars,
        run_syntax_validation=not args.skip_syntax_check,
        reject_syntax_failures=True,
    )
    deduped, dup_stats = deduplicate_examples(
        raw_examples,
        near_dup_threshold=args.near_dup_threshold,
        excluded_examples=preserved_test,
    )
    train, valid, new_test = stratified_split(
        deduped,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        allow_empty_test=bool(preserved_test),
    )
    # Keep preserved test rows first so existing eval IDs (`eval_0001..`) remain unchanged
    test = [*preserved_test, *new_test]
    leakage_report = audit_zero_leakage(train, valid, test, near_dup_threshold=args.near_dup_threshold)

    train_path = output_dir / "train.jsonl"
    valid_path = output_dir / "valid.jsonl"
    test_path = output_dir / "test.jsonl"
    manifest_path = output_dir / "dataset_manifest.json"
    eval_suite_path = eval_dir / "eval_suite.jsonl"

    all_kept = [*train, *valid, *test]
    print("=" * 72)
    print("Dataset Preparation & Anti-Leakage Summary")
    print("=" * 72)
    print(f"Input directory       : {input_dir}")
    print(f"Preserved test rows   : {len(preserved_test)}")
    print(f"Valid raw records     : {len(raw_examples)} (rejected: {len(rejected)})")
    print(f"Duplicates removed    : {dup_stats}")
    print(f"Unique clean non-test : {len(deduped)}")
    print(f"Split counts          : train={len(train)}, valid={len(valid)}, test={len(test)} (new_test={len(new_test)})")
    print(f"Zero-leakage audit    : {'PASSED' if leakage_report['passed'] else 'FAILED'}")

    if rejected:
        print("\nFirst rejected lines:")
        for reason in rejected[:5]:
            print(f"  - {reason}")

    if args.dry_run:
        print("\n[DRY-RUN] Validation and leakage checks succeeded; no files written.")
        return 0

    for target, desc in (
        (train_path, "processed train split"),
        (valid_path, "processed valid split"),
        (test_path, "processed test split"),
        (manifest_path, "dataset manifest"),
        (eval_suite_path, "evaluation suite"),
    ):
        ensure_non_destructive_file(target, force=args.force, description=desc)

    checksums = {
        "train.jsonl": _write_jsonl(train_path, ({"messages": ex.messages} for ex in train)),
        "valid.jsonl": _write_jsonl(valid_path, ({"messages": ex.messages} for ex in valid)),
        "test.jsonl": _write_jsonl(test_path, ({"messages": ex.messages} for ex in test)),
        "eval_suite.jsonl": _write_jsonl(
            eval_suite_path,
            (
                {
                    "id": ex.eval_id or f"eval_{idx:04d}",
                    "task_type": ex.task_type,
                    "language": ex.language,
                    "difficulty": ex.difficulty,
                    "source": ex.source,
                    "verification_status": ex.verification_status,
                    "check_python_syntax": ex.check_python_syntax,
                    "expected_keywords": ex.expected_keywords,
                    "messages": ex.messages[:-1],
                    "reference_answer": ex.messages[-1]["content"],
                }
                for idx, ex in enumerate(test, start=1)
            ),
        ),
    }

    manifest = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "ratios": {
            "train": args.train_ratio,
            "valid": args.valid_ratio,
            "test": args.test_ratio,
        },
        "counts": {
            "raw_valid": len(raw_examples),
            "rejected": len(rejected),
            **dup_stats,
            "unique_new_pool": len(deduped),
            "preserved_test": len(preserved_test),
            "new_test": len(new_test),
            "train": len(train),
            "valid": len(valid),
            "test": len(test),
            "total_final": len(all_kept),
        },
        "distributions": {
            "overall_category": _counter_dict(all_kept, "task_type"),
            "overall_language": _counter_dict(all_kept, "language"),
            "overall_difficulty": _counter_dict(all_kept, "difficulty"),
            "overall_source": _counter_dict(all_kept, "source"),
            "train_category": _counter_dict(train, "task_type"),
            "valid_category": _counter_dict(valid, "task_type"),
            "test_category": _counter_dict(test, "task_type"),
        },
        "syntax_verification": _verification_summary(all_kept),
        "leakage_audit": leakage_report,
        "sha256": checksums,
        "rejected_samples": rejected[:50],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\n[OK] Wrote splits to {output_dir} and eval suite to {eval_suite_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
