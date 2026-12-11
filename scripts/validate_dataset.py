"""Multi-language code syntax & quality validator for dataset expansion.

Uses only real locally installed compilers/parsers:
  - Python (`ast.parse` + `compile`)
  - JavaScript / Node.js (`node --check`)
  - C++20 (`clang++ -fsyntax-only -std=c++20 -x c++ -`)
  - SQLite-compatible SQL (`sqlite3` in-memory execution when self-contained DDL+DML)

Languages/contexts without a local compiler/type-checker (e.g. TypeScript, React
TSX/JSX without `tsc`, PostgreSQL-specific queries, or prose-only answers) are
explicitly marked `unverified_manual_review` and never falsely claimed verified.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+\-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)

POSTGRES_DIALECT_RE = re.compile(
    r"\b(?:JSONB|GIN|GIST|ILIKE|DISTINCT\s+ON|SERIAL|BIGSERIAL|TIMESTAMPTZ|LATERAL|CONCURRENTLY|ARRAY\[)\b|::",
    re.IGNORECASE,
)


@dataclass
class BlockValidationResult:
    """Validation result for one fenced code block inside an assistant answer."""

    fence_lang: str
    status: str  # "verified" | "failed" | "unverified_manual_review"
    validator: str
    error: Optional[str] = None


def extract_fenced_blocks(text: str) -> List[Tuple[str, str]]:
    """Return `(language_tag, code)` tuples for all fenced blocks in `text`."""
    return [(m.group(1).strip().lower(), m.group(2).strip()) for m in FENCE_RE.finditer(text) if m.group(2).strip()]


def _validate_python_block(code: str) -> BlockValidationResult:
    """Validate Python syntax with `ast.parse` and `compile`."""
    try:
        ast.parse(code)
        compile(code, "<dataset_python>", "exec")
        return BlockValidationResult("python", "verified", "python:ast.parse+compile")
    except SyntaxError as exc:
        return BlockValidationResult("python", "failed", "python:ast.parse", f"line {exc.lineno}: {exc.msg}")


def _validate_javascript_block(code: str, node_bin: str) -> BlockValidationResult:
    """Validate plain JavaScript / Node.js syntax using `node --check`."""
    is_esm = bool(re.search(r"(?:^|\n)\s*(?:import\s+|export\s+)", code))
    suffix = ".mjs" if is_esm else ".cjs"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=suffix, encoding="utf-8", delete=False) as tf:
            tf.write(code)
            tmp_path = Path(tf.name)
        proc = subprocess.run([node_bin, "--check", str(tmp_path)], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            return BlockValidationResult("javascript", "verified", f"node:{suffix}:--check")
        err = (proc.stderr or proc.stdout).strip().splitlines()[:3]
        return BlockValidationResult("javascript", "failed", f"node:{suffix}:--check", " | ".join(err))
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _validate_cpp_block(code: str, clang_bin: str) -> BlockValidationResult:
    """Validate C++20 syntax using `clang++ -fsyntax-only -std=c++20`."""
    proc = subprocess.run(
        [clang_bin, "-fsyntax-only", "-std=c++20", "-x", "c++", "-"],
        input=code,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode == 0:
        return BlockValidationResult("cpp", "verified", "clang++:-fsyntax-only:-std=c++20")
    err_lines = [line for line in proc.stderr.splitlines() if "error:" in line][:3]
    err_msg = " | ".join(err_lines) if err_lines else proc.stderr.strip()[:240]
    return BlockValidationResult("cpp", "failed", "clang++:-fsyntax-only:-std=c++20", err_msg)


def _validate_sql_block(code: str) -> BlockValidationResult:
    """Validate self-contained SQLite DDL/DML scripts; mark dialect/schema-dependent SQL for review."""
    if POSTGRES_DIALECT_RE.search(code):
        return BlockValidationResult(
            "sql",
            "unverified_manual_review",
            "sql:manual_review",
            "Contains PostgreSQL/dialect-specific syntax outside SQLite scope",
        )
    has_create = bool(re.search(r"\bCREATE\s+(?:TABLE|VIEW|INDEX|TRIGGER)\b", code, re.IGNORECASE))
    if not has_create:
        return BlockValidationResult(
            "sql",
            "unverified_manual_review",
            "sql:manual_review",
            "Standalone query without DDL schema definition in snippet",
        )
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(code)
        return BlockValidationResult("sql", "verified", "sqlite3:in_memory_executescript")
    except sqlite3.Error as exc:
        return BlockValidationResult("sql", "failed", "sqlite3:in_memory_executescript", str(exc))
    finally:
        conn.close()


def _has_balanced_delimiters(code: str) -> bool:
    """Quick structural sanity check for languages without a local compiler."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    stack: List[str] = []
    in_str: Optional[str] = None
    escaped = False
    for ch in code:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str is not None:
            escaped = True
            continue
        if in_str is not None:
            if ch == in_str:
                in_str = None
            continue
        if ch in {"'", '"', "`"}:
            in_str = ch
            continue
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                return False
            stack.pop()
    return not stack and in_str is None


def validate_assistant_code(
    assistant_text: str,
    record_language: str,
    node_bin: Optional[str] = None,
    clang_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate all code blocks in an assistant response and return structured status."""
    node_exe = node_bin if node_bin is not None else shutil.which("node")
    clang_exe = clang_bin if clang_bin is not None else shutil.which("clang++")

    blocks = extract_fenced_blocks(assistant_text)
    if not blocks:
        return {
            "verification_status": "unverified_manual_review",
            "verification_notes": "No fenced code block present (conceptual/architectural text; manual review)",
            "blocks_checked": 0,
            "validators": [],
            "errors": [],
        }

    results: List[BlockValidationResult] = []
    for fence_lang, code in blocks:
        lang = fence_lang or record_language.lower()
        if lang in {"python", "py", "fastapi"}:
            results.append(_validate_python_block(code))
        elif lang in {"javascript", "js", "node", "nodejs"}:
            # Skip JSX snippets masquerading under `js`
            if re.search(r"<[A-Z][A-Za-z0-9]*[\s/>]|return\s*\(\s*<", code):
                ok = _has_balanced_delimiters(code)
                results.append(
                    BlockValidationResult(
                        lang,
                        "unverified_manual_review" if ok else "failed",
                        "jsx:delimiter_check",
                        None if ok else "Unbalanced JSX/JS delimiters",
                    )
                )
            elif node_exe:
                results.append(_validate_javascript_block(code, node_exe))
            else:
                results.append(BlockValidationResult(lang, "unverified_manual_review", "node:missing", "node not found"))
        elif lang in {"cpp", "c++", "cc", "cxx"}:
            if clang_exe:
                results.append(_validate_cpp_block(code, clang_exe))
            else:
                results.append(BlockValidationResult(lang, "unverified_manual_review", "clang++:missing", "clang++ missing"))
        elif lang in {"sql"}:
            results.append(_validate_sql_block(code))
        elif lang in {"typescript", "ts", "tsx", "jsx", "react"}:
            # No `tsc` installed locally; mark honestly as unverified_manual_review
            results.append(
                BlockValidationResult(
                    lang,
                    "unverified_manual_review",
                    f"{lang}:no_tsc_manual_review",
                    "No tsc/JSX compiler installed locally; requires manual review",
                )
            )
        else:
            results.append(
                BlockValidationResult(
                    lang,
                    "unverified_manual_review",
                    f"{lang}:manual_review",
                    f"No automated syntax validator configured for '{lang}'",
                )
            )

    failed = [r for r in results if r.status == "failed"]
    verified = [r for r in results if r.status == "verified"]
    unverified = [r for r in results if r.status == "unverified_manual_review"]

    if failed:
        overall = "failed"
    elif verified and not unverified:
        overall = "verified"
    else:
        overall = "unverified_manual_review"

    notes = "; ".join(
        f"{r.fence_lang}:{r.validator}={r.status}" + (f" ({r.error})" if r.error else "")
        for r in results
    )
    return {
        "verification_status": overall,
        "verification_notes": notes,
        "blocks_checked": len(results),
        "validators": sorted({r.validator for r in results}),
        "errors": [r.error for r in failed if r.error],
    }


def summarize_verification(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate syntax verification counts across records."""
    by_status: Counter[str] = Counter()
    by_language: Dict[str, Counter[str]] = {}
    for rec in records:
        status = str(rec.get("verification_status") or "unverified_manual_review")
        lang = str(rec.get("language") or "general").lower()
        by_status[status] += 1
        by_language.setdefault(lang, Counter())[status] += 1

    return {
        "total": len(records),
        "by_status": dict(sorted(by_status.items())),
        "by_language": {k: dict(sorted(v.items())) for k, v in sorted(by_language.items())},
    }
