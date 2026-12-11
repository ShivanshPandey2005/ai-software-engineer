"""Safe, non-executing static syntax and symbol verification for generated code."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

_PUBLIC_JAVA_CLASS_RE = re.compile(r"\bpublic\s+class\s+([A-Za-z_][A-Za-z0-9_]*)")


@dataclass(frozen=True)
class CodeVerificationResult:
    """Outcome of non-executing static verification for generated source code."""

    checked: bool
    passed: bool | None
    checker: str | None = None
    errors: list[str] = field(default_factory=list)


def _find_ruff() -> str | None:
    candidate = Path(sys.executable).parent / "ruff"
    if candidate.is_file():
        return str(candidate)
    return shutil.which("ruff")


@lru_cache(maxsize=1)
def _is_jdk_available() -> bool:
    javac = shutil.which("javac")
    if not javac:
        return False
    try:
        proc = subprocess.run([javac, "-version"], capture_output=True, text=True, timeout=5)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _format_error_lines(raw: str, max_lines: int = 8) -> list[str]:
    lines = [line.rstrip() for line in raw.splitlines() if line.strip()]
    return lines[:max_lines]


def _verify_python(code: str) -> CodeVerificationResult:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        detail = f"SyntaxError at line {exc.lineno}: {exc.msg}"
        return CodeVerificationResult(checked=True, passed=False, checker="python-ast", errors=[detail])

    ruff = _find_ruff()
    if not ruff:
        return CodeVerificationResult(checked=True, passed=True, checker="python-ast")

    try:
        proc = subprocess.run(
            [ruff, "check", "--no-cache", "--select", "F821,F823,E9", "--stdin-filename", "generated.py", "-"],
            input=code,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return CodeVerificationResult(checked=True, passed=True, checker="python-ast")

    if proc.returncode != 0:
        errs = _format_error_lines(proc.stdout or proc.stderr)
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker="ast+ruff",
            errors=errs or ["Python static analysis reported undefined names or syntax issues."],
        )
    return CodeVerificationResult(checked=True, passed=True, checker="ast+ruff")


def _verify_c_or_cpp(code: str, *, is_cpp: bool) -> CodeVerificationResult:
    compiler = shutil.which("clang++" if is_cpp else "clang") or shutil.which("g++" if is_cpp else "gcc")
    if not compiler:
        return CodeVerificationResult(checked=False, passed=None)

    cmd = [compiler, "-fsyntax-only"]
    if is_cpp:
        cmd.extend(["-std=c++17", "-x", "c++", "-"])
    else:
        cmd.extend(["-x", "c", "-"])

    checker_name = f"{Path(compiler).name} -fsyntax-only"
    try:
        proc = subprocess.run(cmd, input=code, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return CodeVerificationResult(checked=False, passed=None)

    if proc.returncode != 0:
        errs = _format_error_lines(proc.stderr or proc.stdout)
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker=checker_name,
            errors=errs or ["C/C++ syntax-only check failed."],
        )
    return CodeVerificationResult(checked=True, passed=True, checker=checker_name)


def _verify_javascript(code: str) -> CodeVerificationResult:
    node = shutil.which("node")
    if not node:
        return CodeVerificationResult(checked=False, passed=None)

    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "generated.js"
        target.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run([node, "--check", str(target)], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return CodeVerificationResult(checked=False, passed=None)

    if proc.returncode != 0:
        errs = _format_error_lines(proc.stderr or proc.stdout)
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker="node --check",
            errors=errs or ["JavaScript syntax check failed."],
        )
    return CodeVerificationResult(checked=True, passed=True, checker="node --check")


def _verify_java(code: str) -> CodeVerificationResult:
    if not _is_jdk_available():
        return CodeVerificationResult(checked=False, passed=None)

    javac = shutil.which("javac")
    if not javac:
        return CodeVerificationResult(checked=False, passed=None)

    match = _PUBLIC_JAVA_CLASS_RE.search(code)
    filename = f"{match.group(1)}.java" if match else "Main.java"
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / filename
        src.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [javac, "-d", tmpdir, str(src)],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            return CodeVerificationResult(checked=False, passed=None)

    if proc.returncode != 0:
        errs = _format_error_lines(proc.stderr or proc.stdout)
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker="javac",
            errors=errs or ["Java compilation check failed."],
        )
    return CodeVerificationResult(checked=True, passed=True, checker="javac")


def _verify_bash(code: str) -> CodeVerificationResult:
    bash = shutil.which("bash")
    if not bash:
        return CodeVerificationResult(checked=False, passed=None)
    try:
        proc = subprocess.run([bash, "-n", "-"], input=code, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return CodeVerificationResult(checked=False, passed=None)
    if proc.returncode != 0:
        errs = _format_error_lines(proc.stderr or proc.stdout)
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker="bash -n",
            errors=errs or ["Bash syntax check failed."],
        )
    return CodeVerificationResult(checked=True, passed=True, checker="bash -n")


def _verify_json(code: str) -> CodeVerificationResult:
    try:
        json.loads(code)
        return CodeVerificationResult(checked=True, passed=True, checker="json.loads")
    except json.JSONDecodeError as exc:
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker="json.loads",
            errors=[f"JSONDecodeError at line {exc.lineno} col {exc.colno}: {exc.msg}"],
        )


def _verify_yaml(code: str) -> CodeVerificationResult:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return CodeVerificationResult(checked=False, passed=None)

    try:
        yaml.safe_load(code)
        return CodeVerificationResult(checked=True, passed=True, checker="yaml.safe_load")
    except yaml.YAMLError as exc:
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker="yaml.safe_load",
            errors=_format_error_lines(str(exc), max_lines=4),
        )


def verify_generated_code(language: str, code: str | None) -> CodeVerificationResult:
    """Run non-executing syntax and undefined-symbol verification for supported languages."""
    if not code or not code.strip():
        return CodeVerificationResult(
            checked=True,
            passed=False,
            checker="code-extractor",
            errors=["No complete fenced code block could be extracted from the model output."],
        )

    lang = language.strip().lower()
    if lang in {"python", "fastapi"}:
        return _verify_python(code)
    if lang == "cpp":
        return _verify_c_or_cpp(code, is_cpp=True)
    if lang == "c":
        return _verify_c_or_cpp(code, is_cpp=False)
    if lang in {"javascript", "nodejs"}:
        return _verify_javascript(code)
    if lang == "java":
        return _verify_java(code)
    if lang == "bash":
        return _verify_bash(code)
    if lang == "json":
        return _verify_json(code)
    if lang == "yaml":
        return _verify_yaml(code)
    return CodeVerificationResult(checked=False, passed=None)
