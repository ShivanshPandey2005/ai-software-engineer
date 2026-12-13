"""Safe recursive repository discovery, filtering, binary/secret guards, and UTF-8 loading."""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".c": "c",
    ".h": "c",
    ".go": "go",
    ".rs": "rust",
    ".sql": "sql",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "css",
    ".json": "json",
    ".md": "markdown",
    ".markdown": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sh": "bash",
    ".toml": "toml",
    ".txt": "text",
}

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        ".venv-gguf",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "out",
        "coverage",
        ".coverage",
        "target",
        "qdrant_storage",
        "models",
        "logs",
        "tools",
        ".idea",
        ".vscode",
    }
)

IGNORED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".gguf",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".pyc",
        ".pyo",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".o",
        ".a",
        ".class",
        ".jar",
        ".whl",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".mp3",
        ".mp4",
        ".mov",
        ".sqlite",
        ".db",
    }
)

IGNORED_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "poetry.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "tsconfig.tsbuildinfo",
        "next-env.d.ts",
    }
)

SENSITIVE_FILENAME_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.kdbx",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*credentials*",
    "*secret*",
)

_PRIVATE_KEY_HEADER_RE = re.compile(
    r"-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+|ENCRYPTED\s+)?PRIVATE\s+KEY-----"
    r"|-----BEGIN\s+PGP\s+PRIVATE\s+KEY\s+BLOCK-----",
    re.IGNORECASE,
)
_KNOWN_TOKEN_RE = re.compile(
    r"(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})"
)


@dataclass(frozen=True)
class IngestedFile:
    """Validated UTF-8 source file discovered under repo_root."""

    file_path: str
    language: str
    content: str
    size_bytes: int


@dataclass
class IngestionResult:
    """Repository scan outcome and detailed skip telemetry."""

    repo_root: str
    files: list[IngestedFile] = field(default_factory=list)
    files_scanned: int = 0
    files_skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)

    def record_skip(self, reason: str) -> None:
        self.files_skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


def _load_gitignore_patterns(repo_root: Path) -> list[str]:
    gitignore_path = repo_root / ".gitignore"
    if not gitignore_path.is_file():
        return []
    patterns: list[str] = []
    try:
        raw_lines = gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "!")):
            continue
        patterns.append(stripped)
    return patterns


def _matches_gitignore(rel_posix: str, is_dir: bool, patterns: list[str]) -> bool:
    if not patterns:
        return False
    posix = PurePosixPath(rel_posix)
    name = posix.name
    for raw_pat in patterns:
        dir_only = raw_pat.endswith("/")
        pat = raw_pat.rstrip("/").lstrip("/")
        if not pat:
            continue
        if dir_only and not is_dir:
            if any(fnmatch.fnmatch(part, pat) for part in posix.parts[:-1]):
                return True
            continue
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat) or rel_posix.startswith(f"{pat}/"):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or any(fnmatch.fnmatch(part, pat) for part in posix.parts[:-1]):
                return True
    return False


def _is_sensitive_filename(name: str) -> bool:
    lowered = name.lower()
    return any(fnmatch.fnmatch(lowered, pattern) for pattern in SENSITIVE_FILENAME_PATTERNS)


def _is_binary_bytes(raw: bytes) -> bool:
    sample = raw[:8192]
    if b"\x00" in sample:
        return True
    if not sample:
        return False
    control_count = sum(1 for byte in sample if byte < 32 and byte not in (9, 10, 12, 13, 8))
    return (control_count / len(sample)) > 0.10


def _contains_secret_material(text: str) -> bool:
    return bool(_PRIVATE_KEY_HEADER_RE.search(text) or _KNOWN_TOKEN_RE.search(text))


def discover_and_read_repository(
    repo_root: Path,
    *,
    max_file_bytes: int = 512_000,
    max_files: int = 2000,
    allowed_extensions: dict[str, str] | None = None,
) -> IngestionResult:
    """Recursively discover safe source files under `repo_root` without executing any code."""
    resolved_root = repo_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        raise ValueError(f"Repository path does not exist or is not a directory: '{repo_root}'")

    ext_map = allowed_extensions or EXTENSION_TO_LANGUAGE
    gitignore_patterns = _load_gitignore_patterns(resolved_root)
    result = IngestionResult(repo_root=str(resolved_root))

    for current_dir, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current_path = Path(current_dir)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            candidate_dir = current_path / dname
            if dname in IGNORED_DIRS or candidate_dir.is_symlink():
                continue
            try:
                rel_dir = candidate_dir.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            if _matches_gitignore(rel_dir, is_dir=True, patterns=gitignore_patterns):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if len(result.files) >= max_files:
                result.record_skip("max_files_limit")
                return result

            fpath = current_path / fname
            result.files_scanned += 1

            if fpath.is_symlink():
                try:
                    resolved_file = fpath.resolve()
                    resolved_file.relative_to(resolved_root)
                except (OSError, ValueError):
                    result.record_skip("symlink_escape")
                    continue
            else:
                resolved_file = fpath

            rel_posix = fpath.relative_to(resolved_root).as_posix()
            lower_name = fname.lower()
            lower_ext = fpath.suffix.lower()

            if _is_sensitive_filename(fname):
                result.record_skip("sensitive_file")
                continue

            if _matches_gitignore(rel_posix, is_dir=False, patterns=gitignore_patterns):
                result.record_skip("gitignore")
                continue

            if lower_name in IGNORED_FILENAMES or lower_name.endswith((".min.js", ".min.css")):
                result.record_skip("ignored_generated_or_lockfile")
                continue

            if lower_ext in IGNORED_EXTENSIONS:
                result.record_skip("binary_or_artifact_ext")
                continue

            language = ext_map.get(lower_ext)
            if language is None:
                result.record_skip("unsupported_extension")
                continue

            try:
                size_bytes = resolved_file.stat().st_size
            except OSError:
                result.record_skip("stat_error")
                continue

            if size_bytes == 0:
                result.record_skip("empty_file")
                continue

            if size_bytes > max_file_bytes:
                result.record_skip("file_too_large")
                continue

            try:
                raw_bytes = resolved_file.read_bytes()
            except OSError:
                result.record_skip("read_error")
                continue

            if _is_binary_bytes(raw_bytes):
                result.record_skip("binary_content")
                continue

            try:
                decoded = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                result.record_skip("utf8_decode_error")
                continue

            if not decoded.strip():
                result.record_skip("empty_file")
                continue

            if _contains_secret_material(decoded):
                result.record_skip("secret_material")
                continue

            result.files.append(
                IngestedFile(
                    file_path=rel_posix,
                    language=language,
                    content=decoded,
                    size_bytes=size_bytes,
                )
            )

    return result
