"""Language-aware and line-preserving source code chunker.

Notes on parser honesty:
- Only Python uses stdlib `ast.parse()` (without executing repository code).
- JS/TS/TSX/JSX, Java, C++, C, Go, Rust, SQL, Markdown, HTML, CSS, YAML, and JSON
  use deterministic regex/indentation boundary heuristics (`chunk_strategy="regex_boundary"`).
- Unsupported or plain-text files fall back to line-window chunking (`chunk_strategy="line_window"`).
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass

from backend.app.rag.ingestion import IngestedFile

_JS_TS_BOUNDARY_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\s+([A-Za-z_$][\w$]*)|class\s+([A-Za-z_$][\w$]*)|interface\s+([A-Za-z_$][\w$]*)|type\s+([A-Za-z_$][\w$]*)\s*=|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>)"
)
_C_FAMILY_BOUNDARY_RE = re.compile(
    r"^(?:public|private|protected|internal|static|final|abstract|async|virtual|override|export|inline|template\s*<[^>]+>\s*)*(?:class|struct|interface|enum|trait|impl|namespace|func|fn)\s+([A-Za-z_][A-Za-z0-9_:<>]*)"
)
_C_JAVA_METHOD_RE = re.compile(
    r"^(?:public|private|protected|static|final|synchronized|virtual|inline|override|\s)*[A-Za-z_][\w<>\[\],\s*&]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?(?:throws\s+[\w,\s]+)?\{?\s*$"
)
_SQL_BOUNDARY_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?(?:TABLE|VIEW|MATERIALIZED\s+VIEW|FUNCTION|PROCEDURE|TRIGGER|INDEX)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z0-9_.\"`]+)",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_YAML_JSON_TOP_KEY_RE = re.compile(r'^(?:"([A-Za-z0-9_.-]+)"\s*:|([A-Za-z0-9_.-]+):(?:\s|$))')


@dataclass(frozen=True)
class CodeChunk:
    """Single searchable source chunk with exact repository citation coordinates."""

    file_path: str
    language: str
    start_line: int
    end_line: int
    symbol: str | None
    chunk_strategy: str
    content: str
    content_hash: str


def _hash_chunk(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_chunk(
    *,
    file_path: str,
    language: str,
    start_line: int,
    end_line: int,
    symbol: str | None,
    chunk_strategy: str,
    content: str,
) -> CodeChunk:
    return CodeChunk(
        file_path=file_path,
        language=language,
        start_line=start_line,
        end_line=end_line,
        symbol=symbol,
        chunk_strategy=chunk_strategy,
        content=content,
        content_hash=_hash_chunk(content),
    )


def _split_lines_with_overlap(
    lines: list[str],
    *,
    base_line: int,
    file_path: str,
    language: str,
    symbol: str | None,
    chunk_strategy: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[CodeChunk]:
    """Slice a list of lines into bounded chunks while tracking exact 1-based line numbers."""
    chunks: list[CodeChunk] = []
    n = len(lines)
    idx = 0

    while idx < n:
        cur_chars = 0
        end = idx
        while end < n:
            line_len = len(lines[end]) + 1
            if end > idx and cur_chars + line_len > chunk_size:
                break
            cur_chars += line_len
            end += 1

        text = "\n".join(lines[idx:end]).strip("\n")
        if text.strip():
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language=language,
                    start_line=base_line + idx,
                    end_line=base_line + end - 1,
                    symbol=symbol,
                    chunk_strategy=chunk_strategy,
                    content=text,
                )
            )

        if end >= n:
            break

        if chunk_overlap <= 0:
            idx = end
            continue

        overlap_chars = 0
        back = end - 1
        while back > idx:
            overlap_chars += len(lines[back]) + 1
            if overlap_chars >= chunk_overlap:
                break
            back -= 1
        idx = back if back > idx else end

    return chunks


def _ast_node_span(node: ast.AST) -> tuple[int, int]:
    start = getattr(node, "lineno", 1)
    decorators = getattr(node, "decorator_list", ())
    if decorators:
        start = min([start] + [getattr(d, "lineno", start) for d in decorators])
    end = getattr(node, "end_lineno", None) or start
    return start, end


def _emit_python_ast_node(
    node: ast.AST,
    all_lines: list[str],
    *,
    file_path: str,
    chunk_size: int,
    chunk_overlap: int,
    prefix: str | None = None,
) -> list[CodeChunk]:
    start, end = _ast_node_span(node)
    segment_lines = all_lines[start - 1 : end]
    segment_text = "\n".join(segment_lines).strip("\n")
    node_name = getattr(node, "name", None)
    symbol = f"{prefix}.{node_name}" if (prefix and node_name) else node_name

    if len(segment_text) <= chunk_size:
        return [
            _make_chunk(
                file_path=file_path,
                language="python",
                start_line=start,
                end_line=end,
                symbol=symbol,
                chunk_strategy="python_ast",
                content=segment_text,
            )
        ]

    if isinstance(node, ast.ClassDef):
        methods = [
            child
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if methods:
            out: list[CodeChunk] = []
            first_method_start, _ = _ast_node_span(methods[0])
            header_end = max(start, first_method_start - 1)
            header_lines = all_lines[start - 1 : header_end]
            out.extend(
                _split_lines_with_overlap(
                    header_lines,
                    base_line=start,
                    file_path=file_path,
                    language="python",
                    symbol=symbol,
                    chunk_strategy="python_ast",
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            for method in methods:
                out.extend(
                    _emit_python_ast_node(
                        method,
                        all_lines,
                        file_path=file_path,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        prefix=symbol,
                    )
                )
            return out

    return _split_lines_with_overlap(
        segment_lines,
        base_line=start,
        file_path=file_path,
        language="python",
        symbol=symbol,
        chunk_strategy="python_ast",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def _chunk_python_ast(
    source: str,
    *,
    file_path: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[CodeChunk]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        lines = source.splitlines()
        return _split_lines_with_overlap(
            lines,
            base_line=1,
            file_path=file_path,
            language="python",
            symbol=None,
            chunk_strategy="line_window",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    all_lines = source.splitlines()
    chunks: list[CodeChunk] = []
    cursor = 1

    for stmt in tree.body:
        stmt_start, stmt_end = _ast_node_span(stmt)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if cursor < stmt_start:
                gap_lines = all_lines[cursor - 1 : stmt_start - 1]
                if any(line.strip() for line in gap_lines):
                    chunks.extend(
                        _split_lines_with_overlap(
                            gap_lines,
                            base_line=cursor,
                            file_path=file_path,
                            language="python",
                            symbol="<module>",
                            chunk_strategy="python_ast",
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                    )
            chunks.extend(
                _emit_python_ast_node(
                    stmt,
                    all_lines,
                    file_path=file_path,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            cursor = max(cursor, stmt_end + 1)

    if cursor <= len(all_lines):
        tail_lines = all_lines[cursor - 1 :]
        if any(line.strip() for line in tail_lines):
            chunks.extend(
                _split_lines_with_overlap(
                    tail_lines,
                    base_line=cursor,
                    file_path=file_path,
                    language="python",
                    symbol="<module>",
                    chunk_strategy="python_ast",
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )

    if not chunks and all_lines:
        return _split_lines_with_overlap(
            all_lines,
            base_line=1,
            file_path=file_path,
            language="python",
            symbol="<module>",
            chunk_strategy="python_ast",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    return chunks


def _detect_regex_symbol(line: str, language: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    if language in {"javascript", "typescript", "tsx", "jsx"}:
        match = _JS_TS_BOUNDARY_RE.match(stripped)
        if match:
            return next((grp for grp in match.groups() if grp), None)
    elif language in {"java", "cpp", "c", "go", "rust"}:
        match = _C_FAMILY_BOUNDARY_RE.match(stripped)
        if match:
            return match.group(1)
        if language in {"java", "cpp", "c"} and not line.startswith((" ", "\t")):
            m2 = _C_JAVA_METHOD_RE.match(stripped)
            if m2 and m2.group(1) not in {"if", "for", "while", "switch", "catch"}:
                return m2.group(1)
    elif language == "sql":
        match = _SQL_BOUNDARY_RE.match(stripped)
        if match:
            return match.group(1).strip('"`')
    elif language == "markdown":
        match = _MD_HEADING_RE.match(stripped)
        if match:
            return match.group(2).strip()
    elif language in {"yaml", "json"} and (len(line) - len(line.lstrip(" ")) <= 2):
        match = _YAML_JSON_TOP_KEY_RE.match(stripped)
        if match:
            return match.group(1) or match.group(2)
    elif (
        language in {"html", "css"}
        and not line.startswith((" ", "\t"))
        and stripped.startswith(("<section", "<main", "<header", "<footer", "<form", ".", "#", "@media"))
    ):
        return stripped[:40].rstrip(" {>")
    return None


_REGEX_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {
        "javascript",
        "typescript",
        "tsx",
        "jsx",
        "java",
        "cpp",
        "c",
        "go",
        "rust",
        "sql",
        "html",
        "css",
        "json",
        "markdown",
        "yaml",
    }
)


def _chunk_by_regex_boundaries(
    source: str,
    *,
    file_path: str,
    language: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[CodeChunk]:
    lines = source.splitlines()
    if not lines:
        return []

    spans: list[tuple[int, int, str | None]] = []
    block_start = 1
    current_symbol: str | None = None

    for idx, raw_line in enumerate(lines, start=1):
        sym = _detect_regex_symbol(raw_line, language)
        if sym is not None and idx > block_start:
            spans.append((block_start, idx - 1, current_symbol))
            block_start = idx
            current_symbol = sym
        elif sym is not None and idx == block_start:
            current_symbol = sym

    spans.append((block_start, len(lines), current_symbol))

    # Merge tiny adjacent non-oversized sections until near chunk_size? Better keep declaration
    # boundaries intact unless contiguous small header lines are < 120 chars.
    merged_spans: list[tuple[int, int, str | None]] = []
    for start, end, sym in spans:
        text_len = sum(len(lines[i - 1]) + 1 for i in range(start, end + 1))
        if (
            merged_spans
            and text_len < 160
            and (sum(len(lines[i - 1]) + 1 for i in range(merged_spans[-1][0], end + 1)) <= chunk_size)
        ):
            prev_start, _, prev_sym = merged_spans[-1]
            merged_spans[-1] = (prev_start, end, prev_sym or sym)
        else:
            merged_spans.append((start, end, sym))

    chunks: list[CodeChunk] = []
    for start, end, sym in merged_spans:
        seg_lines = lines[start - 1 : end]
        seg_text = "\n".join(seg_lines).strip("\n")
        if not seg_text.strip():
            continue
        if len(seg_text) <= chunk_size:
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language=language,
                    start_line=start,
                    end_line=end,
                    symbol=sym,
                    chunk_strategy="regex_boundary",
                    content=seg_text,
                )
            )
        else:
            chunks.extend(
                _split_lines_with_overlap(
                    seg_lines,
                    base_line=start,
                    file_path=file_path,
                    language=language,
                    symbol=sym,
                    chunk_strategy="regex_boundary",
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
    return chunks


def chunk_source_file(
    ingested: IngestedFile,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[CodeChunk]:
    """Chunk an ingested source file into line-referenced semantic/boundary blocks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if ingested.language == "python":
        return _chunk_python_ast(
            ingested.content,
            file_path=ingested.file_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    if ingested.language in _REGEX_SUPPORTED_LANGUAGES:
        return _chunk_by_regex_boundaries(
            ingested.content,
            file_path=ingested.file_path,
            language=ingested.language,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    return _split_lines_with_overlap(
        ingested.content.splitlines(),
        base_line=1,
        file_path=ingested.file_path,
        language=ingested.language,
        symbol=None,
        chunk_strategy="line_window",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
