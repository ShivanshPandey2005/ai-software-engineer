"""Prompt construction and structured response parsing for coding tasks."""

from __future__ import annotations

import asyncio
import re
from uuid import uuid4

from backend.app.config import Settings
from backend.app.core.exceptions import AppError
from backend.app.schemas.requests import (
    ChatRequest,
    DebugRequest,
    ExplainRequest,
    GenerateRequest,
    UnitTestsRequest,
)
from backend.app.schemas.responses import (
    ChatResponse,
    DebugResponse,
    ExplainResponse,
    GenerateResponse,
    InferenceMetrics,
    TestsResponse,
)
from backend.app.services.code_verification import (
    CodeVerificationResult,
    verify_generated_code,
)
from backend.app.services.ollama_service import OllamaService

BASE_SYSTEM_PROMPT = (
    "You are an expert AI software engineer. "
    "Provide clean, strictly valid, self-contained, production-grade code and concise technical explanations."
)

_LANGUAGE_GENERATION_HINTS: dict[str, str] = {
    "python": (
        "Place all imports at the top, define every helper before use, and simulate/guard "
        "execution cleanly without blocking input() loops unless interactive CLI input is requested."
    ),
    "fastapi": "Include complete FastAPI imports, Pydantic models, and cleanly runnable route handlers.",
    "cpp": (
        "Include all required standard headers (such as <iostream>, <vector>, <map>, <cstdlib>, <ctime>), "
        "declare every field and function before use, use EnumName::Value for scoped enums, "
        "prefer simple self-contained functions/structs over multi-class boilerplate, provide int main(), "
        "and avoid blocking std::cin unless interactive input is requested."
    ),
    "c": (
        "Include all required standard headers (such as <stdio.h>, <stdlib.h>, <time.h>), "
        "declare every struct/function before use, provide int main(void), "
        "and avoid blocking scanf unless interactive input is requested."
    ),
    "java": (
        "Name the entry class `public class Main` with `public static void main(String[] args)` "
        "for single-file compiler compatibility, include all imports, and keep variable/array types consistent."
    ),
    "javascript": (
        "Write clean standalone Node.js-compatible JavaScript with simple functions/objects "
        "and no blocking prompt() or readline loops unless requested."
    ),
    "nodejs": "Use standard Node.js built-ins cleanly without missing third-party dependencies unless requested.",
    "typescript": "Ensure strict TypeScript types match across variables, arrays, maps, and signatures.",
    "go": "Use `package main` with complete imports and a runnable `func main()`.",
    "rust": "Include necessary `use` statements, explicit mutability/types, and a runnable `fn main()`.",
}

_CODE_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+.-]*)\s*\n(.*?)```", re.DOTALL)
_SECTION_RE = re.compile(
    r"(?ms)^(?:#{1,4}\s*|\*\*)?(?P<title>[A-Za-z][A-Za-z0-9 _/-]{1,40})(?:\*\*)?:?\s*\n(?P<body>.*?)(?=^#{1,4}\s|\*\*?[A-Za-z][A-Za-z0-9 _/-]{1,40}\*\*?:?\s*\n|\Z)"
)
_NO_BUG_RE = re.compile(
    r"(?:^|\.\s*)(?:no bugs?(?:\s+(?:were|was)\s+found|\s+found)?|no defects?(?:\s+(?:were|was)\s+found|\s+found)?|no issues?(?:\s+(?:were|was)\s+found|\s+found)?|the\s+(?:provided\s+)?code\s+(?:is|appears)\s+(?:already\s+)?correct)\b",
    re.IGNORECASE,
)


def _extract_primary_code_block(text: str) -> str | None:
    match = _CODE_BLOCK_RE.search(text)
    return match.group(2).strip() if match else None


def _extract_generated_code(text: str, language: str) -> str | None:
    """Extract the most relevant fenced code block for `/api/v1/generate`."""
    matches = [(tag.strip().lower(), body.strip()) for tag, body in _CODE_BLOCK_RE.findall(text) if body.strip()]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][1]

    preferred_tags = {
        "python": {"python", "py"},
        "fastapi": {"python", "py", "fastapi"},
        "javascript": {"javascript", "js"},
        "nodejs": {"javascript", "js", "nodejs", "node"},
        "typescript": {"typescript", "ts"},
        "tsx": {"tsx", "typescript", "ts"},
        "jsx": {"jsx", "javascript", "js"},
        "react": {"tsx", "jsx", "typescript", "javascript"},
        "cpp": {"cpp", "c++", "cxx"},
        "c": {"c"},
        "java": {"java"},
        "go": {"go", "golang"},
        "rust": {"rust", "rs"},
        "sql": {"sql", "postgres", "postgresql", "sqlite"},
        "bash": {"bash", "sh", "shell", "zsh"},
    }.get(language, {language})

    for tag, body in matches:
        if tag in preferred_tags:
            return body
    return max(matches, key=lambda item: len(item[1]))[1]


def _extract_sections(text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    for match in _SECTION_RE.finditer(text):
        key = match.group("title").strip().lower()
        body = match.group("body").strip()
        if key and body:
            sections[key] = body
    return sections


def _find_section(sections: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for key, value in sections.items():
        if any(candidate in key for candidate in candidates):
            return value
    return None


def _extract_bullet_items(section_text: str | None) -> list[str]:
    if not section_text:
        return []
    items: list[str] = []
    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        cleaned = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line).strip()
        if cleaned:
            items.append(cleaned)
    return items[:8]


class CodingService:
    """High-level software engineering workflows backed by OllamaService."""

    def __init__(self, ollama_service: OllamaService, settings: Settings) -> None:
        self._ollama = ollama_service
        self._settings = settings

    def _enforce_text_limit(self, text: str, field_name: str) -> None:
        if len(text) > self._settings.max_request_chars:
            raise AppError(
                status_code=422,
                code="payload_too_large",
                message=f"'{field_name}' exceeds configured limit of {self._settings.max_request_chars} characters.",
            )

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Handle stateless single-turn or client-provided multi-turn engineering chat."""
        self._enforce_text_limit(request.message, "message")
        if len(request.history) > self._settings.max_history_messages:
            raise AppError(
                status_code=422,
                code="history_limit_exceeded",
                message=f"Conversation history cannot exceed {self._settings.max_history_messages} messages.",
            )
        history_chars = sum(len(turn.content) for turn in request.history)
        if history_chars > self._settings.max_history_total_chars:
            raise AppError(
                status_code=422,
                code="history_limit_exceeded",
                message=(
                    f"Conversation history exceeds configured limit of "
                    f"{self._settings.max_history_total_chars} characters."
                ),
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
        for turn in request.history:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": request.message})

        result = await self._ollama.chat(
            messages,
            temperature=request.temperature,
            model=request.model,
        )
        conversation_id = request.conversation_id or f"ephemeral-{uuid4().hex[:12]}"
        return ChatResponse(
            response=result.content,
            model=result.model,
            conversation_id=conversation_id,
            metrics=result.metrics,
        )

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate clean, self-contained runnable code tailored to language and requirements."""
        self._enforce_text_limit(request.prompt, "prompt")
        lang_label = "an appropriate programming language" if request.language == "generic" else request.language
        req_block = ""
        if request.requirements:
            bullets = "\n".join(f"- {item}" for item in request.requirements)
            req_block = f"\n\nRequirements:\n{bullets}"
        lang_hint = _LANGUAGE_GENERATION_HINTS.get(request.language, "")
        hint_line = f"\n{lang_hint}" if lang_hint else ""

        user_prompt = (
            f"Write complete, single-file, runnable {lang_label} code that compiles and executes cleanly.{hint_line}"
            f"{req_block}\n\n"
            f"Task:\n{request.prompt}\n\n"
            "Ensure every variable, type, import/header, and helper function is declared before use. "
            "Keep the implementation concise and focused without repetition so ONE complete fenced code block is always returned cleanly, followed by brief notes."
        )
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        chosen_temp = 0.0 if request.temperature is None else request.temperature
        result = await self._ollama.chat(messages, temperature=chosen_temp, model=request.model)

        latest_response = result.content
        latest_code = _extract_generated_code(latest_response, request.language)
        total_latency_ms = result.metrics.latency_ms
        total_prompt_tokens = result.metrics.prompt_tokens
        total_completion_tokens = result.metrics.completion_tokens
        latest_tps = result.metrics.tokens_per_second

        verification = CodeVerificationResult(checked=False, passed=None)
        if self._settings.enable_static_code_verification:
            verification = await asyncio.to_thread(
                verify_generated_code, request.language, latest_code
            )
            repair_messages = list(messages)
            for _ in range(self._settings.code_repair_max_attempts):
                if verification.passed is not False:
                    break
                err_summary = "\n".join(verification.errors)
                repair_prompt = (
                    f"The {request.language} code failed static/compiler verification with:\n"
                    f"{err_summary}\n\n"
                    "Fix ALL reported errors carefully while preserving the task requirements. "
                    "Declare all imports, headers, variables, fields, and helper functions cleanly. "
                    f"Return ONE complete fixed ```{'' if request.language == 'generic' else request.language}``` fenced code block."
                )
                repair_messages.append({"role": "assistant", "content": latest_response})
                repair_messages.append({"role": "user", "content": repair_prompt})
                try:
                    repaired = await self._ollama.chat(
                        repair_messages,
                        temperature=0.0,
                        model=request.model,
                    )
                except AppError:
                    break

                total_latency_ms += repaired.metrics.latency_ms
                total_prompt_tokens += repaired.metrics.prompt_tokens
                total_completion_tokens += repaired.metrics.completion_tokens
                latest_tps = repaired.metrics.tokens_per_second

                candidate_code = _extract_generated_code(repaired.content, request.language)
                if not candidate_code or candidate_code == latest_code:
                    break

                latest_response = repaired.content
                latest_code = candidate_code
                verification = await asyncio.to_thread(
                    verify_generated_code, request.language, latest_code
                )

        merged_metrics = InferenceMetrics(
            latency_ms=round(total_latency_ms, 2),
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            tokens_per_second=latest_tps,
        )
        return GenerateResponse(
            model=result.model,
            language=request.language,
            code=latest_code,
            verified=verification.passed,
            verification_checker=verification.checker,
            verification_warnings=[] if verification.passed else verification.errors,
            response=latest_response,
            metrics=merged_metrics,
        )

    async def debug(self, request: DebugRequest) -> DebugResponse:
        """Analyze code critically for defects without assuming a bug must exist."""
        self._enforce_text_limit(request.code, "code")
        fence_lang = "" if request.language == "generic" else request.language
        error_ctx = f"\nObserved error/symptom:\n{request.error_message}\n" if request.error_message else ""
        user_prompt = (
            f"Inspect the following {request.language} code carefully.{error_ctx}\n"
            f"```{fence_lang}\n{request.code}\n```\n\n"
            "First trace execution line-by-line across boundary conditions (empty input, single element, "
            "off-by-one indices, infinite loops, mutating collections while iterating, null/zero checks) "
            "and check whether the observed error/symptom can occur.\n"
            "If you find ANY defect or boundary failure, explain the root cause under '### Identified Issue' and "
            "provide the complete fixed implementation inside a fenced code block under '### Corrected Code'. "
            "Only state 'No bug found' under '### Identified Issue' if every normal and boundary case is genuinely correct.\n\n"
            "Respond using these headings:\n"
            "### Identified Issue\n"
            "### Explanation\n"
            "### Corrected Code\n"
            "### Edge Cases"
        )
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        chosen_temp = 0.0 if request.temperature is None else request.temperature
        result = await self._ollama.chat(
            messages,
            temperature=chosen_temp,
            model=request.model,
        )
        sections = _extract_sections(result.content)
        identified = _find_section(sections, ("identified issue", "issue", "root cause"))
        explanation = _find_section(sections, ("explanation", "analysis", "cause"))
        corrected_section = _find_section(sections, ("corrected code", "fixed code", "patch", "fix"))
        edge_section = _find_section(sections, ("edge case", "edge cases", "boundary"))

        if identified is None:
            first_para = result.content.split("\n\n", 1)[0].strip()
            identified = first_para or result.content
        if explanation is None:
            explanation = result.content

        corrected_code = _extract_primary_code_block(corrected_section) if corrected_section else None
        if corrected_code is None and not (corrected_section and _NO_BUG_RE.search(corrected_section)):
            all_blocks = _CODE_BLOCK_RE.findall(result.content)
            corrected_code = all_blocks[-1][1].strip() if all_blocks else None

        bug_detected: bool | None = not _NO_BUG_RE.search(identified)
        return DebugResponse(
            model=result.model,
            language=request.language,
            bug_detected=bug_detected,
            identified_issue=identified,
            explanation=explanation,
            corrected_code=corrected_code,
            edge_cases=_extract_bullet_items(edge_section),
            response=result.content,
            metrics=result.metrics,
        )

    async def explain(self, request: ExplainRequest) -> ExplainResponse:
        """Explain code at the requested detail level plus time/space complexity when applicable."""
        self._enforce_text_limit(request.code, "code")
        fence_lang = "" if request.language == "generic" else request.language
        detail_guidance = {
            "low": "Provide a concise high-level summary in a few sentences.",
            "medium": "Provide a clear walkthrough of the logic, inputs, and key behaviors.",
            "high": "Provide a thorough step-by-step trace, design trade-offs, and edge cases.",
        }[request.detail_level]

        user_prompt = (
            f"Explain this {request.language} code. {detail_guidance}\n"
            "Include time and space complexity when applicable.\n\n"
            f"```{fence_lang}\n{request.code}\n```\n\n"
            "Use headings:\n"
            "### Explanation\n"
            "### Complexity"
        )
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        result = await self._ollama.chat(
            messages,
            temperature=request.temperature,
            model=request.model,
        )
        sections = _extract_sections(result.content)
        explanation = _find_section(sections, ("explanation", "walkthrough", "summary")) or result.content
        complexity = _find_section(sections, ("complexity", "time", "big o"))
        return ExplainResponse(
            model=result.model,
            language=request.language,
            detail_level=request.detail_level,
            explanation=explanation,
            complexity=complexity,
            response=result.content,
            metrics=result.metrics,
        )

    async def generate_tests(self, request: UnitTestsRequest) -> TestsResponse:
        """Generate normal, boundary, and edge unit test cases for the specified framework."""
        self._enforce_text_limit(request.code, "code")
        fence_lang = "" if request.language == "generic" else request.language
        user_prompt = (
            f"Write unit tests for the following {request.language} code using `{request.framework}`.\n"
            "Strictly match the exact function names, return values, and raised exception types shown in the code; "
            "do NOT assert exceptions or validations (such as rejecting inf/NaN) unless the code actually implements them.\n"
            "Include normal cases, boundary cases, and actual error cases. "
            "Put ONLY valid runnable test code inside ONE fenced code block under '### Test Code' "
            "(no markdown headings or prose inside the code fence).\n\n"
            f"```{fence_lang}\n{request.code}\n```\n\n"
            "Use headings:\n"
            "### Test Code\n"
            "### Covered Cases"
        )
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        chosen_temp = 0.0 if request.temperature is None else request.temperature
        result = await self._ollama.chat(
            messages,
            temperature=chosen_temp,
            model=request.model,
        )
        sections = _extract_sections(result.content)
        test_section = _find_section(sections, ("test code", "unit tests", "tests"))
        cases_section = _find_section(sections, ("covered case", "test case", "edge case"))
        test_code = (
            _extract_primary_code_block(test_section) if test_section else None
        ) or _extract_primary_code_block(result.content)
        covered_cases = _extract_bullet_items(cases_section)
        if not covered_cases and test_code:
            covered_cases = re.findall(r"def\s+(test_[A-Za-z0-9_]+)\s*\(", test_code)[:12]
        return TestsResponse(
            model=result.model,
            language=request.language,
            framework=request.framework,
            test_code=test_code,
            covered_cases=covered_cases,
            response=result.content,
            metrics=result.metrics,
        )
