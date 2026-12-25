"""Unified trace loader with automatic 5-ecosystem format sniffing.

Supports:
- OpenAI Chat Completions / Responses API / Codex CLI (`openai_trace`)
- Anthropic Messages API / Claude Code JSONL (`anthropic_jsonl`)
- Google Gemini API / Vertex AI / Gemini CLI (`gemini_trace`)
- LangGraph Checkpoints & LangChain Events (`langgraph_trace`)
- OpenTelemetry GenAI (`gen_ai.*`) / Langfuse / Phoenix Spans (`otel_genai`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from .anthropic_jsonl import AnthropicJsonlAdapter
from .base import ParsedTrace, TraceAdapter
from .gemini_trace import GeminiTraceAdapter
from .langgraph_trace import LangGraphTraceAdapter
from .openai_trace import OpenAITraceAdapter
from .otel_genai import OTelGenAIAdapter
from ..tokenizer import _BASE64_DATA_URI_RE

ADAPTERS: dict[str, TraceAdapter] = {
    "anthropic_jsonl": AnthropicJsonlAdapter(),
    "openai_trace": OpenAITraceAdapter(),
    "gemini_trace": GeminiTraceAdapter(),
    "langgraph_trace": LangGraphTraceAdapter(),
    "otel_genai": OTelGenAIAdapter(),
}

FORMAT_ALIASES: dict[str, str] = {
    "auto": "auto",
    "anthropic": "anthropic_jsonl",
    "claude": "anthropic_jsonl",
    "claude_code": "anthropic_jsonl",
    "anthropic_jsonl": "anthropic_jsonl",
    "openai": "openai_trace",
    "codex": "openai_trace",
    "responses": "openai_trace",
    "openai_trace": "openai_trace",
    "gemini": "gemini_trace",
    "vertex": "gemini_trace",
    "gemini_trace": "gemini_trace",
    "langgraph": "langgraph_trace",
    "langchain": "langgraph_trace",
    "langgraph_trace": "langgraph_trace",
    "otel": "otel_genai",
    "opentelemetry": "otel_genai",
    "langfuse": "otel_genai",
    "phoenix": "otel_genai",
    "otel_genai": "otel_genai",
}


def _sanitize_jsonl_line(line: str) -> str:
    """Strip multi-megabyte inline base64 data URIs on huge lines before JSON decoding."""
    if len(line) > 8192 and "data:image/" in line:
        return _BASE64_DATA_URI_RE.sub("data:image/png;base64,<omitted>", line)
    return line


def _strip_b64_data_uris_bytes(raw_bytes: bytes) -> bytes:
    """Strip multi-megabyte inline `data:image/...;base64,...` JSON string payloads at C bytes.find() speed."""
    marker = b"data:image/"
    idx = raw_bytes.find(marker)
    if idx < 0:
        return raw_bytes
    out = bytearray()
    pos = 0
    n = len(raw_bytes)
    while idx >= 0:
        b64_pos = raw_bytes.find(b";base64,", idx, idx + 64)
        if b64_pos < 0:
            out.extend(raw_bytes[pos : idx + len(marker)])
            pos = idx + len(marker)
            idx = raw_bytes.find(marker, pos)
            continue
        end_quote = raw_bytes.find(b'"', b64_pos + 8)
        if end_quote < 0:
            end_quote = n
        # Only strip when payload is actually large (>= 64 bytes of base64)
        if end_quote - (b64_pos + 8) >= 64:
            out.extend(raw_bytes[pos : b64_pos + 8])
            out.extend(b"<omitted>")
            pos = end_quote
        else:
            out.extend(raw_bytes[pos:end_quote])
            pos = end_quote
        idx = raw_bytes.find(marker, pos)
    out.extend(raw_bytes[pos:])
    return bytes(out)


def _decode_json_bytes_line(raw_bytes: bytes) -> Any:
    """Decode one JSONL line from raw UTF-8 bytes in C, stripping giant inline base64 data URIs when present."""
    if len(raw_bytes) > 8192 and b"data:image/" in raw_bytes:
        raw_bytes = _strip_b64_data_uris_bytes(raw_bytes)
    try:
        return json.loads(raw_bytes)
    except UnicodeDecodeError:
        return json.loads(raw_bytes.decode("utf-8", errors="replace"))


def _decode_file_streaming(path: Path) -> tuple[Any, list[dict[str, Any]]]:
    """Stream JSONL files via binary BufferedReader (C-speed memchr + zero TextIOWrapper overhead)."""
    with path.open("rb") as fh:
        first_line = b""
        for raw_line in fh:
            stripped = raw_line.strip()
            if stripped:
                if stripped.startswith(b"\xef\xbb\xbf"):
                    stripped = stripped[3:].lstrip()
                if stripped:
                    first_line = stripped
                    break
        if not first_line:
            return None, []

        first_obj: Any = None
        first_parsed = False
        try:
            first_obj = _decode_json_bytes_line(first_line)
            first_parsed = True
        except json.JSONDecodeError:
            first_parsed = False

        if first_parsed:
            next_line = b""
            for raw_line in fh:
                stripped = raw_line.strip()
                if stripped:
                    next_line = stripped
                    break
            if not next_line:
                if isinstance(first_obj, dict):
                    return first_obj, []
                if isinstance(first_obj, list):
                    return first_obj, [item for item in first_obj if isinstance(item, dict)]
                return first_obj, []

            lines: list[dict[str, Any]] = []
            if isinstance(first_obj, dict):
                lines.append(first_obj)
            try:
                second_obj = _decode_json_bytes_line(next_line)
                if isinstance(second_obj, dict):
                    lines.append(second_obj)
            except json.JSONDecodeError:
                pass
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = _decode_json_bytes_line(stripped)
                    if isinstance(obj, dict):
                        lines.append(obj)
                except json.JSONDecodeError:
                    continue
            return None, lines

        remainder = fh.read()
        full_text = (first_line + b"\n" + remainder).decode("utf-8-sig", errors="replace")
        return _decode_raw_text(full_text)


def _decode_raw_text(raw_text: str) -> tuple[Any, list[dict[str, Any]]]:
    """Decode either a single JSON document or newline-delimited JSONL records."""
    stripped = raw_text.strip()
    if not stripped:
        return None, []

    try:
        parsed = json.loads(_sanitize_jsonl_line(stripped))
        if isinstance(parsed, dict):
            return parsed, []
        if isinstance(parsed, list):
            dicts = [item for item in parsed if isinstance(item, dict)]
            return parsed, dicts
    except json.JSONDecodeError:
        pass

    lines: list[dict[str, Any]] = []
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(_sanitize_jsonl_line(line))
            if isinstance(obj, dict):
                lines.append(obj)
        except json.JSONDecodeError:
            continue
    return None, lines


def detect_adapter(data: Any, lines: list[dict[str, Any]]) -> TraceAdapter:
    """Select the highest-confidence adapter by structural signature scoring."""
    best_adapter: TraceAdapter = ADAPTERS["openai_trace"]
    best_score = -1.0
    for adapter in ADAPTERS.values():
        score = adapter.sniff(data, lines)
        if score > best_score:
            best_score = score
            best_adapter = adapter
    return best_adapter


def load_trace(
    source: Union[str, Path],
    *,
    format_hint: str = "auto",
    model_override: Optional[str] = None,
    is_raw_text: bool = False,
) -> ParsedTrace:
    """Load and normalize a trace file (streaming for JSONL) or raw JSON/JSONL string into ParsedTrace."""
    if is_raw_text:
        source_path = "<memory>"
        data, lines = _decode_raw_text(str(source))
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Trace file not found: {path}")
        source_path = str(path)
        data, lines = _decode_file_streaming(path)

    if data is None and not lines:
        raise ValueError(f"Unable to parse any valid JSON/JSONL records from {source_path}")

    canonical_fmt = FORMAT_ALIASES.get(format_hint.strip().lower())
    if canonical_fmt is None:
        raise ValueError(f"Unsupported format_hint={format_hint!r}. Choose from: {sorted(FORMAT_ALIASES.keys())}")

    adapter = detect_adapter(data, lines) if canonical_fmt == "auto" else ADAPTERS[canonical_fmt]
    return adapter.parse(data, lines, source_path=source_path, model_override=model_override)


__all__ = [
    "ADAPTERS",
    "AnthropicJsonlAdapter",
    "GeminiTraceAdapter",
    "LangGraphTraceAdapter",
    "OTelGenAIAdapter",
    "OpenAITraceAdapter",
    "ParsedTrace",
    "TraceAdapter",
    "detect_adapter",
    "load_trace",
]
