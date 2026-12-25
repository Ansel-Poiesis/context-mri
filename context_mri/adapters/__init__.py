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


def _decode_raw_text(raw_text: str) -> tuple[Any, list[dict[str, Any]]]:
    """Decode either a single JSON document or newline-delimited JSONL records."""
    stripped = raw_text.strip()
    if not stripped:
        return None, []

    try:
        parsed = json.loads(stripped)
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
            obj = json.loads(line)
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
    """Load and normalize a trace file (or raw JSON/JSONL string) into ParsedTrace."""
    if is_raw_text:
        raw_text = str(source)
        source_path = "<memory>"
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Trace file not found: {path}")
        raw_text = path.read_text(encoding="utf-8-sig")
        source_path = str(path)

    data, lines = _decode_raw_text(raw_text)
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
