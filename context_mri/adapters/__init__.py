"""Unified trace loader with automatic multi-format sniffing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from .anthropic_jsonl import AnthropicJsonlAdapter
from .base import ParsedTrace, TraceAdapter
from .langgraph_trace import LangGraphTraceAdapter
from .openai_trace import OpenAITraceAdapter

ADAPTERS: dict[str, TraceAdapter] = {
    "anthropic_jsonl": AnthropicJsonlAdapter(),
    "openai_trace": OpenAITraceAdapter(),
    "langgraph_trace": LangGraphTraceAdapter(),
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
    "langgraph": "langgraph_trace",
    "langchain": "langgraph_trace",
    "langgraph_trace": "langgraph_trace",
}


def _decode_raw_text(raw_text: str) -> tuple[Any, list[dict[str, Any]]]:
    """Decode either a single JSON document or newline-delimited JSONL records."""
    stripped = raw_text.strip()
    if not stripped:
        return None, []

    # Try full JSON document first
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, []
        if isinstance(parsed, list):
            dicts = [item for item in parsed if isinstance(item, dict)]
            return parsed, dicts
    except json.JSONDecodeError:
        pass

    # Fall back to JSONL line-by-line decoding (tolerant of trailing partial/blank lines)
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
    "LangGraphTraceAdapter",
    "OpenAITraceAdapter",
    "ParsedTrace",
    "TraceAdapter",
    "detect_adapter",
    "load_trace",
]
