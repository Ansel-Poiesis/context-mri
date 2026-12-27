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
import re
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


# Stop at the exact URI boundary by scanning forward through valid base64 bytes
# (`A-Za-z0-9+/=`). Never skip over intermediate spans or jump to a quote/tail probe,
# so trailing instructions/JSON after >64 KiB images are always preserved verbatim.
_MIME_SUBTYPE_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.+-")
_MIME_SUBTYPE_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.+-")
_B64_BYTES = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
_SCAN_CHUNK_INITIAL = 4096
_SCAN_CHUNK_MAX = 524288

_CONVERSATION_KEYS = frozenset(
    {
        "role",
        "messages",
        "message",
        "input",
        "contents",
        "parts",
        "candidates",
        "spans",
        "resourceSpans",
        "observations",
        "channel_values",
        "payload",
    }
)


def _strip_b64_data_uris_bytes(raw_bytes: bytes, *, _first_idx: int = -1) -> bytes:
    """Strip inline `data:image/<subtype>;base64,<>=64 b64 bytes>` payloads without swallowing trailing text.

    Scans forward linearly from `base64,` in cache-friendly chunks (4 KiB -> 512 KiB) using C-speed
    `bytes.translate(None, _B64_BYTES)` + `bytes.find` (`memchr`) to stop at the exact first
    non-base64 byte (`"`, whitespace, newline, `\\`, `}`, `]`, CJK UTF-8 >= 0x80, etc.).
    Strictly O(N) total work and bounded transient memory even on 200 MB traces.
    """
    marker = b"data:image/"
    idx = _first_idx if _first_idx >= 0 else raw_bytes.find(marker)
    if idx < 0:
        return raw_bytes

    n = len(raw_bytes)
    out = bytearray()
    pos = 0

    while idx >= 0:
        subtype_start = idx + 11
        b64_pos = raw_bytes.find(b";base64,", subtype_start, subtype_start + 128)
        if b64_pos <= subtype_start or any(b not in _MIME_SUBTYPE_BYTES for b in raw_bytes[subtype_start:b64_pos]):
            out.extend(raw_bytes[pos:subtype_start])
            pos = subtype_start
            idx = raw_bytes.find(marker, pos)
            continue

        start = b64_pos + 8
        cur = start
        step = _SCAN_CHUNK_INITIAL
        end = n
        while cur < n:
            nxt = cur + step
            if nxt > n:
                nxt = n
            non_b64 = raw_bytes[cur:nxt].translate(None, _B64_BYTES)
            if non_b64:
                end = raw_bytes.find(non_b64[0], cur, nxt)
                break
            cur = nxt
            if step < _SCAN_CHUNK_MAX:
                step <<= 2

        if end - start >= 64:
            out.extend(raw_bytes[pos:start])
            out.extend(b"<omitted>")
            pos = end
        else:
            out.extend(raw_bytes[pos:start])
            pos = start
        idx = raw_bytes.find(marker, pos)

    out.extend(raw_bytes[pos:])
    return bytes(out)


def _strip_b64_data_uris_str(text: str, *, _first_idx: int = -1) -> str:
    """Exact linear forward-scanning string counterpart of `_strip_b64_data_uris_bytes`."""
    marker = "data:image/"
    idx = _first_idx if _first_idx >= 0 else text.find(marker)
    if idx < 0:
        return text

    n = len(text)
    out: list[str] = []
    pos = 0

    while idx >= 0:
        subtype_start = idx + 11
        b64_pos = text.find(";base64,", subtype_start, subtype_start + 128)
        if b64_pos <= subtype_start or any(c not in _MIME_SUBTYPE_CHARS for c in text[subtype_start:b64_pos]):
            out.append(text[pos:subtype_start])
            pos = subtype_start
            idx = text.find(marker, pos)
            continue

        start = b64_pos + 8
        cur = start
        step = _SCAN_CHUNK_INITIAL
        end = n
        while cur < n:
            nxt = cur + step
            if nxt > n:
                nxt = n
            # 1:1 char-to-byte projection: code points > 0xFF map to b'?' (not in _B64_BYTES),
            # so non_b64[0] is guaranteed to locate the exact first non-base64 char in text[cur:nxt].
            encoded = text[cur:nxt].encode("latin1", errors="replace")
            non_b64 = encoded.translate(None, _B64_BYTES)
            if non_b64:
                end = cur + encoded.find(non_b64[0])
                break
            cur = nxt
            if step < _SCAN_CHUNK_MAX:
                step <<= 2

        if end - start >= 64:
            out.append(text[pos:start])
            out.append("<omitted>")
            pos = end
        else:
            out.append(text[pos:start])
            pos = start
        idx = text.find(marker, pos)

    out.append(text[pos:])
    return "".join(out)


def _is_toxillm_event_only_log(data: Any, lines: list[dict[str, Any]]) -> bool:
    """Return True when payload is a pure ToxiLLM fault event log without conversation records."""
    samples: list[dict[str, Any]] = []
    if isinstance(data, dict):
        samples = [data]
    elif isinstance(data, list):
        samples = [item for item in data[:20] if isinstance(item, dict)]
    elif lines:
        samples = [rec for rec in lines[:20] if isinstance(rec, dict)]
    if not samples:
        return False

    event_hits = 0
    for rec in samples:
        if any(k in rec for k in _CONVERSATION_KEYS):
            return False
        if "event_id" in rec and ("fault_type" in rec or "rule_id" in rec):
            event_hits += 1
    return event_hits > 0 and event_hits * 2 >= len(samples)


def _sanitize_jsonl_line(line: str) -> str:
    if len(line) > 8192:
        idx = line.find("data:image/")
        if idx >= 0:
            return _strip_b64_data_uris_str(line, _first_idx=idx)
    return line


def _trim_jsonl_bytes(raw_line: bytes) -> bytes:
    """Avoid copying multi-megabyte JSONL lines just to strip trailing whitespace."""
    if not raw_line:
        return b""
    if len(raw_line) > 8192 and raw_line[0] in (123, 91):  # '{' or '['
        return raw_line
    return raw_line.strip()


def _decode_json_bytes_line(raw_bytes: bytes) -> Any:
    """Decode one JSONL line from raw UTF-8 bytes in C, stripping giant inline base64 data URIs when present."""
    if len(raw_bytes) > 8192:
        idx = raw_bytes.find(b"data:image/")
        if idx >= 0:
            raw_bytes = _strip_b64_data_uris_bytes(raw_bytes, _first_idx=idx)
    try:
        return json.loads(raw_bytes)
    except UnicodeDecodeError:
        return json.loads(raw_bytes.decode("utf-8", errors="replace"))


def _decode_file_streaming(path: Path) -> tuple[Any, list[dict[str, Any]]]:
    """Stream JSONL files via binary BufferedReader (C-speed memchr + zero TextIOWrapper overhead)."""
    with path.open("rb") as fh:
        first_line = b""
        for raw_line in fh:
            stripped = _trim_jsonl_bytes(raw_line)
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
                stripped = _trim_jsonl_bytes(raw_line)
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
                stripped = _trim_jsonl_bytes(raw_line)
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
    if not raw_text:
        return None, []
    if raw_text.startswith("\ufeff"):
        raw_text = raw_text[1:]

    # Fast line-first path mirrors `_decode_file_streaming` so multi-line JSONL traces
    # with giant inline images are never sanitized or copied twice, while single-line
    # inputs with a trailing newline avoid copying the entire buffer via `splitlines()`.
    nl_pos = raw_text.find("\n")
    if (nl_pos >= 0 and nl_pos < len(raw_text) - 1) or (nl_pos < 0 and "\r" in raw_text):
        raw_lines = raw_text.splitlines()
        first_idx = -1
        first_line = ""
        for i, candidate in enumerate(raw_lines):
            if candidate and not candidate.isspace():
                first_idx = i
                first_line = candidate if (len(candidate) > 8192 and candidate[0] in "{[") else candidate.strip()
                break
        if first_idx < 0:
            return None, []

        first_obj: Any = None
        first_parsed = False
        try:
            first_obj = json.loads(_sanitize_jsonl_line(first_line))
            first_parsed = True
        except json.JSONDecodeError:
            first_parsed = False

        if first_parsed:
            rest = [
                ln if (len(ln) > 8192 and ln[0] in "{[") else ln.strip()
                for ln in raw_lines[first_idx + 1 :]
                if ln and not ln.isspace()
            ]
            if not rest:
                if isinstance(first_obj, dict):
                    return first_obj, []
                if isinstance(first_obj, list):
                    return first_obj, [item for item in first_obj if isinstance(item, dict)]
                return first_obj, []

            lines: list[dict[str, Any]] = []
            if isinstance(first_obj, dict):
                lines.append(first_obj)
            for line in rest:
                try:
                    obj = json.loads(_sanitize_jsonl_line(line))
                    if isinstance(obj, dict):
                        lines.append(obj)
                except json.JSONDecodeError:
                    continue
            return None, lines

    stripped = raw_text if (len(raw_text) > 8192 and raw_text[0] in "{[") else raw_text.strip()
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

    lines = []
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
    best_score = 0.0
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

    if canonical_fmt == "auto" and _is_toxillm_event_only_log(data, lines):
        raise ValueError(
            f"Detected ToxiLLM fault event-only log without conversation turns in {source_path}. "
            "Provide the companion conversation trace (e.g. chaos_attack_trace.v1.jsonl) instead."
        )

    # A lone chat message or JSONL envelope is valid JSON too. Route it through
    # the same sniffing and parsing path as a multi-record transcript.
    if isinstance(data, dict) and ("role" in data or ("type" in data and ("message" in data or "payload" in data))):
        data, lines = None, [data]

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
