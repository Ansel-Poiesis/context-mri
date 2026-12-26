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


# Stop at the URI boundary. Finding the next JSON quote would discard inline
# instructions and could mistake an escaped quote for the end of the string.
_MIME_SUBTYPE_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.+-")
_MIME_SUBTYPE_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.+-")
_B64_BYTES = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
_B64_STR_DELETE_MAP = {ord(c): None for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="}
_NON_B64_BYTES_RE = re.compile(rb"[^A-Za-z0-9+/=]")
_NON_B64_STR_RE = re.compile(r"[^A-Za-z0-9+/=]")
_EXACT_SCAN_THRESHOLD = 65536
_TAIL_PROBE_INITIAL = 4096
_TAIL_PROBE_MAX = 65536


def _strip_b64_data_uris_bytes(raw_bytes: bytes, *, _first_idx: int = -1) -> bytes:
    """Strip inline `data:image/<subtype>;base64,<>=64 b64 bytes>` payloads without swallowing trailing text.

    Uses monotonic single-byte `bytes.find` (C `memchr`) cursors for structural delimiters
    (`"`, `\\`, `:`) so multi-image lines remain strictly O(N), exact regex scanning for
    spans <= 64 KiB, and exponential tail rollback for immediate non-escaped trailing text
    (e.g. Markdown `)`, CJK characters, or prose) on multi-megabyte payloads.
    """
    marker = b"data:image/"
    idx = _first_idx if _first_idx >= 0 else raw_bytes.find(marker)
    if idx < 0:
        return raw_bytes

    n = len(raw_bytes)
    out = bytearray()
    pos = 0

    # Monotonic single-byte memchr cursors: (hit, scanned_to) invariants guarantee O(N) total scan.
    q_hit = -1
    bs_hit = -1
    bs_scan = 0
    col_hit = -1
    col_scan = 0

    while idx >= 0:
        subtype_start = idx + 11
        b64_pos = raw_bytes.find(b";base64,", subtype_start, subtype_start + 128)
        if b64_pos <= subtype_start or any(b not in _MIME_SUBTYPE_BYTES for b in raw_bytes[subtype_start:b64_pos]):
            out.extend(raw_bytes[pos:subtype_start])
            pos = subtype_start
            idx = raw_bytes.find(marker, pos)
            continue

        start = b64_pos + 8

        # 1. Next quote '"' (or raw newline if unquoted)
        if q_hit < start:
            q_hit = raw_bytes.find(b'"', start)
            if q_hit < 0:
                q_hit = n
        end = q_hit
        if end == n:
            nl = raw_bytes.find(b"\n", start, end)
            if nl >= 0:
                end = nl

        # 2. Next backslash '\' (stops at JSON escapes: \n, \r, \t, \", \\, \uXXXX)
        if end - start >= 64:
            if bs_hit >= start:
                if bs_hit < end:
                    end = bs_hit
            else:
                sf = start if start > bs_scan else bs_scan
                if sf < end:
                    found = raw_bytes.find(b"\\", sf, end)
                    if found >= 0:
                        bs_hit = found
                        bs_scan = found + 1
                        end = found
                    else:
                        bs_hit = -1
                        bs_scan = end

        # 3. Next colon ':' (stops before any subsequent data:image/ or URI/JSON key)
        if end - start >= 64:
            if col_hit >= start:
                if col_hit < end:
                    end = col_hit
            else:
                sf = start if start > col_scan else col_scan
                if sf < end:
                    found = raw_bytes.find(b":", sf, end)
                    if found >= 0:
                        col_hit = found
                        col_scan = found + 1
                        end = found
                    else:
                        col_hit = -1
                        col_scan = end

        span = end - start
        if span >= 64:
            if span <= _EXACT_SCAN_THRESHOLD:
                m = _NON_B64_BYTES_RE.search(raw_bytes, start, end)
                if m is not None:
                    end = m.start()
            else:
                # Exact tail verification + exponential rollback for non-escaped trailing text
                win = _TAIL_PROBE_INITIAL
                probe_end = end
                bad_start = -1
                while probe_end > start:
                    probe_start = max(start, probe_end - win)
                    if raw_bytes[probe_start:probe_end].translate(None, _B64_BYTES):
                        bad_start = probe_start
                        probe_end = probe_start
                        win = min(win * 2, _TAIL_PROBE_MAX)
                    else:
                        break
                if bad_start >= 0:
                    m = _NON_B64_BYTES_RE.search(raw_bytes, bad_start, end)
                    if m is not None:
                        end = m.start()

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
    """Zero-encode string counterpart of `_strip_b64_data_uris_bytes` for in-memory traces."""
    marker = "data:image/"
    idx = _first_idx if _first_idx >= 0 else text.find(marker)
    if idx < 0:
        return text

    n = len(text)
    out: list[str] = []
    pos = 0

    q_hit = -1
    bs_hit = -1
    bs_scan = 0
    col_hit = -1
    col_scan = 0

    while idx >= 0:
        subtype_start = idx + 11
        b64_pos = text.find(";base64,", subtype_start, subtype_start + 128)
        if b64_pos <= subtype_start or any(c not in _MIME_SUBTYPE_CHARS for c in text[subtype_start:b64_pos]):
            out.append(text[pos:subtype_start])
            pos = subtype_start
            idx = text.find(marker, pos)
            continue

        start = b64_pos + 8

        if q_hit < start:
            q_hit = text.find('"', start)
            if q_hit < 0:
                q_hit = n
        end = q_hit
        if end == n:
            nl = text.find("\n", start, end)
            if nl >= 0:
                end = nl

        if end - start >= 64:
            if bs_hit >= start:
                if bs_hit < end:
                    end = bs_hit
            else:
                sf = start if start > bs_scan else bs_scan
                if sf < end:
                    found = text.find("\\", sf, end)
                    if found >= 0:
                        bs_hit = found
                        bs_scan = found + 1
                        end = found
                    else:
                        bs_hit = -1
                        bs_scan = end

        if end - start >= 64:
            if col_hit >= start:
                if col_hit < end:
                    end = col_hit
            else:
                sf = start if start > col_scan else col_scan
                if sf < end:
                    found = text.find(":", sf, end)
                    if found >= 0:
                        col_hit = found
                        col_scan = found + 1
                        end = found
                    else:
                        col_hit = -1
                        col_scan = end

        span = end - start
        if span >= 64:
            if span <= _EXACT_SCAN_THRESHOLD:
                m = _NON_B64_STR_RE.search(text, start, end)
                if m is not None:
                    end = m.start()
            else:
                win = _TAIL_PROBE_INITIAL
                probe_end = end
                bad_start = -1
                while probe_end > start:
                    probe_start = max(start, probe_end - win)
                    if text[probe_start:probe_end].translate(_B64_STR_DELETE_MAP):
                        bad_start = probe_start
                        probe_end = probe_start
                        win = min(win * 2, _TAIL_PROBE_MAX)
                    else:
                        break
                if bad_start >= 0:
                    m = _NON_B64_STR_RE.search(text, bad_start, end)
                    if m is not None:
                        end = m.start()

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

    # A lone chat message or JSONL envelope is valid JSON too. Route it through
    # the same sniffing and parsing path as a multi-record transcript.
    if isinstance(data, dict) and ("role" in data or ("type" in data and ("message" in data or "payload" in data))):
        data, lines = None, [data]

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
