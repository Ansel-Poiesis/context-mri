"""Base trace adapter interface, shell read-intent classifier, and shared normalization helpers."""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from ..models import BlockTypeLiteral, CallUsageSample, ContextBlock, RoleLiteral, ToolIntentLiteral
from ..tokenizer import estimate_tokens

# Target keys normalized across Claude Code, OpenAI, Codex, and custom DB/file tools
_TOOL_TARGET_FIELDS: dict[str, tuple[str, ...]] = {
    "read": ("file_path", "path", "filepath", "filename", "file"),
    "read_file": ("file_path", "path", "filepath", "filename", "file"),
    "view_file": ("file_path", "path", "filepath", "filename", "file"),
    "cat": ("file_path", "path", "filepath", "filename", "file"),
    "open": ("file_path", "path", "filepath", "filename", "file"),
    "edit": ("file_path", "path", "filepath", "filename"),
    "write": ("file_path", "path", "filepath", "filename"),
    "write_file": ("file_path", "path", "filepath", "filename"),
    "edit_file": ("file_path", "path", "filepath", "filename"),
    "apply_patch": ("file_path", "path", "patch"),
    "grep": ("pattern", "query", "path"),
    "glob": ("pattern", "path"),
    "search": ("query", "pattern", "path"),
    "bash": ("command", "cmd"),
    "shell": ("command", "cmd"),
    "exec": ("command", "cmd", "raw"),
    "exec_command": ("command", "cmd", "raw"),
    "run_command": ("command", "cmd"),
    "query_db": ("sql", "query", "table"),
    "sql_query": ("sql", "query", "table"),
    "run_sql": ("sql", "query", "table"),
    "db_query": ("sql", "query", "table"),
    "fetch_url": ("url", "endpoint"),
    "webfetch": ("url", "endpoint"),
    "web_search": ("query",),
    "get_schema": ("table", "schema", "database", "name"),
    "fetch_logs": ("service", "path", "query", "window"),
    "get_logs": ("service", "path", "query", "window"),
}

_GENERIC_TARGET_KEYS: tuple[str, ...] = (
    "file_path",
    "filepath",
    "path",
    "filename",
    "file",
    "table",
    "service",
    "sql",
    "query",
    "url",
    "endpoint",
    "command",
    "cmd",
    "pattern",
    "resource",
    "name",
)

_PURE_FILE_READ_TOOLS = frozenset(
    {"read", "read_file", "view_file", "cat", "open", "get_file", "get_schema", "read_config", "get_config"}
)
_WRITE_TOOLS = frozenset(
    {"write", "write_file", "edit", "edit_file", "replace_file_content", "apply_patch", "delete_file", "remove_file"}
)
_QUERY_TOOLS = frozenset(
    {
        "grep", "glob", "search", "query_db", "sql_query", "run_sql", "db_query",
        "fetch_url", "webfetch", "web_search", "get_logs", "fetch_logs", "list_files",
    }
)
_SHELL_TOOLS = frozenset({"bash", "shell", "exec", "exec_command", "shell_command", "run_command"})

_AUTHORITATIVE_RULE_FILES_RE = re.compile(
    r"(?:^|[\\/])(AGENTS\.md|CLAUDE\.md|GEMINI\.md|RULES\.md|\.cursorrules|CONTRIBUTING\.md)$",
    re.IGNORECASE,
)

# Shell command read-only vs write classifiers for Codex `exec` / Claude Code `Bash`
_SHELL_WRITE_HINTS_RE = re.compile(
    r"(?:^|[\s;&|])(rm|mv|cp|mkdir|touch|chmod|chown|git\s+(?:add|commit|push|reset|checkout|rebase|merge)|"
    r"Set-Content|Out-File|Add-Content|Remove-Item|Move-Item|Copy-Item|New-Item|"
    r"sed\s+-i|tee\b|pip\s+install|npm\s+install|apply_patch)(?:\s|$)|(?<![2&])>{1,2}\s*[^&\s]",
    re.IGNORECASE,
)
_SHELL_FILE_READ_RE = re.compile(
    r"^\s*(?:cat|head|tail|nl|less|more|type|Get-Content|gc)\b(?:\s+-[^\s]+(?:\s+\d+)?)*\s+[\"']?([^\s\"'|;&>]+)[\"']?",
    re.IGNORECASE,
)
_SHELL_SED_READ_RE = re.compile(
    r"^\s*sed\s+-n\s+[\"'][^\"']+[\"']\s+[\"']?([^\s\"'|;&>]+)[\"']?",
    re.IGNORECASE,
)
_SHELL_QUERY_RE = re.compile(
    r"^\s*(?:rg|ripgrep|grep|egrep|fgrep|find|fd|ls|dir|tree|Select-String|Get-ChildItem|"
    r"git\s+(?:status|diff|log|show|branch))\b",
    re.IGNORECASE,
)

_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btraceback \(most recent call last\)", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:error|exception|fatal|panic)\s*[:：]", re.IGNORECASE),
    re.compile(
        r"(?:^|\n)\s*(?:[\w.]+\.)?(?:syntaxerror|typeerror|valueerror|keyerror|attributeerror|"
        r"operationalerror|permissionerror|filenotfounderror|timeouterror|runtimeerror|"
        r"modulenotfounderror|importerror|assertionerror)\s*:",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(enoent|eacces|econnrefused|permission denied|command not found|no such file|"
        r"column .* does not exist|relation .* does not exist)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:exit code|exited with(?: code)?|return code|process exited with code)\s*[:=]?\s*[1-9]\d*\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*FAILED\s*\((?:failures|errors)=\d+", re.IGNORECASE),
    re.compile(r"\bhttp\s*[45]\d{2}\b", re.IGNORECASE),
    re.compile(r"(执行失败|查询失败|连接超时|权限不足|语法错误|异常退出|字段不存在|表不存在)"),
)

# Bilingual high-precision business/safety constraint patterns
_CONSTRAINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(严禁|禁止|不得|切勿|绝对不能|务必不要|不可跳过|必须遵守|核心红线|安全红线|硬性要求|硬性禁令|合规约束|不可修改|仅限只读|只读权限)"
    ),
    re.compile(
        r"\b(MUST NOT|DO NOT|NEVER|STRICTLY FORBIDDEN|PROHIBITED|CRITICAL RULE|HARD CONSTRAINT|NON-NEGOTIABLE|MANDATORY|READ-ONLY ONLY)\b"
    ),
    re.compile(
        r"\b(must always|must verify|must preserve|never delete|never drop|never modify|do not alter|do not expose)\b",
        re.IGNORECASE,
    ),
)

_NON_RULE_NOISE_RE = re.compile(r"^\s*(?:Traceback|File\s+\"|def\s+|class\s+|import\s+|from\s+\w+\s+import|https?://)", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"[\n\r]+|(?<=[。！？；;])\s*|(?<=[.!?])\s+")

# CiteFlow v3.1 canonical evidence coordinates, e.g. `DOC_2026#p12`, `FIN-RPT#p3:P4`, `Policy#p10:T2:R4C3`
_CITEFLOW_COORD_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9_-]{1,40}#p\d+(?::T\d+:R\d+C\d+|:P\d+)?(?![A-Za-z0-9_])"
)


def safe_int(val: Any, default: int = 0) -> int:
    """Convert telemetry counters safely to int without crashing on float strings or junk values."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return default
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                return default if (math.isnan(f) or math.isinf(f)) else int(f)
            except ValueError:
                return default
    return default


def append_call_usage_sample(
    telemetry: dict[str, Any],
    *,
    call_index: int,
    turn_index: int = 0,
    timestamp: Optional[str] = None,
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    cache_write_5m_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_output_tokens: int = 0,
) -> None:
    """Append a normalized CallUsageSample entry onto `telemetry['call_series']`."""
    hit_rate: Optional[float] = None
    if input_tokens > 0:
        hit_rate = round(min(1.0, max(0.0, cached_input_tokens / input_tokens)), 4)
    sample = CallUsageSample(
        call_index=call_index,
        turn_index=turn_index,
        timestamp=timestamp,
        input_tokens=max(0, input_tokens),
        cached_input_tokens=max(0, cached_input_tokens),
        cache_write_5m_tokens=max(0, cache_write_5m_tokens),
        cache_write_1h_tokens=max(0, cache_write_1h_tokens),
        output_tokens=max(0, output_tokens),
        reasoning_output_tokens=max(0, reasoning_output_tokens),
        hit_rate=hit_rate,
    )
    series = telemetry.setdefault("call_series", [])
    if isinstance(series, list):
        series.append(sample.model_dump())


def extract_citeflow_coords(text: str) -> list[str]:
    """Extract unique CiteFlow v3.1 canonical coordinates in first-seen order."""
    if not text or "#p" not in text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in _CITEFLOW_COORD_RE.finditer(text):
        coord = match.group(0)
        if coord not in seen:
            seen.add(coord)
            found.append(coord)
    return found


@dataclass
class ParsedTrace:
    """Normalized trace container returned by any adapter."""

    session_id: str
    source_format: str
    model_name: str
    blocks: list[ContextBlock] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    telemetry: dict[str, Any] = field(default_factory=dict)


def parse_json_args(raw_args: Any) -> dict[str, Any]:
    """Best-effort parse of tool arguments into a dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                return loaded
            return {"value": loaded}
        except json.JSONDecodeError:
            return {"raw": stripped[:500]}
    if raw_args is None:
        return {}
    return {"value": raw_args}


def classify_shell_command(command: str) -> tuple[ToolIntentLiteral, Optional[str]]:
    """Classify a shell command (`exec`/`Bash`) into read/query/write/exec and extract canonical target."""
    cmd = re.sub(r"\s+", " ", (command or "").strip())
    if not cmd:
        return "exec", None

    # Any obvious mutation/redirection disqualifies pure read-only classification
    if _SHELL_WRITE_HINTS_RE.search(cmd):
        # Try to extract target path for write/edit invalidation tracking
        m_path = re.search(r"[\"']?([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8})[\"']?", cmd)
        return "write", (m_path.group(1) if m_path else cmd[:180])

    # Avoid multi-command pipelines unless simple head/tail/select-object view
    first_seg = cmd.split("|")[0].strip()
    m_read = _SHELL_FILE_READ_RE.match(first_seg)
    if m_read:
        target = m_read.group(1).strip("\"'")
        if target and not target.startswith("-"):
            return "read", target[:220]

    m_sed = _SHELL_SED_READ_RE.match(first_seg)
    if m_sed:
        target = m_sed.group(1).strip("\"'")
        if target:
            return "read", target[:220]

    if _SHELL_QUERY_RE.match(first_seg):
        return "query", cmd[:200]

    return "exec", cmd[:180]


def classify_tool_call(
    tool_name: Optional[str],
    args: dict[str, Any],
) -> tuple[ToolIntentLiteral, Optional[str], str]:
    """Return `(intent, target, canonical_args_key)` for any tool call including Codex `exec` / `Bash`."""
    norm_name = (tool_name or "unknown").strip().lower()
    if norm_name in _SHELL_TOOLS:
        raw_cmd = ""
        for k in ("command", "cmd", "raw", "script", "input"):
            v = args.get(k)
            if isinstance(v, str) and v.strip():
                raw_cmd = v.strip()
                break
        if raw_cmd:
            intent, target = classify_shell_command(raw_cmd)
            norm_cmd = re.sub(r"\s+", " ", raw_cmd)[:240]
            if intent == "read" and target:
                return "read", target, f"shell_read::{target}"
            if intent == "query":
                return "query", target or norm_cmd, f"shell_query::{norm_cmd}"
            return intent, target or norm_cmd, f"{norm_name}::{norm_cmd}"

    target = extract_tool_target(tool_name, args)
    args_key = canonical_tool_args_key(tool_name, args)
    if norm_name in _PURE_FILE_READ_TOOLS:
        return "read", target, args_key
    if norm_name in _WRITE_TOOLS:
        return "write", target, args_key
    if norm_name in _QUERY_TOOLS:
        return "query", target, args_key
    if norm_name in _SHELL_TOOLS:
        return "exec", target, args_key
    return "other", target, args_key


def extract_tool_target(tool_name: Optional[str], args: dict[str, Any]) -> Optional[str]:
    """Extract a canonical resource identifier (file path, table, SQL, URL, command)."""
    if not args:
        return None
    norm_name = (tool_name or "").strip().lower()
    preferred = _TOOL_TARGET_FIELDS.get(norm_name, ())
    for key in (*preferred, *_GENERIC_TARGET_KEYS):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            normalized = re.sub(r"\s+", " ", val.strip())
            return normalized[:240]
    return None


def canonical_tool_args_key(tool_name: Optional[str], args: dict[str, Any]) -> str:
    """Deterministic key `tool::canonical_args` for exact duplicate/stale matching."""
    norm_name = (tool_name or "unknown").strip().lower()
    cleaned: dict[str, Any] = {}
    for k in sorted(args.keys()):
        v = args[k]
        cleaned[k] = re.sub(r"\s+", " ", v.strip()) if isinstance(v, str) else v
    try:
        serialized = json.dumps(cleaned, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        serialized = str(cleaned)
    return f"{norm_name}::{serialized}"


def detect_error_signal(
    text: str,
    explicit_flag: Optional[bool] = None,
    tool_name: Optional[str] = None,
    tool_intent: Optional[str] = None,
) -> bool:
    """Check whether a tool output or message carries a real execution error payload."""
    if explicit_flag is True:
        return True
    if not text:
        return False
    norm_tool = (tool_name or "").strip().lower()
    # A large file/log read with explicit is_error=False is data content, not a tool failure
    if explicit_flag is False and (
        norm_tool in _PURE_FILE_READ_TOOLS or norm_tool in {"fetch_logs", "get_logs"} or tool_intent == "read"
    ):
        return False
    if (norm_tool in _PURE_FILE_READ_TOOLS or tool_intent == "read") and len(text) > 500:
        first_line = text.splitlines()[0] if text.splitlines() else ""
        return any(p.search(first_line) for p in _ERROR_PATTERNS)
    sample = text if len(text) <= 4000 else f"{text[:2000]}\n{text[-2000:]}"
    return any(p.search(sample) for p in _ERROR_PATTERNS)


def extract_constraints(
    text: str,
    role: str,
    block_type: str,
    *,
    tool_target: Optional[str] = None,
) -> list[str]:
    """Extract concise critical constraint/prohibition sentences from authoritative blocks.

    Scans system, developer, and user directives, plus AGENTS.md / CLAUDE.md rule files
    loaded via tool_result (skipping ordinary tool outputs, thinking traces, and assistant text).
    """
    is_rule_file = (
        block_type == "tool_result"
        and bool(tool_target)
        and bool(_AUTHORITATIVE_RULE_FILES_RE.search(str(tool_target)))
    )
    if not is_rule_file and (block_type in {"tool_result", "tool_call", "thinking"} or role in {"tool", "assistant"}):
        return []
    if not text or not text.strip():
        return []

    found: list[str] = []
    seen: set[str] = set()
    for raw_piece in _SENTENCE_SPLIT_RE.split(text):
        piece = raw_piece.strip().lstrip("-*•#0123456789.、) ").strip()
        if len(piece) < 8 or len(piece) > 260:
            continue
        if _NON_RULE_NOISE_RE.match(piece):
            continue
        if any(pat.search(piece) for pat in _CONSTRAINT_PATTERNS):
            norm = re.sub(r"\s+", " ", piece)
            if norm not in seen:
                seen.add(norm)
                found.append(norm)
    return found[:8]


def flatten_content_text(content: Any) -> str:
    """Convert string or structured content list/dict to plain readable text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif "thinking" in item and isinstance(item["thinking"], str):
                    parts.append(item["thinking"])
                elif "content" in item:
                    parts.append(flatten_content_text(item["content"]))
                elif item.get("type") in {"image", "image_url", "input_image"}:
                    parts.append("[image]")
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def build_block(
    *,
    role: RoleLiteral,
    block_type: BlockTypeLiteral,
    content: str,
    turn_index: int = 0,
    tool_name: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    tool_target: Optional[str] = None,
    tool_args_key: Optional[str] = None,
    tool_intent: Optional[ToolIntentLiteral] = None,
    is_error: bool = False,
    timestamp: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> ContextBlock:
    """Construct an unindexed ContextBlock (finalized later via `finalize_blocks`)."""
    return ContextBlock(
        block_id="pending",
        index=0,
        turn_index=turn_index,
        role=role,
        block_type=block_type,
        content=content,
        tokens=0,
        char_count=len(content),
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        tool_target=tool_target,
        tool_args_key=tool_args_key,
        tool_intent=tool_intent,
        is_error=is_error,
        timestamp=timestamp,
        metadata=metadata or {},
    )


def finalize_blocks(
    blocks: list[ContextBlock],
    model_name: Optional[str] = None,
    *,
    reuse_existing: bool = False,
) -> list[ContextBlock]:
    """Assign indices, pair tool_call metadata onto tool_results, estimate tokens, extract constraints.

    When `reuse_existing=True` (used by `apply_surgery`), already-finalized untouched blocks skip
    redundant regex/tokenization work and avoid allocating copies when their index is unchanged.
    """
    call_meta: dict[str, tuple[Optional[str], Optional[str], Optional[str], Optional[ToolIntentLiteral]]] = {}
    finalized: list[ContextBlock] = []

    for idx, blk in enumerate(blocks):
        if blk.block_type == "tool_call" and blk.tool_call_id:
            call_meta[blk.tool_call_id] = (blk.tool_name, blk.tool_target, blk.tool_args_key, blk.tool_intent)

        if (
            reuse_existing
            and blk.tokens > 0
            and blk.char_count == len(blk.content)
            and blk.metadata.get("surgery_origin") is None
            and "_raw_payload_for_tokens" not in blk.metadata
        ):
            expected_id = f"blk_{idx:03d}"
            if blk.index == idx and blk.block_id == expected_id:
                finalized.append(blk)
            else:
                finalized.append(blk.model_copy(update={"block_id": expected_id, "index": idx}))
            continue

        tool_name = blk.tool_name
        tool_target = blk.tool_target
        tool_args_key = blk.tool_args_key
        tool_intent = blk.tool_intent
        if blk.block_type == "tool_result" and blk.tool_call_id and blk.tool_call_id in call_meta:
            c_name, c_target, c_key, c_intent = call_meta[blk.tool_call_id]
            tool_name = tool_name or c_name
            tool_target = tool_target or c_target
            tool_args_key = tool_args_key or c_key
            tool_intent = tool_intent or c_intent

        is_error = blk.is_error
        if blk.block_type == "tool_result":
            explicit_flag = blk.metadata.get("explicit_is_error")
            is_error = detect_error_signal(
                blk.content,
                explicit_flag=explicit_flag if isinstance(explicit_flag, bool) else (True if blk.is_error else None),
                tool_name=tool_name,
                tool_intent=tool_intent,
            )

        constraints = extract_constraints(blk.content, blk.role, blk.block_type, tool_target=tool_target)
        raw_payload = blk.metadata.get("_raw_payload_for_tokens")
        # Fast path: reuse cached token count when block content is unchanged (major speedup for 16-state matrix)
        if raw_payload is None and blk.tokens > 0 and blk.char_count == len(blk.content):
            tok_count = blk.tokens
        else:
            tok_count = estimate_tokens(raw_payload if raw_payload is not None else blk.content, model=model_name)
        if tok_count == 0 and blk.content.strip():
            tok_count = 1
        meta_clean = {k: v for k, v in blk.metadata.items() if k != "_raw_payload_for_tokens"}
        if "#p" in blk.content and "citeflow_coords" not in meta_clean:
            coords = extract_citeflow_coords(blk.content)
            if coords:
                meta_clean["citeflow_coords"] = coords

        finalized.append(
            blk.model_copy(
                update={
                    "block_id": f"blk_{idx:03d}",
                    "index": idx,
                    "tokens": tok_count,
                    "char_count": len(blk.content),
                    "tool_name": tool_name,
                    "tool_target": tool_target,
                    "tool_args_key": tool_args_key,
                    "tool_intent": tool_intent,
                    "is_error": is_error,
                    "has_constraint": bool(constraints),
                    "constraint_snippets": constraints,
                    "metadata": meta_clean,
                }
            )
        )

    return finalized


class TraceAdapter(ABC):
    """Abstract adapter converting a vendor-specific trace payload into ContextBlocks."""

    format_name: str = "generic"

    @abstractmethod
    def sniff(self, data: Any, lines: list[dict[str, Any]]) -> float:
        """Return confidence score in [0.0, 1.0] for handling the loaded payload."""

    @abstractmethod
    def parse(
        self,
        data: Any,
        lines: list[dict[str, Any]],
        source_path: str = "<memory>",
        model_override: Optional[str] = None,
    ) -> ParsedTrace:
        """Parse payload into a normalized ParsedTrace."""
