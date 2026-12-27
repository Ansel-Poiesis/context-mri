"""Zero-trust 8-channel secret/PII redactor, AST ReDoS guard, symlink-safe sandbox, and safe Markdown helpers."""

from __future__ import annotations

import functools
import os
import re
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

try:
    import re._parser as _re_parser  # type: ignore[import-not-found]
except ImportError:  # Python 3.10 fallback
    import sre_parse as _re_parser  # type: ignore[no-redef]

from .models import (
    ChaosCorrelationSummary,
    ContextBlock,
    MRIScanReport,
    PathologyFinding,
    SurgeryAction,
    SurgeryResult,
    TraceTreeNode,
    TraceTreeSummary,
)

# ---------------------------------------------------------------------------
# Sensitive Key Taxonomy & 22+ Idempotent Secret / PII / Path Rules
# ---------------------------------------------------------------------------

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "client_secret",
        "api_key",
        "apikey",
        "x_api_key",
        "x_goog_api_key",
        "anthropic_api_key",
        "openai_api_key",
        "x_auth_token",
        "x_control_token",
        "control_token",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "session_token",
        "private_key",
        "authorization",
        "cookie",
        "set_cookie",
        "database_url",
        "db_password",
        "dsn",
        "connection_string",
        "bearer",
    }
)

_SENSITIVE_KEY_SUFFIXES = (
    "_password",
    "_passwd",
    "_secret",
    "_token",
    "_api_key",
    "_apikey",
    "_private_key",
    "_access_key",
    "_auth_token",
)

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "auth",
        "sig",
        "signature",
        "password",
        "secret",
    }
)

_KV_NAME_ALT = (
    r"password|passwd|pwd|secret|client_secret|api_key|apikey|x[-_]api[-_]key|"
    r"x[-_]goog[-_]api[-_]key|x[-_]auth[-_]token|access_token|refresh_token|"
    r"auth_token|private_key|authorization|cookie|set[-_]cookie|db_password|dsn|database_url"
)

_ALREADY_MASKED_RE = re.compile(r"^\[REDACTED_[A-Z0-9_]+\]$")

_RULES: list[tuple[str, re.Pattern[str], Any]] = [
    (
        "private_key_block",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "private_key_partial",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "url_credentials",
        re.compile(
            r"(?i)\b((?:https?|wss?|postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqps?)://[^:\s/\"'@]+:)(?!\[REDACTED_)([^@\s/\"']+)(@)"
        ),
        lambda m: f"{m.group(1)}[REDACTED_PASSWORD]{m.group(3)}",
    ),
    # Provider tokens — negative lookbehind avoids `\b` bypass on underscore-prefixed IDs (e.g. `call_ghp_...`)
    (
        "anthropic_key",
        re.compile(r"(?<![A-Za-z0-9-])sk-ant-(?:api\d+-|oat\d+-|sid\d+-)?[A-Za-z0-9_-]{12,}"),
        "[REDACTED_API_KEY]",
    ),
    (
        "openai_key",
        re.compile(r"(?<![A-Za-z0-9-])sk-(?:proj|svcacct|live|test)-[A-Za-z0-9_-]{12,}"),
        "[REDACTED_API_KEY]",
    ),
    (
        "stripe_key",
        re.compile(r"(?<![A-Za-z0-9-])(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),
        "[REDACTED_API_KEY]",
    ),
    (
        "openai_legacy_key",
        re.compile(r"(?<![A-Za-z0-9-])sk-[A-Za-z0-9]{20,}"),
        "[REDACTED_API_KEY]",
    ),
    (
        "huggingface_token",
        re.compile(r"(?<![A-Za-z0-9-])hf_[A-Za-z0-9]{20,}"),
        "[REDACTED_API_KEY]",
    ),
    (
        "aws_access_key",
        re.compile(r"(?<![A-Za-z0-9-])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "google_api_key",
        re.compile(r"(?<![A-Za-z0-9-])AIza[0-9A-Za-z_-]{30,}"),
        "[REDACTED_GOOGLE_KEY]",
    ),
    (
        "slack_token",
        re.compile(r"(?<![A-Za-z0-9-])xox[baprs]-[0-9A-Za-z-]{10,}"),
        "[REDACTED_SLACK_TOKEN]",
    ),
    (
        "github_token",
        re.compile(r"(?<![A-Za-z0-9-])(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}"),
        "[REDACTED_GH_TOKEN]",
    ),
    (
        "jwt_token",
        re.compile(r"(?<![A-Za-z0-9-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
        "[REDACTED_JWT]",
    ),
    (
        "auth_scheme_token",
        re.compile(r"(?i)\b(Bearer|Basic)\s+(?!\[REDACTED_)([A-Za-z0-9._~+/=-]{10,})"),
        lambda m: f"{m.group(1)} [REDACTED_TOKEN]",
    ),
    (
        "azure_sas_sig",
        re.compile(r"(?i)([?&]sig=)(?!\[REDACTED_)([A-Za-z0-9%+/=]{16,})"),
        lambda m: f"{m.group(1)}[REDACTED_TOKEN]",
    ),
    (
        "url_query_secret",
        re.compile(
            r"(?i)([?&](?:key|api[-_]?key|apikey|token|access[-_]?token|auth|sig|signature|password|secret)=)(?!\[REDACTED_|%5BREDACTED_)([^&\s\"'<>#\\`]+)"
        ),
        lambda m: f"{m.group(1)}[REDACTED_SECRET]",
    ),
    # Structured KV secrets (plain JSON, backslash-escaped JSON, quoted env, unquoted env/logfmt)
    (
        "kv_json_escaped",
        re.compile(
            r'(?i)(\\+"(?:' + _KV_NAME_ALT + r')\\+"\s*:\s*\\+")(?!\[REDACTED_)((?:[^"\\]|\\(?!")){3,})(\\+")'
        ),
        lambda m: f"{m.group(1)}[REDACTED_SECRET]{m.group(3)}",
    ),
    (
        "kv_json",
        re.compile(
            r'(?i)(["\'](?:' + _KV_NAME_ALT + r')["\']\s*:\s*["\'])(?!\[REDACTED_)([^"\']{3,})(["\'])'
        ),
        lambda m: f"{m.group(1)}[REDACTED_SECRET]{m.group(3)}",
    ),
    (
        "kv_quoted_assign",
        re.compile(
            r"(?i)((?<!REDACTED_)\b(?:" + _KV_NAME_ALT + r")\s*=\s*['\"])(?!\[REDACTED_)([^'\"]{3,})(['\"])"
        ),
        lambda m: f"{m.group(1)}[REDACTED_SECRET]{m.group(3)}",
    ),
    (
        "kv_plain_assign",
        re.compile(
            r"(?i)((?<!REDACTED_)\b(?:" + _KV_NAME_ALT + r")\s*(?:=|:)\s*)(?!\[REDACTED_)(?!\"|'|\\)([^\s,;&\"'}{)\]]{3,})"
        ),
        lambda m: f"{m.group(1)}[REDACTED_SECRET]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "cn_phone",
        re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    # Host user-home paths: JSON double-backslash, Windows single-backslash, forward-slash, POSIX
    (
        "win_user_path_escaped",
        re.compile(r"(?i)([A-Z]:\\\\Users\\\\)(?!\[REDACTED_USER\])([^\\\s\"']+)"),
        lambda m: f"{m.group(1)}[REDACTED_USER]",
    ),
    (
        "win_user_path",
        re.compile(r"(?i)([A-Z]:\\Users\\)(?!\[REDACTED_USER\])([^\\\s\"']+)"),
        lambda m: f"{m.group(1)}[REDACTED_USER]",
    ),
    (
        "win_user_path_slash",
        re.compile(r"(?i)([A-Z]:/Users/)(?!\[REDACTED_USER\])([^/\s\"']+)"),
        lambda m: f"{m.group(1)}[REDACTED_USER]",
    ),
    (
        "posix_user_path",
        re.compile(r"(/Users/|/home/)(?!\[REDACTED_USER\])([^/\s\"']+)"),
        lambda m: f"{m.group(1)}[REDACTED_USER]",
    ),
]


def is_sensitive_key(key: str) -> bool:
    """Return True if a dict/header key name denotes a credential or secret field."""
    norm = key.strip().lower().replace("-", "_")
    if norm in _SENSITIVE_KEY_EXACT:
        return True
    return any(norm.endswith(suffix) for suffix in _SENSITIVE_KEY_SUFFIXES)


def redact_text(text: str) -> tuple[str, int]:
    """Idempotently scrub secrets, DB credentials, keys, tokens, paths, and PII from a string."""
    if not text:
        return text, 0
    if _ALREADY_MASKED_RE.match(text):
        return text, 0
    total = 0
    out = text
    for _name, pattern, repl in _RULES:
        out, count = pattern.subn(repl, out)
        total += count
    return out, total


def redact_url(url: str) -> str:
    """Strip embedded user:pass credentials and sensitive query parameters from a URL."""
    if not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        cleaned, _ = redact_text(url)
        return cleaned
    netloc = parts.netloc
    if "@" in netloc:
        userinfo, hostport = netloc.rsplit("@", 1)
        if ":" in userinfo:
            user, _ = userinfo.split(":", 1)
            netloc = f"{user}:[REDACTED_PASSWORD]@{hostport}"
        else:
            netloc = f"[REDACTED_TOKEN]@{hostport}"
    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        cleaned_pairs = []
        for k, v in pairs:
            if k.lower().replace("-", "_") in _SENSITIVE_QUERY_KEYS or is_sensitive_key(k):
                cleaned_pairs.append((k, "[REDACTED_SECRET]"))
            else:
                cv, _ = redact_text(v)
                cleaned_pairs.append((k, cv))
        query = urlencode(cleaned_pairs)
    rebuilt = urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    final, _ = redact_text(rebuilt)
    return final


def safe_display_source(path_or_str: str) -> str:
    """Return a sanitized basename/label that never leaks local host directory layout."""
    raw = str(path_or_str or "").strip()
    if not raw:
        return "session"
    if "://" in raw:
        return redact_url(raw)
    if "\\" in raw or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        name = PureWindowsPath(raw).name or raw
    else:
        name = Path(raw).name or raw
    cleaned, _ = redact_text(name)
    return cleaned


def redact_value(value: Any) -> tuple[Any, int]:
    """Recursively scrub all string keys and leaves inside nested dicts/lists."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        total = 0
        out_list = []
        for item in value:
            c_item, n = redact_value(item)
            total += n
            out_list.append(c_item)
        return out_list, total
    if isinstance(value, tuple):
        total = 0
        out_items = []
        for item in value:
            c_item, n = redact_value(item)
            total += n
            out_items.append(c_item)
        return tuple(out_items), total
    if isinstance(value, dict):
        total = 0
        out_dict: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str):
                ck, nk = redact_text(k)
                total += nk
            else:
                ck = k
            if isinstance(k, str) and is_sensitive_key(k) and isinstance(v, str) and v.strip():
                if _ALREADY_MASKED_RE.match(v.strip()):
                    out_dict[ck] = v
                else:
                    out_dict[ck] = "[REDACTED_SECRET]"
                    total += 1
            else:
                c_val, nv = redact_value(v)
                total += nv
                out_dict[ck] = c_val
        return out_dict, total
    return value, 0


def _redact_block(blk: ContextBlock) -> tuple[ContextBlock, int]:
    hits = 0
    clean_content, n1 = redact_text(blk.content)
    hits += n1
    clean_target = blk.tool_target
    if clean_target:
        clean_target, n2 = redact_text(clean_target)
        hits += n2
    clean_args_key = blk.tool_args_key
    if clean_args_key:
        clean_args_key, n_ak = redact_text(clean_args_key)
        hits += n_ak
    clean_tool_name = blk.tool_name
    if clean_tool_name:
        clean_tool_name, n_tn = redact_text(clean_tool_name)
        hits += n_tn
    clean_call_id = blk.tool_call_id
    if clean_call_id:
        clean_call_id, n_cid = redact_text(clean_call_id)
        hits += n_cid
    clean_snippets: list[str] = []
    for s in blk.constraint_snippets:
        cs, n3 = redact_text(s)
        hits += n3
        clean_snippets.append(cs)
    clean_meta, n_meta = redact_value(blk.metadata)
    hits += n_meta
    return (
        blk.model_copy(
            update={
                "content": clean_content,
                "tool_name": clean_tool_name,
                "tool_call_id": clean_call_id,
                "tool_target": clean_target,
                "tool_args_key": clean_args_key,
                "constraint_snippets": clean_snippets,
                "metadata": clean_meta,
            }
        ),
        hits,
    )


def redact_report(report: MRIScanReport) -> tuple[MRIScanReport, int]:
    """Return a deep-copied MRIScanReport with secrets/PII scrubbed across EVERY field."""
    total_hits = 0
    new_blocks: list[ContextBlock] = []
    for blk in report.blocks:
        c_blk, n = _redact_block(blk)
        total_hits += n
        new_blocks.append(c_blk)

    new_findings: list[PathologyFinding] = []
    for f in report.findings:
        c_title, nt = redact_text(f.title)
        c_diag, nd = redact_text(f.diagnosis)
        c_ev, ne = redact_value(f.evidence)
        total_hits += nt + nd + ne
        new_findings.append(
            f.model_copy(update={"title": c_title, "diagnosis": c_diag, "evidence": c_ev})
        )

    new_actions: list[SurgeryAction] = []
    for a in report.recommended_actions:
        c_lbl, n1 = redact_text(a.label)
        c_desc, n2 = redact_text(a.description)
        c_guar, n3 = redact_text(a.preserve_guarantee)
        total_hits += n1 + n2 + n3
        new_actions.append(
            a.model_copy(update={"label": c_lbl, "description": c_desc, "preserve_guarantee": c_guar})
        )

    clean_dangling: list[str] = []
    for cid in report.dangling_tool_call_ids:
        c_cid, nc = redact_text(cid)
        total_hits += nc
        clean_dangling.append(c_cid)

    clean_chaos_events, n_ce = redact_value(report.chaos_correlation.event_details)
    total_hits += n_ce
    clean_chaos = report.chaos_correlation.model_copy(update={"event_details": clean_chaos_events})

    clean_tree_nodes: list[TraceTreeNode] = []
    for nd_item in report.trace_tree.nodes:
        c_lbl, nl = redact_text(nd_item.label)
        c_nid, ni = redact_text(nd_item.node_id)
        total_hits += nl + ni
        clean_tree_nodes.append(nd_item.model_copy(update={"node_id": c_nid, "label": c_lbl}))
    clean_tree = report.trace_tree.model_copy(update={"nodes": clean_tree_nodes})

    clean_cliffs, n_cl = redact_value(report.cache_cliffs)
    total_hits += n_cl

    clean_src_path, n_path = redact_text(report.source_path)
    clean_sess_id, n_sid = redact_text(report.session_id)
    total_hits += n_path + n_sid
    return (
        report.model_copy(
            update={
                "session_id": clean_sess_id,
                "source_path": clean_src_path,
                "dangling_tool_call_ids": clean_dangling,
                "blocks": new_blocks,
                "findings": new_findings,
                "recommended_actions": new_actions,
                "chaos_correlation": clean_chaos,
                "trace_tree": clean_tree,
                "cache_cliffs": clean_cliffs,
            }
        ),
        total_hits,
    )


def redact_surgery_result(surgery: SurgeryResult) -> tuple[SurgeryResult, int]:
    """Return a deep-copied SurgeryResult with all blocks, messages, notes, and native configs scrubbed."""
    total_hits = 0
    clean_blocks: list[ContextBlock] = []
    for blk in surgery.cleaned_blocks:
        c_blk, n = _redact_block(blk)
        total_hits += n
        clean_blocks.append(c_blk)
    clean_msgs, n_msg = redact_value(surgery.cleaned_messages)
    total_hits += n_msg
    clean_notes: list[str] = []
    for note in surgery.action_notes:
        cn, nn = redact_text(note)
        total_hits += nn
        clean_notes.append(cn)
    clean_ce = surgery.cache_economics
    if clean_ce is not None:
        c_exp, n1 = redact_text(clean_ce.explanation)
        c_rec, n2 = redact_text(clean_ce.ttl_recommendation)
        c_cfg, n3 = redact_value(clean_ce.provider_native_config)
        c_cliffs, n4 = redact_value(clean_ce.cache_cliffs)
        total_hits += n1 + n2 + n3 + n4
        clean_ce = clean_ce.model_copy(
            update={
                "explanation": c_exp,
                "ttl_recommendation": c_rec,
                "provider_native_config": c_cfg,
                "cache_cliffs": c_cliffs,
            }
        )
    return (
        surgery.model_copy(
            update={
                "cleaned_blocks": clean_blocks,
                "cleaned_messages": clean_msgs,
                "action_notes": clean_notes,
                "cache_economics": clean_ce,
            }
        ),
        total_hits,
    )


def redact_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Recursively scrub secrets and PII from exported messages (including nested tool_calls arguments)."""
    cleaned, total_hits = redact_value(messages)
    return cleaned, total_hits


# ---------------------------------------------------------------------------
# Stdlib Regex-AST ReDoS Guard
# ---------------------------------------------------------------------------

def _audit_ast(nodes: Any, *, in_repeat: bool = False, field_name: str = "pattern") -> int:
    unbounded_run = 0
    total_unbounded = 0
    for op, av in nodes:
        op_name = getattr(op, "name", str(op))
        if op_name in {"MAX_REPEAT", "MIN_REPEAT"}:
            min_r, max_r, sub = av
            is_multi = max_r == _re_parser.MAXREPEAT or max_r > 1
            if in_repeat and is_multi:
                raise ValueError(f"{field_name} contains nested quantifiers (ReDoS risk)")
            if max_r == _re_parser.MAXREPEAT:
                unbounded_run += 1
                total_unbounded += 1
                if unbounded_run >= 4:
                    raise ValueError(f"{field_name} contains too many consecutive unbounded quantifiers")
                if total_unbounded >= 5:
                    raise ValueError(
                        f"{field_name} contains too many unbounded quantifiers in one sequence (polynomial ReDoS risk)"
                    )
            else:
                unbounded_run = 0
            sub_unbounded = _audit_ast(sub, in_repeat=in_repeat or is_multi, field_name=field_name)
            if max_r != _re_parser.MAXREPEAT:
                total_unbounded += sub_unbounded
                if total_unbounded >= 5:
                    raise ValueError(
                        f"{field_name} contains too many unbounded quantifiers in one sequence (polynomial ReDoS risk)"
                    )
        elif op_name == "SUBPATTERN":
            total_unbounded += _audit_ast(av[3], in_repeat=in_repeat, field_name=field_name)
            if total_unbounded >= 5:
                raise ValueError(
                    f"{field_name} contains too many unbounded quantifiers in one sequence (polynomial ReDoS risk)"
                )
            unbounded_run = 0
        elif op_name == "BRANCH":
            if in_repeat:
                raise ValueError(f"{field_name} contains quantified alternation (ReDoS risk)")
            branch_max = 0
            for branch in av[1]:
                b_unb = _audit_ast(branch, in_repeat=in_repeat, field_name=field_name)
                if b_unb > branch_max:
                    branch_max = b_unb
            total_unbounded += branch_max
            if total_unbounded >= 5:
                raise ValueError(
                    f"{field_name} contains too many unbounded quantifiers in one sequence (polynomial ReDoS risk)"
                )
            unbounded_run = 0
        elif op_name in {"GROUPREF", "GROUPREF_EXISTS"}:
            raise ValueError(f"{field_name} backreferences are disallowed (ReDoS risk)")
        elif op_name in {"ASSERT", "ASSERT_NOT"}:
            if in_repeat:
                raise ValueError(f"{field_name} lookarounds inside quantifiers are disallowed")
            _audit_ast(av[1], in_repeat=True, field_name=field_name)
            unbounded_run = 0
        else:
            unbounded_run = 0
    return total_unbounded


@functools.lru_cache(maxsize=256)
def validate_safe_regex(pattern: str, *, max_len: int = 256, field_name: str = "pattern") -> re.Pattern[str]:
    """Compile a user-supplied regex after full stdlib AST ReDoS safety audit."""
    if len(pattern) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length ({max_len} chars)")
    try:
        parsed = _re_parser.parse(pattern)
    except re.error as exc:
        raise ValueError(f"{field_name} is not a valid regex: {exc}") from exc
    _audit_ast(parsed, in_repeat=False, field_name=field_name)
    return re.compile(pattern, re.IGNORECASE)


# ---------------------------------------------------------------------------
# Symlink / NTFS-Junction-Safe Root Sandbox
# ---------------------------------------------------------------------------

def resolve_allowed_root(env_var: str = "CONTEXT_MRI_ALLOWED_ROOT") -> Path:
    """Resolve the sandbox root directory for MCP file-reading tools."""
    raw = os.environ.get(env_var, "").strip()
    return Path(raw).resolve() if raw else Path.cwd().resolve()


def ensure_within_root(target: str | Path, *, allowed_root: Path | None = None) -> Path:
    """Resolve ``target`` (following symlinks & Windows junctions) and enforce containment."""
    root = Path(os.path.realpath(str(allowed_root or resolve_allowed_root())))
    raw_target = str(target)
    if "\x00" in raw_target:
        raise PermissionError("Access denied: invalid null byte in path.")
    candidate = Path(raw_target)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = Path(os.path.realpath(str(candidate)))
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError("Access denied: requested path is outside the allowed workspace root.") from exc
    return resolved


# ---------------------------------------------------------------------------
# Safe PR Markdown Escaping Helpers (Zero Backtick / HTML / Heading Breakout)
# ---------------------------------------------------------------------------

_BACKTICK_RUN_RE = re.compile(r"`+")


def escape_markdown_code(text: str) -> str:
    """Wrap arbitrary untrusted text in a breakout-proof CommonMark inline code span."""
    cleaned = re.sub(r"[\r\n\u2028\u2029]+", " ", str(text or "")).strip()
    runs = [len(m.group(0)) for m in _BACKTICK_RUN_RE.finditer(cleaned)]
    fence = "`" * (max(runs, default=0) + 1)
    if cleaned.startswith("`") or cleaned.endswith("`"):
        return f"{fence} {cleaned} {fence}"
    return f"{fence}{cleaned}{fence}"


def escape_markdown_prose(text: str) -> str:
    """Sanitize untrusted text for Markdown table cells & bullets (escapes ` | < > and newlines)."""
    s = re.sub(r"[\r\n\u2028\u2029]+", " ", str(text or "")).strip()
    s = s.replace("\\", "\\\\")
    s = s.replace("`", "\\`").replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")
    return s
