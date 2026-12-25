"""Share-safe recursive PII and secret scrubber for ContextMRI reports, findings, and exports."""

from __future__ import annotations

import re
from typing import Any

from .models import ContextBlock, MRIScanReport, PathologyFinding

_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "private_key_block",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "db_url_password",
        re.compile(r"(?i)\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqps?)://[^:\s/\"']+:)([^@\s/\"']+)(@)"),
        r"\1[REDACTED_PASSWORD]\3",
    ),
    ("anthropic_openai_key", re.compile(r"\bsk-(?:ant-api\d+-|proj-|live|test)?[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED_GOOGLE_KEY]"),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]{16,}\b"), "[REDACTED_GH_TOKEN]"),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED_JWT]"),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_TOKEN]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("cn_phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[REDACTED_PHONE]"),
    ("win_user_path", re.compile(r"(?i)([A-Z]:\\Users\\)([^\\\s\"']+)"), r"\1[REDACTED_USER]"),
    ("posix_user_path", re.compile(r"(/Users/|/home/)([^/\s\"']+)"), r"\1[REDACTED_USER]"),
]


def redact_text(text: str) -> tuple[str, int]:
    """Scrub secrets, DB credentials, keys, tokens, and PII from a string."""
    total = 0
    out = text
    for _name, pattern, repl in _RULES:
        out, count = pattern.subn(repl, out)
        total += count
    return out, total


def redact_value(value: Any) -> tuple[Any, int]:
    """Recursively scrub all string leaves inside nested dicts/lists."""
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
    if isinstance(value, dict):
        total = 0
        out_dict = {}
        for k, v in value.items():
            c_val, n = redact_value(v)
            total += n
            out_dict[k] = c_val
        return out_dict, total
    return value, 0


def redact_report(report: MRIScanReport) -> tuple[MRIScanReport, int]:
    """Return a deep-copied MRIScanReport with PII/secrets scrubbed across blocks, findings, and metadata."""
    total_hits = 0
    new_blocks: list[ContextBlock] = []
    for blk in report.blocks:
        clean_content, n1 = redact_text(blk.content)
        total_hits += n1
        clean_target = blk.tool_target
        if clean_target:
            clean_target, n2 = redact_text(clean_target)
            total_hits += n2
        clean_args_key = blk.tool_args_key
        if clean_args_key:
            clean_args_key, n_ak = redact_text(clean_args_key)
            total_hits += n_ak
        clean_snippets: list[str] = []
        for s in blk.constraint_snippets:
            cs, n3 = redact_text(s)
            total_hits += n3
            clean_snippets.append(cs)
        clean_meta, n_meta = redact_value(blk.metadata)
        total_hits += n_meta
        new_blocks.append(
            blk.model_copy(
                update={
                    "content": clean_content,
                    "tool_target": clean_target,
                    "tool_args_key": clean_args_key,
                    "constraint_snippets": clean_snippets,
                    "metadata": clean_meta,
                }
            )
        )

    new_findings: list[PathologyFinding] = []
    for f in report.findings:
        c_title, nt = redact_text(f.title)
        c_diag, nd = redact_text(f.diagnosis)
        c_ev, ne = redact_value(f.evidence)
        total_hits += nt + nd + ne
        new_findings.append(
            f.model_copy(
                update={
                    "title": c_title,
                    "diagnosis": c_diag,
                    "evidence": c_ev,
                }
            )
        )

    clean_src_path, n_path = redact_text(report.source_path)
    clean_sess_id, n_sid = redact_text(report.session_id)
    total_hits += n_path + n_sid
    return (
        report.model_copy(
            update={
                "session_id": clean_sess_id,
                "source_path": clean_src_path,
                "blocks": new_blocks,
                "findings": new_findings,
            }
        ),
        total_hits,
    )


def redact_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Recursively scrub secrets and PII from exported messages (including nested tool_calls arguments)."""
    cleaned, total_hits = redact_value(messages)
    return cleaned, total_hits
