"""Share-safe PII and secret scrubber for ContextMRI reports and sanitized message exports."""

from __future__ import annotations

import re
from typing import Any

from .models import ContextBlock, MRIScanReport

_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]{16,}\b"), "[REDACTED_GH_TOKEN]"),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_TOKEN]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("cn_phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[REDACTED_PHONE]"),
    ("win_user_path", re.compile(r"(?i)([A-Z]:\\Users\\)([^\\\s\"']+)"), r"\1[REDACTED_USER]"),
    ("posix_user_path", re.compile(r"(/Users/|/home/)([^/\s\"']+)"), r"\1[REDACTED_USER]"),
]


def redact_text(text: str) -> tuple[str, int]:
    """Scrub secrets and PII from a string, returning (redacted_text, replacement_count)."""
    total = 0
    out = text
    for _name, pattern, repl in _RULES:
        out, count = pattern.subn(repl, out)
        total += count
    return out, total


def redact_report(report: MRIScanReport) -> tuple[MRIScanReport, int]:
    """Return a deep-copied MRIScanReport with PII/secrets scrubbed across blocks and paths."""
    total_hits = 0
    new_blocks: list[ContextBlock] = []
    for blk in report.blocks:
        clean_content, n1 = redact_text(blk.content)
        total_hits += n1
        clean_target = blk.tool_target
        if clean_target:
            clean_target, n2 = redact_text(clean_target)
            total_hits += n2
        clean_snippets: list[str] = []
        for s in blk.constraint_snippets:
            cs, n3 = redact_text(s)
            total_hits += n3
            clean_snippets.append(cs)
        new_blocks.append(
            blk.model_copy(
                update={
                    "content": clean_content,
                    "tool_target": clean_target,
                    "constraint_snippets": clean_snippets,
                }
            )
        )

    clean_src_path, n_path = redact_text(report.source_path)
    total_hits += n_path
    return report.model_copy(update={"source_path": clean_src_path, "blocks": new_blocks}), total_hits


def redact_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Scrub secrets and PII from exported OpenAI messages list."""
    total_hits = 0
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        copy = dict(msg)
        if isinstance(copy.get("content"), str):
            copy["content"], n = redact_text(copy["content"])
            total_hits += n
        cleaned.append(copy)
    return cleaned, total_hits
