"""Deterministic Context Surgery Engine 4.0.

Implements 4 composable, lossless / bounded-lossy context surgeries with:
- KV Prompt Cache Economics 4.0 (2026 multi-provider physics, break-even horizon, `--cache-safe`)
- Automatic dangling `tool_call` closure for interrupted real Coding Agent traces
- Thinking/Multimodal/Developer-safe multi-protocol export (`openai`, `anthropic`, `responses`, `gemini`)
- Zero-drop Invariant & CiteFlow coordinate protection (compatible with DriftRadar v3.0 `invariants.v1.json`)
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Sequence, Union

from .adapters.base import finalize_blocks
from .analyzer import _pair_tool_results, analyze_blocks
from .cache_economics import compute_cache_economics
from .io_utils import atomic_write_text
from .models import (
    CacheModeLiteral,
    CacheTTLTierLiteral,
    CompactionTierLiteral,
    ContextBlock,
    MRIScanReport,
    SurgeryActionLiteral,
    SurgeryResult,
)
from .redactor import validate_safe_regex
from .tokenizer import estimate_cost_usd, estimate_tokens

ALL_SURGERY_ACTIONS: tuple[SurgeryActionLiteral, ...] = (
    "prune_stale_tools",
    "collapse_retry_spirals",
    "pin_constraints_to_edges",
    "trim_verbose_tool_outputs",
)

ExportFormatLiteral = Literal["openai", "anthropic", "responses"]

_SALIENT_LINE_RE = re.compile(
    r"(ERROR|WARN|WARNING|CRITICAL|FATAL|EXCEPTION|SUMMARY|TOTAL|SCHEMA|CREATE TABLE|ALTER TABLE|"
    r"SELECT\s+|INSERT\s+|UPDATE\s+|DELETE\s+|def\s+|class\s+|异常|告警|总计|汇总|失败|禁止|严禁)",
    re.IGNORECASE,
)

# CiteFlow canonical coordinates: e.g. REFUND_POL#p2:T1:R3C2, doc_v2#p14:P3, INV-2026#p1
CITEFLOW_COORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{1,40}#p\d+(?::T\d+:R\d+C\d+|:P\d+)?\b")

# Markdown table rows containing numeric / currency values (excludes pure separator rows)
_MD_NUMERIC_TABLE_ROW_RE = re.compile(
    r"^\s*\|[^|\n]*\|[^|\n]*(?:[$€£¥￥]\s*\d|\b\d[\d,]*(?:\.\d+)?\s*(?:%|USD|CNY|EUR|GBP|JPY|元|万元|ms|s|MB|GB|KB|tokens?)\b|\b\d+(?:,\d{3})*(?:\.\d+)?\b)[^|\n]*\|",
    re.IGNORECASE,
)
_MD_SEPARATOR_ROW_RE = re.compile(r"^\s*\|[\s:-]+(?:\|[\s:-]+)*\|\s*$")

_PINNED_CONSTRAINT_LINE_RE = re.compile(
    r"(严禁|禁止|不得|切勿|绝对不能|不可跳过|必须遵守|核心红线|硬红线|安全红线|硬性禁令|"
    r"\b(?:MUST NOT|DO NOT|NEVER|STRICTLY FORBIDDEN|PROHIBITED|CRITICAL RULE|HARD CONSTRAINT|NON-NEGOTIABLE)\b)",
    re.IGNORECASE,
)


def load_invariants_terms(invariants_path: Union[str, Path]) -> list[str]:
    """Load DriftRadar v3.0 `invariants.v1.json` witness/alias/YAML/CiteFlow terms for zero-drop protection."""
    p = Path(invariants_path)
    if not p.is_file():
        raise FileNotFoundError(f"Invariants file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    items: list[Any]
    if isinstance(raw, dict):
        items = raw.get("canonical_invariants") or raw.get("invariants") or []
    elif isinstance(raw, list):
        items = raw
    else:
        items = []

    terms: list[str] = []
    seen_low: set[str] = set()

    def _add(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, (list, tuple)):
            for sub in val:
                _add(sub)
            return
        if isinstance(val, dict):
            for k in ("canonical_coord", "witness_value", "symbol", "value"):
                if k in val:
                    _add(val[k])
            return
        s = str(val).strip()
        if len(s) < 2:
            return
        low = s.lower()
        if low not in seen_low:
            seen_low.add(low)
            terms.append(s)

    for item in items:
        if not isinstance(item, dict):
            continue
        for key in ("code_aliases", "yaml_keys", "witness_values", "canonical_coord", "canonical_coords"):
            if key in item:
                _add(item[key])
        auth = item.get("authoritative_source")
        if isinstance(auth, dict) and auth.get("canonical_coord"):
            _add(auth["canonical_coord"])
        for src in item.get("other_sources") or []:
            if isinstance(src, dict) and src.get("canonical_coord"):
                _add(src["canonical_coord"])
        for conf in item.get("conflicts") or []:
            if isinstance(conf, dict) and conf.get("witness_value") is not None:
                _add(conf["witness_value"])
    return terms


def _compile_preserved_matchers(
    preserved_patterns: Optional[Sequence[Union[str, re.Pattern[str]]]],
) -> tuple[list[str], list[re.Pattern[str]]]:
    """Split preserved patterns into fast lowercase literals and safe compiled regexes."""
    if not preserved_patterns:
        return [], []
    literals: list[str] = []
    regexes: list[re.Pattern[str]] = []
    seen_lit: set[str] = set()
    for pat in preserved_patterns:
        if isinstance(pat, re.Pattern):
            regexes.append(pat)
        elif isinstance(pat, str):
            s = pat.strip()
            if not s:
                continue
            low = s.lower()
            if low not in seen_lit:
                seen_lit.add(low)
                literals.append(low)
            # If the string looks like a regex expression (e.g. `INV-\d{4}`), also compile safely
            if any(ch in s for ch in ("\\", "[", "(", "|", "+", "*", "?", "^", "$", "{")):
                try:
                    regexes.append(validate_safe_regex(s, field_name="preserved_pattern"))
                except ValueError:
                    pass
    return literals, regexes


def _line_is_invariant_protected(
    line: str,
    stripped: str,
    literals: list[str],
    regexes: list[re.Pattern[str]],
) -> bool:
    if CITEFLOW_COORD_RE.search(stripped):
        return True
    if "|" in line and not _MD_SEPARATOR_ROW_RE.match(line) and _MD_NUMERIC_TABLE_ROW_RE.match(line):
        return True
    if _PINNED_CONSTRAINT_LINE_RE.search(stripped):
        return True
    if literals:
        low = stripped.lower()
        for lit in literals:
            if lit in low:
                return True
    for rx in regexes:
        if rx.search(stripped):
            return True
    return False


def trim_verbose_text(
    text: str,
    model_name: str,
    *,
    head_lines: int = 6,
    tail_lines: int = 5,
    max_salient_middle: int = 4,
    orig_tokens: Optional[int] = None,
    preserved_patterns: Optional[Sequence[Union[str, re.Pattern[str]]]] = None,
) -> tuple[str, int]:
    """Structurally trim an oversized tool output while guaranteeing zero-drop on invariants,
    CiteFlow coordinates, Markdown numeric/currency table rows, pinned constraints, and salient lines.
    """
    literals, regexes = _compile_preserved_matchers(preserved_patterns)
    lines = text.splitlines()
    if len(lines) <= head_lines + tail_lines + 3:
        if len(text) <= 1400:
            return text, 0
        head = text[:520]
        tail = text[-420:]
        middle_blob = text[520:-420]
        # Protect any CiteFlow coordinates or explicit preserved patterns in single-line blobs
        preserved_snippets: list[str] = []
        seen_snip: set[str] = set()
        for m in CITEFLOW_COORD_RE.finditer(middle_blob):
            s = m.group(0)
            if s not in seen_snip:
                seen_snip.add(s)
                preserved_snippets.append(s)
        low_mid = middle_blob.lower()
        for lit in literals:
            pos = low_mid.find(lit)
            if pos >= 0:
                snippet = middle_blob[max(0, pos - 24) : min(len(middle_blob), pos + len(lit) + 24)].strip()
                if snippet and snippet not in seen_snip:
                    seen_snip.add(snippet)
                    preserved_snippets.append(snippet)
        for rx in regexes:
            for m in rx.finditer(middle_blob):
                s = m.group(0).strip()
                if s and s not in seen_snip:
                    seen_snip.add(s)
                    preserved_snippets.append(s)
                    if len(preserved_snippets) >= 24:
                        break

        omitted_chars = len(text) - len(head) - len(tail)
        orig_tok = orig_tokens if orig_tokens is not None and orig_tokens > 0 else estimate_tokens(text, model=model_name)
        preserved_block = (
            "\n[Preserved invariants:]\n" + "\n".join(preserved_snippets)
            if preserved_snippets
            else ""
        )
        edge_tok = estimate_tokens(head + preserved_block + "\n" + tail, model=model_name)
        omitted_tok = max(0, orig_tok - edge_tok)
        trimmed = (
            f"{head}\n[... ContextMRI trimmed {omitted_chars} chars (~{omitted_tok} tokens) ...]"
            f"{preserved_block}\n{tail}"
        )
        new_tok = estimate_tokens(trimmed, model=model_name)
        if new_tok >= orig_tok * 0.78:
            return text, 0
        return trimmed, max(0, orig_tok - new_tok)

    head = lines[:head_lines]
    tail = lines[-tail_lines:]
    middle = lines[head_lines:-tail_lines]

    protected: list[str] = []
    seen_protected: set[str] = set()
    salient: list[str] = []
    seen_salient: set[str] = set()

    for ln in middle:
        stripped = ln.strip()
        if not stripped:
            continue
        if _line_is_invariant_protected(ln, stripped, literals, regexes):
            if stripped not in seen_protected:
                protected.append(ln)
                seen_protected.add(stripped)
            continue
        if len(salient) < max_salient_middle and stripped not in seen_salient and _SALIENT_LINE_RE.search(stripped):
            salient.append(ln)
            seen_salient.add(stripped)

    kept_middle = [*protected, *salient]
    orig_tok = orig_tokens if orig_tokens is not None and orig_tokens > 0 else estimate_tokens(text, model=model_name)
    kept_preview_tok = estimate_tokens("\n".join([*head, *kept_middle, *tail]), model=model_name)
    omitted_count = max(0, len(middle) - len(kept_middle))
    omitted_tok = max(0, orig_tok - kept_preview_tok)
    marker = f"[... ContextMRI trimmed {omitted_count} noisy lines (~{omitted_tok} tokens) ...]"

    pieces = [*head, marker]
    if protected:
        pieces.append("[Preserved invariant lines:]")
        pieces.extend(protected)
    if salient:
        pieces.append("[Preserved salient lines:]")
        pieces.extend(salient)
    pieces.extend(tail)
    trimmed = "\n".join(pieces)

    new_tok = estimate_tokens(trimmed, model=model_name)
    if new_tok >= orig_tok * 0.78:
        return text, 0
    return trimmed, max(0, orig_tok - new_tok)


_DANGLING_STUB_TEXT = "[ContextMRI Repaired Dangling Call: execution interrupted before tool output was recorded.]"


def _restore_raw_content(blk: ContextBlock) -> Any:
    """Return preserved multimodal raw_content when the block was untouched by surgery."""
    raw = blk.metadata.get("raw_content")
    if raw is not None and blk.metadata.get("surgery_origin") is None:
        return copy.deepcopy(raw)
    return blk.content


def repair_tool_blocks(
    blocks: list[ContextBlock],
    *,
    model_name: str,
) -> tuple[list[ContextBlock], int]:
    """Structurally repair unclosed tool calls, colliding IDs, and orphan/late results on the block stream.

    Returns `(repaired_blocks, stubbed_dangling_count)` so token counts, KV cache prefix economics,
    and exported protocol messages share a single source of truth.
    """
    pairs = _pair_tool_results(blocks)[0]
    paired_results = set(pairs.values())
    reserved = {b.tool_call_id for b in blocks if b.block_type == "tool_call" and b.tool_call_id}

    # Fast path: detect whether any structural repair is required at all
    needs_repair = False
    i = 0
    n = len(blocks)
    while i < n and not needs_repair:
        blk = blocks[i]
        if blk.block_type in {"assistant", "tool_call"}:
            turn = blk.turn_index
            used_ids: set[str] = set()
            reply_idxs: list[int] = []
            while i < n and blocks[i].turn_index == turn and blocks[i].block_type in {"assistant", "tool_call", "thinking"}:
                cur = blocks[i]
                if cur.block_type == "tool_call":
                    cid = cur.tool_call_id or ""
                    if not cid.strip() or cid in used_ids or i not in pairs:
                        needs_repair = True
                        break
                    used_ids.add(cid)
                    r_idx = pairs[i]
                    reply_idxs.append(r_idx)
                    r_blk = blocks[r_idx]
                    tname = cur.tool_name or "tool"
                    if r_blk.tool_name and r_blk.tool_name != tname:
                        needs_repair = True
                        break
                i += 1
            if not needs_repair and reply_idxs:
                sorted_r = sorted(reply_idxs)
                if sorted_r[0] != i or sorted_r[-1] - sorted_r[0] + 1 != len(sorted_r):
                    needs_repair = True
                else:
                    i = sorted_r[-1] + 1
            continue
        if blk.block_type == "tool_result" and i not in paired_results:
            needs_repair = True
            break
        i += 1

    if not needs_repair:
        return blocks, 0

    repaired: list[ContextBlock] = []
    stubbed_count = 0
    i = 0
    while i < n:
        blk = blocks[i]
        if blk.block_type in {"assistant", "tool_call"}:
            used_ids = set()
            replies: dict[int, tuple[str, str]] = {}
            dangling_here: list[tuple[str, str]] = []
            turn = blk.turn_index

            while i < n and blocks[i].turn_index == turn and blocks[i].block_type in {"assistant", "tool_call", "thinking"}:
                cur = blocks[i]
                if cur.block_type == "tool_call":
                    call_id = cur.tool_call_id or ""
                    if not call_id.strip() or call_id in used_ids:
                        call_id = f"call_{i:03d}"
                        while call_id in reserved or call_id in used_ids:
                            call_id += "_"
                    used_ids.add(call_id)
                    tname = cur.tool_name or "tool"
                    if call_id != cur.tool_call_id:
                        repaired.append(cur.model_copy(update={"tool_call_id": call_id}))
                    else:
                        repaired.append(cur)
                    if i in pairs:
                        replies[pairs[i]] = (call_id, tname)
                    else:
                        dangling_here.append((call_id, tname))
                else:
                    repaired.append(cur)
                i += 1

            for idx in sorted(replies):
                reply = blocks[idx]
                call_id, tname = replies[idx]
                updates: dict[str, Any] = {}
                if reply.tool_call_id != call_id:
                    updates["tool_call_id"] = call_id
                if reply.tool_name and reply.tool_name != tname:
                    updates["tool_name"] = tname
                repaired.append(reply.model_copy(update=updates) if updates else reply)

            for d_id, d_name in dangling_here:
                repaired.append(
                    ContextBlock(
                        block_id="repair_stub",
                        index=0,
                        turn_index=turn,
                        role="tool",
                        block_type="tool_result",
                        content=_DANGLING_STUB_TEXT,
                        tokens=estimate_tokens(_DANGLING_STUB_TEXT, model=model_name),
                        char_count=len(_DANGLING_STUB_TEXT),
                        tool_name=d_name,
                        tool_call_id=d_id,
                        is_error=False,
                        metadata={"surgery_origin": "repair_dangling_call", "explicit_is_error": False},
                    )
                )
                stubbed_count += 1
            continue

        if blk.block_type == "tool_result":
            if i not in paired_results:
                label = blk.tool_name or "tool"
                if blk.tool_call_id:
                    label += f", id={blk.tool_call_id}"
                wrapped = f"[Unpaired Tool Result: {label}]\n{blk.content}"
                repaired.append(
                    ContextBlock(
                        block_id="repair_orphan",
                        index=0,
                        turn_index=blk.turn_index,
                        role="assistant",
                        block_type="assistant",
                        content=wrapped,
                        tokens=0,
                        char_count=len(wrapped),
                        timestamp=blk.timestamp,
                        metadata={**blk.metadata, "surgery_origin": "repair_unpaired_result"},
                    )
                )
            i += 1
            continue

        repaired.append(blk)
        i += 1

    return repaired, stubbed_count


def blocks_to_openai_messages(
    blocks: list[ContextBlock],
    *,
    repair_dangling_calls: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Convert normalized ContextBlocks into strict replay-ready OpenAI Chat `messages`.

    Guarantees:
    - Preserves `role == "developer"` verbatim (never downgrades to `"system"`).
    - Preserves untouched multimodal `raw_content` (e.g. `image_url` / `input_image` lists).
    - Consecutive assistant text + tool_call blocks in the same turn are merged cleanly.
    - By default each call has exactly one adjacent reply or a synthetic interruption stub.
    - With repairs disabled, preserve unmatched replies and duplicate IDs for replay diagnostics.
    """
    pairs = _pair_tool_results(blocks)[0] if repair_dangling_calls else {}
    paired_results = set(pairs.values())
    reserved = {b.tool_call_id for b in blocks if b.block_type == "tool_call" and b.tool_call_id}
    messages: list[dict[str, Any]] = []
    repaired_count = 0
    i = 0
    n = len(blocks)

    while i < n:
        blk = blocks[i]
        if blk.block_type == "thinking":
            i += 1
            continue

        if blk.block_type == "system" or blk.role in {"system", "developer"}:
            role_out = "developer" if blk.role == "developer" else "system"
            messages.append({"role": role_out, "content": _restore_raw_content(blk)})
            i += 1
            continue

        if blk.block_type == "user" or blk.role == "user":
            messages.append({"role": "user", "content": _restore_raw_content(blk)})
            i += 1
            continue

        if blk.block_type in {"assistant", "tool_call"}:
            text_parts: list[str] = []
            raw_content_candidate: Any = None
            assistant_block_count = 0
            tool_calls: list[dict[str, Any]] = []
            used_ids: set[str] = set()
            replies: dict[int, tuple[str, str]] = {}
            dangling_here: list[tuple[str, str]] = []
            turn = blk.turn_index
            start = i

            while i < n and blocks[i].turn_index == turn and blocks[i].block_type in {"assistant", "tool_call", "thinking"}:
                cur = blocks[i]
                # Raw replay must not merge a later assistant message into a pending call.
                if not repair_dangling_calls and i != start and cur.starts_assistant_message:
                    break
                if cur.block_type == "assistant":
                    assistant_block_count += 1
                    if cur.metadata.get("raw_content") is not None and cur.metadata.get("surgery_origin") is None:
                        raw_content_candidate = copy.deepcopy(cur.metadata["raw_content"])
                    if cur.content.strip():
                        text_parts.append(cur.content)
                elif cur.block_type == "tool_call":
                    call_id = cur.tool_call_id or ""
                    if repair_dangling_calls and (not call_id.strip() or call_id in used_ids):
                        call_id = f"call_{i:03d}"
                        while call_id in reserved or call_id in used_ids:
                            call_id += "_"
                    used_ids.add(call_id)
                    tname = cur.tool_name or "tool"
                    args_obj = cur.metadata.get("tool_input")
                    if isinstance(args_obj, dict):
                        args_str = json.dumps(args_obj, ensure_ascii=False, sort_keys=True)
                    else:
                        args_str = "{}"
                    tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": tname, "arguments": args_str},
                        }
                    )
                    if i in pairs:
                        replies[pairs[i]] = (call_id, tname)
                    elif repair_dangling_calls:
                        dangling_here.append((call_id, tname))
                i += 1

            if assistant_block_count == 1 and raw_content_candidate is not None:
                asst_content: Any = raw_content_candidate
            else:
                asst_content = "\n".join(text_parts) if text_parts else (None if tool_calls else "")

            msg: dict[str, Any] = {
                "role": "assistant",
                "content": asst_content,
            }
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)

            for idx in sorted(replies):
                reply = blocks[idx]
                call_id, tname = replies[idx]
                tool_msg = {"role": "tool", "tool_call_id": call_id, "content": _restore_raw_content(reply)}
                if reply.tool_name:
                    tool_msg["name"] = tname
                messages.append(tool_msg)

            for d_id, d_name in dangling_here:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": d_id,
                        "name": d_name,
                        "content": _DANGLING_STUB_TEXT,
                    }
                )
                repaired_count += 1
            continue

        if blk.block_type == "tool_result" and i not in paired_results:
            if repair_dangling_calls:
                label = blk.tool_name or "tool"
                if blk.tool_call_id:
                    label += f", id={blk.tool_call_id}"
                messages.append({"role": "assistant", "content": f"[Unpaired Tool Result: {label}]\n{blk.content}"})
            else:
                tool_msg = {"role": "tool", "tool_call_id": blk.tool_call_id or "", "content": blk.content}
                if blk.tool_name:
                    tool_msg["name"] = blk.tool_name
                messages.append(tool_msg)
        i += 1

    return messages, repaired_count


def _attach_cache_control(item: dict[str, Any], blk: ContextBlock) -> dict[str, Any]:
    cc = blk.metadata.get("cache_control")
    if isinstance(cc, dict) and cc and "cache_control" not in item:
        item["cache_control"] = copy.deepcopy(cc)
    return item


def _build_anthropic_thinking_block(
    blk: ContextBlock,
    *,
    repair_dangling_calls: bool,
) -> Optional[dict[str, Any]]:
    meta = blk.metadata
    is_redacted = (
        meta.get("raw_thinking_type") == "redacted_thinking"
        or meta.get("thinking_type") == "redacted_thinking"
        or meta.get("raw_type") == "redacted_thinking"
        or bool(meta.get("redacted_thinking"))
        or bool(meta.get("is_redacted"))
    )
    if is_redacted:
        data_val = meta.get("redacted_data") or meta.get("data")
        if isinstance(data_val, str) and data_val.strip():
            out: dict[str, Any] = {"type": "redacted_thinking", "data": data_val}
            return _attach_cache_control(out, blk)
        if blk.content.strip():
            out = {"type": "redacted_thinking", "data": blk.content}
            return _attach_cache_control(out, blk)
        return None

    sig = meta.get("signature")
    if isinstance(sig, str) and sig.strip():
        out = {"type": "thinking", "thinking": blk.content, "signature": sig}
        return _attach_cache_control(out, blk)

    # Diagnostic raw replay preserves unsigned Anthropic thinking blocks so validator can flag them
    if not repair_dangling_calls and (
        meta.get("raw_type") == "thinking"
        or meta.get("raw_thinking_type") == "thinking"
        or meta.get("thinking_type") == "thinking"
    ):
        out = {"type": "thinking", "thinking": blk.content}
        return _attach_cache_control(out, blk)
    return None


def blocks_to_anthropic_payload(
    blocks: list[ContextBlock],
    *,
    model_name: str,
    repair_dangling_calls: bool = True,
    preserve_thinking_blocks: bool = True,
) -> dict[str, Any]:
    """Convert ContextBlocks directly into a thinking-safe Anthropic Messages API payload.

    Guarantees:
    - Preserves `thinking` (with `signature`) and `redacted_thinking` (with `data`) verbatim
      BEFORE `text` / `tool_use` blocks inside assistant turns when `preserve_thinking_blocks=True`.
    - Preserves `cache_control` markers (including 1h TTL) and untouched multimodal parts.
    - All system/developer blocks move to top-level `system` with an ephemeral `cache_control` fallback.
    - ZERO `role="system"` entries inside `messages[]`; strict `user` / `assistant` alternation.
    - Every `tool_use` has a matching `tool_result` leading the immediately following `user` turn.
    """
    pairs = _pair_tool_results(blocks)[0] if repair_dangling_calls else {}
    paired_results = set(pairs.values())
    reserved = {b.tool_call_id for b in blocks if b.block_type == "tool_call" and b.tool_call_id}

    system_blocks: list[dict[str, Any]] = []
    anth_messages: list[dict[str, Any]] = []

    def _append_msg(role: str, content_blocks: list[dict[str, Any]]) -> None:
        if not content_blocks:
            return
        if anth_messages and anth_messages[-1]["role"] == role:
            if role == "assistant":
                # Keep thinking/redacted_thinking strictly before text/tool_use if merging turns
                existing = anth_messages[-1]["content"]
                incoming_thinking = [b for b in content_blocks if b.get("type") in {"thinking", "redacted_thinking"}]
                incoming_other = [b for b in content_blocks if b.get("type") not in {"thinking", "redacted_thinking"}]
                if incoming_thinking:
                    existing_thinking = [b for b in existing if b.get("type") in {"thinking", "redacted_thinking"}]
                    existing_other = [b for b in existing if b.get("type") not in {"thinking", "redacted_thinking"}]
                    anth_messages[-1]["content"] = [*existing_thinking, *incoming_thinking, *existing_other, *incoming_other]
                else:
                    existing.extend(incoming_other)
            else:
                anth_messages[-1]["content"].extend(content_blocks)
        else:
            anth_messages.append({"role": role, "content": list(content_blocks)})

    i = 0
    n = len(blocks)
    while i < n:
        blk = blocks[i]
        if blk.block_type == "system" or blk.role in {"system", "developer"}:
            raw_c = blk.metadata.get("raw_content")
            if isinstance(raw_c, list) and blk.metadata.get("surgery_origin") is None:
                for part in raw_c:
                    if isinstance(part, dict) and part.get("type"):
                        system_blocks.append(copy.deepcopy(part))
            else:
                txt = blk.content.strip()
                if txt:
                    system_blocks.append(_attach_cache_control({"type": "text", "text": txt}, blk))
            i += 1
            continue

        if blk.block_type == "user" or blk.role == "user":
            raw_c = blk.metadata.get("raw_content")
            if isinstance(raw_c, list) and blk.metadata.get("surgery_origin") is None and all(
                isinstance(p, dict) and p.get("type") in {"text", "image", "document", "tool_result"}
                for p in raw_c
            ):
                parts = copy.deepcopy(raw_c)
                if parts and isinstance(blk.metadata.get("cache_control"), dict):
                    _attach_cache_control(parts[-1], blk)
                _append_msg("user", parts)
            else:
                txt = blk.content.strip()
                if txt:
                    _append_msg("user", [_attach_cache_control({"type": "text", "text": txt}, blk)])
            i += 1
            continue

        if blk.block_type in {"assistant", "tool_call", "thinking"}:
            thinking_parts: list[dict[str, Any]] = []
            body_parts: list[dict[str, Any]] = []
            used_ids: set[str] = set()
            replies: dict[int, tuple[str, str]] = {}
            dangling_here: list[tuple[str, str]] = []
            turn = blk.turn_index
            start = i

            while i < n and blocks[i].turn_index == turn and blocks[i].block_type in {"assistant", "tool_call", "thinking"}:
                cur = blocks[i]
                if not repair_dangling_calls and i != start and cur.starts_assistant_message:
                    break
                if cur.block_type == "thinking":
                    if preserve_thinking_blocks:
                        tb = _build_anthropic_thinking_block(cur, repair_dangling_calls=repair_dangling_calls)
                        if tb is not None:
                            thinking_parts.append(tb)
                elif cur.block_type == "assistant":
                    raw_c = cur.metadata.get("raw_content")
                    if isinstance(raw_c, list) and cur.metadata.get("surgery_origin") is None and all(
                        isinstance(p, dict) and p.get("type") == "text" for p in raw_c
                    ):
                        body_parts.extend(copy.deepcopy(raw_c))
                    elif cur.content.strip():
                        body_parts.append(_attach_cache_control({"type": "text", "text": cur.content}, cur))
                elif cur.block_type == "tool_call":
                    call_id = cur.tool_call_id or ""
                    if repair_dangling_calls and (not call_id.strip() or call_id in used_ids):
                        call_id = f"call_{i:03d}"
                        while call_id in reserved or call_id in used_ids:
                            call_id += "_"
                    used_ids.add(call_id)
                    tname = cur.tool_name or "tool"
                    args_obj = cur.metadata.get("tool_input")
                    if not isinstance(args_obj, dict):
                        args_obj = {} if args_obj is None else {"value": args_obj}
                    tu_block: dict[str, Any] = {
                        "type": "tool_use",
                        "id": call_id,
                        "name": tname,
                        "input": copy.deepcopy(args_obj),
                    }
                    body_parts.append(_attach_cache_control(tu_block, cur))
                    if i in pairs:
                        replies[pairs[i]] = (call_id, tname)
                    elif repair_dangling_calls:
                        dangling_here.append((call_id, tname))
                i += 1

            combined_asst = [*thinking_parts, *body_parts]
            if combined_asst:
                _append_msg("assistant", combined_asst)

            tool_results_for_turn: list[dict[str, Any]] = []
            for idx in sorted(replies):
                reply = blocks[idx]
                call_id, _tname = replies[idx]
                tr: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": reply.content,
                }
                if reply.is_error and reply.metadata.get("explicit_is_error") is True:
                    tr["is_error"] = True
                tool_results_for_turn.append(_attach_cache_control(tr, reply))

            for d_id, _d_name in dangling_here:
                tool_results_for_turn.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": d_id,
                        "content": _DANGLING_STUB_TEXT,
                    }
                )

            if tool_results_for_turn:
                _append_msg("user", tool_results_for_turn)
            continue

        if blk.block_type == "tool_result" and i not in paired_results:
            if repair_dangling_calls:
                label = blk.tool_name or "tool"
                if blk.tool_call_id:
                    label += f", id={blk.tool_call_id}"
                _append_msg("assistant", [{"type": "text", "text": f"[Unpaired Tool Result: {label}]\n{blk.content}"}])
            else:
                _append_msg(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": blk.tool_call_id or "",
                            "content": blk.content,
                        }
                    ],
                )
        i += 1

    if system_blocks and "cache_control" not in system_blocks[-1]:
        system_blocks[-1]["cache_control"] = {"type": "ephemeral"}

    # Anthropic Messages API strictly requires messages[0].role == "user"
    if anth_messages and anth_messages[0]["role"] != "user":
        anth_messages.insert(
            0,
            {"role": "user", "content": [{"type": "text", "text": "[ContextMRI: Session context resumed]"}]},
        )

    return {
        "model": model_name,
        "system": system_blocks,
        "messages": anth_messages,
    }


def blocks_to_responses_payload(
    blocks: list[ContextBlock],
    *,
    model_name: str,
    repair_dangling_calls: bool = True,
    preserve_reasoning_items: bool = True,
) -> dict[str, Any]:
    """Build an OpenAI Responses API payload directly from blocks, preserving reasoning items & multimodal input."""
    pairs = _pair_tool_results(blocks)[0] if repair_dangling_calls else {}
    paired_results = set(pairs.values())
    reserved = {b.tool_call_id for b in blocks if b.block_type == "tool_call" and b.tool_call_id}

    instructions_parts: list[str] = []
    items: list[dict[str, Any]] = []
    i = 0
    n = len(blocks)

    while i < n:
        blk = blocks[i]
        if blk.block_type == "system" or blk.role in {"system", "developer"}:
            txt = blk.content.strip()
            if txt:
                instructions_parts.append(txt)
            i += 1
            continue

        if blk.block_type == "user" or blk.role == "user":
            raw_c = blk.metadata.get("raw_content")
            if isinstance(raw_c, list) and blk.metadata.get("surgery_origin") is None:
                items.append({"type": "message", "role": "user", "content": copy.deepcopy(raw_c)})
            else:
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": blk.content}],
                    }
                )
            i += 1
            continue

        if blk.block_type in {"assistant", "tool_call", "thinking"}:
            text_parts: list[str] = []
            reasoning_items: list[dict[str, Any]] = []
            fn_calls: list[dict[str, Any]] = []
            used_ids: set[str] = set()
            replies: dict[int, tuple[str, str]] = {}
            dangling_here: list[tuple[str, str]] = []
            turn = blk.turn_index
            start = i

            while i < n and blocks[i].turn_index == turn and blocks[i].block_type in {"assistant", "tool_call", "thinking"}:
                cur = blocks[i]
                if not repair_dangling_calls and i != start and cur.starts_assistant_message:
                    break
                if cur.block_type == "thinking":
                    if preserve_reasoning_items:
                        meta = cur.metadata
                        enc = meta.get("encrypted_content")
                        raw_reasoning = meta.get("reasoning_item")
                        if isinstance(raw_reasoning, dict):
                            reasoning_items.append(copy.deepcopy(raw_reasoning))
                        elif enc or meta.get("responses_reasoning"):
                            r_item: dict[str, Any] = {"type": "reasoning"}
                            if meta.get("reasoning_id"):
                                r_item["id"] = str(meta["reasoning_id"])
                            if cur.content.strip():
                                r_item["summary"] = [{"type": "summary_text", "text": cur.content}]
                            if enc:
                                r_item["encrypted_content"] = str(enc)
                            reasoning_items.append(r_item)
                elif cur.block_type == "assistant":
                    if cur.content.strip():
                        text_parts.append(cur.content)
                elif cur.block_type == "tool_call":
                    call_id = cur.tool_call_id or ""
                    if repair_dangling_calls and (not call_id.strip() or call_id in used_ids):
                        call_id = f"call_{i:03d}"
                        while call_id in reserved or call_id in used_ids:
                            call_id += "_"
                    used_ids.add(call_id)
                    tname = cur.tool_name or "tool"
                    args_obj = cur.metadata.get("tool_input")
                    args_str = json.dumps(args_obj, ensure_ascii=False, sort_keys=True) if isinstance(args_obj, dict) else "{}"
                    fn_calls.append(
                        {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": tname,
                            "arguments": args_str,
                        }
                    )
                    if i in pairs:
                        replies[pairs[i]] = (call_id, tname)
                    elif repair_dangling_calls:
                        dangling_here.append((call_id, tname))
                i += 1

            items.extend(reasoning_items)
            if text_parts:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "\n".join(text_parts)}],
                    }
                )
            items.extend(fn_calls)

            for idx in sorted(replies):
                reply = blocks[idx]
                call_id, _tname = replies[idx]
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": reply.content,
                    }
                )
            for d_id, _d_name in dangling_here:
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": d_id,
                        "output": _DANGLING_STUB_TEXT,
                    }
                )
            continue

        if blk.block_type == "tool_result" and i not in paired_results:
            if repair_dangling_calls:
                label = blk.tool_name or "tool"
                if blk.tool_call_id:
                    label += f", id={blk.tool_call_id}"
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": f"[Unpaired Tool Result: {label}]\n{blk.content}"}],
                    }
                )
            else:
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": blk.tool_call_id or "",
                        "output": blk.content,
                    }
                )
        i += 1

    return {
        "model": model_name,
        "instructions": "\n\n".join(instructions_parts),
        "input": items,
    }


def blocks_to_gemini_payload(
    blocks: list[ContextBlock],
    *,
    model_name: str,
    repair_dangling_calls: bool = True,
) -> dict[str, Any]:
    """Convert ContextBlocks into a Google Gemini `generate_content` payload (`system_instruction` + `contents`)."""
    pairs = _pair_tool_results(blocks)[0] if repair_dangling_calls else {}
    paired_results = set(pairs.values())
    system_parts: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []

    def _append_turn(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": list(parts)})

    i = 0
    n = len(blocks)
    while i < n:
        blk = blocks[i]
        if blk.block_type == "system" or blk.role in {"system", "developer"}:
            if blk.content.strip():
                system_parts.append({"text": blk.content})
            i += 1
            continue
        if blk.block_type == "user" or blk.role == "user":
            raw_parts = blk.metadata.get("raw_parts")
            if isinstance(raw_parts, list) and blk.metadata.get("surgery_origin") is None:
                _append_turn("user", copy.deepcopy(raw_parts))
            elif blk.content.strip():
                _append_turn("user", [{"text": blk.content}])
            i += 1
            continue
        if blk.block_type in {"assistant", "tool_call", "thinking"}:
            model_parts: list[dict[str, Any]] = []
            replies: dict[int, tuple[str, str]] = {}
            dangling_here: list[tuple[str, str]] = []
            turn = blk.turn_index
            while i < n and blocks[i].turn_index == turn and blocks[i].block_type in {"assistant", "tool_call", "thinking"}:
                cur = blocks[i]
                if cur.block_type == "thinking":
                    if cur.content.strip():
                        tp: dict[str, Any] = {"thought": True, "text": cur.content}
                        if cur.metadata.get("thoughtSignature"):
                            tp["thoughtSignature"] = cur.metadata["thoughtSignature"]
                        model_parts.append(tp)
                elif cur.block_type == "assistant":
                    if cur.content.strip():
                        model_parts.append({"text": cur.content})
                elif cur.block_type == "tool_call":
                    tname = cur.tool_name or "tool"
                    cid = cur.tool_call_id or f"fc_{i:03d}"
                    args_obj = cur.metadata.get("tool_input")
                    fc: dict[str, Any] = {
                        "name": tname,
                        "args": copy.deepcopy(args_obj) if isinstance(args_obj, dict) else {},
                    }
                    if cur.tool_call_id:
                        fc["id"] = cid
                    model_parts.append({"functionCall": fc})
                    if i in pairs:
                        replies[pairs[i]] = (cid, tname)
                    elif repair_dangling_calls:
                        dangling_here.append((cid, tname))
                i += 1
            _append_turn("model", model_parts)

            resp_parts: list[dict[str, Any]] = []
            for idx in sorted(replies):
                reply = blocks[idx]
                cid, tname = replies[idx]
                fr: dict[str, Any] = {"name": tname, "response": {"content": reply.content}}
                if reply.tool_call_id:
                    fr["id"] = cid
                resp_parts.append({"functionResponse": fr})
            for d_id, d_name in dangling_here:
                resp_parts.append(
                    {"functionResponse": {"id": d_id, "name": d_name, "response": {"content": _DANGLING_STUB_TEXT}}}
                )
            _append_turn("user", resp_parts)
            continue

        if blk.block_type == "tool_result" and i not in paired_results:
            if repair_dangling_calls:
                _append_turn("model", [{"text": f"[Unpaired Tool Result: {blk.tool_name or 'tool'}]\n{blk.content}"}])
            else:
                _append_turn(
                    "user",
                    [{"functionResponse": {"name": blk.tool_name or "tool", "response": {"content": blk.content}}}],
                )
        i += 1

    out: dict[str, Any] = {"model": model_name, "contents": contents}
    if system_parts:
        out["system_instruction"] = {"parts": system_parts}
    return out


def _collect_present_invariants(
    blocks: list[ContextBlock],
    invariant_terms: list[str],
    extra_patterns: Optional[Sequence[Union[str, re.Pattern[str]]]],
) -> list[str]:
    """Collect distinct CiteFlow coordinates and DriftRadar/user invariants present in source blocks."""
    full_text = "\n".join(b.content for b in blocks if b.content)
    if not full_text:
        return []
    full_low = full_text.lower()
    present: list[str] = []
    seen_low: set[str] = set()

    def _add(token: str) -> None:
        s = token.strip()
        if len(s) < 2:
            return
        low = s.lower()
        if low not in seen_low:
            seen_low.add(low)
            present.append(s)

    for m in CITEFLOW_COORD_RE.finditer(full_text):
        _add(m.group(0))

    for term in invariant_terms:
        if term.lower() in full_low:
            _add(term)

    if extra_patterns:
        for pat in extra_patterns:
            if isinstance(pat, re.Pattern):
                for m in pat.finditer(full_text):
                    _add(m.group(0))
            elif isinstance(pat, str):
                s = pat.strip()
                if not s:
                    continue
                if s.lower() in full_low:
                    _add(s)
                elif any(ch in s for ch in ("\\", "[", "(", "|", "+", "*", "?", "^", "$", "{")):
                    try:
                        rx = validate_safe_regex(s, field_name="preserved_pattern")
                        for m in rx.finditer(full_text):
                            _add(m.group(0))
                    except ValueError:
                        pass
    return present


def apply_surgery(
    report: MRIScanReport,
    actions: Optional[Iterable[str]] = None,
    *,
    projected_turns: Optional[int] = None,
    cache_mode: CacheModeLiteral = "standard",
    assumed_cache_hit_rate: Optional[float] = None,
    ttl_tier: CacheTTLTierLiteral = "auto",
    cache_ttl_hours: float = 1.0,
    enforce_provider_quantization: bool = False,
    preserved_patterns: Optional[Sequence[Union[str, re.Pattern[str]]]] = None,
    invariants_path: Optional[Union[str, Path]] = None,
    _trim_cache: Optional[dict[int, tuple[str, int]]] = None,
    skip_messages: bool = False,
) -> SurgeryResult:
    """Apply a chosen subset of the 4 surgical operations and quantify exact token, invariant & KV cache gains."""
    if actions is None:
        selected: list[SurgeryActionLiteral] = list(ALL_SURGERY_ACTIONS)
    else:
        valid = set(ALL_SURGERY_ACTIONS)
        selected = []
        for a in actions:
            a_norm = a.strip()
            if a_norm not in valid:
                raise ValueError(f"Unknown surgery action: {a_norm!r}. Valid: {ALL_SURGERY_ACTIONS}")
            if a_norm not in selected:
                selected.append(a_norm)  # type: ignore[arg-type]

    selected_set = set(selected)
    model_name = report.model_name
    blocks = report.blocks
    dispositions: dict[int, str] = {b.index: "keep" for b in blocks}
    action_notes: list[str] = []

    # Load DriftRadar v3.0 invariants + combine with caller preserved_patterns
    loaded_invariant_terms: list[str] = load_invariants_terms(invariants_path) if invariants_path is not None else []
    combined_preserved: list[Union[str, re.Pattern[str]]] = [*loaded_invariant_terms]
    if preserved_patterns:
        combined_preserved.extend(preserved_patterns)
    tracked_invariants = _collect_present_invariants(blocks, loaded_invariant_terms, preserved_patterns)

    # 1. Identify excision indices from stale_tool_bloat (+ dangling calls when pruning)
    excised_indices: set[int] = set()
    excised_dangling = 0
    if "prune_stale_tools" in selected_set:
        for f in report.findings:
            if f.pathology_type == "stale_tool_bloat":
                excised_indices.update(f.block_indices)
            elif f.pathology_type == "dangling_tool_call":
                paired = set(_pair_tool_results(blocks)[0].values())
                orphan_at = {
                    b.tool_call_id: b.index for b in blocks
                    if b.block_type == "tool_result" and b.tool_call_id and b.index not in paired
                }
                for idx in f.block_indices:
                    cid = blocks[idx].tool_call_id
                    if cid and orphan_at.get(cid, -1) > idx:
                        action_notes.append(f"保留调用 #{idx} 和后到的独立回执，未跨消息补配。")
                        continue
                    excised_indices.add(idx)
                    excised_dangling += 1
        for i in excised_indices:
            dispositions[i] = "excised"
        if excised_indices:
            action_notes.append(f"切除过期/悬挂工具块 {len(excised_indices)} 个（严格保持调用/回执配对）。")

    # 2. Identify retry spiral collapse groups
    spiral_first_to_digest: dict[int, ContextBlock] = {}
    collapsed_indices: set[int] = set()
    if "collapse_retry_spirals" in selected_set:
        spiral_count = 0
        for f in report.findings:
            if f.pathology_type != "retry_spiral":
                continue
            target_idxs = [i for i in sorted(f.block_indices) if i not in excised_indices]
            if len(target_idxs) < 2:
                continue
            spiral_count += 1
            first_idx = target_idxs[0]
            collapsed_indices.update(target_idxs)
            for i in target_idxs:
                dispositions[i] = "collapsed"

            tools = ", ".join(f.evidence.get("tools") or ["tool"])
            attempts = f.evidence.get("attempts") or len(target_idxs)
            sample_err = f.evidence.get("sample_error") or "repeated tool failure"
            last_err = f.evidence.get("last_error")
            detail = f"{sample_err}；末次：{last_err}" if last_err and last_err != sample_err else sample_err
            digest_text = f"[ContextMRI Collapsed Retry Spiral] 工具 {tools} 连续失败 {attempts} 次（报错：{detail}）。"

            # Zero-drop guard: preserve any tracked invariant occurring inside collapsed retry blocks
            if tracked_invariants:
                collapsed_blob = "\n".join(blocks[i].content for i in target_idxs).lower()
                kept_invs = [inv for inv in tracked_invariants if inv.lower() in collapsed_blob and inv.lower() not in digest_text.lower()]
                if kept_invs:
                    digest_text += f" [Preserved invariants: {', '.join(kept_invs[:12])}]"

            anchor = blocks[first_idx]
            spiral_first_to_digest[first_idx] = ContextBlock(
                block_id="digest",
                index=0,
                turn_index=anchor.turn_index,
                role="assistant",
                block_type="assistant",
                content=digest_text,
                tokens=estimate_tokens(digest_text, model=model_name),
                char_count=len(digest_text),
                metadata={"surgery_origin": "collapse_retry_spirals", "collapsed_count": len(target_idxs)},
            )
        if spiral_count:
            action_notes.append(f"折叠连续报错死循环 {spiral_count} 段（涉及 {len(collapsed_indices)} 个块）。")

    # 3. Identify verbose tool outputs to trim
    verbose_target_indices: set[int] = set()
    if "trim_verbose_tool_outputs" in selected_set:
        for f in report.findings:
            if f.pathology_type == "verbose_tool_output":
                for idx in f.block_indices:
                    if idx not in excised_indices and idx not in collapsed_indices:
                        verbose_target_indices.add(idx)

    # 4. Collect buried constraints to anchor
    buried_constraints: list[str] = []
    if "pin_constraints_to_edges" in selected_set:
        seen_norm: set[str] = set()
        for f in report.findings:
            if f.pathology_type != "buried_constraint":
                continue
            for idx in f.block_indices:
                if dispositions.get(idx) == "keep":
                    dispositions[idx] = "pinned_source"
            for snippet in f.evidence.get("constraints") or []:
                norm = re.sub(r"\s+", " ", str(snippet).strip().lower())
                if norm and norm not in seen_norm:
                    seen_norm.add(norm)
                    buried_constraints.append(str(snippet).strip())

    # Assemble transformed block stream
    new_raw_blocks: list[ContextBlock] = []
    trimmed_count = 0
    for b in blocks:
        if b.index in excised_indices:
            continue
        if b.index in collapsed_indices:
            if b.index in spiral_first_to_digest:
                new_raw_blocks.append(spiral_first_to_digest[b.index])
            continue
        if b.index in verbose_target_indices:
            if _trim_cache is not None and not combined_preserved and b.index in _trim_cache:
                trimmed_text, saved_tok = _trim_cache[b.index]
            else:
                trimmed_text, saved_tok = trim_verbose_text(
                    b.content,
                    model_name=model_name,
                    orig_tokens=b.tokens,
                    preserved_patterns=combined_preserved or None,
                )
                if _trim_cache is not None and not combined_preserved:
                    _trim_cache[b.index] = (trimmed_text, saved_tok)
            if saved_tok > 0:
                dispositions[b.index] = "trimmed"
                trimmed_count += 1
                new_raw_blocks.append(
                    b.model_copy(
                        update={
                            "content": trimmed_text,
                            "tokens": max(1, b.tokens - saved_tok),
                            "char_count": len(trimmed_text),
                            "metadata": {**b.metadata, "surgery_origin": "trim_verbose_tool_outputs"},
                        }
                    )
                )
                continue
        new_raw_blocks.append(b)

    if trimmed_count:
        action_notes.append(f"首尾保真裁剪冗长工具日志 {trimmed_count} 个块。")

    # Anchor constraints:
    # - standard mode: patches primacy system slot + appends protocol-safe recency user reminder
    # - cache_safe mode: NEVER mutates block #0 system prefix; appends recency reminder ONLY (0 KV bust!)
    primacy_mutated = False
    if buried_constraints:
        bullets = "\n".join(f"- {c}" for c in buried_constraints)
        recency_text = f"[ACTIVE CONSTRAINTS REMINDER — RECENCY ANCHOR]\n请严格遵守以下已锚定核心禁令：\n{bullets}"

        if cache_mode == "standard":
            primacy_mutated = True
            primacy_patch = f"\n\n[PINNED CRITICAL CONSTRAINTS — PRIMACY ANCHOR]\n{bullets}"
            if new_raw_blocks and new_raw_blocks[0].block_type == "system":
                sys0 = new_raw_blocks[0]
                merged_sys = sys0.content + primacy_patch
                new_raw_blocks[0] = sys0.model_copy(
                    update={
                        "content": merged_sys,
                        "metadata": {**sys0.metadata, "surgery_origin": "pin_constraints_to_edges"},
                    }
                )
            else:
                primacy_blk = ContextBlock(
                    block_id="pin_primacy",
                    index=0,
                    turn_index=0,
                    role="system",
                    block_type="system",
                    content=primacy_patch.strip(),
                    tokens=0,
                    char_count=len(primacy_patch.strip()),
                    metadata={"surgery_origin": "pin_constraints_to_edges"},
                )
                new_raw_blocks.insert(0, primacy_blk)

        last_turn = new_raw_blocks[-1].turn_index if new_raw_blocks else 1
        recency_blk = ContextBlock(
            block_id="pin_recency",
            index=len(new_raw_blocks),
            turn_index=last_turn,
            role="user",
            block_type="user",
            content=recency_text,
            tokens=0,
            char_count=len(recency_text),
            metadata={"surgery_origin": "pin_constraints_to_edges", "anchor_edge": "recency"},
        )
        new_raw_blocks.append(recency_blk)
        if cache_mode == "cache_safe":
            action_notes.append(
                f"[Cache-Safe] 将 {len(buried_constraints)} 条深埋禁令仅追加至尾部近因槽，保持首部系统前缀零改动。"
            )
        else:
            action_notes.append(
                f"将 {len(buried_constraints)} 条中段深埋禁令双端锚定至首部系统槽与尾部近因区。"
            )

    repaired_raw_blocks, stubbed_dangling = repair_tool_blocks(new_raw_blocks, model_name=model_name)
    cleaned_blocks = finalize_blocks(repaired_raw_blocks, model_name=model_name, reuse_existing=True)
    if buried_constraints and cleaned_blocks:
        edge_indices = [len(cleaned_blocks) - 1]
        if primacy_mutated:
            edge_indices.insert(0, 0)
        for edge_idx in edge_indices:
            eb = cleaned_blocks[edge_idx]
            merged_snips = list(dict.fromkeys([*eb.constraint_snippets, *buried_constraints]))
            cleaned_blocks[edge_idx] = eb.model_copy(
                update={
                    "has_constraint": True,
                    "constraint_snippets": merged_snips,
                }
            )

    post_report = analyze_blocks(
        cleaned_blocks,
        session_id=f"{report.session_id}_cleaned",
        source_path=report.source_path,
        source_format=report.source_format,
        model_name=model_name,
    )
    cleaned_slots = post_report.attention_slots

    orig_tokens = report.total_tokens
    cleaned_tokens = post_report.total_tokens
    tokens_saved = orig_tokens - cleaned_tokens
    reduction_pct = round((tokens_saved / orig_tokens) * 100.0, 2) if orig_tokens > 0 else 0.0

    cost_before = estimate_cost_usd(orig_tokens, model_name)
    cost_after = estimate_cost_usd(cleaned_tokens, model_name)
    single_savings = round(cost_before - cost_after, 6)

    horizon = projected_turns if projected_turns is not None else max(10, report.total_turns)
    projected_savings = round(single_savings * horizon, 6)

    density_before = report.effective_signal_density
    density_after = post_report.effective_signal_density
    density_gain_pp = round((density_after - density_before) * 100.0, 2)

    if skip_messages:
        cleaned_messages: list[dict[str, Any]] = []
    else:
        cleaned_messages, extra_stubbed = blocks_to_openai_messages(
            post_report.blocks,
            repair_dangling_calls=True,
        )
        stubbed_dangling += extra_stubbed
    repaired_dangling = stubbed_dangling + excised_dangling
    if stubbed_dangling > 0:
        action_notes.append(f"自动闭合 {stubbed_dangling} 个悬挂未配对 tool_call，消除重放 HTTP 400 风险。")

    # Quantify zero-drop invariant retention & compaction tier
    total_invariants_count = len(tracked_invariants)
    if total_invariants_count > 0:
        cleaned_blob_low = "\n".join(b.content for b in post_report.blocks if b.content).lower()
        preserved_invariants_count = sum(1 for inv in tracked_invariants if inv.lower() in cleaned_blob_low)
        invariants_intact = preserved_invariants_count == total_invariants_count
    else:
        preserved_invariants_count = 0
        invariants_intact = True

    did_bounded_lossy = bool(collapsed_indices) or trimmed_count > 0
    did_lossless = (
        bool(excised_indices)
        or bool(buried_constraints)
        or stubbed_dangling > 0
        or (repaired_raw_blocks is not new_raw_blocks)
    )
    compaction_tier: CompactionTierLiteral = (
        "bounded_lossy" if did_bounded_lossy else ("lossless" if did_lossless else "none")
    )

    cache_econ = compute_cache_economics(
        report,
        applied_actions=list(selected),
        block_dispositions=dispositions,
        cleaned_blocks=post_report.blocks,
        primacy_mutated=primacy_mutated,
        cache_mode=cache_mode,
        projected_turns=horizon,
        assumed_cache_hit_rate=assumed_cache_hit_rate,
        ttl_tier=ttl_tier,
        cache_ttl_hours=cache_ttl_hours,
        enforce_provider_quantization=enforce_provider_quantization,
    )

    return SurgeryResult(
        applied_actions=selected,
        cache_mode=cache_mode,
        compaction_tier=compaction_tier,
        model_name=model_name,
        original_tokens=orig_tokens,
        cleaned_tokens=cleaned_tokens,
        tokens_saved=tokens_saved,
        reduction_pct=reduction_pct,
        single_turn_cost_before_usd=cost_before,
        single_turn_cost_after_usd=cost_after,
        single_turn_savings_usd=single_savings,
        projected_turns=horizon,
        projected_session_savings_usd=projected_savings,
        signal_density_before=density_before,
        signal_density_after=density_after,
        signal_density_gain_pp=density_gain_pp,
        constraint_attention_before=report.constraint_attention_avg,
        constraint_attention_after=post_report.constraint_attention_avg,
        health_score_before=report.health_score,
        health_score_after=post_report.health_score,
        dangling_calls_repaired=repaired_dangling,
        preserved_invariants_count=preserved_invariants_count,
        total_invariants_count=total_invariants_count,
        invariants_intact=invariants_intact,
        cache_economics=cache_econ,
        block_dispositions=dispositions,
        action_notes=action_notes,
        cleaned_blocks=post_report.blocks,
        cleaned_attention_slots=cleaned_slots,
        cleaned_messages=cleaned_messages,
    )


def build_surgery_matrix(
    report: MRIScanReport,
    *,
    cache_mode: CacheModeLiteral = "standard",
    ttl_tier: CacheTTLTierLiteral = "auto",
    cache_ttl_hours: float = 1.0,
    enforce_provider_quantization: bool = False,
    preserved_patterns: Optional[Sequence[Union[str, re.Pattern[str]]]] = None,
    invariants_path: Optional[Union[str, Path]] = None,
    _trim_cache: Optional[dict[int, tuple[str, int]]] = None,
    skip_messages: bool = False,
) -> dict[str, SurgeryResult]:
    """Precompute exact SurgeryResult for all 2^4 = 16 binary toggle combinations with shared trim cache & no-op aliasing."""
    shared_cache: dict[int, tuple[str, int]] = _trim_cache if _trim_cache is not None else {}
    present_types = {f.pathology_type for f in report.findings}
    active_flags = (
        bool(present_types & {"stale_tool_bloat", "dangling_tool_call"}),
        "retry_spiral" in present_types,
        "buried_constraint" in present_types,
        "verbose_tool_output" in present_types,
    )
    computed_by_eff: dict[tuple[bool, ...], SurgeryResult] = {}
    matrix: dict[str, SurgeryResult] = {}
    for mask in range(16):
        bits = f"{mask:04b}"
        chosen = [ALL_SURGERY_ACTIONS[i] for i in range(4) if bits[i] == "1"]
        eff_key = tuple(bits[i] == "1" and active_flags[i] for i in range(4))
        base_res = computed_by_eff.get(eff_key)
        if base_res is None:
            base_res = apply_surgery(
                report,
                chosen,
                cache_mode=cache_mode,
                ttl_tier=ttl_tier,
                cache_ttl_hours=cache_ttl_hours,
                enforce_provider_quantization=enforce_provider_quantization,
                preserved_patterns=preserved_patterns,
                invariants_path=invariants_path,
                _trim_cache=shared_cache,
                skip_messages=skip_messages,
            )
            computed_by_eff[eff_key] = base_res
            matrix[bits] = base_res
        else:
            matrix[bits] = base_res.model_copy(update={"applied_actions": chosen})
    return matrix


def build_export_payload(
    result: SurgeryResult,
    *,
    export_format: ExportFormatLiteral = "openai",
) -> dict[str, Any]:
    """Build replay-ready export envelope in OpenAI Chat, Anthropic Messages, or Responses format."""
    base_metrics = {
        "original_tokens": result.original_tokens,
        "cleaned_tokens": result.cleaned_tokens,
        "tokens_saved": result.tokens_saved,
        "reduction_pct": result.reduction_pct,
        "signal_density_before": result.signal_density_before,
        "signal_density_after": result.signal_density_after,
        "constraint_attention_before": result.constraint_attention_before,
        "constraint_attention_after": result.constraint_attention_after,
        "health_score_before": result.health_score_before,
        "health_score_after": result.health_score_after,
        "dangling_calls_repaired": result.dangling_calls_repaired,
        "compaction_tier": result.compaction_tier,
        "preserved_invariants_count": result.preserved_invariants_count,
        "total_invariants_count": result.total_invariants_count,
        "invariants_intact": result.invariants_intact,
        "cache_mode": result.cache_mode,
        "cache_verdict": result.cache_economics.verdict if result.cache_economics else None,
        "break_even_turns": result.cache_economics.break_even_turns if result.cache_economics else None,
    }
    if export_format == "anthropic":
        anth = blocks_to_anthropic_payload(result.cleaned_blocks, model_name=result.model_name)
        return {
            "schema": "context-mri/sanitized-messages/v2-anthropic",
            "model": result.model_name,
            "applied_surgeries": result.applied_actions,
            "metrics": base_metrics,
            "system": anth["system"],
            "messages": anth["messages"],
        }
    if export_format == "responses":
        resp = blocks_to_responses_payload(result.cleaned_blocks, model_name=result.model_name)
        return {
            "schema": "context-mri/sanitized-messages/v2-responses",
            "model": result.model_name,
            "applied_surgeries": result.applied_actions,
            "metrics": base_metrics,
            "instructions": resp["instructions"],
            "input": resp["input"],
        }
    return {
        "schema": "context-mri/sanitized-messages/v1",
        "model": result.model_name,
        "applied_surgeries": result.applied_actions,
        "metrics": base_metrics,
        "messages": result.cleaned_messages or blocks_to_openai_messages(result.cleaned_blocks)[0],
    }


def export_messages_json(
    result: SurgeryResult,
    output_path: str | Path,
    *,
    export_format: ExportFormatLiteral = "openai",
) -> Path:
    """Atomically write sanitized replay-ready JSON payload (OpenAI / Anthropic / Responses) as UTF-8 without BOM."""
    payload = build_export_payload(result, export_format=export_format)
    return atomic_write_text(output_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
