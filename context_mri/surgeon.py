"""Deterministic Context Surgery Engine v2.0.

Implements 4 composable, lossless/low-loss context surgeries with:
- KV Prompt Cache Economics (bust penalty, break-even turns, and `--cache-safe` prefix-preserving mode)
- Automatic dangling `tool_call` closure for interrupted real Coding Agent traces
- Multi-protocol replay-valid export (`openai` Chat Completions, `anthropic` Messages, `responses` API)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

from .adapters.base import finalize_blocks
from .analyzer import _pair_tool_results, analyze_blocks
from .cache_economics import compute_cache_economics
from .io_utils import atomic_write_text
from .models import (
    CacheModeLiteral,
    ContextBlock,
    MRIScanReport,
    SurgeryActionLiteral,
    SurgeryResult,
)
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


def trim_verbose_text(
    text: str,
    model_name: str,
    *,
    head_lines: int = 6,
    tail_lines: int = 5,
    max_salient_middle: int = 4,
    orig_tokens: Optional[int] = None,
) -> tuple[str, int]:
    """Structurally trim an oversized tool output while preserving head, tail, and salient lines."""
    lines = text.splitlines()
    if len(lines) <= head_lines + tail_lines + 3:
        if len(text) <= 1400:
            return text, 0
        head = text[:520]
        tail = text[-420:]
        omitted_chars = len(text) - len(head) - len(tail)
        orig_tok = orig_tokens if orig_tokens is not None and orig_tokens > 0 else estimate_tokens(text, model=model_name)
        edge_tok = estimate_tokens(head + "\n" + tail, model=model_name)
        omitted_tok = max(0, orig_tok - edge_tok)
        trimmed = f"{head}\n[... ContextMRI trimmed {omitted_chars} chars (~{omitted_tok} tokens) ...]\n{tail}"
        saved = max(0, orig_tok - estimate_tokens(trimmed, model=model_name))
        return trimmed, saved

    head = lines[:head_lines]
    tail = lines[-tail_lines:]
    middle = lines[head_lines:-tail_lines]

    salient: list[str] = []
    seen_salient: set[str] = set()
    for ln in middle:
        stripped = ln.strip()
        if not stripped or stripped in seen_salient:
            continue
        if _SALIENT_LINE_RE.search(stripped):
            salient.append(ln)
            seen_salient.add(stripped)
            if len(salient) >= max_salient_middle:
                break

    orig_tok = orig_tokens if orig_tokens is not None and orig_tokens > 0 else estimate_tokens(text, model=model_name)
    kept_preview_tok = estimate_tokens("\n".join([*head, *salient, *tail]), model=model_name)
    omitted_count = max(0, len(middle) - len(salient))
    omitted_tok = max(0, orig_tok - kept_preview_tok)
    marker = f"[... ContextMRI trimmed {omitted_count} noisy lines (~{omitted_tok} tokens) ...]"

    pieces = [*head, marker]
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
                # Ensure replies are contiguous immediately after this assistant/tool_call group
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
            messages.append({"role": "system", "content": blk.content})
            i += 1
            continue

        if blk.block_type == "user" or blk.role == "user":
            messages.append({"role": "user", "content": blk.content})
            i += 1
            continue

        if blk.block_type in {"assistant", "tool_call"}:
            text_parts: list[str] = []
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

            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else (None if tool_calls else ""),
            }
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)

            # Keep parallel results in source order and contiguous even when an
            # unrelated or duplicate result was recorded in the same batch.
            for idx in sorted(replies):
                reply = blocks[idx]
                call_id, tname = replies[idx]
                tool_msg = {"role": "tool", "tool_call_id": call_id, "content": reply.content}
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
                # Preserve orphaned data without inventing another user instruction.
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


def blocks_to_anthropic_payload(
    blocks: list[ContextBlock], *, model_name: str, repair_dangling_calls: bool = True
) -> dict[str, Any]:
    """Convert ContextBlocks into an Anthropic Messages API payload.

    Guarantees:
    - All system blocks move to top-level `system` with an ephemeral KV `cache_control` breakpoint.
    - ZERO `role="system"` entries inside `messages[]`.
    - Strict `user` / `assistant` alternation (consecutive same-role turns merged cleanly).
    - By default, every `tool_use` has a matching `tool_result` in the immediately following `user` turn.
      Disable repairs to diagnose the original pairing during A/B replay.
    """
    openai_msgs, _ = blocks_to_openai_messages(blocks, repair_dangling_calls=repair_dangling_calls)
    system_blocks: list[dict[str, Any]] = []
    anth_messages: list[dict[str, Any]] = []

    def _append_msg(role: str, content_blocks: list[dict[str, Any]]) -> None:
        if not content_blocks:
            return
        if anth_messages and anth_messages[-1]["role"] == role:
            anth_messages[-1]["content"].extend(content_blocks)
        else:
            anth_messages.append({"role": role, "content": list(content_blocks)})

    for m in openai_msgs:
        role = m.get("role")
        if role in {"system", "developer"}:
            txt = str(m.get("content") or "").strip()
            if txt:
                system_blocks.append({"type": "text", "text": txt})
        elif role == "user":
            txt = str(m.get("content") or "").strip()
            if txt:
                _append_msg("user", [{"type": "text", "text": txt}])
        elif role == "assistant":
            c_blocks: list[dict[str, Any]] = []
            txt = str(m.get("content") or "").strip()
            if txt:
                c_blocks.append({"type": "text", "text": txt})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_in = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_in = {"raw": str(raw_args)}
                c_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": str(fn.get("name") or "tool"),
                        "input": parsed_in if isinstance(parsed_in, dict) else {"value": parsed_in},
                    }
                )
            _append_msg("assistant", c_blocks)
        elif role == "tool":
            _append_msg(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": m["tool_call_id"],
                        "content": str(m.get("content") or ""),
                    }
                ],
            )

    if system_blocks:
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
    blocks: list[ContextBlock], *, model_name: str, repair_dangling_calls: bool = True
) -> dict[str, Any]:
    """Build a Responses payload, optionally retaining unpaired items for A/B diagnostics."""
    openai_msgs, _ = blocks_to_openai_messages(blocks, repair_dangling_calls=repair_dangling_calls)
    instructions_parts: list[str] = []
    items: list[dict[str, Any]] = []

    for m in openai_msgs:
        role = m.get("role")
        if role in {"system", "developer"}:
            txt = str(m.get("content") or "").strip()
            if txt:
                instructions_parts.append(txt)
        elif role == "user":
            items.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": str(m.get("content") or "")}],
                }
            )
        elif role == "assistant":
            txt = str(m.get("content") or "").strip()
            if txt:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": txt}],
                    }
                )
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": str(fn.get("name") or "tool"),
                        "arguments": str(fn.get("arguments") or "{}"),
                    }
                )
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": m["tool_call_id"],
                    "output": str(m.get("content") or ""),
                }
            )

    return {
        "model": model_name,
        "instructions": "\n\n".join(instructions_parts),
        "input": items,
    }


def apply_surgery(
    report: MRIScanReport,
    actions: Optional[Iterable[str]] = None,
    *,
    projected_turns: Optional[int] = None,
    cache_mode: CacheModeLiteral = "standard",
    assumed_cache_hit_rate: Optional[float] = None,
    _trim_cache: Optional[dict[int, tuple[str, int]]] = None,
    skip_messages: bool = False,
) -> SurgeryResult:
    """Apply a chosen subset of the 4 surgical operations and quantify exact token + KV cache gains."""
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

    # 1. Identify excision indices from stale_tool_bloat (+ dangling calls when pruning)
    excised_indices: set[int] = set()
    excised_dangling = 0
    if "prune_stale_tools" in selected_set:
        for f in report.findings:
            if f.pathology_type == "stale_tool_bloat":
                excised_indices.update(f.block_indices)
            elif f.pathology_type == "dangling_tool_call":
                # A late receipt is evidence, not a result available at the time of
                # the call. Keep both in source order, with an interruption stub.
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
        # Findings already contain both indices of each stale pair. Expanding by
        # raw call ID here would also delete later calls that reused the same ID.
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
            if _trim_cache is not None and b.index in _trim_cache:
                trimmed_text, saved_tok = _trim_cache[b.index]
            else:
                trimmed_text, saved_tok = trim_verbose_text(
                    b.content, model_name=model_name, orig_tokens=b.tokens
                )
                if _trim_cache is not None:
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

        # Protocol-safe trailing recency anchor (`role="user"` is 100% legal on OpenAI, Anthropic, and Gemini)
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

    cache_econ = compute_cache_economics(
        report,
        applied_actions=list(selected),
        block_dispositions=dispositions,
        cleaned_blocks=post_report.blocks,
        primacy_mutated=primacy_mutated,
        cache_mode=cache_mode,
        projected_turns=horizon,
        assumed_cache_hit_rate=assumed_cache_hit_rate,
    )

    return SurgeryResult(
        applied_actions=selected,
        cache_mode=cache_mode,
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
