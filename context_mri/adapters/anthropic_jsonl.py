"""Anthropic Messages API JSON & Claude Code JSONL trace adapter.

Includes:
1. Per-block streaming merge & snapshot deduplication by `message.id` (preserving
   `thinking`, `redacted_thinking`, `text`, and `tool_use` blocks emitted across lines).
2. Ground-truth `message.usage` & top-level `usage` telemetry extraction including
   5m vs 1h `cache_creation` tiers and per-call `CallUsageSample` series.
3. Extended thinking (`signature`), `redacted_thinking` (`data`), `cache_control`,
   multi-agent tree metadata (`uuid`/`parentUuid`/`isSidechain`/`agentId`), and top-level `tools`.
4. Shell read-intent classification for Claude Code `Bash` tool calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .base import (
    ParsedTrace,
    TraceAdapter,
    append_call_usage_sample,
    build_block,
    classify_tool_call,
    detect_error_signal,
    finalize_blocks,
    flatten_content_text,
    parse_json_args,
    safe_int,
)
from ..models import ContextBlock
from ..tokenizer import estimate_tokens

_SKIP_RECORD_TYPES = frozenset({"summary", "file-history-snapshot", "progress", "queue-operation"})
_ANTHROPIC_BLOCK_TYPES = frozenset({"tool_use", "tool_result", "thinking", "redacted_thinking"})


def _is_progressive_text_update(prev_text: str, new_text: str) -> bool:
    """Detect streaming text snapshots such as 'Reading...' -> 'Reading config.yaml now.'
    or CJK progressive edits ending with '。' before continuation."""
    prev = prev_text.strip()
    new = new_text.strip()
    if not prev or not new:
        return prev == new
    if new == prev or new.startswith(prev):
        return True
    trimmed = prev.rstrip(".…。！？!?,， \t")
    if len(trimmed) >= 3 and new.startswith(trimmed):
        return True
    return False


def _merge_content_items(
    existing: list[Any],
    incoming: list[Any],
    *,
    is_multi_block_snapshot: bool = False,
) -> list[Any]:
    """Merge Claude Code streaming content blocks for one `message.id` without dropping earlier blocks."""
    merged = list(existing)
    for inc_pos, item in enumerate(incoming):
        if isinstance(item, str):
            if item in merged:
                continue
            if merged and isinstance(merged[-1], str) and _is_progressive_text_update(merged[-1], item):
                merged[-1] = item
            else:
                merged.append(item)
            continue
        if not isinstance(item, dict):
            continue

        itype = item.get("type")
        if itype == "tool_use":
            tid = str(item.get("id") or "")
            replaced = False
            for idx, prev in enumerate(merged):
                if not isinstance(prev, dict) or prev.get("type") != "tool_use":
                    continue
                if tid and str(prev.get("id") or "") == tid:
                    merged[idx] = item
                    replaced = True
                    break
                if not tid and prev == item:
                    replaced = True
                    break
            if not replaced:
                merged.append(item)
        elif itype == "thinking":
            new_sig = str(item.get("signature") or "")
            new_txt = str(item.get("thinking") or item.get("text") or "")
            replaced = False
            for idx, prev in enumerate(merged):
                if not isinstance(prev, dict) or prev.get("type") != "thinking":
                    continue
                prev_sig = str(prev.get("signature") or "")
                prev_txt = str(prev.get("thinking") or prev.get("text") or "")
                if (new_sig and prev_sig == new_sig) or (new_txt and new_txt == prev_txt):
                    merged_item = dict(prev)
                    merged_item.update(item)
                    if prev_sig and not new_sig:
                        merged_item["signature"] = prev_sig
                    merged[idx] = merged_item
                    replaced = True
                    break
                if prev_txt and new_txt and _is_progressive_text_update(prev_txt, new_txt):
                    merged_item = dict(prev)
                    merged_item.update(item)
                    if prev_sig and not new_sig:
                        merged_item["signature"] = prev_sig
                    merged[idx] = merged_item
                    replaced = True
                    break
            if not replaced:
                merged.append(item)
        elif itype == "redacted_thinking":
            new_data = str(item.get("data") or "")
            replaced = False
            for idx, prev in enumerate(merged):
                if isinstance(prev, dict) and prev.get("type") == "redacted_thinking":
                    if str(prev.get("data") or "") == new_data:
                        merged[idx] = item
                        replaced = True
                        break
            if not replaced:
                merged.append(item)
        elif itype == "text":
            new_txt = str(item.get("text") or "")
            replaced = False
            # Deduplicate exact match or replace a progressive streaming draft
            for idx in range(len(merged) - 1, -1, -1):
                prev = merged[idx]
                if not isinstance(prev, dict) or prev.get("type") != "text":
                    continue
                prev_txt = str(prev.get("text") or "")
                if prev_txt == new_txt:
                    merged[idx] = item
                    replaced = True
                    break
                if idx == len(merged) - 1 and _is_progressive_text_update(prev_txt, new_txt):
                    merged[idx] = item
                    replaced = True
                    break
                if (
                    is_multi_block_snapshot
                    and idx == inc_pos
                    and _is_progressive_text_update(prev_txt, new_txt)
                ):
                    merged[idx] = item
                    replaced = True
                    break
                break
            if not replaced:
                merged.append(item)
        else:
            if item not in merged:
                merged.append(item)
    return merged


def _extract_tree_meta(rec: dict[str, Any]) -> dict[str, Any]:
    """Extract Claude Code message lineage & explicit subagent/sidechain tree metadata."""
    meta: dict[str, Any] = {}
    uuid_val = rec.get("uuid")
    parent_val = rec.get("parentUuid")
    agent_id = rec.get("agentId")
    is_sidechain = bool(rec.get("isSidechain"))

    if uuid_val:
        meta["msg_uuid"] = str(uuid_val)
        meta["uuid"] = str(uuid_val)
    if parent_val:
        meta["parent_uuid"] = str(parent_val)

    # Only assign explicit subagent/sidechain tree nodes when provenance actually indicates a
    # subagent or sidechain; ordinary linear single-agent messages keep msg_uuid/parent_uuid only.
    if agent_id or is_sidechain:
        if agent_id:
            meta["node_id"] = str(agent_id)
            meta["agent_id"] = str(agent_id)
            meta["node_label"] = str(agent_id)
        elif uuid_val:
            meta["node_id"] = f"sidechain:{uuid_val}"
            meta["node_label"] = f"sidechain:{uuid_val}"
        if parent_val:
            meta["parent_id"] = str(parent_val)
        if is_sidechain:
            meta["is_sidechain"] = True
    return meta


class AnthropicJsonlAdapter(TraceAdapter):
    """Adapter for Claude Code JSONL transcripts and Anthropic Messages API JSON."""

    format_name = "anthropic_jsonl"

    def sniff(self, data: Any, lines: list[dict[str, Any]]) -> float:
        score = 0.0
        if lines:
            cc_hits = 0
            anth_block_hits = 0
            for rec in lines[:25]:
                if not isinstance(rec, dict):
                    continue
                if "sessionId" in rec or "parentUuid" in rec or "isSidechain" in rec:
                    cc_hits += 2
                if rec.get("type") in {"user", "assistant", "summary"} and isinstance(rec.get("message"), dict):
                    cc_hits += 2
                msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
                content = msg.get("content")
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") in _ANTHROPIC_BLOCK_TYPES:
                            anth_block_hits += 2
            if cc_hits > 0:
                score = max(score, min(0.98, 0.55 + cc_hits * 0.08))
            if anth_block_hits > 0:
                score = max(score, min(0.95, 0.50 + anth_block_hits * 0.1))

        if isinstance(data, dict):
            if "messages" in data and isinstance(data["messages"], list):
                has_top_system = "system" in data
                has_anth_blocks = any(
                    isinstance(m, dict)
                    and isinstance(m.get("content"), list)
                    and any(
                        isinstance(b, dict) and b.get("type") in _ANTHROPIC_BLOCK_TYPES
                        for b in m["content"]
                    )
                    for m in data["messages"][:20]
                )
                if has_anth_blocks:
                    score = max(score, 0.94)
                elif has_top_system and str(data.get("model", "")).lower().startswith("claude"):
                    score = max(score, 0.90)
                elif has_top_system:
                    score = max(score, 0.72)

        return score

    def _deduplicate_claude_code_records(self, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge streaming per-block / snapshot records sharing the same assistant `message.id`."""
        last_index_by_msg_id: dict[str, int] = {}
        grouped_by_msg_id: dict[str, list[dict[str, Any]]] = {}

        for idx, rec in enumerate(lines):
            if not isinstance(rec, dict):
                continue
            msg = rec.get("message")
            if isinstance(msg, dict) and msg.get("id") and rec.get("type") == "assistant":
                mid = str(msg["id"])
                last_index_by_msg_id[mid] = idx
                grouped_by_msg_id.setdefault(mid, []).append(rec)

        merged_by_msg_id: dict[str, dict[str, Any]] = {}
        for mid, group in grouped_by_msg_id.items():
            if len(group) == 1:
                merged_by_msg_id[mid] = group[0]
                continue

            merged_rec = dict(group[-1])
            merged_msg = dict(group[-1].get("message") or {})
            merged_content: list[Any] = []
            latest_usage: Any = None
            first_parent_uuid = None
            first_agent_id = None
            seen_sidechain = False

            for rec in group:
                if first_parent_uuid is None and rec.get("parentUuid"):
                    first_parent_uuid = rec["parentUuid"]
                if first_agent_id is None and rec.get("agentId"):
                    first_agent_id = rec["agentId"]
                if rec.get("isSidechain"):
                    seen_sidechain = True

                msg = rec.get("message")
                if not isinstance(msg, dict):
                    continue
                if msg.get("model") and not merged_msg.get("model"):
                    merged_msg["model"] = msg["model"]
                if isinstance(msg.get("usage"), dict) and msg["usage"]:
                    latest_usage = msg["usage"]
                elif isinstance(rec.get("usage"), dict) and rec["usage"] and latest_usage is None:
                    latest_usage = rec["usage"]

                content = msg.get("content")
                if isinstance(content, list):
                    merged_content = _merge_content_items(
                        merged_content,
                        content,
                        is_multi_block_snapshot=len(content) > 1,
                    )
                elif isinstance(content, str) and content.strip():
                    merged_content = _merge_content_items(
                        merged_content,
                        [{"type": "text", "text": content}],
                    )

            if merged_content:
                merged_msg["content"] = merged_content
            if latest_usage is not None:
                merged_msg["usage"] = latest_usage
            merged_rec["message"] = merged_msg
            if first_parent_uuid is not None:
                merged_rec["parentUuid"] = first_parent_uuid
            if first_agent_id is not None and not merged_rec.get("agentId"):
                merged_rec["agentId"] = first_agent_id
            if seen_sidechain:
                merged_rec["isSidechain"] = True
            merged_by_msg_id[mid] = merged_rec

        deduped: list[dict[str, Any]] = []
        for idx, rec in enumerate(lines):
            if not isinstance(rec, dict):
                continue
            msg = rec.get("message")
            if isinstance(msg, dict) and msg.get("id") and rec.get("type") == "assistant":
                mid = str(msg["id"])
                if last_index_by_msg_id.get(mid) != idx:
                    continue
                deduped.append(merged_by_msg_id[mid])
                continue
            deduped.append(rec)
        return deduped

    def _ingest_system_field(
        self,
        sys_obj: Any,
        blocks: list[ContextBlock],
        *,
        timestamp: Optional[str] = None,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        if not sys_obj:
            return
        if isinstance(sys_obj, list):
            emitted_any = False
            for item in sys_obj:
                if isinstance(item, dict):
                    txt = str(item.get("text") or "").strip()
                    if not txt:
                        txt = flatten_content_text(item).strip()
                    if txt:
                        meta: dict[str, Any] = dict(extra_meta or {})
                        if isinstance(item.get("cache_control"), dict):
                            meta["cache_control"] = item["cache_control"]
                        blocks.append(
                            build_block(
                                role="system",
                                block_type="system",
                                content=txt,
                                turn_index=0,
                                timestamp=timestamp,
                                metadata=meta,
                            )
                        )
                        emitted_any = True
                elif isinstance(item, str) and item.strip():
                    blocks.append(
                        build_block(
                            role="system",
                            block_type="system",
                            content=item.strip(),
                            turn_index=0,
                            timestamp=timestamp,
                            metadata=dict(extra_meta or {}),
                        )
                    )
                    emitted_any = True
            if emitted_any:
                return

        sys_text = flatten_content_text(sys_obj).strip()
        if sys_text:
            blocks.append(
                build_block(
                    role="system",
                    block_type="system",
                    content=sys_text,
                    turn_index=0,
                    timestamp=timestamp,
                    metadata=dict(extra_meta or {}),
                )
            )

    def _expand_message(
        self,
        role: str,
        content: Any,
        turn_index: int,
        timestamp: Optional[str],
        blocks: list[ContextBlock],
        *,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        norm_role = role if role in {"system", "developer", "user", "assistant", "tool"} else "user"
        start = len(blocks)
        base_meta = dict(extra_meta or {})

        if isinstance(content, str):
            text = content.strip()
            if not text:
                return
            btype = "system" if norm_role in {"system", "developer"} else ("assistant" if norm_role == "assistant" else "user")
            blocks.append(
                build_block(
                    role=norm_role,
                    block_type=btype,
                    content=text,
                    turn_index=turn_index,
                    timestamp=timestamp,
                    metadata=dict(base_meta),
                )
            )
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    if item.strip():
                        btype = "assistant" if norm_role == "assistant" else "user"
                        blocks.append(
                            build_block(
                                role=norm_role,
                                block_type=btype,
                                content=item.strip(),
                                turn_index=turn_index,
                                timestamp=timestamp,
                                metadata=dict(base_meta),
                            )
                        )
                    continue
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                item_meta = dict(base_meta)
                if isinstance(item.get("cache_control"), dict):
                    item_meta["cache_control"] = item["cache_control"]

                if itype == "thinking":
                    thought = str(item.get("thinking") or item.get("text") or "").strip()
                    sig = item.get("signature")
                    if thought or (isinstance(sig, str) and sig):
                        item_meta["_raw_payload_for_tokens"] = item
                        item_meta["raw_thinking_type"] = "thinking"
                        item_meta["thinking_type"] = "thinking"
                        item_meta["raw_type"] = "thinking"
                        if isinstance(sig, str) and sig:
                            item_meta["signature"] = sig
                        blocks.append(
                            build_block(
                                role="assistant",
                                block_type="thinking",
                                content=thought or "[thinking]",
                                turn_index=turn_index,
                                timestamp=timestamp,
                                metadata=item_meta,
                            )
                        )
                elif itype == "redacted_thinking":
                    redacted_data = str(item.get("data") or "")
                    item_meta["_raw_payload_for_tokens"] = item
                    item_meta["raw_thinking_type"] = "redacted_thinking"
                    item_meta["thinking_type"] = "redacted_thinking"
                    item_meta["raw_type"] = "redacted_thinking"
                    item_meta["redacted_data"] = redacted_data
                    item_meta["data"] = redacted_data
                    blocks.append(
                        build_block(
                            role="assistant",
                            block_type="thinking",
                            content="[redacted_thinking]",
                            turn_index=turn_index,
                            timestamp=timestamp,
                            metadata=item_meta,
                        )
                    )
                elif itype == "tool_use":
                    tname = str(item.get("name") or "unknown_tool")
                    tid = str(item.get("id") or "")
                    args = parse_json_args(item.get("input"))
                    intent, target, args_key = classify_tool_call(tname, args)
                    rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                    item_meta["tool_input"] = args
                    blocks.append(
                        build_block(
                            role="assistant",
                            block_type="tool_call",
                            content=rendered,
                            turn_index=turn_index,
                            tool_name=tname,
                            tool_call_id=tid or None,
                            tool_target=target,
                            tool_args_key=args_key,
                            tool_intent=intent,
                            timestamp=timestamp,
                            metadata=item_meta,
                        )
                    )
                elif itype == "tool_result":
                    tid = str(item.get("tool_use_id") or "")
                    body_text = flatten_content_text(item.get("content")).strip()
                    explicit_err: Optional[bool] = bool(item["is_error"]) if "is_error" in item else None
                    item_meta["explicit_is_error"] = explicit_err
                    blocks.append(
                        build_block(
                            role="tool",
                            block_type="tool_result",
                            content=body_text,
                            turn_index=turn_index,
                            tool_call_id=tid or None,
                            is_error=detect_error_signal(body_text, explicit_flag=explicit_err),
                            timestamp=timestamp,
                            metadata=item_meta,
                        )
                    )
                elif itype == "text":
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        btype = "system" if norm_role in {"system", "developer"} else ("assistant" if norm_role == "assistant" else "user")
                        blocks.append(
                            build_block(
                                role=norm_role,
                                block_type=btype,
                                content=txt,
                                turn_index=turn_index,
                                timestamp=timestamp,
                                metadata=item_meta,
                            )
                        )
                elif itype in {"image", "image_url", "input_image"}:
                    item_meta["_raw_payload_for_tokens"] = item
                    item_meta["has_image"] = True
                    item_meta["raw_content"] = [item]
                    blocks.append(
                        build_block(
                            role=norm_role,
                            block_type="user" if norm_role == "user" else "assistant",
                            content="[inline image attachment]",
                            turn_index=turn_index,
                            timestamp=timestamp,
                            metadata=item_meta,
                        )
                    )
        else:
            rendered = flatten_content_text(content).strip()
            if rendered:
                btype = "assistant" if norm_role == "assistant" else "user"
                blocks.append(
                    build_block(
                        role=norm_role,
                        block_type=btype,
                        content=rendered,
                        turn_index=turn_index,
                        timestamp=timestamp,
                        metadata=dict(base_meta),
                    )
                )

        if norm_role == "assistant" and len(blocks) > start:
            blocks[start].starts_assistant_message = True

    @staticmethod
    def _ingest_tools(tools: Any, telemetry: dict[str, Any], *, model_name: Optional[str] = None) -> None:
        if isinstance(tools, list) and tools:
            tok = estimate_tokens(tools, model=model_name)
            telemetry["embedded_tool_schema_tokens"] = telemetry.get("embedded_tool_schema_tokens", 0) + tok
            telemetry["embedded_tool_count"] = telemetry.get("embedded_tool_count", 0) + len(tools)

    @staticmethod
    def _ingest_anthropic_usage(
        usage: Any,
        telemetry: dict[str, Any],
        *,
        turn_index: int = 0,
        timestamp: Optional[str] = None,
    ) -> None:
        if not isinstance(usage, dict):
            return
        uncached_inp = max(0, safe_int(usage.get("input_tokens")))
        cache_read = max(0, safe_int(usage.get("cache_read_input_tokens")))
        cache_create = max(0, safe_int(usage.get("cache_creation_input_tokens")))
        cache_creation_obj = usage.get("cache_creation")
        write_5m = 0
        write_1h = 0
        if isinstance(cache_creation_obj, dict):
            write_5m = max(0, safe_int(cache_creation_obj.get("ephemeral_5m_input_tokens")))
            write_1h = max(0, safe_int(cache_creation_obj.get("ephemeral_1h_input_tokens")))
        if cache_create == 0 and (write_5m > 0 or write_1h > 0):
            cache_create = write_5m + write_1h
        elif cache_create > 0 and write_5m == 0 and write_1h == 0:
            write_5m = cache_create

        out = max(0, safe_int(usage.get("output_tokens")))
        total_inp = uncached_inp + cache_read + cache_create
        if total_inp <= 0 and out <= 0:
            return
        telemetry["has_ground_truth"] = True
        call_idx = telemetry.get("api_calls", 0) + 1
        telemetry["api_calls"] = call_idx
        telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + total_inp
        telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cache_read
        telemetry["cache_write_input_tokens"] = telemetry.get("cache_write_input_tokens", 0) + cache_create
        telemetry["cache_write_5m_tokens"] = telemetry.get("cache_write_5m_tokens", 0) + write_5m
        telemetry["cache_write_1h_tokens"] = telemetry.get("cache_write_1h_tokens", 0) + write_1h
        telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + out
        telemetry["last_input_tokens"] = total_inp
        telemetry["last_cached_input_tokens"] = cache_read
        if telemetry["input_tokens"] > 0:
            telemetry["observed_cache_hit_rate"] = round(
                min(1.0, max(0.0, telemetry["cached_input_tokens"] / telemetry["input_tokens"])),
                4,
            )
        append_call_usage_sample(
            telemetry,
            call_index=call_idx,
            turn_index=turn_index,
            timestamp=timestamp,
            input_tokens=total_inp,
            cached_input_tokens=cache_read,
            cache_write_5m_tokens=write_5m,
            cache_write_1h_tokens=write_1h,
            output_tokens=out,
            reasoning_output_tokens=0,
        )

    def parse(
        self,
        data: Any,
        lines: list[dict[str, Any]],
        source_path: str = "<memory>",
        model_override: Optional[str] = None,
    ) -> ParsedTrace:
        blocks: list[ContextBlock] = []
        telemetry: dict[str, Any] = {}
        session_id = Path(source_path).stem if source_path != "<memory>" else "anthropic_session"
        detected_model = "claude-sonnet-4-5"
        turn_index = 0

        if isinstance(data, dict) and isinstance(data.get("messages"), list):
            if data.get("model"):
                detected_model = str(data["model"])
            if data.get("session_id"):
                session_id = str(data["session_id"])
            self._ingest_tools(data.get("tools"), telemetry, model_name=model_override or detected_model)
            if data.get("system"):
                self._ingest_system_field(data["system"], blocks, timestamp=data.get("timestamp"))
            for msg in data["messages"]:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "user")
                if role == "user" and not self._is_pure_tool_result_msg(msg.get("content")):
                    turn_index += 1
                self._ingest_anthropic_usage(
                    msg.get("usage"),
                    telemetry,
                    turn_index=turn_index,
                    timestamp=msg.get("timestamp"),
                )
                self._expand_message(role, msg.get("content"), turn_index, msg.get("timestamp"), blocks)
            if isinstance(data.get("usage"), dict):
                self._ingest_anthropic_usage(
                    data.get("usage"),
                    telemetry,
                    turn_index=turn_index,
                    timestamp=data.get("timestamp"),
                )
        else:
            deduped = self._deduplicate_claude_code_records(lines)
            for rec in deduped:
                rtype = str(rec.get("type") or "")
                if rtype in _SKIP_RECORD_TYPES or rec.get("isMeta"):
                    continue
                if rec.get("sessionId"):
                    session_id = str(rec["sessionId"])
                if rec.get("model"):
                    detected_model = str(rec["model"])

                tree_meta = _extract_tree_meta(rec)
                rec_ts = rec.get("timestamp")
                self._ingest_tools(rec.get("tools"), telemetry, model_name=model_override or detected_model)

                if rec.get("system"):
                    self._ingest_system_field(rec["system"], blocks, timestamp=rec_ts, extra_meta=tree_meta)
                    # Do NOT drop `message` or `content` when carried on the same JSONL record!
                    if not isinstance(rec.get("message"), dict) and "content" not in rec:
                        continue

                msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
                if msg.get("model"):
                    detected_model = str(msg["model"])
                role = str(msg.get("role") or rtype or "user")
                if role not in {"system", "developer", "user", "assistant", "tool"}:
                    continue
                content = msg.get("content")
                if role == "user" and not self._is_pure_tool_result_msg(content):
                    turn_index += 1

                usage_payload = msg.get("usage") if isinstance(msg.get("usage"), dict) else rec.get("usage")
                self._ingest_anthropic_usage(
                    usage_payload,
                    telemetry,
                    turn_index=turn_index,
                    timestamp=rec_ts or msg.get("timestamp"),
                )
                self._expand_message(
                    role,
                    content,
                    turn_index,
                    rec_ts or msg.get("timestamp"),
                    blocks,
                    extra_meta=tree_meta,
                )

        model_name = model_override or detected_model
        return ParsedTrace(
            session_id=session_id,
            source_format=self.format_name,
            model_name=model_name,
            blocks=finalize_blocks(blocks, model_name=model_name),
            telemetry=telemetry,
        )

    @staticmethod
    def _is_pure_tool_result_msg(content: Any) -> bool:
        if not isinstance(content, list) or not content:
            return False
        return all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
