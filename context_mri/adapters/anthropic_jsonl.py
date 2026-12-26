"""Anthropic Messages API JSON & Claude Code JSONL trace adapter.

Includes:
1. Streaming snapshot deduplication by `message.id` (keeping only the final record).
2. Ground-truth `message.usage` telemetry extraction (`input_tokens`,
   `cache_read_input_tokens`, `cache_creation_input_tokens`, `output_tokens`).
3. Shell read-intent classification for Claude Code `Bash` tool calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .base import (
    ParsedTrace,
    TraceAdapter,
    build_block,
    classify_tool_call,
    detect_error_signal,
    finalize_blocks,
    flatten_content_text,
    parse_json_args,
)
from ..models import ContextBlock

_SKIP_RECORD_TYPES = frozenset({"summary", "file-history-snapshot", "progress", "queue-operation"})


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
                        if isinstance(blk, dict) and blk.get("type") in {"tool_use", "tool_result", "thinking"}:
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
                        isinstance(b, dict) and b.get("type") in {"tool_use", "tool_result", "thinking"}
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
        """Keep the final streaming snapshot for each Anthropic assistant `message.id`."""
        last_index_by_msg_id: dict[str, int] = {}
        for idx, rec in enumerate(lines):
            if not isinstance(rec, dict):
                continue
            msg = rec.get("message")
            if isinstance(msg, dict) and msg.get("id") and rec.get("type") == "assistant":
                last_index_by_msg_id[str(msg["id"])] = idx

        deduped: list[dict[str, Any]] = []
        for idx, rec in enumerate(lines):
            if not isinstance(rec, dict):
                continue
            msg = rec.get("message")
            if isinstance(msg, dict) and msg.get("id") and rec.get("type") == "assistant":
                if last_index_by_msg_id.get(str(msg["id"])) != idx:
                    continue
            deduped.append(rec)
        return deduped

    def _expand_message(
        self,
        role: str,
        content: Any,
        turn_index: int,
        timestamp: Optional[str],
        blocks: list[ContextBlock],
    ) -> None:
        norm_role = role if role in {"system", "developer", "user", "assistant", "tool"} else "user"
        start = len(blocks)

        if isinstance(content, str):
            text = content.strip()
            if not text:
                return
            btype = "system" if norm_role in {"system", "developer"} else ("assistant" if norm_role == "assistant" else "user")
            blocks.append(build_block(role=norm_role, block_type=btype, content=text, turn_index=turn_index, timestamp=timestamp))
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    if item.strip():
                        btype = "assistant" if norm_role == "assistant" else "user"
                        blocks.append(build_block(role=norm_role, block_type=btype, content=item.strip(), turn_index=turn_index, timestamp=timestamp))
                    continue
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "thinking":
                    thought = str(item.get("thinking") or item.get("text") or "").strip()
                    if thought:
                        blocks.append(
                            build_block(
                                role="assistant",
                                block_type="thinking",
                                content=thought,
                                turn_index=turn_index,
                                timestamp=timestamp,
                                metadata={"_raw_payload_for_tokens": item},
                            )
                        )
                elif itype == "tool_use":
                    tname = str(item.get("name") or "unknown_tool")
                    tid = str(item.get("id") or "")
                    args = parse_json_args(item.get("input"))
                    intent, target, args_key = classify_tool_call(tname, args)
                    rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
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
                            metadata={"tool_input": args},
                        )
                    )
                elif itype == "tool_result":
                    tid = str(item.get("tool_use_id") or "")
                    body_text = flatten_content_text(item.get("content")).strip()
                    explicit_err: Optional[bool] = bool(item["is_error"]) if "is_error" in item else None
                    blocks.append(
                        build_block(
                            role="tool",
                            block_type="tool_result",
                            content=body_text,
                            turn_index=turn_index,
                            tool_call_id=tid or None,
                            is_error=detect_error_signal(body_text, explicit_flag=explicit_err),
                            timestamp=timestamp,
                            metadata={"explicit_is_error": explicit_err},
                        )
                    )
                elif itype == "text":
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        btype = "system" if norm_role in {"system", "developer"} else ("assistant" if norm_role == "assistant" else "user")
                        blocks.append(build_block(role=norm_role, block_type=btype, content=txt, turn_index=turn_index, timestamp=timestamp))
                elif itype in {"image", "image_url", "input_image"}:
                    blocks.append(
                        build_block(
                            role=norm_role,
                            block_type="user" if norm_role == "user" else "assistant",
                            content="[inline image attachment]",
                            turn_index=turn_index,
                            timestamp=timestamp,
                            metadata={"_raw_payload_for_tokens": item, "has_image": True},
                        )
                    )
        else:
            rendered = flatten_content_text(content).strip()
            if rendered:
                btype = "assistant" if norm_role == "assistant" else "user"
                blocks.append(build_block(role=norm_role, block_type=btype, content=rendered, turn_index=turn_index, timestamp=timestamp))

        if norm_role == "assistant" and len(blocks) > start:
            blocks[start].starts_assistant_message = True

    @staticmethod
    def _ingest_anthropic_usage(usage: Any, telemetry: dict[str, Any]) -> None:
        if not isinstance(usage, dict):
            return
        uncached_inp = int(usage.get("input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_create = int(usage.get("cache_creation_input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        total_inp = uncached_inp + cache_read + cache_create
        if total_inp <= 0 and out <= 0:
            return
        telemetry["has_ground_truth"] = True
        telemetry["api_calls"] = telemetry.get("api_calls", 0) + 1
        telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + total_inp
        telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cache_read
        telemetry["cache_write_input_tokens"] = telemetry.get("cache_write_input_tokens", 0) + cache_create
        telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + out
        telemetry["last_input_tokens"] = total_inp
        telemetry["last_cached_input_tokens"] = cache_read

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
            if data.get("system"):
                sys_text = flatten_content_text(data["system"]).strip()
                if sys_text:
                    blocks.append(build_block(role="system", block_type="system", content=sys_text, turn_index=0))
            for msg in data["messages"]:
                if not isinstance(msg, dict):
                    continue
                self._ingest_anthropic_usage(msg.get("usage"), telemetry)
                role = str(msg.get("role") or "user")
                if role == "user" and not self._is_pure_tool_result_msg(msg.get("content")):
                    turn_index += 1
                self._expand_message(role, msg.get("content"), turn_index, msg.get("timestamp"), blocks)
        else:
            deduped = self._deduplicate_claude_code_records(lines)
            for rec in deduped:
                rtype = str(rec.get("type") or "")
                if rtype in _SKIP_RECORD_TYPES or rec.get("isMeta"):
                    continue
                if rec.get("sessionId"):
                    session_id = str(rec["sessionId"])
                if rec.get("system"):
                    sys_text = flatten_content_text(rec["system"]).strip()
                    if sys_text:
                        blocks.append(
                            build_block(
                                role="system",
                                block_type="system",
                                content=sys_text,
                                turn_index=0,
                                timestamp=rec.get("timestamp"),
                            )
                        )
                    continue

                msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
                if msg.get("model"):
                    detected_model = str(msg["model"])
                self._ingest_anthropic_usage(msg.get("usage"), telemetry)
                role = str(msg.get("role") or rtype or "user")
                if role not in {"system", "developer", "user", "assistant", "tool"}:
                    continue
                content = msg.get("content")
                if role == "user" and not self._is_pure_tool_result_msg(content):
                    turn_index += 1
                self._expand_message(role, content, turn_index, rec.get("timestamp") or msg.get("timestamp"), blocks)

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
