"""OpenAI Chat Completions, Responses API, Codex CLI, and ToxiLLM JSONL trace adapter.

Handles:
1. Standard Chat Completions JSON (`{"model": ..., "messages": [...], "tools": [...], "usage": {...}}`)
2. Chat Completions message-per-line JSONL (`{"role": "system"|"developer"|"user"|"assistant"|"tool", ...}`)
   including ToxiLLM v3.0 `_toxi` / `_chaos` provenance metadata and per-message `usage`.
3. OpenAI Responses API JSON (`{"instructions": ..., "input": [...], "tools": [...], "usage": {...}}`)
4. Real Codex CLI JSONL (`session_meta`, `turn_context`, `token_usage_record`,
   monotonic multi-turn `event_msg/token_count`, `response_item/message`,
   `response_item/custom_tool_call`, `response_item/custom_tool_call_output`,
   `response_item/function_call`, `response_item/reasoning`, `response_item/agent_message`,
   `response_item/additional_tools`).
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

_TOXI_FIELDS: tuple[str, ...] = (
    "faults",
    "rules",
    "owasp_asi",
    "owasp_mcp",
    "request_id",
    "protocol",
    "turn",
)


def _has_multimodal_content(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    for item in content:
        if isinstance(item, dict) and (
            item.get("type") in {"image_url", "input_image", "image"} or "image_url" in item
        ):
            return True
    return False


def _extract_toxi_metadata(obj: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Extract normalized ToxiLLM v3.0 `_toxi` / legacy `_chaos` provenance fields."""
    raw_chaos = obj.get("_chaos") if isinstance(obj.get("_chaos"), dict) else None
    raw_toxi = obj.get("_toxi") if isinstance(obj.get("_toxi"), dict) else None
    if not raw_chaos and not raw_toxi:
        return None
    merged: dict[str, Any] = {}
    if raw_chaos:
        merged.update(raw_chaos)
    if raw_toxi:
        merged.update(raw_toxi)
    out: dict[str, Any] = {}
    for key in _TOXI_FIELDS:
        if key in merged and merged[key] is not None:
            out[key] = merged[key]
    return out or None


def _extract_toxi_model(obj: dict[str, Any]) -> Optional[str]:
    for key in ("_toxi", "_chaos"):
        sub = obj.get(key)
        if isinstance(sub, dict) and sub.get("model"):
            return str(sub["model"])
    return None


def _extract_toxi_usage(obj: dict[str, Any]) -> Optional[dict[str, Any]]:
    for key in ("_toxi", "_chaos"):
        sub = obj.get(key)
        if isinstance(sub, dict) and isinstance(sub.get("usage"), dict):
            return sub["usage"]
    return None


def _extract_toxi_tools(obj: dict[str, Any]) -> Optional[list[Any]]:
    for key in ("_toxi", "_chaos"):
        sub = obj.get(key)
        if isinstance(sub, dict) and isinstance(sub.get("tools"), list) and sub["tools"]:
            return sub["tools"]
    return None


class OpenAITraceAdapter(TraceAdapter):
    """Adapter for OpenAI Chat Completions, Responses API, and Codex CLI JSONL traces."""

    format_name = "openai_trace"

    def sniff(self, data: Any, lines: list[dict[str, Any]]) -> float:
        score = 0.0
        if isinstance(data, dict):
            if isinstance(data.get("input"), (list, str)):
                score = max(score, 0.93)
            if "messages" in data and isinstance(data["messages"], list):
                msgs = data["messages"]
                has_oai_tools = any(
                    isinstance(m, dict) and ("tool_calls" in m or m.get("role") in {"tool", "developer"})
                    for m in msgs[:30]
                )
                has_role = any(
                    isinstance(m, dict) and m.get("role") in {"system", "user", "assistant", "tool", "developer"}
                    for m in msgs[:15]
                )
                if has_oai_tools:
                    score = max(score, 0.95)
                elif has_role:
                    score = max(score, 0.80)

        if lines:
            oai_hits = 0
            responses_hits = 0
            for rec in lines[:35]:
                if not isinstance(rec, dict):
                    continue
                rtype = rec.get("type")
                if rtype in {
                    "response_item",
                    "session_meta",
                    "turn_context",
                    "token_usage_record",
                    "function_call",
                    "function_call_output",
                    "custom_tool_call",
                    "custom_tool_call_output",
                    "reasoning",
                    "message",
                }:
                    responses_hits += 2
                if rec.get("role") in {"system", "developer", "user", "assistant", "tool"}:
                    oai_hits += 1
                    if "tool_calls" in rec or rec.get("role") in {"tool", "developer"}:
                        oai_hits += 2
            if responses_hits > 0:
                score = max(score, min(0.97, 0.60 + responses_hits * 0.08))
            if oai_hits > 0:
                score = max(score, min(0.94, 0.55 + oai_hits * 0.07))

        return score

    @staticmethod
    def _ingest_tools(tools: Any, telemetry: dict[str, Any], *, model_name: Optional[str] = None) -> None:
        if isinstance(tools, list) and tools:
            tok = estimate_tokens(tools, model=model_name)
            telemetry["embedded_tool_schema_tokens"] = telemetry.get("embedded_tool_schema_tokens", 0) + tok
            telemetry["embedded_tool_count"] = telemetry.get("embedded_tool_count", 0) + len(tools)

    @staticmethod
    def _ingest_openai_usage(
        usage: Any,
        telemetry: dict[str, Any],
        *,
        turn_index: int = 0,
        timestamp: Optional[str] = None,
    ) -> None:
        """Ingest standard OpenAI Chat Completions & Responses API usage blocks."""
        if not isinstance(usage, dict):
            return
        raw_inp = usage.get("input_tokens") if usage.get("input_tokens") is not None else usage.get("prompt_tokens")
        inp = max(0, safe_int(raw_inp))

        p_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
        if not isinstance(p_details, dict):
            p_details = {}
        raw_cached = (
            usage.get("cached_input_tokens")
            if usage.get("cached_input_tokens") is not None
            else (
                p_details.get("cached_tokens")
                if p_details.get("cached_tokens") is not None
                else usage.get("cached_tokens")
            )
        )
        cached = max(0, safe_int(raw_cached))
        cwrite = max(0, safe_int(usage.get("cache_write_input_tokens") or p_details.get("cache_creation_tokens")))

        raw_out = usage.get("output_tokens") if usage.get("output_tokens") is not None else usage.get("completion_tokens")
        out = max(0, safe_int(raw_out))

        c_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        if not isinstance(c_details, dict):
            c_details = {}
        raw_reas = (
            usage.get("reasoning_output_tokens")
            if usage.get("reasoning_output_tokens") is not None
            else c_details.get("reasoning_tokens")
        )
        reas = max(0, safe_int(raw_reas))

        if inp <= 0 and out <= 0:
            return
        telemetry["has_ground_truth"] = True
        call_idx = telemetry.get("api_calls", 0) + 1
        telemetry["api_calls"] = call_idx
        telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + inp
        telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cached
        telemetry["cache_write_input_tokens"] = telemetry.get("cache_write_input_tokens", 0) + cwrite
        telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + out
        telemetry["reasoning_output_tokens"] = telemetry.get("reasoning_output_tokens", 0) + reas
        telemetry["last_input_tokens"] = inp
        telemetry["last_cached_input_tokens"] = cached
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
            input_tokens=inp,
            cached_input_tokens=cached,
            output_tokens=out,
            reasoning_output_tokens=reas,
        )

    def _consume_chat_message(
        self,
        msg: dict[str, Any],
        turn_index: int,
        blocks: list[ContextBlock],
        telemetry: Optional[dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> int:
        role_raw = str(msg.get("role") or "user").lower()
        role = role_raw if role_raw in {"system", "developer", "user", "assistant", "tool"} else "user"
        ts = timestamp or msg.get("timestamp")
        toxi_meta = _extract_toxi_metadata(msg)

        if role == "user":
            turn_index += 1

        if telemetry is not None:
            msg_usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else _extract_toxi_usage(msg)
            if isinstance(msg_usage, dict):
                self._ingest_openai_usage(msg_usage, telemetry, turn_index=turn_index, timestamp=ts)

        content = msg.get("content")
        text = flatten_content_text(content).strip()
        is_multimodal = _has_multimodal_content(content)

        def _base_meta() -> dict[str, Any]:
            meta: dict[str, Any] = {}
            if toxi_meta:
                meta["toxi"] = toxi_meta
            return meta

        if role in {"system", "developer"}:
            if text:
                meta = _base_meta()
                if is_multimodal:
                    meta["raw_content"] = content
                    meta["has_image"] = True
                    meta["_raw_payload_for_tokens"] = content
                blocks.append(
                    build_block(
                        role=role,
                        block_type="system",
                        content=text,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                    )
                )
            return turn_index

        if role == "tool":
            tid = str(msg.get("tool_call_id") or msg.get("call_id") or "")
            tname = msg.get("name") or msg.get("tool_name")
            explicit_err: Optional[bool] = None
            if "is_error" in msg:
                explicit_err = bool(msg.get("is_error"))
            elif str(msg.get("status", "")).lower() == "error":
                explicit_err = True
            meta = _base_meta()
            meta["explicit_is_error"] = explicit_err
            if is_multimodal:
                meta["raw_content"] = content
                meta["has_image"] = True
                meta["_raw_payload_for_tokens"] = content
            blocks.append(
                build_block(
                    role="tool",
                    block_type="tool_result",
                    content=text,
                    turn_index=turn_index,
                    tool_name=str(tname) if tname else None,
                    tool_call_id=tid or None,
                    is_error=detect_error_signal(text, explicit_flag=explicit_err),
                    timestamp=ts,
                    metadata=meta,
                )
            )
            return turn_index

        if role == "assistant":
            start = len(blocks)
            reasoning = msg.get("reasoning_content")
            if reasoning is None:
                reasoning = msg.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                rmeta = _base_meta()
                if isinstance(msg.get("encrypted_content"), str) and msg["encrypted_content"]:
                    rmeta["encrypted_content"] = msg["encrypted_content"]
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="thinking",
                        content=reasoning.strip(),
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=rmeta,
                    )
                )
            elif isinstance(reasoning, dict):
                rtext = flatten_content_text(reasoning.get("summary") or reasoning.get("text") or "").strip()
                enc = reasoning.get("encrypted_content")
                if rtext or (isinstance(enc, str) and enc):
                    rmeta = _base_meta()
                    rmeta["_raw_payload_for_tokens"] = reasoning
                    if isinstance(enc, str) and enc:
                        rmeta["encrypted_content"] = enc
                    blocks.append(
                        build_block(
                            role="assistant",
                            block_type="thinking",
                            content=rtext or "[encrypted_reasoning]",
                            turn_index=turn_index,
                            timestamp=ts,
                            metadata=rmeta,
                        )
                    )
            if text:
                ameta = _base_meta()
                if is_multimodal:
                    ameta["raw_content"] = content
                    ameta["has_image"] = True
                    ameta["_raw_payload_for_tokens"] = content
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="assistant",
                        content=text,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=ameta,
                    )
                )
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    tname = str(fn.get("name") or "unknown_tool")
                    tid = str(tc.get("id") or tc.get("call_id") or "")
                    args = parse_json_args(fn.get("arguments") or fn.get("input"))
                    intent, target, args_key = classify_tool_call(tname, args)
                    rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                    tc_meta = _base_meta()
                    tc_meta["tool_input"] = args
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
                            timestamp=ts,
                            metadata=tc_meta,
                        )
                    )
            if len(blocks) > start:
                blocks[start].starts_assistant_message = True
            return turn_index

        # user
        if text:
            umeta = _base_meta()
            if is_multimodal:
                umeta["raw_content"] = content
                umeta["has_image"] = True
                umeta["_raw_payload_for_tokens"] = content
            blocks.append(
                build_block(
                    role="user",
                    block_type="user",
                    content=text,
                    turn_index=turn_index,
                    timestamp=ts,
                    metadata=umeta,
                )
            )
        return turn_index

    def _consume_responses_item(
        self,
        item: dict[str, Any],
        turn_index: int,
        blocks: list[ContextBlock],
        telemetry: dict[str, Any],
        timestamp: Optional[str] = None,
    ) -> int:
        # Unwrap Codex JSONL envelope `{"type": "response_item", "payload": {...}}`
        if item.get("type") == "response_item" and isinstance(item.get("payload"), dict):
            return self._consume_responses_item(
                item["payload"],
                turn_index,
                blocks,
                telemetry,
                timestamp=item.get("timestamp") or timestamp,
            )

        itype = str(item.get("type") or "")
        ts = timestamp or item.get("timestamp")
        toxi_meta = _extract_toxi_metadata(item)

        if itype in {"session_meta", "turn_context", "event_msg", "world_state", "configuration_update", "token_usage_record"}:
            return turn_index

        if itype == "additional_tools":
            self._ingest_tools(item.get("tools"), telemetry)
            return turn_index

        if itype == "agent_message":
            txt = flatten_content_text(item.get("content")).strip()
            if txt:
                meta: dict[str, Any] = {
                    "author": item.get("author"),
                    "recipient": item.get("recipient"),
                }
                if item.get("author"):
                    meta["node_id"] = str(item["author"])
                    meta["node_label"] = str(item["author"])
                if item.get("recipient"):
                    meta["parent_id"] = str(item["recipient"])
                if toxi_meta:
                    meta["toxi"] = toxi_meta
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="assistant",
                        content=txt,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                    )
                )
                blocks[-1].starts_assistant_message = True
            return turn_index

        if "role" in item:
            return self._consume_chat_message(item, turn_index, blocks, telemetry=telemetry, timestamp=ts)

        if itype in {"function_call", "custom_tool_call"}:
            tname = str(item.get("name") or "unknown_tool")
            tid = str(item.get("call_id") or item.get("id") or "")
            raw_input = item.get("arguments") if "arguments" in item else item.get("input")
            args = parse_json_args(raw_input)
            intent, target, args_key = classify_tool_call(tname, args)
            rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
            meta = {"tool_input": args}
            if toxi_meta:
                meta["toxi"] = toxi_meta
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
                    timestamp=ts,
                    metadata=meta,
                )
            )
            return turn_index

        if itype in {"function_call_output", "custom_tool_call_output"}:
            tid = str(item.get("call_id") or item.get("tool_call_id") or "")
            output_text = flatten_content_text(item.get("output")).strip()
            explicit_err = True if item.get("is_error") is True else (False if item.get("is_error") is False else None)
            meta = {"explicit_is_error": explicit_err}
            if toxi_meta:
                meta["toxi"] = toxi_meta
            blocks.append(
                build_block(
                    role="tool",
                    block_type="tool_result",
                    content=output_text,
                    turn_index=turn_index,
                    tool_call_id=tid or None,
                    is_error=detect_error_signal(output_text, explicit_flag=explicit_err),
                    timestamp=ts,
                    metadata=meta,
                )
            )
            return turn_index

        if itype == "reasoning":
            summary = flatten_content_text(item.get("summary") or item.get("text") or "").strip()
            enc = item.get("encrypted_content")
            meta: dict[str, Any] = {"_raw_payload_for_tokens": item}
            if isinstance(enc, str) and enc:
                meta["encrypted_content"] = enc
                telemetry["encrypted_reasoning_items"] = telemetry.get("encrypted_reasoning_items", 0) + 1
            if isinstance(item.get("summary"), list):
                meta["reasoning_summary"] = item["summary"]
            if toxi_meta:
                meta["toxi"] = toxi_meta
            if summary or (isinstance(enc, str) and enc):
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="thinking",
                        content=summary or "[encrypted_reasoning]",
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                    )
                )
            return turn_index

        if itype == "output_text":
            txt = str(item.get("text") or "").strip()
            if txt:
                meta = {"toxi": toxi_meta} if toxi_meta else {}
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="assistant",
                        content=txt,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                    )
                )
                blocks[-1].starts_assistant_message = True
            return turn_index

        if itype == "input_text":
            txt = str(item.get("text") or "").strip()
            if txt:
                turn_index += 1
                meta = {"toxi": toxi_meta} if toxi_meta else {}
                blocks.append(
                    build_block(
                        role="user",
                        block_type="user",
                        content=txt,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                    )
                )
            return turn_index

        return turn_index

    @staticmethod
    def _ingest_codex_telemetry(
        rec: dict[str, Any],
        telemetry: dict[str, Any],
        state: dict[str, Any],
        *,
        turn_index: int = 0,
    ) -> Optional[str]:
        """Extract monotonic ground-truth telemetry and CallUsageSample series from Codex JSONL records."""
        rtype = rec.get("type")
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
        ts = rec.get("timestamp") or payload.get("timestamp")
        found_model: Optional[str] = None

        if rtype == "turn_context":
            if payload.get("model"):
                found_model = str(payload["model"])
            return found_model

        if rtype == "token_usage_record":
            if payload.get("model"):
                found_model = str(payload["model"])
            usage = payload.get("usage")
            if isinstance(usage, dict):
                inp = max(0, safe_int(usage.get("input_tokens")))
                cached = max(0, safe_int(usage.get("cached_input_tokens")))
                cwrite = max(0, safe_int(usage.get("cache_write_input_tokens")))
                out = max(0, safe_int(usage.get("output_tokens")))
                reas = max(0, safe_int(usage.get("reasoning_output_tokens")))
                if inp > 0 or out > 0:
                    # If earlier event_msg/token_count seeded provisional totals before token_usage_record,
                    # switch cleanly to authoritative per-call token_usage_record accounting.
                    if not state["has_token_usage_records"] and state["used_token_count"]:
                        telemetry["api_calls"] = 0
                        telemetry["input_tokens"] = 0
                        telemetry["cached_input_tokens"] = 0
                        telemetry["cache_write_input_tokens"] = 0
                        telemetry["output_tokens"] = 0
                        telemetry["reasoning_output_tokens"] = 0
                        telemetry["call_series"] = []
                    state["has_token_usage_records"] = True
                    telemetry["has_ground_truth"] = True
                    call_idx = telemetry.get("api_calls", 0) + 1
                    telemetry["api_calls"] = call_idx
                    telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + inp
                    telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cached
                    telemetry["cache_write_input_tokens"] = telemetry.get("cache_write_input_tokens", 0) + cwrite
                    telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + out
                    telemetry["reasoning_output_tokens"] = telemetry.get("reasoning_output_tokens", 0) + reas
                    telemetry["last_input_tokens"] = inp
                    telemetry["last_cached_input_tokens"] = cached
                    if telemetry["input_tokens"] > 0:
                        telemetry["observed_cache_hit_rate"] = round(
                            min(1.0, max(0.0, telemetry["cached_input_tokens"] / telemetry["input_tokens"])),
                            4,
                        )
                    append_call_usage_sample(
                        telemetry,
                        call_index=call_idx,
                        turn_index=turn_index,
                        timestamp=ts,
                        input_tokens=inp,
                        cached_input_tokens=cached,
                        output_tokens=out,
                        reasoning_output_tokens=reas,
                    )
            return found_model

        if rtype == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info")
            if isinstance(info, dict):
                mcw = safe_int(info.get("model_context_window"))
                if mcw > 0:
                    telemetry["model_context_window"] = mcw
                if not state["has_token_usage_records"]:
                    tot = info.get("total_token_usage")
                    last = info.get("last_token_usage")
                    tot_inp = max(0, safe_int(tot.get("input_tokens"))) if isinstance(tot, dict) else 0
                    tot_cached = max(0, safe_int(tot.get("cached_input_tokens"))) if isinstance(tot, dict) else 0
                    tot_cwrite = max(0, safe_int(tot.get("cache_write_input_tokens"))) if isinstance(tot, dict) else 0
                    tot_out = max(0, safe_int(tot.get("output_tokens"))) if isinstance(tot, dict) else 0
                    tot_reas = max(0, safe_int(tot.get("reasoning_output_tokens"))) if isinstance(tot, dict) else 0

                    last_inp = max(0, safe_int(last.get("input_tokens"))) if isinstance(last, dict) else 0
                    last_cached = max(0, safe_int(last.get("cached_input_tokens"))) if isinstance(last, dict) else 0
                    last_out = max(0, safe_int(last.get("output_tokens"))) if isinstance(last, dict) else 0
                    last_reas = max(0, safe_int(last.get("reasoning_output_tokens"))) if isinstance(last, dict) else 0

                    prev_in = state["prev_tot_in"]
                    prev_out = state["prev_tot_out"]
                    advanced = (tot_inp > prev_in) or (tot_out > prev_out)
                    if isinstance(tot, dict) and (tot_inp > 0 or tot_out > 0) and (not state["used_token_count"] or advanced):
                        state["used_token_count"] = True
                        telemetry["has_ground_truth"] = True
                        telemetry["input_tokens"] = max(telemetry.get("input_tokens", 0), tot_inp)
                        telemetry["cached_input_tokens"] = max(telemetry.get("cached_input_tokens", 0), tot_cached)
                        telemetry["cache_write_input_tokens"] = max(
                            telemetry.get("cache_write_input_tokens", 0), tot_cwrite
                        )
                        telemetry["output_tokens"] = max(telemetry.get("output_tokens", 0), tot_out)
                        telemetry["reasoning_output_tokens"] = max(
                            telemetry.get("reasoning_output_tokens", 0), tot_reas
                        )
                        call_idx = telemetry.get("api_calls", 0) + 1
                        telemetry["api_calls"] = call_idx

                        sample_inp = last_inp if last_inp > 0 else max(0, tot_inp - prev_in)
                        sample_cached = (
                            last_cached
                            if isinstance(last, dict) and last.get("cached_input_tokens") is not None
                            else max(0, tot_cached - state["prev_tot_cached"])
                        )
                        sample_out = last_out if last_out > 0 else max(0, tot_out - prev_out)
                        sample_reas = last_reas if last_reas > 0 else max(0, tot_reas - state["prev_tot_reas"])

                        telemetry["last_input_tokens"] = sample_inp
                        telemetry["last_cached_input_tokens"] = sample_cached
                        if telemetry["input_tokens"] > 0:
                            telemetry["observed_cache_hit_rate"] = round(
                                min(1.0, max(0.0, telemetry["cached_input_tokens"] / telemetry["input_tokens"])),
                                4,
                            )
                        append_call_usage_sample(
                            telemetry,
                            call_index=call_idx,
                            turn_index=turn_index,
                            timestamp=ts,
                            input_tokens=sample_inp,
                            cached_input_tokens=sample_cached,
                            output_tokens=sample_out,
                            reasoning_output_tokens=sample_reas,
                        )
                        state["prev_tot_in"] = max(prev_in, tot_inp)
                        state["prev_tot_cached"] = max(state["prev_tot_cached"], tot_cached)
                        state["prev_tot_out"] = max(prev_out, tot_out)
                        state["prev_tot_reas"] = max(state["prev_tot_reas"], tot_reas)
                    elif isinstance(last, dict) and (last_inp > 0 or last_out > 0) and not isinstance(tot, dict):
                        state["used_token_count"] = True
                        telemetry["has_ground_truth"] = True
                        call_idx = telemetry.get("api_calls", 0) + 1
                        telemetry["api_calls"] = call_idx
                        telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + last_inp
                        telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + last_cached
                        telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + last_out
                        telemetry["reasoning_output_tokens"] = telemetry.get("reasoning_output_tokens", 0) + last_reas
                        telemetry["last_input_tokens"] = last_inp
                        telemetry["last_cached_input_tokens"] = last_cached
                        if telemetry["input_tokens"] > 0:
                            telemetry["observed_cache_hit_rate"] = round(
                                min(1.0, max(0.0, telemetry["cached_input_tokens"] / telemetry["input_tokens"])),
                                4,
                            )
                        append_call_usage_sample(
                            telemetry,
                            call_index=call_idx,
                            turn_index=turn_index,
                            timestamp=ts,
                            input_tokens=last_inp,
                            cached_input_tokens=last_cached,
                            output_tokens=last_out,
                            reasoning_output_tokens=last_reas,
                        )
            return found_model

        if rtype == "event_msg" and payload.get("type") == "thread_settings_applied":
            ts_obj = payload.get("thread_settings")
            if isinstance(ts_obj, dict) and ts_obj.get("model"):
                found_model = str(ts_obj["model"])
            return found_model

        if rtype == "event_msg" and payload.get("type") == "task_started":
            mcw = safe_int(payload.get("model_context_window"))
            if mcw > 0:
                telemetry["model_context_window"] = mcw
            return found_model

        return found_model

    def parse(
        self,
        data: Any,
        lines: list[dict[str, Any]],
        source_path: str = "<memory>",
        model_override: Optional[str] = None,
    ) -> ParsedTrace:
        blocks: list[ContextBlock] = []
        telemetry: dict[str, Any] = {}
        session_id = Path(source_path).stem if source_path != "<memory>" else "openai_session"
        detected_model = "gpt-4.1"
        turn_index = 0
        base_instructions_text: Optional[str] = None
        codex_state: dict[str, Any] = {
            "has_token_usage_records": False,
            "used_token_count": False,
            "prev_tot_in": 0,
            "prev_tot_cached": 0,
            "prev_tot_out": 0,
            "prev_tot_reas": 0,
        }

        if isinstance(data, dict):
            if data.get("model"):
                detected_model = str(data["model"])
            if data.get("session_id"):
                session_id = str(data["session_id"])
            self._ingest_tools(data.get("tools"), telemetry, model_name=model_override or detected_model)
            if data.get("instructions"):
                instr = flatten_content_text(data["instructions"]).strip()
                if instr:
                    blocks.append(build_block(role="system", block_type="system", content=instr, turn_index=0))
            if isinstance(data.get("messages"), list):
                for m in data["messages"]:
                    if isinstance(m, dict):
                        if detected_model == "gpt-4.1":
                            tm = _extract_toxi_model(m)
                            if tm:
                                detected_model = tm
                        turn_index = self._consume_chat_message(m, turn_index, blocks, telemetry=telemetry)
            elif isinstance(data.get("input"), str):
                turn_index = self._consume_chat_message(
                    {"role": "user", "content": data["input"]}, turn_index, blocks, telemetry=telemetry
                )
            elif isinstance(data.get("input"), list):
                for item in data["input"]:
                    if isinstance(item, dict):
                        turn_index = self._consume_responses_item(item, turn_index, blocks, telemetry)
            if isinstance(data.get("usage"), dict):
                self._ingest_openai_usage(
                    data.get("usage"),
                    telemetry,
                    turn_index=turn_index,
                    timestamp=data.get("timestamp"),
                )
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    if detected_model == "gpt-4.1":
                        tm = _extract_toxi_model(item)
                        if tm:
                            detected_model = tm
                    turn_index = self._consume_responses_item(item, turn_index, blocks, telemetry)
        else:
            for rec in lines:
                if not isinstance(rec, dict):
                    continue
                if rec.get("type") == "session_meta" and isinstance(rec.get("payload"), dict):
                    p = rec["payload"]
                    if p.get("id") or p.get("session_id"):
                        session_id = str(p.get("id") or p.get("session_id"))
                    if p.get("model"):
                        detected_model = str(p["model"])
                    bi = p.get("base_instructions")
                    if isinstance(bi, dict) and isinstance(bi.get("text"), str) and bi["text"].strip():
                        base_instructions_text = bi["text"].strip()
                    continue

                t_model = self._ingest_codex_telemetry(rec, telemetry, codex_state, turn_index=turn_index)
                if t_model:
                    detected_model = t_model

                if rec.get("model") and detected_model == "gpt-4.1":
                    detected_model = str(rec["model"])
                elif detected_model == "gpt-4.1":
                    tm = _extract_toxi_model(rec)
                    if tm:
                        detected_model = tm
                if rec.get("session_id"):
                    session_id = str(rec["session_id"])

                if rec.get("type") != "additional_tools" and isinstance(rec.get("tools"), list):
                    self._ingest_tools(rec.get("tools"), telemetry, model_name=model_override or detected_model)

                turn_index = self._consume_responses_item(rec, turn_index, blocks, telemetry)

            # Inject Codex base_instructions at primacy slot if trace had no explicit system prompt block
            if base_instructions_text and not any(b.block_type == "system" for b in blocks[:2]):
                blocks.insert(
                    0,
                    build_block(
                        role="system",
                        block_type="system",
                        content=base_instructions_text,
                        turn_index=0,
                        metadata={"source": "codex_base_instructions"},
                    ),
                )

        model_name = model_override or detected_model
        return ParsedTrace(
            session_id=session_id,
            source_format=self.format_name,
            model_name=model_name,
            blocks=finalize_blocks(blocks, model_name=model_name),
            telemetry=telemetry,
        )
