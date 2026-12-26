"""OpenAI Chat Completions, Responses API, and real Codex CLI JSONL trace adapter.

Handles:
1. Standard Chat Completions JSON (`{"model": ..., "messages": [...]}`)
2. Chat Completions message-per-line JSONL (`{"role": "system"|"user"|"assistant"|"tool", ...}`)
3. OpenAI Responses API JSON (`{"instructions": ..., "input": [...]}`)
4. Real Codex CLI JSONL (`session_meta`, `turn_context`, `token_usage_record`,
   `event_msg/token_count`, `response_item/message`, `response_item/custom_tool_call`,
   `response_item/custom_tool_call_output`, `response_item/function_call`,
   `response_item/reasoning`, `response_item/agent_message`, `response_item/additional_tools`).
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
from ..tokenizer import estimate_tokens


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

    def _consume_chat_message(
        self,
        msg: dict[str, Any],
        turn_index: int,
        blocks: list[ContextBlock],
        timestamp: Optional[str] = None,
    ) -> int:
        role_raw = str(msg.get("role") or "user").lower()
        role = role_raw if role_raw in {"system", "developer", "user", "assistant", "tool"} else "user"
        ts = timestamp or msg.get("timestamp")

        if role == "user":
            turn_index += 1

        content = msg.get("content")
        text = flatten_content_text(content).strip()

        if role in {"system", "developer"}:
            if text:
                blocks.append(build_block(role=role, block_type="system", content=text, turn_index=turn_index, timestamp=ts))
            return turn_index

        if role == "tool":
            tid = str(msg.get("tool_call_id") or msg.get("call_id") or "")
            tname = msg.get("name") or msg.get("tool_name")
            explicit_err: Optional[bool] = None
            if "is_error" in msg:
                explicit_err = bool(msg.get("is_error"))
            elif str(msg.get("status", "")).lower() == "error":
                explicit_err = True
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
                    metadata={"explicit_is_error": explicit_err},
                )
            )
            return turn_index

        if role == "assistant":
            start = len(blocks)
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="thinking",
                        content=reasoning.strip(),
                        turn_index=turn_index,
                        timestamp=ts,
                    )
                )
            if text:
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="assistant",
                        content=text,
                        turn_index=turn_index,
                        timestamp=ts,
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
                            metadata={"tool_input": args},
                        )
                    )
            if len(blocks) > start:
                blocks[start].starts_assistant_message = True
            return turn_index

        # user
        if text:
            blocks.append(build_block(role="user", block_type="user", content=text, turn_index=turn_index, timestamp=ts))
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

        if itype in {"session_meta", "turn_context", "event_msg", "world_state", "configuration_update"}:
            return turn_index

        if itype == "additional_tools":
            tools = item.get("tools")
            if isinstance(tools, list) and tools:
                tok = estimate_tokens(tools)
                telemetry["embedded_tool_schema_tokens"] = telemetry.get("embedded_tool_schema_tokens", 0) + tok
                telemetry["embedded_tool_count"] = telemetry.get("embedded_tool_count", 0) + len(tools)
            return turn_index

        if itype == "agent_message":
            txt = flatten_content_text(item.get("content")).strip()
            if txt:
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="assistant",
                        content=txt,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata={
                            "author": item.get("author"),
                            "recipient": item.get("recipient"),
                        },
                    )
                )
                blocks[-1].starts_assistant_message = True
            return turn_index

        if "role" in item:
            return self._consume_chat_message(item, turn_index, blocks, timestamp=ts)

        if itype in {"function_call", "custom_tool_call"}:
            tname = str(item.get("name") or "unknown_tool")
            tid = str(item.get("call_id") or item.get("id") or "")
            raw_input = item.get("arguments") if "arguments" in item else item.get("input")
            args = parse_json_args(raw_input)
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
                    timestamp=ts,
                    metadata={"tool_input": args},
                )
            )
            return turn_index

        if itype in {"function_call_output", "custom_tool_call_output"}:
            tid = str(item.get("call_id") or item.get("tool_call_id") or "")
            output_text = flatten_content_text(item.get("output")).strip()
            explicit_err = True if item.get("is_error") is True else (False if item.get("is_error") is False else None)
            blocks.append(
                build_block(
                    role="tool",
                    block_type="tool_result",
                    content=output_text,
                    turn_index=turn_index,
                    tool_call_id=tid or None,
                    is_error=detect_error_signal(output_text, explicit_flag=explicit_err),
                    timestamp=ts,
                    metadata={"explicit_is_error": explicit_err},
                )
            )
            return turn_index

        if itype == "reasoning":
            summary = flatten_content_text(item.get("summary") or item.get("text") or "").strip()
            if summary:
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="thinking",
                        content=summary,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata={"_raw_payload_for_tokens": item},
                    )
                )
            elif item.get("encrypted_content"):
                telemetry["encrypted_reasoning_items"] = telemetry.get("encrypted_reasoning_items", 0) + 1
            return turn_index

        if itype == "output_text":
            txt = str(item.get("text") or "").strip()
            if txt:
                blocks.append(build_block(role="assistant", block_type="assistant", content=txt, turn_index=turn_index, timestamp=ts))
                blocks[-1].starts_assistant_message = True
            return turn_index

        if itype == "input_text":
            txt = str(item.get("text") or "").strip()
            if txt:
                turn_index += 1
                blocks.append(build_block(role="user", block_type="user", content=txt, turn_index=turn_index, timestamp=ts))
            return turn_index

        return turn_index

    @staticmethod
    def _ingest_codex_telemetry(rec: dict[str, Any], telemetry: dict[str, Any]) -> Optional[str]:
        """Extract ground-truth input/cached/output token telemetry from Codex JSONL records."""
        rtype = rec.get("type")
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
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
                telemetry["has_ground_truth"] = True
                telemetry["api_calls"] = telemetry.get("api_calls", 0) + 1
                inp = int(usage.get("input_tokens") or 0)
                cached = int(usage.get("cached_input_tokens") or 0)
                cwrite = int(usage.get("cache_write_input_tokens") or 0)
                out = int(usage.get("output_tokens") or 0)
                reas = int(usage.get("reasoning_output_tokens") or 0)
                telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + inp
                telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cached
                telemetry["cache_write_input_tokens"] = telemetry.get("cache_write_input_tokens", 0) + cwrite
                telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + out
                telemetry["reasoning_output_tokens"] = telemetry.get("reasoning_output_tokens", 0) + reas
                telemetry["last_input_tokens"] = inp
                telemetry["last_cached_input_tokens"] = cached
            return found_model

        if rtype == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info")
            if isinstance(info, dict):
                if info.get("model_context_window"):
                    telemetry["model_context_window"] = int(info["model_context_window"])
                # Fallback if trace lacks token_usage_record
                if not telemetry.get("has_ground_truth"):
                    tot = info.get("total_token_usage")
                    last = info.get("last_token_usage")
                    if isinstance(tot, dict) and int(tot.get("input_tokens") or 0) > 0:
                        telemetry["has_ground_truth"] = True
                        telemetry["input_tokens"] = int(tot.get("input_tokens") or 0)
                        telemetry["cached_input_tokens"] = int(tot.get("cached_input_tokens") or 0)
                        telemetry["cache_write_input_tokens"] = int(tot.get("cache_write_input_tokens") or 0)
                        telemetry["output_tokens"] = int(tot.get("output_tokens") or 0)
                        telemetry["reasoning_output_tokens"] = int(tot.get("reasoning_output_tokens") or 0)
                        telemetry["api_calls"] = telemetry.get("api_calls", 0) + 1
                    if isinstance(last, dict):
                        telemetry["last_input_tokens"] = int(last.get("input_tokens") or 0)
                        telemetry["last_cached_input_tokens"] = int(last.get("cached_input_tokens") or 0)
            return found_model

        if rtype == "event_msg" and payload.get("type") == "thread_settings_applied":
            ts = payload.get("thread_settings")
            if isinstance(ts, dict) and ts.get("model"):
                found_model = str(ts["model"])
            return found_model

        if rtype == "event_msg" and payload.get("type") == "task_started":
            if payload.get("model_context_window"):
                telemetry["model_context_window"] = int(payload["model_context_window"])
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

        if isinstance(data, dict):
            if data.get("model"):
                detected_model = str(data["model"])
            if data.get("session_id"):
                session_id = str(data["session_id"])
            if data.get("instructions"):
                instr = flatten_content_text(data["instructions"]).strip()
                if instr:
                    blocks.append(build_block(role="system", block_type="system", content=instr, turn_index=0))
            if isinstance(data.get("messages"), list):
                for m in data["messages"]:
                    if isinstance(m, dict):
                        turn_index = self._consume_chat_message(m, turn_index, blocks)
            elif isinstance(data.get("input"), str):
                turn_index = self._consume_chat_message(
                    {"role": "user", "content": data["input"]}, turn_index, blocks
                )
            elif isinstance(data.get("input"), list):
                for item in data["input"]:
                    if isinstance(item, dict):
                        turn_index = self._consume_responses_item(item, turn_index, blocks, telemetry)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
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

                t_model = self._ingest_codex_telemetry(rec, telemetry)
                if t_model:
                    detected_model = t_model

                if rec.get("model") and detected_model == "gpt-4.1":
                    detected_model = str(rec["model"])
                if rec.get("session_id"):
                    session_id = str(rec["session_id"])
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
