"""OpenTelemetry GenAI (`gen_ai.*`), Langfuse, and Arize Phoenix span export trace adapter.

Parses:
1. OTLP JSON (`{"resourceSpans": [...]}`) or flat span arrays (`{"spans": [...]}` / `[span, ...]`)
2. OpenTelemetry GenAI semantic conventions (`gen_ai.system`, `gen_ai.request.model`,
   `gen_ai.usage.input_tokens`, `gen_ai.usage.cache_read_input_tokens`, `gen_ai.input.messages`,
   OTel GenAI v1.28+ `parts[]` schema, `gen_ai.prompt.<n>.role/content`,
   `gen_ai.completion.<n>.role/content`, and span `events` with `gen_ai.*.message`).
3. Langfuse / Phoenix exported observations (`observations[]` with `input`/`output` messages & `usage`).
4. Per-span cumulative prefix-overlap deduplication (preserving repeated retries & user turns),
   resilient malformed-payload parsing, and span tree metadata (`node_id`/`parent_id`/`node_label`).
"""

from __future__ import annotations

import json
import re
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

_INDEXED_PROMPT_RE = re.compile(r"^gen_ai\.(prompt|completion)\.(\d+)\.(role|content|tool_calls)$")

# Module-level alias for resilient integer coercion
_safe_int = safe_int


def _flatten_otlp_attrs(attrs: Any) -> dict[str, Any]:
    """Normalize either plain dict attributes or OTLP `[{'key': k, 'value': {'stringValue': ...}}]`."""
    if isinstance(attrs, dict):
        return dict(attrs)
    if not isinstance(attrs, list):
        return {}
    out: dict[str, Any] = {}
    for item in attrs:
        if not isinstance(item, dict) or "key" not in item:
            continue
        k = str(item["key"])
        v = item.get("value")
        if isinstance(v, dict):
            for vk in ("stringValue", "intValue", "doubleValue", "boolValue"):
                if vk in v:
                    out[k] = v[vk]
                    break
            else:
                out[k] = v
        else:
            out[k] = v
    return out


def _extract_spans(data: Any, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if isinstance(data.get("resourceSpans"), list):
            for rs in data["resourceSpans"]:
                if not isinstance(rs, dict):
                    continue
                scope_list = rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []
                if not isinstance(scope_list, list):
                    continue
                for ss in scope_list:
                    if not isinstance(ss, dict):
                        continue
                    sp_list = ss.get("spans") or []
                    if not isinstance(sp_list, list):
                        continue
                    for sp in sp_list:
                        if isinstance(sp, dict):
                            spans.append(sp)
        elif isinstance(data.get("spans"), list):
            spans.extend(sp for sp in data["spans"] if isinstance(sp, dict))
        elif isinstance(data.get("observations"), list):
            spans.extend(sp for sp in data["observations"] if isinstance(sp, dict))
        elif "attributes" in data and any(str(k).startswith("gen_ai.") for k in _flatten_otlp_attrs(data.get("attributes"))):
            spans.append(data)
    elif isinstance(data, list):
        spans.extend(sp for sp in data if isinstance(sp, dict))
    else:
        spans.extend(rec for rec in lines if isinstance(rec, dict))
    return spans


def _message_signature(msg: dict[str, Any]) -> str:
    return json.dumps(
        {
            "r": msg.get("role"),
            "c": msg.get("content"),
            "p": msg.get("parts"),
            "tc": msg.get("tool_calls"),
            "id": msg.get("tool_call_id") or msg.get("id"),
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _extract_span_meta(sp: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    span_id = sp.get("spanId") or sp.get("span_id") or sp.get("id")
    parent_id = (
        sp.get("parentSpanId")
        or sp.get("parent_span_id")
        or sp.get("parentObservationId")
        or sp.get("parent_observation_id")
    )
    span_name = sp.get("name")
    if span_id:
        meta["node_id"] = str(span_id)
    if parent_id:
        meta["parent_id"] = str(parent_id)
    if span_name:
        meta["node_label"] = str(span_name)
    return meta


class OTelGenAIAdapter(TraceAdapter):
    """Adapter for OpenTelemetry GenAI semantic-convention spans and Langfuse/Phoenix exports."""

    format_name = "otel_genai"

    def sniff(self, data: Any, lines: list[dict[str, Any]]) -> float:
        score = 0.0
        if isinstance(data, dict):
            if "resourceSpans" in data:
                return 0.98
            if "observations" in data and isinstance(data["observations"], list):
                return 0.94
            if "spans" in data and isinstance(data["spans"], list):
                score = max(score, 0.92)

        spans = _extract_spans(data, lines)
        otel_hits = 0
        for sp in spans[:20]:
            attrs = _flatten_otlp_attrs(sp.get("attributes"))
            if any(k.startswith("gen_ai.") or k.startswith("llm.") or k.startswith("openinference.") for k in attrs):
                otel_hits += 3
            if "traceId" in sp or "spanId" in sp or "trace_id" in sp:
                otel_hits += 1
            for ev in sp.get("events") or []:
                if isinstance(ev, dict) and str(ev.get("name") or "").startswith("gen_ai."):
                    otel_hits += 2
        if otel_hits > 0:
            score = max(score, min(0.97, 0.60 + otel_hits * 0.08))
        return score

    def _append_msg_dict(
        self,
        msg: dict[str, Any],
        turn_index: int,
        blocks: list[ContextBlock],
        ts: Optional[str] = None,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> int:
        role_raw = str(msg.get("role") or "user").lower()
        role = role_raw if role_raw in {"system", "developer", "user", "assistant", "tool"} else "user"
        base_meta = dict(extra_meta or {})

        # Support OTel GenAI v1.28+ structured `parts[]` message schema
        parts = msg.get("parts")
        if isinstance(parts, list) and msg.get("content") is None:
            has_only_tool_resp = bool(parts) and all(
                isinstance(p, dict) and p.get("type") in {"tool_call_response", "tool_result"}
                for p in parts
            )
            if role == "user" and not has_only_tool_resp:
                turn_index += 1
            start = len(blocks)
            for p in parts:
                if not isinstance(p, dict):
                    continue
                ptype = str(p.get("type") or "")
                if ptype in {"reasoning", "thinking"}:
                    rt = flatten_content_text(p.get("content") or p.get("text") or "").strip()
                    if rt:
                        blocks.append(
                            build_block(
                                role="assistant",
                                block_type="thinking",
                                content=rt,
                                turn_index=turn_index,
                                timestamp=ts,
                                metadata=dict(base_meta),
                            )
                        )
                elif ptype == "tool_call":
                    tname = str(p.get("name") or "unknown_tool")
                    tid = str(p.get("id") or p.get("call_id") or "")
                    args = parse_json_args(p.get("arguments") or p.get("input"))
                    intent, target, args_key = classify_tool_call(tname, args)
                    rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                    meta = dict(base_meta)
                    meta["tool_input"] = args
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
                elif ptype in {"tool_call_response", "tool_result"}:
                    tid = str(p.get("id") or p.get("tool_call_id") or "")
                    tname = p.get("name")
                    body = flatten_content_text(
                        p.get("response") if "response" in p else (p.get("result") if "result" in p else p.get("content"))
                    ).strip()
                    blocks.append(
                        build_block(
                            role="tool",
                            block_type="tool_result",
                            content=body,
                            turn_index=turn_index,
                            tool_name=str(tname) if tname else None,
                            tool_call_id=tid or None,
                            is_error=detect_error_signal(body),
                            timestamp=ts,
                            metadata=dict(base_meta),
                        )
                    )
                else:
                    txt = flatten_content_text(p.get("content") if "content" in p else p.get("text")).strip()
                    if txt:
                        btype = "system" if role in {"system", "developer"} else ("assistant" if role == "assistant" else "user")
                        blocks.append(
                            build_block(
                                role=role,
                                block_type=btype,
                                content=txt,
                                turn_index=turn_index,
                                timestamp=ts,
                                metadata=dict(base_meta),
                            )
                        )
            if role == "assistant" and len(blocks) > start:
                blocks[start].starts_assistant_message = True
            return turn_index

        if role == "user":
            turn_index += 1
        text = flatten_content_text(msg.get("content")).strip()

        if role in {"system", "developer"}:
            if text:
                blocks.append(
                    build_block(
                        role=role,
                        block_type="system",
                        content=text,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=dict(base_meta),
                    )
                )
            return turn_index

        if role == "tool":
            tid = str(msg.get("tool_call_id") or msg.get("id") or "")
            tname = msg.get("name")
            blocks.append(
                build_block(
                    role="tool",
                    block_type="tool_result",
                    content=text,
                    turn_index=turn_index,
                    tool_name=str(tname) if tname else None,
                    tool_call_id=tid or None,
                    is_error=detect_error_signal(text),
                    timestamp=ts,
                    metadata=dict(base_meta),
                )
            )
            return turn_index

        if role == "assistant":
            start = len(blocks)
            if text:
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="assistant",
                        content=text,
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=dict(base_meta),
                    )
                )
            tcs = msg.get("tool_calls")
            if isinstance(tcs, str):
                try:
                    tcs = json.loads(tcs)
                except json.JSONDecodeError:
                    tcs = []
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    tname = str(fn.get("name") or "unknown_tool")
                    tid = str(tc.get("id") or tc.get("call_id") or "")
                    args = parse_json_args(fn.get("arguments") or fn.get("input"))
                    intent, target, args_key = classify_tool_call(tname, args)
                    rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                    meta = dict(base_meta)
                    meta["tool_input"] = args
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
            if len(blocks) > start:
                blocks[start].starts_assistant_message = True
            return turn_index

        if text:
            blocks.append(
                build_block(
                    role="user",
                    block_type="user",
                    content=text,
                    turn_index=turn_index,
                    timestamp=ts,
                    metadata=dict(base_meta),
                )
            )
        return turn_index

    @staticmethod
    def _collect_span_messages(sp: dict[str, Any], attrs: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract ordered `(input_msgs, output_msgs)` from one OTel/Langfuse span."""
        in_msgs: list[dict[str, Any]] = []
        out_msgs: list[dict[str, Any]] = []

        # 1) Structured JSON message lists in attributes
        for attr_key, target in (("gen_ai.input.messages", in_msgs), ("gen_ai.output.messages", out_msgs)):
            raw_val = attrs.get(attr_key)
            if isinstance(raw_val, str) and raw_val.strip().startswith("["):
                try:
                    parsed_list = json.loads(raw_val)
                    if isinstance(parsed_list, list):
                        target.extend(m for m in parsed_list if isinstance(m, dict))
                except json.JSONDecodeError:
                    pass
            elif isinstance(raw_val, list):
                target.extend(m for m in raw_val if isinstance(m, dict))

        # 2) Indexed OTel `gen_ai.prompt.0.role` / `gen_ai.completion.0.content` attributes
        indexed_in: dict[int, dict[str, Any]] = {}
        indexed_out: dict[int, dict[str, Any]] = {}
        for k, v in attrs.items():
            m_idx = _INDEXED_PROMPT_RE.match(k)
            if m_idx:
                kind, num, field_name = m_idx.group(1), int(m_idx.group(2)), m_idx.group(3)
                bucket = indexed_in if kind == "prompt" else indexed_out
                bucket.setdefault(num, {})[field_name] = v
        if indexed_in and not in_msgs:
            in_msgs.extend(indexed_in[k] for k in sorted(indexed_in))
        if indexed_out and not out_msgs:
            out_msgs.extend(indexed_out[k] for k in sorted(indexed_out))

        # 3) OTel GenAI span events
        events = sp.get("events")
        if isinstance(events, list):
            role_map = {
                "gen_ai.system.message": "system",
                "gen_ai.user.message": "user",
                "gen_ai.assistant.message": "assistant",
                "gen_ai.tool.message": "tool",
                "gen_ai.choice": "assistant",
            }
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                ev_name = str(ev.get("name") or "")
                if ev_name not in role_map:
                    continue
                ev_attrs = _flatten_otlp_attrs(ev.get("attributes"))
                msg_obj = dict(ev_attrs)
                msg_obj.setdefault("role", role_map[ev_name])
                if "message" in msg_obj and isinstance(msg_obj["message"], dict):
                    msg_obj = {**msg_obj["message"], "role": msg_obj["message"].get("role", role_map[ev_name])}
                if ev_name == "gen_ai.choice":
                    out_msgs.append(msg_obj)
                else:
                    in_msgs.append(msg_obj)

        # 4) Langfuse observation `input` / `output`
        lf_in = sp.get("input")
        if isinstance(lf_in, list):
            in_msgs.extend(m for m in lf_in if isinstance(m, dict) and ("role" in m or "parts" in m))
        elif isinstance(lf_in, dict) and isinstance(lf_in.get("messages"), list):
            in_msgs.extend(m for m in lf_in["messages"] if isinstance(m, dict))
        lf_out = sp.get("output")
        if isinstance(lf_out, dict) and ("role" in lf_out or "parts" in lf_out):
            out_msgs.append(lf_out)
        elif isinstance(lf_out, list):
            out_msgs.extend(m for m in lf_out if isinstance(m, dict) and ("role" in m or "parts" in m))
        elif isinstance(lf_out, str) and lf_out.strip() and lf_in is not None:
            out_msgs.append({"role": "assistant", "content": lf_out.strip()})

        return in_msgs, out_msgs

    def parse(
        self,
        data: Any,
        lines: list[dict[str, Any]],
        source_path: str = "<memory>",
        model_override: Optional[str] = None,
    ) -> ParsedTrace:
        spans = _extract_spans(data, lines)
        blocks: list[ContextBlock] = []
        telemetry: dict[str, Any] = {}
        session_id = Path(source_path).stem if source_path != "<memory>" else "otel_trace"
        detected_model = "gpt-4.1"
        turn_index = 0

        # Per-span cumulative prefix-overlap tracking (NEVER globally deduplicates later retries!)
        emitted_sigs: list[str] = []
        prev_span_sigs: list[str] = []
        prev_input_sigs: list[str] = []

        for sp in spans:
            if not isinstance(sp, dict):
                continue
            if sp.get("traceId") or sp.get("trace_id"):
                session_id = str(sp.get("traceId") or sp.get("trace_id"))
            attrs = _flatten_otlp_attrs(sp.get("attributes"))
            span_meta = _extract_span_meta(sp)
            span_ts = sp.get("startTime") or sp.get("start_time") or sp.get("timestamp")
            span_ts_str = str(span_ts) if span_ts is not None else None

            model_val = (
                attrs.get("gen_ai.response.model")
                or attrs.get("gen_ai.request.model")
                or attrs.get("llm.model_name")
                or sp.get("model")
            )
            if model_val:
                detected_model = str(model_val)

            # Collect & deduplicate span messages by prefix overlap only
            in_msgs, out_msgs = self._collect_span_messages(sp, attrs)
            in_sigs = [_message_signature(m) for m in in_msgs]
            out_sigs = [_message_signature(m) for m in out_msgs]

            skip = 0
            if emitted_sigs and len(in_sigs) >= len(emitted_sigs) and in_sigs[: len(emitted_sigs)] == emitted_sigs:
                skip = len(emitted_sigs)
            elif prev_span_sigs and len(in_sigs) >= len(prev_span_sigs) and in_sigs[: len(prev_span_sigs)] == prev_span_sigs:
                skip = len(prev_span_sigs)
            elif prev_input_sigs and len(in_sigs) > len(prev_input_sigs) and in_sigs[: len(prev_input_sigs)] == prev_input_sigs:
                skip = len(prev_input_sigs)

            for m in in_msgs[skip:]:
                turn_index = self._append_msg_dict(m, turn_index, blocks, ts=span_ts_str, extra_meta=span_meta)
            for m in out_msgs:
                turn_index = self._append_msg_dict(m, turn_index, blocks, ts=span_ts_str, extra_meta=span_meta)

            if in_sigs or out_sigs:
                prev_input_sigs = in_sigs
                prev_span_sigs = in_sigs + out_sigs
                emitted_sigs.extend(in_sigs[skip:])
                emitted_sigs.extend(out_sigs)

            # Usage telemetry (OTel GenAI + Langfuse + OpenInference), resilient via _safe_int
            usage_obj = sp.get("usage") if isinstance(sp.get("usage"), dict) else {}
            usage_details = usage_obj.get("input_details") or usage_obj.get("prompt_tokens_details") or {}
            if not isinstance(usage_details, dict):
                usage_details = {}
            out_details = usage_obj.get("output_details") or usage_obj.get("completion_tokens_details") or {}
            if not isinstance(out_details, dict):
                out_details = {}

            raw_inp = max(
                0,
                _safe_int(
                    attrs.get("gen_ai.usage.input_tokens")
                    or attrs.get("gen_ai.usage.prompt_tokens")
                    or usage_obj.get("input")
                    or usage_obj.get("prompt_tokens")
                ),
            )
            cached = max(
                0,
                _safe_int(
                    attrs.get("gen_ai.usage.cache_read.input_tokens")
                    or attrs.get("gen_ai.usage.cache_read_input_tokens")
                    or attrs.get("gen_ai.usage.cached_input_tokens")
                    or usage_obj.get("cache_read_input_tokens")
                    or usage_obj.get("cached_input_tokens")
                    or usage_obj.get("cached_tokens")
                    or usage_details.get("cached_tokens")
                ),
            )
            cwrite = max(
                0,
                _safe_int(
                    attrs.get("gen_ai.usage.cache_creation.input_tokens")
                    or attrs.get("gen_ai.usage.cache_creation_input_tokens")
                    or usage_obj.get("cache_creation_input_tokens")
                ),
            )
            out = max(
                0,
                _safe_int(
                    attrs.get("gen_ai.usage.output_tokens")
                    or attrs.get("gen_ai.usage.completion_tokens")
                    or usage_obj.get("output")
                    or usage_obj.get("completion_tokens")
                ),
            )
            reas = max(
                0,
                _safe_int(
                    attrs.get("gen_ai.usage.reasoning_tokens")
                    or usage_obj.get("reasoning_tokens")
                    or out_details.get("reasoning_tokens")
                ),
            )

            # Anthropic-style Langfuse usage reports uncached `input` separately from `cache_read` / `cache_creation`.
            # When cached + cwrite exceeds raw_inp, raw_inp is uncached input -> total = raw_inp + cached + cwrite.
            total_inp = raw_inp + cached + cwrite if (cached + cwrite) > raw_inp else raw_inp

            if total_inp > 0 or out > 0:
                telemetry["has_ground_truth"] = True
                call_idx = telemetry.get("api_calls", 0) + 1
                telemetry["api_calls"] = call_idx
                telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + total_inp
                telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cached
                telemetry["cache_write_input_tokens"] = telemetry.get("cache_write_input_tokens", 0) + cwrite
                telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + out
                telemetry["reasoning_output_tokens"] = telemetry.get("reasoning_output_tokens", 0) + reas
                telemetry["last_input_tokens"] = total_inp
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
                    timestamp=span_ts_str,
                    input_tokens=total_inp,
                    cached_input_tokens=cached,
                    cache_write_5m_tokens=cwrite,
                    output_tokens=out,
                    reasoning_output_tokens=reas,
                )

        model_name = model_override or detected_model
        return ParsedTrace(
            session_id=session_id,
            source_format=self.format_name,
            model_name=model_name,
            blocks=finalize_blocks(blocks, model_name=model_name),
            telemetry=telemetry,
        )
