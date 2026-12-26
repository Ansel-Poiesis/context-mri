"""OpenTelemetry GenAI (`gen_ai.*`), Langfuse, and Arize Phoenix span export trace adapter.

Parses:
1. OTLP JSON (`{"resourceSpans": [...]}`) or flat span arrays (`{"spans": [...]}` / `[span, ...]`)
2. OpenTelemetry GenAI semantic conventions (`gen_ai.system`, `gen_ai.request.model`,
   `gen_ai.usage.input_tokens`, `gen_ai.usage.cache_read_input_tokens`, `gen_ai.input.messages`,
   `gen_ai.prompt.<n>.role/content`, `gen_ai.completion.<n>.role/content`, and span `events`
   with `gen_ai.system.message` / `gen_ai.user.message` / `gen_ai.assistant.message` / `gen_ai.tool.message`).
3. Langfuse / Phoenix exported observations (`observations[]` with `input`/`output` messages & `usage`).
"""

from __future__ import annotations

import json
import re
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

_INDEXED_PROMPT_RE = re.compile(r"^gen_ai\.(prompt|completion)\.(\d+)\.(role|content|tool_calls)$")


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
                for ss in (rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []):
                    for sp in (ss.get("spans") or []):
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
    ) -> int:
        role_raw = str(msg.get("role") or "user").lower()
        role = role_raw if role_raw in {"system", "developer", "user", "assistant", "tool"} else "user"
        if role == "user":
            turn_index += 1
        text = flatten_content_text(msg.get("content")).strip()

        if role in {"system", "developer"}:
            if text:
                blocks.append(build_block(role=role, block_type="system", content=text, turn_index=turn_index, timestamp=ts))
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
                )
            )
            return turn_index

        if role == "assistant":
            start = len(blocks)
            if text:
                blocks.append(build_block(role="assistant", block_type="assistant", content=text, turn_index=turn_index, timestamp=ts))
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

        if text:
            blocks.append(build_block(role="user", block_type="user", content=text, turn_index=turn_index, timestamp=ts))
        return turn_index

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
        seen_signatures: set[str] = set()

        def _emit_unique(msg: dict[str, Any], ts: Optional[str] = None) -> None:
            nonlocal turn_index
            sig = json.dumps(
                {
                    "r": msg.get("role"),
                    "c": msg.get("content"),
                    "tc": msg.get("tool_calls"),
                    "id": msg.get("tool_call_id") or msg.get("id"),
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            if sig in seen_signatures:
                return
            seen_signatures.add(sig)
            turn_index = self._append_msg_dict(msg, turn_index, blocks, ts=ts)

        for sp in spans:
            if sp.get("traceId") or sp.get("trace_id"):
                session_id = str(sp.get("traceId") or sp.get("trace_id"))
            attrs = _flatten_otlp_attrs(sp.get("attributes"))
            model_val = (
                attrs.get("gen_ai.response.model")
                or attrs.get("gen_ai.request.model")
                or attrs.get("llm.model_name")
                or sp.get("model")
            )
            if model_val:
                detected_model = str(model_val)

            # Usage telemetry (OTel GenAI + Langfuse + OpenInference)
            usage_obj = sp.get("usage") if isinstance(sp.get("usage"), dict) else {}
            usage_details = usage_obj.get("input_details") or usage_obj.get("prompt_tokens_details") or {}
            inp = int(
                attrs.get("gen_ai.usage.input_tokens")
                or attrs.get("gen_ai.usage.prompt_tokens")
                or usage_obj.get("input")
                or usage_obj.get("prompt_tokens")
                or 0
            )
            cached = int(
                attrs.get("gen_ai.usage.cache_read.input_tokens")
                or attrs.get("gen_ai.usage.cache_read_input_tokens")
                or attrs.get("gen_ai.usage.cached_input_tokens")
                or usage_obj.get("cache_read_input_tokens")
                or usage_obj.get("cached_input_tokens")
                or usage_obj.get("cached_tokens")
                or (usage_details.get("cached_tokens") if isinstance(usage_details, dict) else 0)
                or 0
            )
            cwrite = int(
                attrs.get("gen_ai.usage.cache_creation.input_tokens")
                or attrs.get("gen_ai.usage.cache_creation_input_tokens")
                or usage_obj.get("cache_creation_input_tokens")
                or 0
            )
            out = int(
                attrs.get("gen_ai.usage.output_tokens")
                or attrs.get("gen_ai.usage.completion_tokens")
                or usage_obj.get("output")
                or usage_obj.get("completion_tokens")
                or 0
            )
            if inp > 0 or out > 0:
                telemetry["has_ground_truth"] = True
                telemetry["api_calls"] = telemetry.get("api_calls", 0) + 1
                telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + inp
                telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cached
                telemetry["cache_write_input_tokens"] = telemetry.get("cache_write_input_tokens", 0) + cwrite
                telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + out
                telemetry["last_input_tokens"] = inp
                telemetry["last_cached_input_tokens"] = cached

            # 1) Structured JSON message lists in attributes or Langfuse input/output
            for attr_key in ("gen_ai.input.messages", "gen_ai.output.messages"):
                raw_val = attrs.get(attr_key)
                if isinstance(raw_val, str) and raw_val.strip().startswith("["):
                    try:
                        parsed_list = json.loads(raw_val)
                        for m in parsed_list:
                            if isinstance(m, dict):
                                _emit_unique(m)
                    except json.JSONDecodeError:
                        pass
                elif isinstance(raw_val, list):
                    for m in raw_val:
                        if isinstance(m, dict):
                            _emit_unique(m)

            # 2) Indexed OTel `gen_ai.prompt.0.role` / `gen_ai.completion.0.content` attributes
            indexed: dict[tuple[str, int], dict[str, Any]] = {}
            for k, v in attrs.items():
                m_idx = _INDEXED_PROMPT_RE.match(k)
                if m_idx:
                    kind, num, field_name = m_idx.group(1), int(m_idx.group(2)), m_idx.group(3)
                    indexed.setdefault((kind, num), {})[field_name] = v
            for key in sorted(indexed.keys(), key=lambda x: (0 if x[0] == "prompt" else 1, x[1])):
                _emit_unique(indexed[key])

            # 3) OTel GenAI span events (`gen_ai.system.message`, `gen_ai.user.message`, `gen_ai.assistant.message`, `gen_ai.tool.message`)
            for ev in sp.get("events") or []:
                if not isinstance(ev, dict):
                    continue
                ev_name = str(ev.get("name") or "")
                ev_attrs = _flatten_otlp_attrs(ev.get("attributes"))
                role_map = {
                    "gen_ai.system.message": "system",
                    "gen_ai.user.message": "user",
                    "gen_ai.assistant.message": "assistant",
                    "gen_ai.tool.message": "tool",
                    "gen_ai.choice": "assistant",
                }
                if ev_name in role_map:
                    msg_obj = dict(ev_attrs)
                    msg_obj.setdefault("role", role_map[ev_name])
                    if "message" in msg_obj and isinstance(msg_obj["message"], dict):
                        msg_obj = {**msg_obj["message"], "role": msg_obj["message"].get("role", role_map[ev_name])}
                    _emit_unique(msg_obj)

            # 4) Langfuse observation `input` / `output`
            lf_in = sp.get("input")
            if isinstance(lf_in, list):
                for m in lf_in:
                    if isinstance(m, dict) and "role" in m:
                        _emit_unique(m)
            elif isinstance(lf_in, dict) and isinstance(lf_in.get("messages"), list):
                for m in lf_in["messages"]:
                    if isinstance(m, dict):
                        _emit_unique(m)
            lf_out = sp.get("output")
            if isinstance(lf_out, dict) and "role" in lf_out:
                _emit_unique(lf_out)
            elif isinstance(lf_out, str) and lf_out.strip() and lf_in is not None:
                _emit_unique({"role": "assistant", "content": lf_out.strip()})

        model_name = model_override or detected_model
        return ParsedTrace(
            session_id=session_id,
            source_format=self.format_name,
            model_name=model_name,
            blocks=finalize_blocks(blocks, model_name=model_name),
            telemetry=telemetry,
        )
