"""LangGraph / LangChain checkpoint, state snapshot, and node-event JSON/JSONL adapter."""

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

_LANGCHAIN_TYPE_TO_ROLE = {
    "system": "system",
    "human": "user",
    "user": "user",
    "ai": "assistant",
    "assistant": "assistant",
    "tool": "tool",
    "function": "tool",
}


class LangGraphTraceAdapter(TraceAdapter):
    """Adapter for LangGraph state checkpoints and LangChain message event streams."""

    format_name = "langgraph_trace"

    def sniff(self, data: Any, lines: list[dict[str, Any]]) -> float:
        score = 0.0
        if isinstance(data, dict):
            if "channel_values" in data and isinstance(data["channel_values"], dict) and "messages" in data["channel_values"]:
                score = max(score, 0.97)
            if "values" in data and isinstance(data["values"], dict) and "messages" in data["values"]:
                score = max(score, 0.95)
            if "state" in data and isinstance(data["state"], dict) and "messages" in data["state"]:
                score = max(score, 0.92)
            if "checkpoint_id" in data or "thread_id" in data:
                score = max(score, 0.88)
            msgs = self._extract_message_list(data)
            if msgs and any(self._is_langchain_msg(m) for m in msgs[:15]):
                score = max(score, 0.94)

        if lines:
            lg_hits = 0
            for rec in lines[:25]:
                if not isinstance(rec, dict):
                    continue
                if "node" in rec and ("messages" in rec or "state" in rec or "update" in rec):
                    lg_hits += 2
                if "checkpoint_id" in rec or "thread_id" in rec or "langgraph_node" in rec:
                    lg_hits += 2
                if self._is_langchain_msg(rec):
                    lg_hits += 2
            if lg_hits > 0:
                score = max(score, min(0.96, 0.58 + lg_hits * 0.09))

        return score

    @staticmethod
    def _is_langchain_msg(obj: Any) -> bool:
        if not isinstance(obj, dict):
            return False
        if obj.get("type") in {"human", "ai", "tool", "system"} and "content" in obj:
            return True
        if "lc" in obj and isinstance(obj.get("kwargs"), dict):
            return True
        if "additional_kwargs" in obj and "content" in obj:
            return True
        return False

    @staticmethod
    def _extract_message_list(data: dict[str, Any]) -> list[dict[str, Any]]:
        for key in ("channel_values", "values", "state", "update", "data"):
            nested = data.get(key)
            if isinstance(nested, dict) and isinstance(nested.get("messages"), list):
                return [m for m in nested["messages"] if isinstance(m, dict)]
        if isinstance(data.get("messages"), list):
            return [m for m in data["messages"] if isinstance(m, dict)]
        return []

    def _normalize_lc_msg(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Unwrap LangChain serialized `{"lc": 1, "id": [...], "kwargs": {...}}` objects."""
        if "lc" in raw and isinstance(raw.get("kwargs"), dict):
            kw = dict(raw["kwargs"])
            id_path = raw.get("id") or []
            cls_name = str(id_path[-1]).lower() if isinstance(id_path, list) and id_path else ""
            if "human" in cls_name:
                kw.setdefault("type", "human")
            elif "ai" in cls_name:
                kw.setdefault("type", "ai")
            elif "tool" in cls_name:
                kw.setdefault("type", "tool")
            elif "system" in cls_name:
                kw.setdefault("type", "system")
            return kw
        return raw

    def _consume_msg(
        self,
        raw_msg: dict[str, Any],
        turn_index: int,
        blocks: list[ContextBlock],
        node_name: Optional[str] = None,
    ) -> int:
        msg = self._normalize_lc_msg(raw_msg)
        raw_kind = str(msg.get("type") or msg.get("role") or "human").lower()
        role = _LANGCHAIN_TYPE_TO_ROLE.get(raw_kind, "user")
        ts = msg.get("timestamp")
        resolved_node = node_name or msg.get("langgraph_node")
        if not resolved_node:
            for meta_key in ("metadata", "response_metadata", "additional_kwargs"):
                sub = msg.get(meta_key)
                if isinstance(sub, dict) and sub.get("langgraph_node"):
                    resolved_node = sub["langgraph_node"]
                    break
        extra_meta: dict[str, Any] = {}
        if resolved_node:
            node_str = str(resolved_node)
            extra_meta["langgraph_node"] = node_str
            extra_meta["node_id"] = node_str
            extra_meta["node_label"] = node_str
        parent_node = raw_msg.get("parent_node") or msg.get("parent_node") or raw_msg.get("parent_id")
        if parent_node:
            extra_meta["parent_id"] = str(parent_node)

        if role == "user":
            turn_index += 1

        text = flatten_content_text(msg.get("content")).strip()

        if role == "system":
            if text:
                blocks.append(build_block(role="system", block_type="system", content=text, turn_index=turn_index, timestamp=ts, metadata=extra_meta))
            return turn_index

        if role == "tool":
            tid = str(msg.get("tool_call_id") or "")
            tname = msg.get("name")
            explicit_err = str(msg.get("status", "")).lower() == "error" or bool(msg.get("is_error"))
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
                    metadata=extra_meta,
                )
            )
            return turn_index

        if role == "assistant":
            start = len(blocks)
            if text:
                blocks.append(build_block(role="assistant", block_type="assistant", content=text, turn_index=turn_index, timestamp=ts, metadata=extra_meta))
            tool_calls = msg.get("tool_calls") or (msg.get("additional_kwargs") or {}).get("tool_calls") or []
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    tname = str(fn.get("name") or tc.get("name") or "unknown_tool")
                    tid = str(tc.get("id") or "")
                    args = parse_json_args(tc.get("args") if "args" in tc else fn.get("arguments"))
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
                            metadata={**extra_meta, "tool_input": args},
                        )
                    )
            if len(blocks) > start:
                blocks[start].starts_assistant_message = True
            return turn_index

        if text:
            blocks.append(build_block(role="user", block_type="user", content=text, turn_index=turn_index, timestamp=ts, metadata=extra_meta))
        return turn_index

    def parse(
        self,
        data: Any,
        lines: list[dict[str, Any]],
        source_path: str = "<memory>",
        model_override: Optional[str] = None,
    ) -> ParsedTrace:
        blocks: list[ContextBlock] = []
        session_id = Path(source_path).stem if source_path != "<memory>" else "langgraph_session"
        detected_model = "gpt-4.1"
        turn_index = 0

        if isinstance(data, dict):
            if data.get("thread_id"):
                session_id = str(data["thread_id"])
            elif data.get("session_id"):
                session_id = str(data["session_id"])
            if data.get("model"):
                detected_model = str(data["model"])
            top_node = data.get("langgraph_node") or data.get("node")
            top_node_str = str(top_node) if top_node else None
            for msg in self._extract_message_list(data):
                resp_meta = msg.get("response_metadata") or {}
                if isinstance(resp_meta, dict) and resp_meta.get("model_name"):
                    detected_model = str(resp_meta["model_name"])
                turn_index = self._consume_msg(msg, turn_index, blocks, node_name=top_node_str)
        else:
            for rec in lines:
                if not isinstance(rec, dict):
                    continue
                if rec.get("thread_id"):
                    session_id = str(rec["thread_id"])
                if rec.get("model"):
                    detected_model = str(rec["model"])
                node_name = rec.get("node") or rec.get("langgraph_node")
                msgs = self._extract_message_list(rec)
                if msgs:
                    for msg in msgs:
                        turn_index = self._consume_msg(msg, turn_index, blocks, node_name=str(node_name) if node_name else None)
                elif self._is_langchain_msg(rec):
                    turn_index = self._consume_msg(rec, turn_index, blocks, node_name=str(node_name) if node_name else None)

        model_name = model_override or detected_model
        return ParsedTrace(
            session_id=session_id,
            source_format=self.format_name,
            model_name=model_name,
            blocks=finalize_blocks(blocks, model_name=model_name),
        )
