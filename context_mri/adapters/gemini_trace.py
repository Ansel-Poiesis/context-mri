"""Google Gemini API / Vertex AI / Gemini CLI trace adapter.

Supports:
1. Gemini GenerateContent JSON (`{"systemInstruction": ..., "contents": [...], "candidates": [...], "usageMetadata": {...}}`)
2. Gemini CLI / session JSONL transcripts (`{"role": "user"|"model", "parts": [...]}` or `{"candidates": [...]}`)
   with `thought: true`, `thoughtSignature`, `functionCall`, and `functionResponse`.
3. Ground-truth `usageMetadata` extraction (`promptTokenCount`, `cachedContentTokenCount`,
   `candidatesTokenCount`, `thoughtsTokenCount`) + per-call `CallUsageSample` series.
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


class GeminiTraceAdapter(TraceAdapter):
    """Adapter for Google Gemini API, Vertex AI, and Gemini CLI traces."""

    format_name = "gemini_trace"

    def sniff(self, data: Any, lines: list[dict[str, Any]]) -> float:
        score = 0.0
        if isinstance(data, dict):
            contents = data.get("contents")
            if isinstance(contents, list) and contents:
                has_parts = any(isinstance(c, dict) and isinstance(c.get("parts"), list) for c in contents[:15])
                has_model_role = any(isinstance(c, dict) and c.get("role") == "model" for c in contents[:15])
                if has_parts and (has_model_role or "systemInstruction" in data or "usageMetadata" in data):
                    score = max(score, 0.96)
                elif has_parts:
                    score = max(score, 0.88)
            candidates = data.get("candidates")
            if isinstance(candidates, list) and candidates:
                has_cand_parts = any(
                    isinstance(c, dict)
                    and isinstance(c.get("content"), dict)
                    and isinstance(c["content"].get("parts"), list)
                    for c in candidates[:5]
                )
                if has_cand_parts:
                    score = max(score, 0.95)

        if lines:
            gem_hits = 0
            for rec in lines[:25]:
                if not isinstance(rec, dict):
                    continue
                if isinstance(rec.get("parts"), list):
                    gem_hits += 2
                    if rec.get("role") == "model":
                        gem_hits += 2
                if "usageMetadata" in rec or "systemInstruction" in rec:
                    gem_hits += 2
                if isinstance(rec.get("contents"), list) or isinstance(rec.get("candidates"), list):
                    gem_hits += 2
            if gem_hits > 0:
                score = max(score, min(0.95, 0.56 + gem_hits * 0.09))

        return score

    @staticmethod
    def _ingest_usage(
        meta: Any,
        telemetry: dict[str, Any],
        *,
        turn_index: int = 0,
        timestamp: Optional[str] = None,
    ) -> None:
        if not isinstance(meta, dict):
            return
        prompt_tok = max(0, safe_int(meta.get("promptTokenCount")))
        cached_tok = max(0, safe_int(meta.get("cachedContentTokenCount")))
        cand_tok = max(0, safe_int(meta.get("candidatesTokenCount")))
        thoughts_tok = max(0, safe_int(meta.get("thoughtsTokenCount")))
        if prompt_tok <= 0 and cand_tok <= 0 and thoughts_tok <= 0:
            return
        telemetry["has_ground_truth"] = True
        call_idx = telemetry.get("api_calls", 0) + 1
        telemetry["api_calls"] = call_idx
        telemetry["input_tokens"] = telemetry.get("input_tokens", 0) + prompt_tok
        telemetry["cached_input_tokens"] = telemetry.get("cached_input_tokens", 0) + cached_tok
        telemetry["output_tokens"] = telemetry.get("output_tokens", 0) + cand_tok
        telemetry["reasoning_output_tokens"] = telemetry.get("reasoning_output_tokens", 0) + thoughts_tok
        telemetry["last_input_tokens"] = prompt_tok
        telemetry["last_cached_input_tokens"] = cached_tok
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
            input_tokens=prompt_tok,
            cached_input_tokens=cached_tok,
            output_tokens=cand_tok,
            reasoning_output_tokens=thoughts_tok,
        )

    def _consume_content_entry(
        self,
        entry: dict[str, Any],
        turn_index: int,
        call_seq: list[int],
        pending_ids_by_name: dict[str, list[str]],
        blocks: list[ContextBlock],
        *,
        default_role: str = "user",
    ) -> int:
        raw_role = str(entry.get("role") or default_role).lower()
        role = "assistant" if raw_role in {"model", "assistant"} else ("system" if raw_role == "system" else "user")
        start = len(blocks)
        parts = entry.get("parts")
        if not isinstance(parts, list):
            txt = flatten_content_text(entry.get("content") or entry.get("text")).strip()
            if txt:
                if role == "user":
                    turn_index += 1
                btype = "system" if role == "system" else ("assistant" if role == "assistant" else "user")
                blocks.append(build_block(role=role, block_type=btype, content=txt, turn_index=turn_index))
                if role == "assistant":
                    blocks[-1].starts_assistant_message = True
            return turn_index

        dict_parts = [p for p in parts if isinstance(p, dict)]
        has_pure_fn_resp = bool(dict_parts) and all("functionResponse" in p for p in dict_parts)
        if role == "user" and not has_pure_fn_resp:
            turn_index += 1

        ts = entry.get("timestamp")
        for part in parts:
            if not isinstance(part, dict):
                continue
            thought_sig = part.get("thoughtSignature") or part.get("thought_signature")

            if part.get("thought") is True:
                thought_text = str(part.get("text") or "").strip()
                if thought_text or (isinstance(thought_sig, str) and thought_sig):
                    meta: dict[str, Any] = {"_raw_payload_for_tokens": part}
                    if isinstance(thought_sig, str) and thought_sig:
                        meta["thoughtSignature"] = thought_sig
                    blocks.append(
                        build_block(
                            role="assistant",
                            block_type="thinking",
                            content=thought_text or "[thought]",
                            turn_index=turn_index,
                            timestamp=ts,
                            metadata=meta,
                        )
                    )
            elif "text" in part and isinstance(part["text"], str) and part["text"].strip():
                btype = "system" if role == "system" else ("assistant" if role == "assistant" else "user")
                meta = {}
                if isinstance(thought_sig, str) and thought_sig:
                    meta["thoughtSignature"] = thought_sig
                blocks.append(
                    build_block(
                        role=role,
                        block_type=btype,
                        content=part["text"].strip(),
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                    )
                )
            elif isinstance(part.get("functionCall"), dict):
                fc = part["functionCall"]
                tname = str(fc.get("name") or "unknown_tool")
                call_seq[0] += 1
                cid = str(fc.get("id") or f"gem_call_{call_seq[0]:03d}")
                pending_ids_by_name.setdefault(tname, []).append(cid)
                args = parse_json_args(fc.get("args"))
                intent, target, args_key = classify_tool_call(tname, args)
                rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                meta = {"tool_input": args}
                if isinstance(thought_sig, str) and thought_sig:
                    meta["thoughtSignature"] = thought_sig
                blocks.append(
                    build_block(
                        role="assistant",
                        block_type="tool_call",
                        content=rendered,
                        turn_index=turn_index,
                        tool_name=tname,
                        tool_call_id=cid,
                        tool_target=target,
                        tool_args_key=args_key,
                        tool_intent=intent,
                        timestamp=ts,
                        metadata=meta,
                    )
                )
            elif isinstance(part.get("functionResponse"), dict):
                fr = part["functionResponse"]
                tname = str(fr.get("name") or "unknown_tool")
                cid = str(fr.get("id") or "")
                if cid:
                    # Pop matched explicit ID from pending queue so later orphan responses never steal it
                    queue = pending_ids_by_name.get(tname)
                    if queue and cid in queue:
                        queue.remove(cid)
                    else:
                        for other_q in pending_ids_by_name.values():
                            if cid in other_q:
                                other_q.remove(cid)
                                break
                elif pending_ids_by_name.get(tname):
                    cid = pending_ids_by_name[tname].pop(0)
                resp_obj = fr.get("response")
                body = flatten_content_text(resp_obj).strip()
                explicit_err = isinstance(resp_obj, dict) and (bool(resp_obj.get("error")) or resp_obj.get("is_error") is True)
                blocks.append(
                    build_block(
                        role="tool",
                        block_type="tool_result",
                        content=body,
                        turn_index=turn_index,
                        tool_name=tname,
                        tool_call_id=cid or None,
                        is_error=detect_error_signal(body, explicit_flag=True if explicit_err else None),
                        timestamp=ts,
                    )
                )
            elif "inlineData" in part or "fileData" in part:
                blocks.append(
                    build_block(
                        role=role,
                        block_type="user" if role == "user" else "assistant",
                        content="[inline media attachment]",
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata={"_raw_payload_for_tokens": part, "has_image": True},
                    )
                )

        if role == "assistant" and len(blocks) > start:
            blocks[start].starts_assistant_message = True
        return turn_index

    def _consume_candidates(
        self,
        candidates: Any,
        turn_index: int,
        call_seq: list[int],
        pending_ids: dict[str, list[str]],
        blocks: list[ContextBlock],
    ) -> int:
        if not isinstance(candidates, list):
            return turn_index
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content")
            if isinstance(content, dict):
                turn_index = self._consume_content_entry(
                    content,
                    turn_index,
                    call_seq,
                    pending_ids,
                    blocks,
                    default_role="model",
                )
        return turn_index

    @staticmethod
    def _ingest_tools(tools: Any, telemetry: dict[str, Any], *, model_name: Optional[str] = None) -> None:
        if not isinstance(tools, list) or not tools:
            return
        count = 0
        for t in tools:
            if isinstance(t, dict) and isinstance(t.get("functionDeclarations"), list):
                count += len(t["functionDeclarations"])
            else:
                count += 1
        if count > 0:
            tok = estimate_tokens(tools, model=model_name)
            telemetry["embedded_tool_schema_tokens"] = telemetry.get("embedded_tool_schema_tokens", 0) + tok
            telemetry["embedded_tool_count"] = telemetry.get("embedded_tool_count", 0) + count

    def parse(
        self,
        data: Any,
        lines: list[dict[str, Any]],
        source_path: str = "<memory>",
        model_override: Optional[str] = None,
    ) -> ParsedTrace:
        blocks: list[ContextBlock] = []
        telemetry: dict[str, Any] = {}
        session_id = Path(source_path).stem if source_path != "<memory>" else "gemini_session"
        detected_model = "gemini-2.5-pro"
        turn_index = 0
        call_seq = [0]
        pending_ids: dict[str, list[str]] = {}

        def _ingest_sys_instruction(sys_obj: Any) -> None:
            if not sys_obj:
                return
            if isinstance(sys_obj, dict) and isinstance(sys_obj.get("parts"), list):
                txt = "\n".join(str(p.get("text", "")).strip() for p in sys_obj["parts"] if isinstance(p, dict) and p.get("text"))
            else:
                txt = flatten_content_text(sys_obj).strip()
            if txt:
                blocks.append(build_block(role="system", block_type="system", content=txt, turn_index=0))

        if isinstance(data, dict):
            if data.get("model") or data.get("modelVersion"):
                detected_model = str(data.get("model") or data.get("modelVersion"))
            if data.get("session_id"):
                session_id = str(data["session_id"])
            self._ingest_tools(data.get("tools"), telemetry, model_name=model_override or detected_model)
            _ingest_sys_instruction(data.get("systemInstruction") or data.get("system_instruction"))
            for item in data.get("contents") or []:
                if isinstance(item, dict):
                    turn_index = self._consume_content_entry(item, turn_index, call_seq, pending_ids, blocks)
            turn_index = self._consume_candidates(data.get("candidates"), turn_index, call_seq, pending_ids, blocks)
            self._ingest_usage(
                data.get("usageMetadata"),
                telemetry,
                turn_index=turn_index,
                timestamp=data.get("timestamp"),
            )
        else:
            for rec in lines:
                if not isinstance(rec, dict):
                    continue
                if rec.get("model") or rec.get("modelVersion"):
                    detected_model = str(rec.get("model") or rec.get("modelVersion"))
                if rec.get("session_id"):
                    session_id = str(rec["session_id"])
                self._ingest_tools(rec.get("tools"), telemetry, model_name=model_override or detected_model)
                if rec.get("systemInstruction") or rec.get("system_instruction"):
                    _ingest_sys_instruction(rec.get("systemInstruction") or rec.get("system_instruction"))
                if isinstance(rec.get("contents"), list):
                    for item in rec["contents"]:
                        if isinstance(item, dict):
                            turn_index = self._consume_content_entry(item, turn_index, call_seq, pending_ids, blocks)
                elif isinstance(rec.get("parts"), list):
                    turn_index = self._consume_content_entry(rec, turn_index, call_seq, pending_ids, blocks)
                if isinstance(rec.get("candidates"), list):
                    turn_index = self._consume_candidates(rec.get("candidates"), turn_index, call_seq, pending_ids, blocks)
                self._ingest_usage(
                    rec.get("usageMetadata"),
                    telemetry,
                    turn_index=turn_index,
                    timestamp=rec.get("timestamp"),
                )

        model_name = model_override or detected_model
        return ParsedTrace(
            session_id=session_id,
            source_format=self.format_name,
            model_name=model_name,
            blocks=finalize_blocks(blocks, model_name=model_name),
            telemetry=telemetry,
        )
