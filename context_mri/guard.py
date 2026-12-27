"""Drop-in Production Runtime SDK Middleware (`ContextGuard 4.0`) for OpenAI, Responses, Anthropic & Gemini Agents.

Automatically intercepts outgoing message histories pre-flight in-memory (zero JSON round-trip),
coerces Pydantic SDK objects cleanly, repairs dangling `tool_call`s, evaluates KV Prompt Cache
break-even economics, avoids `CACHE_TRAP` regressions via automatic `cache_safe` fallback without
mutating NO_OP requests, and preserves multimodal / developer / thinking / invariant payloads.
"""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal, Optional, Union

from pydantic import BaseModel, Field

from .adapters.base import (
    classify_tool_call,
    detect_error_signal,
    extract_constraints,
    flatten_content_text,
    parse_json_args,
)
from .analyzer import analyze_blocks
from .models import ContextBlock
from .redactor import redact_messages, redact_value
from .replay import (
    verify_anthropic_protocol,
    verify_responses_protocol,
    verify_tool_pairing,
)
from .surgeon import (
    ALL_SURGERY_ACTIONS,
    apply_surgery,
    blocks_to_anthropic_payload,
    blocks_to_gemini_payload,
    blocks_to_responses_payload,
)
from .tokenizer import estimate_tokens

GuardPolicyLiteral = Literal["auto", "standard", "cache_safe", "repair_only"]
DecisionKindLiteral = Literal[
    "PASS_THROUGH",
    "DANGLING_REPAIR_ONLY",
    "CACHE_SAFE_ANCHOR",
    "FULL_SURGERY",
    "EMERGENCY_PRUNE",
]

_MAX_HISTORY = 1000
_MAX_BLOCK_CACHE = 8192
_MAX_TOOL_CACHE = 4096
_BLOCK_FIELDS = frozenset(ContextBlock.model_fields.keys())
_BLOCK_NEW = ContextBlock.__new__
_OBJ_SETATTR = object.__setattr__


class GuardDecision(BaseModel):
    """Audit record emitted for every pre-flight ContextGuard invocation."""

    decision: DecisionKindLiteral
    reason: str
    model: str
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    health_before: int
    health_after: int
    dangling_calls_repaired: int = 0
    cache_verdict: str = "NO_OP"
    prefix_preserved_pct: float = 100.0
    break_even_turns: Optional[int] = 0
    projected_net_cached_savings_usd: float = 0.0
    applied_actions: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


def _is_plain_json(obj: Any) -> bool:
    """Zero-allocation check: return True if obj contains only plain dict/list/str/int/float/bool/None."""
    t = type(obj)
    if t is str or obj is None or t is int or t is float or t is bool:
        return True
    if t is dict:
        for v in obj.values():
            vt = type(v)
            if vt is str or v is None or vt is int or vt is float or vt is bool:
                continue
            if not _is_plain_json(v):
                return False
        return True
    if t is list:
        for item in obj:
            it = type(item)
            if it is str or item is None or it is int or it is float or it is bool:
                continue
            if not _is_plain_json(item):
                return False
        return True
    return False


def _coerce_sdk_obj(obj: Any) -> Any:
    """Recursively coerce Pydantic v2/v1, OpenAI/Anthropic/Gemini SDK objects into plain Python types.

    Zero-copy fast path when the payload is already composed of plain JSON dicts/lists/primitives.
    """
    t = type(obj)
    if t is str or obj is None or t is int or t is float or t is bool:
        return obj
    if t is dict:
        if _is_plain_json(obj):
            return obj
        return {k: _coerce_sdk_obj(v) for k, v in obj.items()}
    if t is list:
        if _is_plain_json(obj):
            return obj
        return [_coerce_sdk_obj(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _coerce_sdk_obj(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_coerce_sdk_obj(item) for item in obj]
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            return _coerce_sdk_obj(model_dump(exclude_none=True))
        except TypeError:
            return _coerce_sdk_obj(model_dump())
    legacy_dict = getattr(obj, "dict", None)
    if callable(legacy_dict):
        try:
            return _coerce_sdk_obj(legacy_dict(exclude_none=True))
        except TypeError:
            return _coerce_sdk_obj(legacy_dict())
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return _coerce_sdk_obj(to_dict())
    # Duck-typed SimpleNamespace / SDK message objects
    if hasattr(obj, "role") or hasattr(obj, "type") or hasattr(obj, "parts"):
        out: dict[str, Any] = {}
        for attr in (
            "role",
            "type",
            "content",
            "parts",
            "tool_calls",
            "tool_call_id",
            "call_id",
            "name",
            "arguments",
            "output",
            "id",
            "function",
            "reasoning_content",
            "reasoning",
            "summary",
            "encrypted_content",
            "signature",
            "thinking",
            "data",
            "text",
            "input",
            "tool_use_id",
            "is_error",
            "cache_control",
            "function_call",
            "functionCall",
            "function_response",
            "functionResponse",
            "thought",
            "thought_signature",
            "thoughtSignature",
            "inline_data",
            "inlineData",
        ):
            val = getattr(obj, attr, None)
            if val is not None:
                out[attr] = _coerce_sdk_obj(val)
        if out:
            return out
    return str(obj)


def _openai_msg_fingerprint(msg: Any) -> Optional[tuple[Any, ...]]:
    """Fast O(1)-amortized hashable fingerprint for one OpenAI chat message dict."""
    if type(msg) is not dict:
        return None
    content = msg.get("content")
    if content is None:
        c_fp: Any = None
    elif type(content) is str:
        c_fp = (len(content), hash(content))
    else:
        return None
    tcs = msg.get("tool_calls")
    if tcs is None:
        tc_fp: Any = None
    elif type(tcs) is list:
        parts: list[tuple[Any, ...]] = []
        for tc in tcs:
            if type(tc) is not dict:
                return None
            fn = tc.get("function")
            if type(fn) is dict:
                a = fn.get("arguments")
                a_fp = (len(a), hash(a)) if type(a) is str else None
                if a is not None and a_fp is None:
                    return None
                parts.append((tc.get("id"), fn.get("name"), a_fp))
            else:
                return None
        tc_fp = tuple(parts)
    else:
        return None
    reas = msg.get("reasoning_content") or msg.get("reasoning")
    r_fp = (len(reas), hash(reas)) if type(reas) is str else (None if reas is None else False)
    if r_fp is False:
        return None
    return (
        msg.get("role"),
        c_fp,
        tc_fp,
        r_fp,
        msg.get("tool_call_id") or msg.get("call_id"),
        msg.get("name") or msg.get("tool_name"),
        msg.get("is_error"),
        msg.get("status"),
        msg.get("timestamp"),
    )


def _content_digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8", errors="surrogatepass"), digest_size=12).digest()


def _verify_gemini_protocol(payload: dict[str, Any]) -> bool:
    """Verify every Gemini `functionCall` has a matching `functionResponse` in the next `user` turn."""
    contents = payload.get("contents")
    if not isinstance(contents, list):
        return True
    pending_names: list[str] = []
    pending_ids: set[str] = set()
    for turn in contents:
        if isinstance(turn, str):
            if pending_names or pending_ids:
                return False
            continue
        if not isinstance(turn, dict):
            return False
        role = str(turn.get("role") or "user").lower()
        parts = turn.get("parts") or []
        if not isinstance(parts, list):
            parts = [parts]
        if role == "model":
            if pending_names or pending_ids:
                return False
            for part in parts:
                if not isinstance(part, dict):
                    continue
                fc = part.get("functionCall") or part.get("function_call")
                if isinstance(fc, dict):
                    fc_id = fc.get("id")
                    if isinstance(fc_id, str) and fc_id.strip():
                        if fc_id in pending_ids:
                            return False
                        pending_ids.add(fc_id)
                    else:
                        pending_names.append(str(fc.get("name") or "tool"))
        else:
            for part in parts:
                if not isinstance(part, dict):
                    continue
                fr = part.get("functionResponse") or part.get("function_response")
                if isinstance(fr, dict):
                    fr_id = fr.get("id")
                    if isinstance(fr_id, str) and fr_id.strip():
                        if fr_id not in pending_ids:
                            return False
                        pending_ids.remove(fr_id)
                    else:
                        fr_name = str(fr.get("name") or "tool")
                        if fr_name in pending_names:
                            pending_names.remove(fr_name)
                        elif pending_ids:
                            pending_ids.pop()
                        else:
                            return False
            if pending_names or pending_ids:
                return False
    return not pending_names and not pending_ids


def _is_pure_anthropic_tool_result(content: Any) -> bool:
    if not isinstance(content, list) or not content:
        return False
    return all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)


class ContextGuard:
    """Fast, thread-safe pre-flight context optimizer & KV cache protector for production agents."""

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-4-5",
        policy: GuardPolicyLiteral = "auto",
        min_health_trigger: int = 75,
        emergency_utilization_pct: float = 70.0,
        projected_turns: int = 10,
        assumed_cache_hit_rate: Optional[float] = None,
        redact_pii: bool = False,
        invariants_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.model = model
        self.policy = policy
        self.min_health_trigger = min_health_trigger
        self.emergency_utilization_pct = emergency_utilization_pct
        self.projected_turns = projected_turns
        self.assumed_cache_hit_rate = assumed_cache_hit_rate
        self.redact_pii = redact_pii
        self.invariants_path = Path(invariants_path) if invariants_path is not None else None
        self._history_lock = threading.Lock()
        self._history: deque[GuardDecision] = deque(maxlen=_MAX_HISTORY)
        self._cache_lock = threading.Lock()
        self._block_cache: dict[tuple[Any, ...], tuple[int, tuple[str, ...], bool]] = {}
        self._tool_cache: dict[tuple[str, str], tuple[dict[str, Any], str, Optional[str], str, str]] = {}
        # Incremental prefix snapshot for OpenAI steady-state agent loops (turns t -> t+1)
        self._prefix_lock = threading.Lock()
        self._openai_prefix: Optional[
            tuple[
                str,
                list[Optional[tuple[Any, ...]]],
                list[int],  # cumulative block count after each message
                list[int],  # turn_index after each message
                list[ContextBlock],
                dict[str, tuple[Optional[str], Optional[str], Optional[str], Optional[str]]],
            ]
        ] = None

    @property
    def history(self) -> list[GuardDecision]:
        """Thread-safe snapshot of recent GuardDecision audit records (bounded to last 1,000)."""
        with self._history_lock:
            return list(self._history)

    def _record_decision(self, dec: GuardDecision) -> None:
        with self._history_lock:
            self._history.append(dec)

    def _cached_tool_parse(
        self,
        tname: str,
        raw_args: Any,
    ) -> tuple[dict[str, Any], str, Optional[str], str, str]:
        if type(raw_args) is str:
            tkey = (tname, raw_args)
            with self._cache_lock:
                hit = self._tool_cache.get(tkey)
            if hit is not None:
                return hit
            args = parse_json_args(raw_args)
            intent, target, args_key = classify_tool_call(tname, args)
            rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
            val = (args, intent, target, args_key, rendered)
            with self._cache_lock:
                if len(self._tool_cache) >= _MAX_TOOL_CACHE:
                    for k in list(self._tool_cache.keys())[: _MAX_TOOL_CACHE // 4]:
                        self._tool_cache.pop(k, None)
                self._tool_cache[tkey] = val
            return val
        args = parse_json_args(raw_args)
        intent, target, args_key = classify_tool_call(tname, args)
        rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
        return args, intent, target, args_key, rendered

    def _cached_block_analysis(
        self,
        *,
        model: str,
        role: str,
        block_type: str,
        content: str,
        tool_name: Optional[str] = None,
        tool_target: Optional[str] = None,
        tool_intent: Optional[str] = None,
        is_error: bool = False,
        explicit_is_error: Optional[bool] = None,
        raw_payload_for_tokens: Any = None,
    ) -> tuple[int, list[str], bool]:
        if raw_payload_for_tokens is not None:
            tok = estimate_tokens(raw_payload_for_tokens, model=model)
            if tok == 0 and content.strip():
                tok = 1
            cons = extract_constraints(content, role, block_type, tool_target=tool_target)
            eff_err = is_error
            if block_type == "tool_result":
                eff_err = detect_error_signal(
                    content,
                    explicit_flag=explicit_is_error if isinstance(explicit_is_error, bool) else (True if is_error else None),
                    tool_name=tool_name,
                    tool_intent=tool_intent,
                )
            return tok, cons, eff_err

        key = (
            model,
            role,
            block_type,
            len(content),
            _content_digest(content),
            tool_name or "",
            tool_target or "",
            tool_intent or "",
            explicit_is_error,
            is_error,
        )
        with self._cache_lock:
            hit = self._block_cache.get(key)
        if hit is not None:
            return hit[0], list(hit[1]), hit[2]

        tok = estimate_tokens(content, model=model)
        if tok == 0 and content.strip():
            tok = 1
        cons = extract_constraints(content, role, block_type, tool_target=tool_target)
        eff_err = is_error
        if block_type == "tool_result":
            eff_err = detect_error_signal(
                content,
                explicit_flag=explicit_is_error if isinstance(explicit_is_error, bool) else (True if is_error else None),
                tool_name=tool_name,
                tool_intent=tool_intent,
            )

        with self._cache_lock:
            if len(self._block_cache) >= _MAX_BLOCK_CACHE:
                evict_n = _MAX_BLOCK_CACHE // 4
                for k in list(self._block_cache.keys())[:evict_n]:
                    self._block_cache.pop(k, None)
            self._block_cache[key] = (tok, tuple(cons), eff_err)
        return tok, cons, eff_err

    def _make_fast_block(
        self,
        *,
        index: int,
        turn_index: int,
        role: str,
        block_type: str,
        content: str,
        model: str,
        tool_name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
        tool_target: Optional[str] = None,
        tool_args_key: Optional[str] = None,
        tool_intent: Optional[str] = None,
        is_error: bool = False,
        explicit_is_error: Optional[bool] = None,
        timestamp: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        starts_assistant_message: bool = False,
        raw_payload_for_tokens: Any = None,
    ) -> ContextBlock:
        tok, cons, eff_error = self._cached_block_analysis(
            model=model,
            role=role,
            block_type=block_type,
            content=content,
            tool_name=tool_name,
            tool_target=tool_target,
            tool_intent=tool_intent,
            is_error=is_error,
            explicit_is_error=explicit_is_error,
            raw_payload_for_tokens=raw_payload_for_tokens,
        )
        blk = _BLOCK_NEW(ContextBlock)
        _OBJ_SETATTR(
            blk,
            "__dict__",
            {
                "block_id": f"blk_{index:03d}",
                "index": index,
                "turn_index": turn_index,
                "starts_assistant_message": starts_assistant_message,
                "role": role,
                "block_type": block_type,
                "content": content,
                "tokens": tok,
                "char_count": len(content),
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "tool_target": tool_target,
                "tool_args_key": tool_args_key,
                "tool_intent": tool_intent,
                "is_error": eff_error,
                "has_constraint": bool(cons),
                "constraint_snippets": cons,
                "signal_score": 1.0,
                "timestamp": timestamp,
                "metadata": metadata if metadata is not None else {},
            },
        )
        _OBJ_SETATTR(blk, "__pydantic_fields_set__", set(_BLOCK_FIELDS))
        _OBJ_SETATTR(blk, "__pydantic_extra__", None)
        _OBJ_SETATTR(blk, "__pydantic_private__", None)
        return blk

    def _messages_to_blocks_fast(
        self,
        payload: dict[str, Any],
        *,
        format_hint: str,
        model: str,
    ) -> list[ContextBlock]:
        """Direct in-memory normalization to ContextBlocks with zero JSON round-trip."""
        blocks: list[ContextBlock] = []
        call_meta: dict[str, tuple[Optional[str], Optional[str], Optional[str], Optional[str]]] = {}

        def _append(**kwargs: Any) -> ContextBlock:
            b = self._make_fast_block(index=len(blocks), model=model, **kwargs)
            blocks.append(b)
            if b.block_type == "tool_call" and b.tool_call_id:
                call_meta[b.tool_call_id] = (b.tool_name, b.tool_target, b.tool_args_key, b.tool_intent)
            return b

        turn_index = 0

        if format_hint == "anthropic":
            sys_val = payload.get("system")
            if isinstance(sys_val, str) and sys_val.strip():
                _append(role="system", block_type="system", content=sys_val.strip(), turn_index=0)
            elif isinstance(sys_val, list):
                for part in sys_val:
                    if isinstance(part, str) and part.strip():
                        _append(role="system", block_type="system", content=part.strip(), turn_index=0)
                    elif isinstance(part, dict):
                        txt = str(part.get("text") or "").strip()
                        if txt:
                            meta: dict[str, Any] = {}
                            if isinstance(part.get("cache_control"), dict):
                                meta["cache_control"] = dict(part["cache_control"])
                            _append(role="system", block_type="system", content=txt, turn_index=0, metadata=meta)

            for msg in payload.get("messages") or []:
                if not isinstance(msg, dict):
                    continue
                role_raw = str(msg.get("role") or "user").lower()
                role = role_raw if role_raw in {"system", "developer", "user", "assistant", "tool"} else "user"
                content = msg.get("content")
                if role == "user" and not _is_pure_anthropic_tool_result(content):
                    turn_index += 1
                start_len = len(blocks)

                if isinstance(content, str):
                    txt = content.strip()
                    if txt:
                        btype = "system" if role in {"system", "developer"} else ("assistant" if role == "assistant" else "user")
                        _append(role=role, block_type=btype, content=txt, turn_index=turn_index, timestamp=msg.get("timestamp"))
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, str):
                            if item.strip():
                                btype = "assistant" if role == "assistant" else "user"
                                _append(role=role, block_type=btype, content=item.strip(), turn_index=turn_index)
                            continue
                        if not isinstance(item, dict):
                            continue
                        itype = item.get("type")
                        item_meta: dict[str, Any] = {}
                        if isinstance(item.get("cache_control"), dict):
                            item_meta["cache_control"] = dict(item["cache_control"])
                        if itype == "thinking":
                            thought = str(item.get("thinking") or item.get("text") or "").strip()
                            if thought:
                                item_meta["raw_type"] = "thinking"
                                if item.get("signature"):
                                    item_meta["signature"] = str(item["signature"])
                                _append(
                                    role="assistant",
                                    block_type="thinking",
                                    content=thought,
                                    turn_index=turn_index,
                                    metadata=item_meta,
                                    raw_payload_for_tokens=item,
                                )
                        elif itype == "redacted_thinking":
                            data = str(item.get("data") or "")
                            item_meta["thinking_type"] = "redacted_thinking"
                            item_meta["raw_type"] = "redacted_thinking"
                            item_meta["data"] = data
                            _append(
                                role="assistant",
                                block_type="thinking",
                                content="[redacted_thinking]",
                                turn_index=turn_index,
                                metadata=item_meta,
                                raw_payload_for_tokens=item,
                            )
                        elif itype == "tool_use":
                            tname = str(item.get("name") or "unknown_tool")
                            tid = str(item.get("id") or "")
                            args = parse_json_args(item.get("input"))
                            intent, target, args_key = classify_tool_call(tname, args)
                            rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                            item_meta["tool_input"] = args
                            _append(
                                role="assistant",
                                block_type="tool_call",
                                content=rendered,
                                turn_index=turn_index,
                                tool_name=tname,
                                tool_call_id=tid or None,
                                tool_target=target,
                                tool_args_key=args_key,
                                tool_intent=intent,
                                metadata=item_meta,
                            )
                        elif itype == "tool_result":
                            tid = str(item.get("tool_use_id") or "")
                            body_text = flatten_content_text(item.get("content")).strip()
                            explicit_err: Optional[bool] = bool(item["is_error"]) if "is_error" in item else None
                            item_meta["explicit_is_error"] = explicit_err
                            c_name, c_target, c_key, c_intent = call_meta.get(tid, (None, None, None, None))
                            _append(
                                role="tool",
                                block_type="tool_result",
                                content=body_text,
                                turn_index=turn_index,
                                tool_name=c_name,
                                tool_call_id=tid or None,
                                tool_target=c_target,
                                tool_args_key=c_key,
                                tool_intent=c_intent,
                                explicit_is_error=explicit_err,
                                metadata=item_meta,
                            )
                        elif itype == "text":
                            txt = str(item.get("text") or "").strip()
                            if txt:
                                btype = "system" if role in {"system", "developer"} else ("assistant" if role == "assistant" else "user")
                                _append(role=role, block_type=btype, content=txt, turn_index=turn_index, metadata=item_meta)
                        elif itype in {"image", "image_url", "input_image"}:
                            item_meta["has_image"] = True
                            item_meta["raw_content"] = [item]
                            _append(
                                role=role,
                                block_type="user" if role == "user" else "assistant",
                                content="[inline image attachment]",
                                turn_index=turn_index,
                                metadata=item_meta,
                                raw_payload_for_tokens=item,
                            )
                else:
                    rendered = flatten_content_text(content).strip()
                    if rendered:
                        btype = "assistant" if role == "assistant" else "user"
                        _append(role=role, block_type=btype, content=rendered, turn_index=turn_index)

                if role == "assistant" and len(blocks) > start_len:
                    blocks[start_len].starts_assistant_message = True
            return blocks

        if format_hint == "responses":
            instr = payload.get("instructions")
            if instr:
                instr_text = flatten_content_text(instr).strip()
                if instr_text:
                    _append(role="system", block_type="system", content=instr_text, turn_index=0)
            inp = payload.get("input")
            items = [{"role": "user", "content": inp}] if isinstance(inp, str) else (inp if isinstance(inp, list) else [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                itype = str(item.get("type") or "")
                if itype == "function_call":
                    tname = str(item.get("name") or "unknown_tool")
                    tid = str(item.get("call_id") or item.get("id") or "")
                    args = parse_json_args(item.get("arguments") if "arguments" in item else item.get("input"))
                    intent, target, args_key = classify_tool_call(tname, args)
                    rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                    _append(
                        role="assistant",
                        block_type="tool_call",
                        content=rendered,
                        turn_index=turn_index,
                        tool_name=tname,
                        tool_call_id=tid or None,
                        tool_target=target,
                        tool_args_key=args_key,
                        tool_intent=intent,
                        metadata={"tool_input": args},
                    )
                elif itype == "function_call_output":
                    tid = str(item.get("call_id") or item.get("tool_call_id") or "")
                    out_text = flatten_content_text(item.get("output")).strip()
                    explicit_err = True if item.get("is_error") is True else (False if item.get("is_error") is False else None)
                    c_name, c_target, c_key, c_intent = call_meta.get(tid, (None, None, None, None))
                    _append(
                        role="tool",
                        block_type="tool_result",
                        content=out_text,
                        turn_index=turn_index,
                        tool_name=c_name,
                        tool_call_id=tid or None,
                        tool_target=c_target,
                        tool_args_key=c_key,
                        tool_intent=c_intent,
                        explicit_is_error=explicit_err,
                        metadata={"explicit_is_error": explicit_err},
                    )
                elif itype == "reasoning":
                    summary = flatten_content_text(item.get("summary") or item.get("text") or "").strip()
                    enc = item.get("encrypted_content")
                    if summary or enc:
                        meta = {"responses_reasoning": True, "reasoning_item": item}
                        if enc:
                            meta["encrypted_content"] = str(enc)
                        if item.get("id"):
                            meta["reasoning_id"] = str(item["id"])
                        _append(
                            role="assistant",
                            block_type="thinking",
                            content=summary or "[encrypted_reasoning]",
                            turn_index=turn_index,
                            metadata=meta,
                            raw_payload_for_tokens=item,
                        )
                elif "role" in item:
                    role_raw = str(item.get("role") or "user").lower()
                    role = role_raw if role_raw in {"system", "developer", "user", "assistant", "tool"} else "user"
                    if role == "user":
                        turn_index += 1
                    content = item.get("content")
                    text = flatten_content_text(content).strip()
                    if not text and not isinstance(content, list):
                        continue
                    btype = "system" if role in {"system", "developer"} else ("assistant" if role == "assistant" else "user")
                    meta = {"raw_content": content} if isinstance(content, list) else {}
                    b = _append(
                        role=role,
                        block_type=btype,
                        content=text or "[multimodal]",
                        turn_index=turn_index,
                        metadata=meta,
                        raw_payload_for_tokens=content if isinstance(content, list) else None,
                    )
                    if role == "assistant":
                        b.starts_assistant_message = True
            return blocks

        if format_hint == "gemini":
            sys_instr = payload.get("system_instruction") or payload.get("systemInstruction")
            if sys_instr:
                sys_txt = flatten_content_text(sys_instr.get("parts") if isinstance(sys_instr, dict) else sys_instr).strip()
                if sys_txt:
                    _append(role="system", block_type="system", content=sys_txt, turn_index=0)
            pending_by_name: dict[str, deque[str]] = {}
            fc_seq = 0
            for item in payload.get("contents") or []:
                if isinstance(item, str):
                    if item.strip():
                        turn_index += 1
                        _append(role="user", block_type="user", content=item.strip(), turn_index=turn_index)
                    continue
                if not isinstance(item, dict):
                    continue
                role_raw = str(item.get("role") or "user").lower()
                parts = item.get("parts") or []
                if not isinstance(parts, list):
                    parts = [parts]
                has_only_fn_resp = bool(parts) and all(
                    isinstance(p, dict) and ("functionResponse" in p or "function_response" in p)
                    for p in parts
                )
                if role_raw != "model" and not has_only_fn_resp:
                    turn_index += 1
                start_len = len(blocks)

                for part in parts:
                    if isinstance(part, str):
                        if part.strip():
                            r = "assistant" if role_raw == "model" else "user"
                            _append(role=r, block_type=r, content=part.strip(), turn_index=turn_index)
                        continue
                    if not isinstance(part, dict):
                        continue
                    fc = part.get("functionCall") or part.get("function_call")
                    fr = part.get("functionResponse") or part.get("function_response")
                    if isinstance(fc, dict):
                        fc_seq += 1
                        tname = str(fc.get("name") or "unknown_tool")
                        explicit_id = fc.get("id")
                        cid = str(explicit_id) if explicit_id else f"fc_{fc_seq:03d}"
                        if not explicit_id:
                            pending_by_name.setdefault(tname, deque()).append(cid)
                        args = parse_json_args(fc.get("args"))
                        intent, target, args_key = classify_tool_call(tname, args)
                        rendered = f"{tname}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"
                        _append(
                            role="assistant",
                            block_type="tool_call",
                            content=rendered,
                            turn_index=turn_index,
                            tool_name=tname,
                            tool_call_id=cid,
                            tool_target=target,
                            tool_args_key=args_key,
                            tool_intent=intent,
                            metadata={"tool_input": args},
                        )
                    elif isinstance(fr, dict):
                        tname = str(fr.get("name") or "unknown_tool")
                        explicit_id = fr.get("id")
                        if explicit_id:
                            cid = str(explicit_id)
                        elif pending_by_name.get(tname):
                            cid = pending_by_name[tname].popleft()
                        else:
                            cid = ""
                        body = flatten_content_text(fr.get("response")).strip()
                        c_name, c_target, c_key, c_intent = call_meta.get(cid, (tname, None, None, None))
                        _append(
                            role="tool",
                            block_type="tool_result",
                            content=body,
                            turn_index=turn_index,
                            tool_name=c_name or tname,
                            tool_call_id=cid or None,
                            tool_target=c_target,
                            tool_args_key=c_key,
                            tool_intent=c_intent,
                        )
                    elif part.get("thought") is True:
                        txt = str(part.get("text") or "").strip()
                        if txt:
                            tmeta: dict[str, Any] = {}
                            sig = part.get("thoughtSignature") or part.get("thought_signature")
                            if sig:
                                tmeta["thoughtSignature"] = str(sig)
                            _append(role="assistant", block_type="thinking", content=txt, turn_index=turn_index, metadata=tmeta)
                    elif isinstance(part.get("text"), str) and part["text"].strip():
                        r = "assistant" if role_raw == "model" else "user"
                        _append(role=r, block_type=r, content=part["text"].strip(), turn_index=turn_index)
                    elif "inlineData" in part or "inline_data" in part or "fileData" in part or "file_data" in part:
                        r = "assistant" if role_raw == "model" else "user"
                        _append(
                            role=r,
                            block_type=r,
                            content="[inline media attachment]",
                            turn_index=turn_index,
                            metadata={"has_image": True, "raw_parts": [part]},
                            raw_payload_for_tokens=part,
                        )
                if role_raw == "model" and len(blocks) > start_len:
                    blocks[start_len].starts_assistant_message = True
            return blocks

        # Default: OpenAI Chat Completions `messages` (with incremental prefix reuse!)
        raw_msgs = payload.get("messages") or []
        msg_fps = [_openai_msg_fingerprint(m) for m in raw_msgs]
        start_msg_idx = 0
        cum_blocks: list[int] = []
        cum_turns: list[int] = []

        with self._prefix_lock:
            snap = self._openai_prefix
        if snap is not None and snap[0] == model:
            _s_model, prev_fps, prev_cum_b, prev_cum_t, prev_blocks, _prev_cm = snap
            limit = min(len(msg_fps), len(prev_fps))
            match_k = 0
            while match_k < limit and msg_fps[match_k] is not None and msg_fps[match_k] == prev_fps[match_k]:
                match_k += 1
            if match_k > 0:
                reused_blk_cnt = prev_cum_b[match_k - 1]
                blocks = list(prev_blocks[:reused_blk_cnt])
                cum_blocks = list(prev_cum_b[:match_k])
                cum_turns = list(prev_cum_t[:match_k])
                turn_index = prev_cum_t[match_k - 1]
                for rb in blocks:
                    if rb.block_type == "tool_call" and rb.tool_call_id:
                        call_meta[rb.tool_call_id] = (rb.tool_name, rb.tool_target, rb.tool_args_key, rb.tool_intent)
                start_msg_idx = match_k

        for msg in raw_msgs[start_msg_idx:]:
            if not isinstance(msg, dict):
                cum_blocks.append(len(blocks))
                cum_turns.append(turn_index)
                continue
            role_raw = str(msg.get("role") or "user").lower()
            role = role_raw if role_raw in {"system", "developer", "user", "assistant", "tool"} else "user"
            ts = msg.get("timestamp")
            if role == "user":
                turn_index += 1

            content = msg.get("content")
            is_multimodal = isinstance(content, list)
            text = content.strip() if type(content) is str else flatten_content_text(content).strip()

            if role in {"system", "developer"}:
                if text or is_multimodal:
                    meta = {"raw_content": content} if is_multimodal else {}
                    _append(
                        role=role,
                        block_type="system",
                        content=text or "[multimodal]",
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                        raw_payload_for_tokens=content if is_multimodal else None,
                    )
                cum_blocks.append(len(blocks))
                cum_turns.append(turn_index)
                continue

            if role == "tool":
                tid = str(msg.get("tool_call_id") or msg.get("call_id") or "")
                tname = msg.get("name") or msg.get("tool_name")
                explicit_err: Optional[bool] = None
                if "is_error" in msg:
                    explicit_err = bool(msg.get("is_error"))
                elif str(msg.get("status", "")).lower() == "error":
                    explicit_err = True
                c_name, c_target, c_key, c_intent = call_meta.get(tid, (None, None, None, None))
                meta = {"explicit_is_error": explicit_err}
                if is_multimodal:
                    meta["raw_content"] = content
                _append(
                    role="tool",
                    block_type="tool_result",
                    content=text,
                    turn_index=turn_index,
                    tool_name=str(tname) if tname else c_name,
                    tool_call_id=tid or None,
                    tool_target=c_target,
                    tool_args_key=c_key,
                    tool_intent=c_intent,
                    explicit_is_error=explicit_err,
                    timestamp=ts,
                    metadata=meta,
                    raw_payload_for_tokens=content if is_multimodal else None,
                )
                cum_blocks.append(len(blocks))
                cum_turns.append(turn_index)
                continue

            if role == "assistant":
                start_len = len(blocks)
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                if isinstance(reasoning, str) and reasoning.strip():
                    _append(role="assistant", block_type="thinking", content=reasoning.strip(), turn_index=turn_index, timestamp=ts)
                if text or is_multimodal:
                    meta = {"raw_content": content} if is_multimodal else {}
                    _append(
                        role="assistant",
                        block_type="assistant",
                        content=text or "[multimodal]",
                        turn_index=turn_index,
                        timestamp=ts,
                        metadata=meta,
                        raw_payload_for_tokens=content if is_multimodal else None,
                    )
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        tname = str(fn.get("name") or "unknown_tool")
                        tid = str(tc.get("id") or tc.get("call_id") or "")
                        raw_a = fn.get("arguments") if "arguments" in fn else fn.get("input")
                        args, intent, target, args_key, rendered = self._cached_tool_parse(tname, raw_a)
                        _append(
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
                if len(blocks) > start_len:
                    blocks[start_len].starts_assistant_message = True
                cum_blocks.append(len(blocks))
                cum_turns.append(turn_index)
                continue

            # user
            if text or is_multimodal:
                meta = {"raw_content": content} if is_multimodal else {}
                _append(
                    role="user",
                    block_type="user",
                    content=text or "[multimodal]",
                    turn_index=turn_index,
                    timestamp=ts,
                    metadata=meta,
                    raw_payload_for_tokens=content if is_multimodal else None,
                )
            cum_blocks.append(len(blocks))
            cum_turns.append(turn_index)

        with self._prefix_lock:
            self._openai_prefix = (model, msg_fps, cum_blocks, cum_turns, list(blocks), {})
        return blocks

    @staticmethod
    def _validate_protocol(coerced_payload: dict[str, Any], format_hint: str) -> bool:
        if format_hint == "anthropic":
            return verify_anthropic_protocol(coerced_payload)
        if format_hint == "responses":
            return verify_responses_protocol(coerced_payload)
        if format_hint == "gemini":
            return _verify_gemini_protocol(coerced_payload)
        return verify_tool_pairing(coerced_payload.get("messages") or [])

    def _decide_and_operate(
        self,
        raw_payload: dict[str, Any],
        *,
        format_hint: str,
        model_override: Optional[str] = None,
    ) -> tuple[Any, GuardDecision]:
        t0 = time.perf_counter()
        active_model = model_override or self.model
        coerced_payload = _coerce_sdk_obj(raw_payload)
        blocks = self._messages_to_blocks_fast(coerced_payload, format_hint=format_hint, model=active_model)
        report = analyze_blocks(
            blocks,
            session_id="runtime",
            source_path="<runtime>",
            source_format=format_hint,
            model_name=active_model,
        )

        is_emergency = report.utilization_pct >= self.emergency_utilization_pct
        needs_intervention = is_emergency or report.health_score < self.min_health_trigger
        protocol_valid = self._validate_protocol(coerced_payload, format_hint)
        skip_oai_msgs = format_hint != "openai"

        if self.policy == "repair_only" or not needs_intervention:
            if protocol_valid:
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                dec = GuardDecision(
                    decision="PASS_THROUGH",
                    reason="Protocol checks passed. No context surgery requested.",
                    model=active_model,
                    tokens_before=report.total_tokens,
                    tokens_after=report.total_tokens,
                    tokens_saved=0,
                    health_before=report.health_score,
                    health_after=report.health_score,
                    cache_verdict="NO_OP",
                    prefix_preserved_pct=100.0,
                    break_even_turns=0,
                    latency_ms=dt,
                )
                self._record_decision(dec)
                return None, dec

            repair_res = apply_surgery(
                report,
                [],
                projected_turns=self.projected_turns,
                cache_mode="standard",
                assumed_cache_hit_rate=self.assumed_cache_hit_rate,
                invariants_path=self.invariants_path,
                skip_messages=skip_oai_msgs,
            )
            rce = repair_res.cache_economics
            rep_cnt = repair_res.dangling_calls_repaired
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            dec = GuardDecision(
                decision="DANGLING_REPAIR_ONLY",
                reason=f"Repaired message ordering and tool pairing without pruning. Added {rep_cnt} missing replies.",
                model=active_model,
                tokens_before=repair_res.original_tokens,
                tokens_after=repair_res.cleaned_tokens,
                tokens_saved=repair_res.tokens_saved,
                health_before=repair_res.health_score_before,
                health_after=repair_res.health_score_after,
                dangling_calls_repaired=rep_cnt,
                cache_verdict=rce.verdict if rce else "CACHE_SAFE_IMMEDIATE",
                prefix_preserved_pct=rce.prefix_preserved_pct if rce else 100.0,
                break_even_turns=rce.break_even_turns if rce else 0,
                projected_net_cached_savings_usd=rce.projected_net_cached_savings_usd if rce else 0.0,
                latency_ms=dt,
            )
            self._record_decision(dec)
            return ("repaired_only", repair_res.cleaned_blocks, repair_res.cleaned_messages), dec

        has_buried_constraints = any(f.pathology_type == "buried_constraint" for f in report.findings)

        # Fast-path explicit cache_safe policy: never waste CPU running full surgery first
        if self.policy == "cache_safe":
            if not has_buried_constraints and protocol_valid:
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                dec = GuardDecision(
                    decision="CACHE_SAFE_ANCHOR",
                    reason="Explicit cache_safe policy: 0 buried constraints and valid protocol; returned original messages untouched.",
                    model=active_model,
                    tokens_before=report.total_tokens,
                    tokens_after=report.total_tokens,
                    tokens_saved=0,
                    health_before=report.health_score,
                    health_after=report.health_score,
                    cache_verdict="NO_OP",
                    prefix_preserved_pct=100.0,
                    break_even_turns=0,
                    applied_actions=["pin_constraints_to_edges"],
                    latency_ms=dt,
                )
                self._record_decision(dec)
                return None, dec

            safe_res = apply_surgery(
                report,
                ["pin_constraints_to_edges"],
                projected_turns=self.projected_turns,
                cache_mode="cache_safe",
                assumed_cache_hit_rate=self.assumed_cache_hit_rate,
                invariants_path=self.invariants_path,
                skip_messages=skip_oai_msgs,
            )
            sce = safe_res.cache_economics
            is_noop = sce is not None and sce.verdict == "NO_OP" and safe_res.dangling_calls_repaired == 0 and protocol_valid
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            dec = GuardDecision(
                decision="CACHE_SAFE_ANCHOR",
                reason="Explicit cache_safe policy: appended recency constraint anchor with 100% prefix preservation.",
                model=active_model,
                tokens_before=safe_res.original_tokens,
                tokens_after=safe_res.cleaned_tokens,
                tokens_saved=safe_res.tokens_saved,
                health_before=safe_res.health_score_before,
                health_after=safe_res.health_score_after,
                dangling_calls_repaired=safe_res.dangling_calls_repaired,
                cache_verdict=sce.verdict if sce else "CACHE_SAFE_IMMEDIATE",
                prefix_preserved_pct=sce.prefix_preserved_pct if sce else 100.0,
                break_even_turns=sce.break_even_turns if sce else 0,
                projected_net_cached_savings_usd=sce.projected_net_cached_savings_usd if sce else 0.0,
                applied_actions=list(safe_res.applied_actions),
                latency_ms=dt,
            )
            self._record_decision(dec)
            return (None if is_noop else ("surgery", safe_res.cleaned_blocks, safe_res.cleaned_messages)), dec

        # Evaluate full surgery candidate
        full_res = apply_surgery(
            report,
            list(ALL_SURGERY_ACTIONS),
            projected_turns=self.projected_turns,
            cache_mode="standard",
            assumed_cache_hit_rate=self.assumed_cache_hit_rate,
            invariants_path=self.invariants_path,
            skip_messages=skip_oai_msgs,
        )
        ce = full_res.cache_economics

        if self.policy == "auto" and not is_emergency and ce is not None and ce.verdict == "CACHE_TRAP":
            if not has_buried_constraints and protocol_valid:
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                dec = GuardDecision(
                    decision="CACHE_SAFE_ANCHOR",
                    reason=(
                        "Full pruning detected as CACHE_TRAP under warm KV hit rate; 0 buried constraints "
                        "and valid protocol, returning original messages untouched with 100% prefix preservation."
                    ),
                    model=active_model,
                    tokens_before=report.total_tokens,
                    tokens_after=report.total_tokens,
                    tokens_saved=0,
                    health_before=report.health_score,
                    health_after=report.health_score,
                    cache_verdict="NO_OP",
                    prefix_preserved_pct=100.0,
                    break_even_turns=0,
                    applied_actions=["pin_constraints_to_edges"],
                    latency_ms=dt,
                )
                self._record_decision(dec)
                return None, dec

            safe_res = apply_surgery(
                report,
                ["pin_constraints_to_edges"],
                projected_turns=self.projected_turns,
                cache_mode="cache_safe",
                assumed_cache_hit_rate=self.assumed_cache_hit_rate,
                invariants_path=self.invariants_path,
                skip_messages=skip_oai_msgs,
            )
            sce = safe_res.cache_economics
            is_noop = sce is not None and sce.verdict == "NO_OP" and safe_res.dangling_calls_repaired == 0 and protocol_valid
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            dec = GuardDecision(
                decision="CACHE_SAFE_ANCHOR",
                reason="Full pruning detected as CACHE_TRAP under warm KV hit rate; automatically downgraded to zero-bust cache_safe recency anchor.",
                model=active_model,
                tokens_before=safe_res.original_tokens,
                tokens_after=safe_res.cleaned_tokens,
                tokens_saved=safe_res.tokens_saved,
                health_before=safe_res.health_score_before,
                health_after=safe_res.health_score_after,
                dangling_calls_repaired=safe_res.dangling_calls_repaired,
                cache_verdict=sce.verdict if sce else "CACHE_SAFE_IMMEDIATE",
                prefix_preserved_pct=sce.prefix_preserved_pct if sce else 100.0,
                break_even_turns=sce.break_even_turns if sce else 0,
                projected_net_cached_savings_usd=sce.projected_net_cached_savings_usd if sce else 0.0,
                applied_actions=list(safe_res.applied_actions),
                latency_ms=dt,
            )
            self._record_decision(dec)
            return (None if is_noop else ("surgery", safe_res.cleaned_blocks, safe_res.cleaned_messages)), dec

        is_full_noop = ce is not None and ce.verdict == "NO_OP" and full_res.dangling_calls_repaired == 0 and protocol_valid
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        kind: DecisionKindLiteral = "EMERGENCY_PRUNE" if is_emergency else "FULL_SURGERY"
        reason = (
            f"Window utilization {report.utilization_pct:.1f}% >= {self.emergency_utilization_pct:.1f}% emergency budget; executed full surgery."
            if is_emergency
            else f"Positive KV cache ROI ({ce.verdict if ce else 'OK'}, break-even={ce.break_even_turns if ce else 0}t); executed full surgery."
        )
        dec = GuardDecision(
            decision=kind,
            reason=reason,
            model=active_model,
            tokens_before=full_res.original_tokens,
            tokens_after=full_res.cleaned_tokens,
            tokens_saved=full_res.tokens_saved,
            health_before=full_res.health_score_before,
            health_after=full_res.health_score_after,
            dangling_calls_repaired=full_res.dangling_calls_repaired,
            cache_verdict=ce.verdict if ce else "NO_OP",
            prefix_preserved_pct=ce.prefix_preserved_pct if ce else 100.0,
            break_even_turns=ce.break_even_turns if ce else None,
            projected_net_cached_savings_usd=ce.projected_net_cached_savings_usd if ce else 0.0,
            applied_actions=list(full_res.applied_actions),
            latency_ms=dt,
        )
        self._record_decision(dec)
        return (None if is_full_noop else ("surgery", full_res.cleaned_blocks, full_res.cleaned_messages)), dec

    def optimize_openai(
        self,
        messages: list[Any],
        *,
        model: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], GuardDecision]:
        """Pre-flight optimize an OpenAI Chat Completions `messages` list (dicts or Pydantic SDK objects)."""
        outcome, decision = self._decide_and_operate(
            {"model": model or self.model, "messages": messages},
            format_hint="openai",
            model_override=model,
        )
        if outcome is None:
            out_msgs = list(messages)
            if self.redact_pii:
                out_msgs = _coerce_sdk_obj(out_msgs)
                out_msgs, _ = redact_messages(out_msgs)
            return out_msgs, decision
        out_msgs = outcome[2]
        if self.redact_pii:
            out_msgs, _ = redact_messages(out_msgs)
        return out_msgs, decision

    def optimize_anthropic(
        self,
        *,
        messages: list[Any],
        system: Any = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Pre-flight optimize an Anthropic Messages payload (thinking-safe, cache_control-safe)."""
        active_model = model or self.model
        payload: dict[str, Any] = {"model": active_model, "messages": messages}
        if system is not None:
            payload["system"] = system
        outcome, decision = self._decide_and_operate(
            payload,
            format_hint="anthropic",
            model_override=active_model,
        )
        if outcome is None:
            out: dict[str, Any] = {"messages": list(messages)}
            if system is not None:
                out["system"] = system
        else:
            cleaned_blocks = outcome[1]
            anth = blocks_to_anthropic_payload(
                cleaned_blocks,
                model_name=active_model,
                preserve_thinking_blocks=True,
            )
            out = {"system": anth["system"], "messages": anth["messages"]}
        if self.redact_pii:
            out["messages"], _ = redact_messages(_coerce_sdk_obj(out["messages"]))
            if "system" in out and out["system"] is not None:
                out["system"], _ = redact_value(_coerce_sdk_obj(out["system"]))
        return out, decision

    def optimize_responses(
        self,
        input_items: Any,
        *,
        instructions: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Pre-flight optimize an OpenAI Responses API payload (`input` + optional `instructions`)."""
        active_model = model or self.model
        payload: dict[str, Any] = {"model": active_model, "input": input_items}
        if instructions is not None:
            payload["instructions"] = instructions
        outcome, decision = self._decide_and_operate(
            payload,
            format_hint="responses",
            model_override=active_model,
        )
        if outcome is None:
            out: dict[str, Any] = {
                "input": list(input_items) if isinstance(input_items, list) else input_items,
            }
            if instructions is not None:
                out["instructions"] = instructions
        else:
            cleaned_blocks = outcome[1]
            resp = blocks_to_responses_payload(
                cleaned_blocks,
                model_name=active_model,
                preserve_reasoning_items=True,
            )
            out = {"input": resp["input"]}
            if resp.get("instructions"):
                out["instructions"] = resp["instructions"]
            elif instructions is not None:
                out["instructions"] = instructions
        if self.redact_pii:
            out["input"], _ = redact_value(_coerce_sdk_obj(out["input"]))
            if "instructions" in out and out["instructions"] is not None:
                out["instructions"], _ = redact_value(_coerce_sdk_obj(out["instructions"]))
        return out, decision

    def optimize_gemini(
        self,
        contents: Any,
        *,
        system_instruction: Any = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Pre-flight optimize a Google Gemini `generate_content` payload (`contents` + optional `system_instruction`)."""
        active_model = model or self.model
        payload: dict[str, Any] = {
            "model": active_model,
            "contents": contents if isinstance(contents, list) else [contents],
        }
        if system_instruction is not None:
            payload["system_instruction"] = system_instruction
        outcome, decision = self._decide_and_operate(
            payload,
            format_hint="gemini",
            model_override=active_model,
        )
        if outcome is None:
            out: dict[str, Any] = {
                "contents": list(contents) if isinstance(contents, list) else contents,
            }
            if system_instruction is not None:
                out["system_instruction"] = system_instruction
        else:
            cleaned_blocks = outcome[1]
            gem = blocks_to_gemini_payload(cleaned_blocks, model_name=active_model)
            out = {"contents": gem["contents"]}
            if "system_instruction" in gem:
                out["system_instruction"] = gem["system_instruction"]
            elif system_instruction is not None:
                out["system_instruction"] = system_instruction
        if self.redact_pii:
            out["contents"], _ = redact_value(_coerce_sdk_obj(out["contents"]))
            if "system_instruction" in out and out["system_instruction"] is not None:
                out["system_instruction"], _ = redact_value(_coerce_sdk_obj(out["system_instruction"]))
        return out, decision

    async def optimize_openai_async(
        self,
        messages: list[Any],
        *,
        model: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], GuardDecision]:
        """Async non-blocking wrapper around `optimize_openai` via `asyncio.to_thread`."""
        return await asyncio.to_thread(self.optimize_openai, messages, model=model)

    async def optimize_anthropic_async(
        self,
        *,
        messages: list[Any],
        system: Any = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Async non-blocking wrapper around `optimize_anthropic` via `asyncio.to_thread`."""
        return await asyncio.to_thread(self.optimize_anthropic, messages=messages, system=system, model=model)

    async def optimize_responses_async(
        self,
        input_items: Any,
        *,
        instructions: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Async non-blocking wrapper around `optimize_responses` via `asyncio.to_thread`."""
        return await asyncio.to_thread(
            self.optimize_responses, input_items, instructions=instructions, model=model
        )

    async def optimize_gemini_async(
        self,
        contents: Any,
        *,
        system_instruction: Any = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Async non-blocking wrapper around `optimize_gemini` via `asyncio.to_thread`."""
        return await asyncio.to_thread(
            self.optimize_gemini, contents, system_instruction=system_instruction, model=model
        )

    def stats(self) -> dict[str, Any]:
        """Aggregate thread-safe runtime guard metrics across all recorded turns."""
        snap = self.history
        return {
            "calls": len(snap),
            "total_tokens_saved": sum(d.tokens_saved for d in snap),
            "total_dangling_repaired": sum(d.dangling_calls_repaired for d in snap),
            "cache_traps_avoided": sum(1 for d in snap if d.decision == "CACHE_SAFE_ANCHOR"),
            "full_surgeries": sum(1 for d in snap if d.decision in {"FULL_SURGERY", "EMERGENCY_PRUNE"}),
            "pass_throughs": sum(1 for d in snap if d.decision == "PASS_THROUGH"),
            "avg_latency_ms": round(sum(d.latency_ms for d in snap) / len(snap), 2) if snap else 0.0,
        }


# ---------------------------------------------------------------------------
# Sync Client Wrappers: OpenAI Chat, OpenAI Responses, Anthropic, Gemini
# ---------------------------------------------------------------------------


class _GuardedOpenAICompletions:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    def create(self, *args: Any, **kwargs: Any) -> Any:
        if "messages" in kwargs and isinstance(kwargs["messages"], list):
            opt_msgs, _ = self._guard.optimize_openai(kwargs["messages"], model=kwargs.get("model"))
            kwargs = {**kwargs, "messages": opt_msgs}
        return self._inner.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _GuardedOpenAIChat:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self.completions = _GuardedOpenAICompletions(inner.completions, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _GuardedOpenAIResponses:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    def create(self, *args: Any, **kwargs: Any) -> Any:
        if "input" in kwargs:
            opt, _ = self._guard.optimize_responses(
                kwargs["input"],
                instructions=kwargs.get("instructions"),
                model=kwargs.get("model"),
            )
            kwargs = {**kwargs, "input": opt["input"]}
            if "instructions" in opt and opt["instructions"]:
                kwargs["instructions"] = opt["instructions"]
        return self._inner.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class GuardedOpenAIClient:
    """Drop-in wrapper around `openai.OpenAI` intercepting BOTH `chat.completions.create` AND `responses.create`."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        if hasattr(client, "chat"):
            self.chat = _GuardedOpenAIChat(client.chat, guard)
        if hasattr(client, "responses"):
            self.responses = _GuardedOpenAIResponses(client.responses, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


class GuardedOpenAIResponsesClient:
    """Dedicated sync wrapper around an OpenAI Responses client (`client.responses.create`)."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        if hasattr(client, "responses"):
            self.responses = _GuardedOpenAIResponses(client.responses, guard)
        else:
            self.responses = _GuardedOpenAIResponses(client, guard)

    def create(self, *args: Any, **kwargs: Any) -> Any:
        return self.responses.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


class _GuardedAnthropicMessages:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    def create(self, *args: Any, **kwargs: Any) -> Any:
        if "messages" in kwargs and isinstance(kwargs["messages"], list):
            opt, _ = self._guard.optimize_anthropic(
                messages=kwargs["messages"],
                system=kwargs.get("system"),
                model=kwargs.get("model"),
            )
            kwargs = {**kwargs, "messages": opt["messages"]}
            if "system" in opt and opt["system"]:
                kwargs["system"] = opt["system"]
        return self._inner.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class GuardedAnthropicClient:
    """Drop-in wrapper around `anthropic.Anthropic` attaching `ContextGuard` to `messages.create`."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        self.messages = _GuardedAnthropicMessages(client.messages, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def _extract_gemini_system_instruction(kwargs: dict[str, Any]) -> Any:
    if "system_instruction" in kwargs:
        return kwargs.get("system_instruction")
    cfg = kwargs.get("config")
    if isinstance(cfg, dict):
        return cfg.get("system_instruction")
    if cfg is not None and hasattr(cfg, "system_instruction"):
        return getattr(cfg, "system_instruction")
    return None


class _GuardedGeminiModels:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        model_hint = kwargs.get("model") or getattr(self._inner, "model_name", None)
        sys_instr = _extract_gemini_system_instruction(kwargs)
        if "contents" in kwargs:
            opt, _ = self._guard.optimize_gemini(
                kwargs["contents"],
                system_instruction=sys_instr,
                model=model_hint,
            )
            kwargs = {**kwargs, "contents": opt["contents"]}
            if "system_instruction" in kwargs and "system_instruction" in opt:
                kwargs["system_instruction"] = opt["system_instruction"]
        elif args:
            opt, _ = self._guard.optimize_gemini(
                args[0],
                system_instruction=sys_instr,
                model=model_hint,
            )
            args = (opt["contents"], *args[1:])
        return self._inner.generate_content(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class GuardedGeminiClient:
    """Drop-in sync wrapper for `google.genai.Client` (`models.generate_content`) and `GenerativeModel` (`generate_content`)."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        if hasattr(client, "models"):
            self.models = _GuardedGeminiModels(client.models, guard)

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        return _GuardedGeminiModels(self._client, self.guard).generate_content(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def wrap_openai_client(client: Any, guard: Optional[ContextGuard] = None, **guard_kwargs: Any) -> GuardedOpenAIClient:
    """Wrap any OpenAI-compatible client with pre-flight ContextGuard protection (Chat + Responses)."""
    return GuardedOpenAIClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_openai_responses_client(
    client: Any,
    guard: Optional[ContextGuard] = None,
    **guard_kwargs: Any,
) -> GuardedOpenAIResponsesClient:
    """Wrap an OpenAI Responses client with pre-flight ContextGuard protection."""
    return GuardedOpenAIResponsesClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_anthropic_client(client: Any, guard: Optional[ContextGuard] = None, **guard_kwargs: Any) -> GuardedAnthropicClient:
    """Wrap any Anthropic-compatible client with pre-flight ContextGuard protection."""
    return GuardedAnthropicClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_gemini_client(client: Any, guard: Optional[ContextGuard] = None, **guard_kwargs: Any) -> GuardedGeminiClient:
    """Wrap a Google Gemini client (`google.genai.Client` or `GenerativeModel`) with pre-flight ContextGuard."""
    return GuardedGeminiClient(client, guard or ContextGuard(**guard_kwargs))


# ---------------------------------------------------------------------------
# Async Client Wrappers: OpenAI Chat, OpenAI Responses, Anthropic, Gemini
# ---------------------------------------------------------------------------


class _GuardedAsyncOpenAICompletions:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        if "messages" in kwargs and isinstance(kwargs["messages"], list):
            opt_msgs, _ = await self._guard.optimize_openai_async(kwargs["messages"], model=kwargs.get("model"))
            kwargs = {**kwargs, "messages": opt_msgs}
        return await self._inner.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _GuardedAsyncOpenAIChat:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self.completions = _GuardedAsyncOpenAICompletions(inner.completions, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _GuardedAsyncOpenAIResponses:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        if "input" in kwargs:
            opt, _ = await self._guard.optimize_responses_async(
                kwargs["input"],
                instructions=kwargs.get("instructions"),
                model=kwargs.get("model"),
            )
            kwargs = {**kwargs, "input": opt["input"]}
            if "instructions" in opt and opt["instructions"]:
                kwargs["instructions"] = opt["instructions"]
        return await self._inner.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class GuardedAsyncOpenAIClient:
    """Drop-in async wrapper around `openai.AsyncOpenAI` intercepting BOTH `chat.completions.create` AND `responses.create`."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        if hasattr(client, "chat"):
            self.chat = _GuardedAsyncOpenAIChat(client.chat, guard)
        if hasattr(client, "responses"):
            self.responses = _GuardedAsyncOpenAIResponses(client.responses, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


class GuardedAsyncOpenAIResponsesClient:
    """Dedicated async wrapper around an OpenAI Async Responses client."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        if hasattr(client, "responses"):
            self.responses = _GuardedAsyncOpenAIResponses(client.responses, guard)
        else:
            self.responses = _GuardedAsyncOpenAIResponses(client, guard)

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        return await self.responses.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


class _GuardedAsyncAnthropicMessages:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        if "messages" in kwargs and isinstance(kwargs["messages"], list):
            opt, _ = await self._guard.optimize_anthropic_async(
                messages=kwargs["messages"],
                system=kwargs.get("system"),
                model=kwargs.get("model"),
            )
            kwargs = {**kwargs, "messages": opt["messages"]}
            if "system" in opt and opt["system"]:
                kwargs["system"] = opt["system"]
        return await self._inner.create(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class GuardedAsyncAnthropicClient:
    """Drop-in async wrapper around `anthropic.AsyncAnthropic` attaching `ContextGuard` to `messages.create`."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        self.messages = _GuardedAsyncAnthropicMessages(client.messages, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


class _GuardedAsyncGeminiModels:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        self._guard = guard

    async def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        model_hint = kwargs.get("model") or getattr(self._inner, "model_name", None)
        sys_instr = _extract_gemini_system_instruction(kwargs)
        if "contents" in kwargs:
            opt, _ = await self._guard.optimize_gemini_async(
                kwargs["contents"],
                system_instruction=sys_instr,
                model=model_hint,
            )
            kwargs = {**kwargs, "contents": opt["contents"]}
            if "system_instruction" in kwargs and "system_instruction" in opt:
                kwargs["system_instruction"] = opt["system_instruction"]
        elif args:
            opt, _ = await self._guard.optimize_gemini_async(
                args[0],
                system_instruction=sys_instr,
                model=model_hint,
            )
            args = (opt["contents"], *args[1:])
        return await self._inner.generate_content(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _GuardedAsyncGeminiAio:
    def __init__(self, inner: Any, guard: ContextGuard) -> None:
        self._inner = inner
        if hasattr(inner, "models"):
            self.models = _GuardedAsyncGeminiModels(inner.models, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class GuardedAsyncGeminiClient:
    """Drop-in async wrapper for Gemini (`client.models.generate_content`, `client.aio.models.generate_content`, or `generate_content`)."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        if hasattr(client, "models"):
            self.models = _GuardedAsyncGeminiModels(client.models, guard)
        if hasattr(client, "aio"):
            self.aio = _GuardedAsyncGeminiAio(client.aio, guard)

    async def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        return await _GuardedAsyncGeminiModels(self._client, self.guard).generate_content(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def wrap_async_openai_client(
    client: Any,
    guard: Optional[ContextGuard] = None,
    **guard_kwargs: Any,
) -> GuardedAsyncOpenAIClient:
    """Wrap an `openai.AsyncOpenAI`-compatible client with non-blocking pre-flight ContextGuard (Chat + Responses)."""
    return GuardedAsyncOpenAIClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_async_openai_responses_client(
    client: Any,
    guard: Optional[ContextGuard] = None,
    **guard_kwargs: Any,
) -> GuardedAsyncOpenAIResponsesClient:
    """Wrap an async OpenAI Responses client with non-blocking pre-flight ContextGuard."""
    return GuardedAsyncOpenAIResponsesClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_async_anthropic_client(
    client: Any,
    guard: Optional[ContextGuard] = None,
    **guard_kwargs: Any,
) -> GuardedAsyncAnthropicClient:
    """Wrap an `anthropic.AsyncAnthropic`-compatible client with non-blocking pre-flight ContextGuard."""
    return GuardedAsyncAnthropicClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_async_gemini_client(
    client: Any,
    guard: Optional[ContextGuard] = None,
    **guard_kwargs: Any,
) -> GuardedAsyncGeminiClient:
    """Wrap an async Google Gemini client with non-blocking pre-flight ContextGuard."""
    return GuardedAsyncGeminiClient(client, guard or ContextGuard(**guard_kwargs))


# ---------------------------------------------------------------------------
# LangGraph StateGraph Node Integration
# ---------------------------------------------------------------------------


def _coerce_langgraph_message(msg: Any) -> dict[str, Any]:
    """Convert either a plain dict, Pydantic SDK object, or LangChain BaseMessage into an OpenAI message dict."""
    if isinstance(msg, dict):
        return dict(msg)
    if hasattr(msg, "model_dump") and callable(msg.model_dump) and hasattr(msg, "role"):
        dumped = _coerce_sdk_obj(msg)
        if isinstance(dumped, dict) and "role" in dumped:
            return dumped
    role_map = {
        "human": "user",
        "user": "user",
        "ai": "assistant",
        "assistant": "assistant",
        "system": "system",
        "developer": "developer",
        "tool": "tool",
        "function": "tool",
    }
    raw_type = str(getattr(msg, "type", "") or getattr(msg, "role", "user")).lower()
    role = role_map.get(raw_type, "user")
    out: dict[str, Any] = {"role": role, "content": getattr(msg, "content", "")}
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls and role == "assistant":
        normalized_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            tc_dict = _coerce_sdk_obj(tc) if not isinstance(tc, dict) else tc
            if isinstance(tc_dict, dict):
                tc_id = str(tc_dict.get("id") or f"lg_call_{idx}")
                if "function" in tc_dict and isinstance(tc_dict["function"], dict):
                    normalized_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": tc_dict["function"],
                        }
                    )
                else:
                    args = tc_dict.get("args", {})
                    arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                    normalized_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": str(tc_dict.get("name") or "tool"), "arguments": arg_str},
                        }
                    )
        if normalized_calls:
            out["tool_calls"] = normalized_calls
    tc_id = getattr(msg, "tool_call_id", None)
    if tc_id and role == "tool":
        out["tool_call_id"] = str(tc_id)
    name = getattr(msg, "name", None)
    if name:
        out["name"] = str(name)
    return out


def make_langgraph_context_guard_node(
    guard: Optional[ContextGuard] = None,
    *,
    messages_key: str = "messages",
    decision_key: str = "context_mri_decision",
    **guard_kwargs: Any,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a drop-in LangGraph StateGraph node that optimizes `state[messages_key]` pre-LLM."""
    active_guard = guard or ContextGuard(**guard_kwargs)

    def context_guard_node(state: dict[str, Any]) -> dict[str, Any]:
        raw_msgs = state.get(messages_key) or []
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return {decision_key: {"decision": "PASS_THROUGH", "reason": "Empty message state."}}
        normalized = [_coerce_langgraph_message(m) for m in raw_msgs]
        model_hint = state.get("model") if isinstance(state.get("model"), str) else None
        optimized, decision = active_guard.optimize_openai(normalized, model=model_hint)
        return {
            messages_key: optimized,
            decision_key: decision.model_dump(mode="json"),
        }

    return context_guard_node
