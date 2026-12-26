"""Drop-in Production Runtime SDK Middleware (`ContextGuard`) for OpenAI & Anthropic Agents.

Automatically intercepts outgoing message histories pre-flight, repairs dangling `tool_call`s,
evaluates KV Prompt Cache break-even economics, avoids `CACHE_TRAP` regressions via automatic
`cache_safe` fallback, and executes full surgical pruning only when net cached ROI is positive
or window utilization crosses the emergency budget threshold.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from .adapters import load_trace
from .analyzer import analyze_blocks
from .redactor import redact_messages, redact_value
from .replay import verify_anthropic_protocol, verify_tool_pairing
from .surgeon import (
    ALL_SURGERY_ACTIONS,
    apply_surgery,
    blocks_to_anthropic_payload,
    blocks_to_openai_messages,
)

GuardPolicyLiteral = Literal["auto", "standard", "cache_safe", "repair_only"]
DecisionKindLiteral = Literal[
    "PASS_THROUGH",
    "DANGLING_REPAIR_ONLY",
    "CACHE_SAFE_ANCHOR",
    "FULL_SURGERY",
    "EMERGENCY_PRUNE",
]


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


class ContextGuard:
    """Zero-overhead pre-flight context optimizer & KV cache protector for production agents."""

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
    ) -> None:
        self.model = model
        self.policy = policy
        self.min_health_trigger = min_health_trigger
        self.emergency_utilization_pct = emergency_utilization_pct
        self.projected_turns = projected_turns
        self.assumed_cache_hit_rate = assumed_cache_hit_rate
        self.redact_pii = redact_pii
        self.history: list[GuardDecision] = []

    def _decide_and_operate(
        self,
        raw_payload: dict[str, Any],
        *,
        format_hint: str,
        model_override: Optional[str] = None,
    ) -> tuple[Any, GuardDecision]:
        t0 = time.perf_counter()
        active_model = model_override or self.model
        parsed = load_trace(json.dumps(raw_payload, ensure_ascii=False), format_hint=format_hint, model_override=active_model, is_raw_text=True)
        report = analyze_blocks(
            parsed.blocks,
            session_id=parsed.session_id,
            source_path="<runtime>",
            source_format=parsed.source_format,
            model_name=active_model,
            raw_telemetry=parsed.telemetry,
        )

        is_emergency = report.utilization_pct >= self.emergency_utilization_pct
        needs_intervention = is_emergency or report.health_score < self.min_health_trigger

        if self.policy == "repair_only" or not needs_intervention:
            # A duplicate or orphan reply can leave zero dangling calls. Validate
            # the original message boundaries before returning an unchanged request.
            protocol_valid = (
                verify_anthropic_protocol(raw_payload)
                if format_hint == "anthropic"
                else verify_tool_pairing(raw_payload["messages"])
            )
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
                self.history.append(dec)
                return None, dec

            repair_res = apply_surgery(
                report,
                [],
                projected_turns=self.projected_turns,
                cache_mode="standard",
                assumed_cache_hit_rate=self.assumed_cache_hit_rate,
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
            self.history.append(dec)
            return ("repaired_only", repair_res.cleaned_blocks, repair_res.cleaned_messages), dec

        # Evaluate full surgery candidate
        full_res = apply_surgery(
            report,
            list(ALL_SURGERY_ACTIONS),
            projected_turns=self.projected_turns,
            cache_mode="standard",
            assumed_cache_hit_rate=self.assumed_cache_hit_rate,
        )
        ce = full_res.cache_economics

        if self.policy == "cache_safe" or (
            self.policy == "auto" and not is_emergency and ce is not None and ce.verdict == "CACHE_TRAP"
        ):
            safe_res = apply_surgery(
                report,
                ["pin_constraints_to_edges"],
                projected_turns=self.projected_turns,
                cache_mode="cache_safe",
                assumed_cache_hit_rate=self.assumed_cache_hit_rate,
            )
            sce = safe_res.cache_economics
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            reason = (
                "Full pruning detected as CACHE_TRAP under warm KV hit rate; automatically downgraded to zero-bust cache_safe recency anchor."
                if self.policy == "auto"
                else "Explicit cache_safe policy: appended recency constraint anchor with 100% prefix preservation."
            )
            dec = GuardDecision(
                decision="CACHE_SAFE_ANCHOR",
                reason=reason,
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
            self.history.append(dec)
            return ("surgery", safe_res.cleaned_blocks, safe_res.cleaned_messages), dec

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
        self.history.append(dec)
        return ("surgery", full_res.cleaned_blocks, full_res.cleaned_messages), dec

    def optimize_openai(
        self,
        messages: list[dict[str, Any]],
        *,
        model: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], GuardDecision]:
        """Pre-flight optimize an OpenAI Chat Completions `messages` list."""
        outcome, decision = self._decide_and_operate(
            {"model": model or self.model, "messages": messages},
            format_hint="openai",
            model_override=model,
        )
        out_msgs = list(messages) if outcome is None else outcome[2]
        if self.redact_pii:
            out_msgs, _ = redact_messages(out_msgs)
        return out_msgs, decision

    def optimize_anthropic(
        self,
        *,
        messages: list[dict[str, Any]],
        system: Any = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Pre-flight optimize an Anthropic Messages payload (strict top-level `system` + alternating `messages`)."""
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
            anth = blocks_to_anthropic_payload(cleaned_blocks, model_name=active_model)
            out = {"system": anth["system"], "messages": anth["messages"]}
        if self.redact_pii:
            out["messages"], _ = redact_messages(out["messages"])
            if "system" in out and out["system"] is not None:
                out["system"], _ = redact_value(out["system"])
        return out, decision

    async def optimize_openai_async(
        self,
        messages: list[dict[str, Any]],
        *,
        model: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], GuardDecision]:
        """Async non-blocking wrapper around `optimize_openai` via `asyncio.to_thread`."""
        return await asyncio.to_thread(self.optimize_openai, messages, model=model)

    async def optimize_anthropic_async(
        self,
        *,
        messages: list[dict[str, Any]],
        system: Any = None,
        model: Optional[str] = None,
    ) -> tuple[dict[str, Any], GuardDecision]:
        """Async non-blocking wrapper around `optimize_anthropic` via `asyncio.to_thread`."""
        return await asyncio.to_thread(self.optimize_anthropic, messages=messages, system=system, model=model)

    def stats(self) -> dict[str, Any]:
        """Aggregate runtime guard metrics across all intercepted turns."""
        return {
            "calls": len(self.history),
            "total_tokens_saved": sum(d.tokens_saved for d in self.history),
            "total_dangling_repaired": sum(d.dangling_calls_repaired for d in self.history),
            "cache_traps_avoided": sum(1 for d in self.history if d.decision == "CACHE_SAFE_ANCHOR"),
            "full_surgeries": sum(1 for d in self.history if d.decision in {"FULL_SURGERY", "EMERGENCY_PRUNE"}),
            "pass_throughs": sum(1 for d in self.history if d.decision == "PASS_THROUGH"),
            "avg_latency_ms": round(sum(d.latency_ms for d in self.history) / len(self.history), 2) if self.history else 0.0,
        }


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


class GuardedOpenAIClient:
    """Drop-in wrapper around an `openai.OpenAI` client attaching `ContextGuard` to `chat.completions.create`."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        self.chat = _GuardedOpenAIChat(client.chat, guard)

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
    """Drop-in wrapper around an `anthropic.Anthropic` client attaching `ContextGuard` to `messages.create`."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        self.messages = _GuardedAnthropicMessages(client.messages, guard)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def wrap_openai_client(client: Any, guard: Optional[ContextGuard] = None, **guard_kwargs: Any) -> GuardedOpenAIClient:
    """Wrap any OpenAI-compatible client with automatic pre-flight ContextGuard protection."""
    return GuardedOpenAIClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_anthropic_client(client: Any, guard: Optional[ContextGuard] = None, **guard_kwargs: Any) -> GuardedAnthropicClient:
    """Wrap any Anthropic-compatible client with automatic pre-flight ContextGuard protection."""
    return GuardedAnthropicClient(client, guard or ContextGuard(**guard_kwargs))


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


class GuardedAsyncOpenAIClient:
    """Drop-in async wrapper around `openai.AsyncOpenAI` attaching `ContextGuard` to `chat.completions.create`."""

    def __init__(self, client: Any, guard: ContextGuard) -> None:
        self._client = client
        self.guard = guard
        self.chat = _GuardedAsyncOpenAIChat(client.chat, guard)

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


def wrap_async_openai_client(
    client: Any,
    guard: Optional[ContextGuard] = None,
    **guard_kwargs: Any,
) -> GuardedAsyncOpenAIClient:
    """Wrap an `openai.AsyncOpenAI`-compatible client with non-blocking pre-flight ContextGuard."""
    return GuardedAsyncOpenAIClient(client, guard or ContextGuard(**guard_kwargs))


def wrap_async_anthropic_client(
    client: Any,
    guard: Optional[ContextGuard] = None,
    **guard_kwargs: Any,
) -> GuardedAsyncAnthropicClient:
    """Wrap an `anthropic.AsyncAnthropic`-compatible client with non-blocking pre-flight ContextGuard."""
    return GuardedAsyncAnthropicClient(client, guard or ContextGuard(**guard_kwargs))


def _coerce_langgraph_message(msg: Any) -> dict[str, Any]:
    """Convert either a plain dict or a LangChain BaseMessage-like object into an OpenAI message dict."""
    if isinstance(msg, dict):
        return dict(msg)
    role_map = {
        "human": "user",
        "user": "user",
        "ai": "assistant",
        "assistant": "assistant",
        "system": "system",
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
            if isinstance(tc, dict):
                tc_id = str(tc.get("id") or f"lg_call_{idx}")
                if "function" in tc and isinstance(tc["function"], dict):
                    normalized_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": tc["function"],
                        }
                    )
                else:
                    args = tc.get("args", {})
                    arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                    normalized_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": str(tc.get("name") or "tool"), "arguments": arg_str},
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
