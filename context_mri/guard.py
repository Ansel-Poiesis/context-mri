"""Drop-in Production Runtime SDK Middleware (`ContextGuard`) for OpenAI & Anthropic Agents.

Automatically intercepts outgoing message histories pre-flight, repairs dangling `tool_call`s,
evaluates KV Prompt Cache break-even economics, avoids `CACHE_TRAP` regressions via automatic
`cache_safe` fallback, and executes full surgical pruning only when net cached ROI is positive
or window utilization crosses the emergency budget threshold.
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .adapters import load_trace
from .analyzer import analyze_blocks
from .redactor import redact_messages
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

        has_dangling = len(report.dangling_tool_call_ids) > 0
        is_emergency = report.utilization_pct >= self.emergency_utilization_pct
        needs_intervention = is_emergency or report.health_score < self.min_health_trigger

        if self.policy == "repair_only" or (not needs_intervention and not has_dangling):
            if not has_dangling:
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                dec = GuardDecision(
                    decision="PASS_THROUGH",
                    reason="Context healthy and protocol-valid; zero mutation to keep 100% KV cache warm.",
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

            repaired_msgs, rep_cnt = blocks_to_openai_messages(report.blocks, repair_dangling_calls=True)
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            dec = GuardDecision(
                decision="DANGLING_REPAIR_ONLY",
                reason=f"Repaired {rep_cnt} dangling tool_call(s) to prevent HTTP 400 without altering history.",
                model=active_model,
                tokens_before=report.total_tokens,
                tokens_after=report.total_tokens,
                tokens_saved=0,
                health_before=report.health_score,
                health_after=report.health_score,
                dangling_calls_repaired=rep_cnt,
                cache_verdict="CACHE_SAFE_IMMEDIATE",
                prefix_preserved_pct=100.0,
                break_even_turns=0,
                latency_ms=dt,
            )
            self.history.append(dec)
            return ("repaired_only", report.blocks, repaired_msgs), dec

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
            return out, decision
        cleaned_blocks = outcome[1]
        anth = blocks_to_anthropic_payload(cleaned_blocks, model_name=active_model)
        return {"system": anth["system"], "messages": anth["messages"]}, decision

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
