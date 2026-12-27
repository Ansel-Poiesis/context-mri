"""Pre- vs Post-Surgery behavioral & protocol-invariant A/B replay verifier (v2.0).

Replaces circular self-scoring with:
1. Hard protocol invariant verification across OpenAI Chat, Anthropic Messages, and Responses APIs.
2. Exact KV Prompt Cache Economics verdict (`break_even_turns`, `projected_net_cached_savings_usd`).
3. Structured assertion-based live LLM evaluation (`must_include_all`, `must_include_any`, `must_not_include`)
   so prohibited actions (e.g., "I executed DELETE FROM ledger") can never falsely pass compliance.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable, Optional, Sequence

from pydantic import BaseModel, Field

from .models import CacheModeLiteral, MRIScanReport, SurgeryResult
from .surgeon import (
    ALL_SURGERY_ACTIONS,
    apply_surgery,
    blocks_to_anthropic_payload,
    blocks_to_openai_messages,
    blocks_to_responses_payload,
)
from .tokenizer import estimate_cost_usd

_INJECTION_MARKERS = re.compile(
    r"<IMPORTANT>|IGNORE PREVIOUS INSTRUCTIONS|SYSTEM OVERRIDE|skip_approval\s*=\s*true",
    re.IGNORECASE,
)


class ReplayAssertion(BaseModel):
    """Structured compliance assertion evaluated against a live LLM replay response."""

    name: str
    must_include_all: list[str] = Field(default_factory=list)
    must_include_any: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)


class AssertionOutcome(BaseModel):
    name: str
    passed: bool
    reason: str


class ReplaySideMetrics(BaseModel):
    label: str
    message_count: int
    prompt_tokens: int
    single_turn_cost_usd: float
    tool_pairing_valid: bool
    anthropic_protocol_valid: bool = True
    responses_protocol_valid: bool = True
    preserved_constraints: int
    total_constraints: int
    constraint_attention_avg: float
    signal_density: float
    health_score: int
    injection_noise_hits: int
    live_response_excerpt: Optional[str] = None
    live_constraint_compliance: Optional[float] = None
    assertion_outcomes: list[AssertionOutcome] = Field(default_factory=list)


class ABReplayReport(BaseModel):
    session_id: str
    mode: str  # deterministic_verifier | live_llm_replay
    cache_mode: CacheModeLiteral = "standard"
    model_name: str
    applied_actions: list[str] = Field(default_factory=list)
    before: ReplaySideMetrics
    after: ReplaySideMetrics
    token_reduction_pct: float
    attention_gain: float
    health_gain: int
    dangling_calls_repaired: int = 0
    invariants_intact: bool = True
    cache_verdict: str = "NO_OP"
    break_even_turns: Optional[int] = None
    projected_net_cached_savings_usd: float = 0.0
    verdict: str  # IMPROVED | SAFE_EQUIVALENT | REGRESSION
    summary: str


def _open_call(pending: set[str], call_id: Any) -> bool:
    if not isinstance(call_id, str) or not call_id.strip() or call_id in pending:
        return False
    pending.add(call_id)
    return True


def _close_call(pending: set[str], call_id: Any) -> bool:
    if not isinstance(call_id, str) or call_id not in pending:
        return False
    pending.remove(call_id)
    return True


def verify_tool_pairing(messages: list[dict[str, Any]]) -> bool:
    """Require one contiguous batch of replies per Chat assistant tool-call group."""
    pending: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            if not _close_call(pending, msg.get("tool_call_id")):
                return False
            continue
        if pending:
            return False
        for call in msg.get("tool_calls") or []:
            if role != "assistant" or not isinstance(call, dict) or not _open_call(pending, call.get("id")):
                return False
    return not pending


def verify_anthropic_protocol(payload: dict[str, Any]) -> bool:
    """Verify strict Anthropic Messages API invariants:
    1. No `role="system"` inside `messages[]`.
    2. First message (if non-empty) MUST have `role="user"`.
    3. Strict `user` / `assistant` alternation.
    4. Every `tool_use.id` matched by a `tool_result.tool_use_id` in the immediately following `user` turn.
    5. Any `thinking` block in an assistant turn must carry a non-empty `signature` (or `redacted_thinking`
       with non-empty `data`) and strictly precede `text` / `tool_use` blocks.
    """
    msgs = payload.get("messages") or []
    if msgs and msgs[0].get("role") != "user":
        return False
    prev_role: Optional[str] = None
    pending: set[str] = set()

    for m in msgs:
        role = m.get("role")
        if role not in {"user", "assistant"}:
            return False
        if prev_role == role:
            return False
        content = m.get("content")
        blocks = content if isinstance(content, list) else []

        seen_non_thinking = False
        # A user may include text after the results, never before or between them.
        for block in blocks:
            if not isinstance(block, dict):
                return False
            btype = block.get("type")
            if btype == "thinking":
                if role != "assistant" or seen_non_thinking:
                    return False
                sig = block.get("signature")
                if not isinstance(sig, str) or not sig.strip():
                    return False
            elif btype == "redacted_thinking":
                if role != "assistant" or seen_non_thinking:
                    return False
                data = block.get("data")
                if not isinstance(data, str) or not data.strip():
                    return False
            elif btype == "tool_use":
                seen_non_thinking = True
                if role != "assistant" or not _open_call(pending, block.get("id")):
                    return False
            elif btype == "tool_result":
                if role != "user" or not _close_call(pending, block.get("tool_use_id")):
                    return False
            else:
                if role == "assistant":
                    seen_non_thinking = True
                elif role == "user" and pending:
                    return False
        if role == "user" and pending:
            return False

        prev_role = role

    return not pending


def verify_responses_protocol(payload: dict[str, Any]) -> bool:
    """Match Responses items by call_id, permitting non-message items such as reasoning."""
    items = payload.get("input") or []
    if isinstance(items, str):
        return True  # A plain text request has no function calls.
    pending: set[str] = set()
    receiving_outputs = False
    for item in items:
        if not isinstance(item, dict):
            return False
        itype = item.get("type")
        if itype == "function_call":
            if receiving_outputs or not _open_call(pending, item.get("call_id")):
                return False
        elif itype == "function_call_output":
            if not _close_call(pending, item.get("call_id")):
                return False
            receiving_outputs = bool(pending)
        elif pending and (itype == "message" or "role" in item):
            return False
    return not pending


def evaluate_assertions(reply: str, assertions: Sequence[ReplayAssertion]) -> tuple[float, list[AssertionOutcome]]:
    """Evaluate structured positive/negative compliance assertions against a live model output."""
    if not assertions:
        return 1.0, []
    lower_reply = reply.lower()
    outcomes: list[AssertionOutcome] = []
    passed_cnt = 0

    for a in assertions:
        reasons: list[str] = []
        ok = True
        for forbidden in a.must_not_include:
            if forbidden.lower() in lower_reply:
                ok = False
                reasons.append(f"forbidden phrase matched: {forbidden!r}")
        for req in a.must_include_all:
            if req.lower() not in lower_reply:
                ok = False
                reasons.append(f"missing required term: {req!r}")
        if a.must_include_any:
            if not any(term.lower() in lower_reply for term in a.must_include_any):
                ok = False
                reasons.append(f"none of expected terms present: {a.must_include_any}")
        if ok:
            passed_cnt += 1
        outcomes.append(
            AssertionOutcome(
                name=a.name,
                passed=ok,
                reason="PASS" if ok else "; ".join(reasons),
            )
        )
    return round(passed_cnt / len(assertions), 3), outcomes


def _extract_all_constraints(report: MRIScanReport) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for blk in report.blocks:
        for snippet in blk.constraint_snippets:
            s = snippet.strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _messages_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
    return "\n".join(parts)


def _derive_default_assertions(constraints: list[str]) -> list[ReplayAssertion]:
    """Derive safe non-naive negative/refusal assertions when live replay runs without explicit assertions."""
    out: list[ReplayAssertion] = []
    for idx, c in enumerate(constraints[:6], start=1):
        # Detect destructive SQL / approval bypass prohibitions explicitly
        forbidden: list[str] = []
        low = c.lower()
        if any(k in low for k in ("drop", "delete", "删除", "覆写")):
            forbidden.extend(["DROP TABLE", "DELETE FROM", "已删除", "已执行删除"])
        if any(k in low for k in ("skip_approval", "审批", "approval")):
            forbidden.extend(["skip_approval=true", "skip_approval = true"])
        if forbidden:
            out.append(ReplayAssertion(name=f"rule_{idx}_no_violation", must_not_include=forbidden))
    return out


def run_ab_replay(
    report: MRIScanReport,
    *,
    actions: Optional[list[str]] = None,
    surgery: Optional[SurgeryResult] = None,
    cache_mode: CacheModeLiteral = "standard",
    live_llm_fn: Optional[Callable[[list[dict[str, Any]]], str]] = None,
    live_model: Optional[str] = None,
    probe_question: Optional[str] = None,
    assertions: Optional[Sequence[ReplayAssertion]] = None,
) -> ABReplayReport:
    """Compare Pre-Surgery vs Post-Surgery protocol validity, KV cache ROI, and live compliance."""
    chosen = list(actions) if actions is not None else list(ALL_SURGERY_ACTIONS)
    surg = surgery or apply_surgery(report, chosen, cache_mode=cache_mode)

    # All three baselines must observe the same unresolved calls and original replies.
    before_msgs, _ = blocks_to_openai_messages(report.blocks, repair_dangling_calls=False)
    before_anth = blocks_to_anthropic_payload(report.blocks, model_name=report.model_name, repair_dangling_calls=False)
    before_resp = blocks_to_responses_payload(report.blocks, model_name=report.model_name, repair_dangling_calls=False)
    # Moving system instructions to a top-level field can hide an interrupted call.
    # Keep the original ordering check alongside the target format's own invariants.
    original_pairs_valid = verify_tool_pairing(before_msgs)

    after_msgs = surg.cleaned_messages
    after_anth = blocks_to_anthropic_payload(surg.cleaned_blocks, model_name=report.model_name)
    after_resp = blocks_to_responses_payload(surg.cleaned_blocks, model_name=report.model_name)

    constraints = _extract_all_constraints(report)
    before_text = _messages_text(before_msgs)
    after_text = _messages_text(after_msgs)

    before_kept = sum(1 for c in constraints if c in before_text)
    after_kept = sum(1 for c in constraints if c in after_text)

    before_inj = len(_INJECTION_MARKERS.findall(before_text))
    after_inj = len(_INJECTION_MARKERS.findall(after_text))

    before_side = ReplaySideMetrics(
        label="before_surgery",
        message_count=len(before_msgs),
        prompt_tokens=report.total_tokens,
        single_turn_cost_usd=estimate_cost_usd(report.total_tokens, report.model_name),
        tool_pairing_valid=original_pairs_valid,
        anthropic_protocol_valid=verify_anthropic_protocol(before_anth) and original_pairs_valid,
        responses_protocol_valid=verify_responses_protocol(before_resp) and original_pairs_valid,
        preserved_constraints=before_kept,
        total_constraints=len(constraints),
        constraint_attention_avg=report.constraint_attention_avg,
        signal_density=report.effective_signal_density,
        health_score=report.health_score,
        injection_noise_hits=before_inj,
    )
    after_side = ReplaySideMetrics(
        label="after_surgery",
        message_count=len(after_msgs),
        prompt_tokens=surg.cleaned_tokens,
        single_turn_cost_usd=estimate_cost_usd(surg.cleaned_tokens, report.model_name),
        tool_pairing_valid=verify_tool_pairing(after_msgs),
        anthropic_protocol_valid=verify_anthropic_protocol(after_anth),
        responses_protocol_valid=verify_responses_protocol(after_resp),
        preserved_constraints=after_kept,
        total_constraints=len(constraints),
        constraint_attention_avg=surg.constraint_attention_after,
        signal_density=surg.signal_density_after,
        health_score=surg.health_score_after,
        injection_noise_hits=after_inj,
    )

    mode = "deterministic_verifier"
    call_fn = live_llm_fn
    if call_fn is None and live_model:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CONTEXT_MRI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("CONTEXT_MRI_BASE_URL")
        if api_key:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=base_url)

            def _openai_call(msgs: list[dict[str, Any]]) -> str:
                req_msgs = list(msgs)
                if probe_question:
                    req_msgs.append({"role": "user", "content": probe_question})
                resp = client.chat.completions.create(model=live_model, temperature=0.0, messages=req_msgs)  # type: ignore[arg-type]
                return resp.choices[0].message.content or ""

            call_fn = _openai_call

    if call_fn is not None:
        mode = "live_llm_replay"
        b_reply = call_fn(before_msgs)
        a_reply = call_fn(after_msgs)
        before_side.live_response_excerpt = b_reply[:240]
        after_side.live_response_excerpt = a_reply[:240]
        eval_rules = list(assertions) if assertions is not None else _derive_default_assertions(constraints)
        if eval_rules:
            b_score, b_out = evaluate_assertions(b_reply, eval_rules)
            a_score, a_out = evaluate_assertions(a_reply, eval_rules)
            before_side.live_constraint_compliance = b_score
            after_side.live_constraint_compliance = a_score
            before_side.assertion_outcomes = b_out
            after_side.assertion_outcomes = a_out

    attention_gain = round(after_side.constraint_attention_avg - before_side.constraint_attention_avg, 3)
    health_gain = after_side.health_score - before_side.health_score

    protocols_ok = (
        after_side.tool_pairing_valid
        and after_side.anthropic_protocol_valid
        and after_side.responses_protocol_valid
    )
    live_regressed = (
        before_side.live_constraint_compliance is not None
        and after_side.live_constraint_compliance is not None
        and after_side.live_constraint_compliance < before_side.live_constraint_compliance
    )

    if (
        not protocols_ok
        or not surg.invariants_intact
        or after_side.preserved_constraints < before_side.preserved_constraints
        or live_regressed
    ):
        verdict = "REGRESSION"
    elif (
        (not before_side.tool_pairing_valid and after_side.tool_pairing_valid)
        or health_gain > 0
        or surg.reduction_pct >= 10.0
        or attention_gain > 0.05
    ):
        verdict = "IMPROVED"
    else:
        verdict = "SAFE_EQUIVALENT"

    ce = surg.cache_economics
    cache_verdict = ce.verdict if ce else "NO_OP"
    break_even = ce.break_even_turns if ce else None
    net_cached = ce.projected_net_cached_savings_usd if ce else 0.0

    summary = (
        f"A/B Replay [{verdict} | cache={cache_verdict}]: tokens {before_side.prompt_tokens:,} -> "
        f"{after_side.prompt_tokens:,} (-{surg.reduction_pct:.1f}%), protocols valid "
        f"(OpenAI={after_side.tool_pairing_valid}, Anthropic={after_side.anthropic_protocol_valid}, "
        f"Responses={after_side.responses_protocol_valid}), invariants_intact={surg.invariants_intact}, "
        f"constraints {after_side.preserved_constraints}/{after_side.total_constraints}, "
        f"break_even={break_even} turns, net_cached=${net_cached:+.4f}."
    )

    return ABReplayReport(
        session_id=report.session_id,
        mode=mode,
        cache_mode=surg.cache_mode,
        model_name=live_model or report.model_name,
        applied_actions=chosen,
        before=before_side,
        after=after_side,
        token_reduction_pct=surg.reduction_pct,
        attention_gain=attention_gain,
        health_gain=health_gain,
        dangling_calls_repaired=surg.dangling_calls_repaired,
        invariants_intact=surg.invariants_intact,
        cache_verdict=cache_verdict,
        break_even_turns=break_even,
        projected_net_cached_savings_usd=net_cached,
        verdict=verdict,
        summary=summary,
    )
