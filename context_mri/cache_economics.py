"""KV Prompt Cache Economics Engine: prefix stability, cache bust penalty, and break-even horizon.

Models the real-world tension between client-side context surgery and provider KV prompt caching
(Anthropic 1.25x cache write / 0.10x cache read; OpenAI 1.0x write / 0.10x-0.50x read).
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, Optional

from .models import (
    CacheEconomics,
    CacheModeLiteral,
    CacheVerdictLiteral,
    ContextBlock,
    MRIScanReport,
)
from .tokenizer import get_model_spec


def build_provider_native_config(
    report: MRIScanReport,
    *,
    model_name: str,
    break_even_turns: Optional[int],
    verdict: CacheVerdictLiteral,
) -> dict[str, Any]:
    """Emit copy-pasteable provider-native context management config aligned with cache stability."""
    spec = get_model_spec(model_name)
    if verdict == "CACHE_TRAP":
        action = "Preserve the prefix. Consider --cache-safe with pin_constraints_to_edges alone."
    elif verdict == "NO_OP":
        action = "No prompt change."
    elif verdict == "CACHE_SAFE_IMMEDIATE":
        action = "No rebuild surcharge. Check the projected input cost before applying."
    else:
        action = f"Rebuild cost is recovered after {break_even_turns} projected turns."
    trigger_tokens = max(24_000, min(int(spec.context_limit * 0.45), max(report.total_tokens, 32_000)))
    if spec.provider == "anthropic":
        return {
            "provider": "anthropic",
            "strategy": "server_side_context_editing_with_ephemeral_cache",
            "context_management": {
                "edits": [
                    {
                        "type": "clear_tool_uses_20250919",
                        "trigger": {"type": "input_tokens", "value": trigger_tokens},
                        "keep": {"type": "tool_uses", "value": 3},
                        "clear_at_least": {"type": "input_tokens", "value": 4000},
                    }
                ]
            },
            "cache_control_hint": "Place cache_control={'type': 'ephemeral'} on static system + tool schemas; avoid mutating block #0 mid-session.",
            "recommended_action": action,
            "break_even_turns": break_even_turns,
        }

    return {
        "provider": spec.provider,
        "strategy": "prefix_preserving_prompt_cache",
        "prompt_cache_key_hint": f"ctxmri:{report.session_id}:v1",
        "prefix_rule": "Keep system instructions + MCP tool definitions byte-identical at index 0; append recency reminders at tail.",
        "compaction_trigger_tokens": trigger_tokens,
        "recommended_action": action,
        "break_even_turns": break_even_turns,
    }


def _same_prompt_block(a: ContextBlock, b: ContextBlock) -> bool:
    """Ignore local IDs, diagnostic scores and other fields not sent to the model."""
    return a is b or (
        a.role == b.role and a.block_type == b.block_type and a.content == b.content
        and a.tokens == b.tokens and a.tool_call_id == b.tool_call_id and a.tool_name == b.tool_name
        and a.metadata.get("tool_input") == b.metadata.get("tool_input")
    )


def compute_cache_economics(
    report: MRIScanReport,
    *,
    applied_actions: list[str],
    block_dispositions: dict[int, str],
    cleaned_blocks: list[ContextBlock],
    primacy_mutated: bool,
    cache_mode: CacheModeLiteral = "standard",
    projected_turns: int = 10,
    assumed_cache_hit_rate: Optional[float] = None,
) -> CacheEconomics:
    """Estimate prefix rebuild cost from normalized blocks at the configured offline rates.

    Action names and disposition flags remain accepted for API compatibility. Only the
    resulting prompt determines the prefix, including edits made by direct SDK callers.
    """
    if projected_turns < 0:
        raise ValueError("projected_turns must be non-negative")
    spec = get_model_spec(report.model_name)
    observed = report.telemetry.observed_cache_hit_rate if report.telemetry.has_ground_truth else None
    telemetry_grounded = assumed_cache_hit_rate is None and observed is not None
    hit_rate = assumed_cache_hit_rate if assumed_cache_hit_rate is not None else observed
    if hit_rate is None:
        hit_rate = report.cache_hit_rate_effective
    hit_rate = max(0.0, min(1.0, float(hit_rate)))

    orig_tokens = report.total_tokens
    cleaned_tokens = sum(b.tokens for b in cleaned_blocks)
    tokens_saved = orig_tokens - cleaned_tokens

    first_mutated: Optional[int] = None
    preserved_prefix_tokens = 0
    for position, original in enumerate(report.blocks):
        if position == len(cleaned_blocks) or not _same_prompt_block(original, cleaned_blocks[position]):
            first_mutated = original.index
            break
        preserved_prefix_tokens += original.tokens

    # Tail appends never invalidate the original prompt. Tail deletions leave no suffix to rebuild.
    busted_prefix_tokens = cleaned_tokens - preserved_prefix_tokens if first_mutated is not None else 0
    prefix_preserved_pct = round(100 * preserved_prefix_tokens / orig_tokens, 2) if orig_tokens else 100.0

    # Keep decimal rates exact through payback and projection, even below one microdollar.
    hit = Decimal(str(hit_rate))
    in_rate = Decimal(str(spec.input_per_m))
    read_rate = Decimal(str(spec.cache_read_per_m))
    write_rate = Decimal(str(spec.effective_cache_write_per_m()))
    blended_rate = hit * read_rate + (1 - hit) * in_rate
    penalty = busted_prefix_tokens * hit * max(Decimal(0), write_rate - read_rate) / 1_000_000
    per_turn_uncached = tokens_saved * in_rate / 1_000_000
    per_turn_cached = tokens_saved * blended_rate / 1_000_000
    projected_uncached = per_turn_uncached * projected_turns
    projected_net_cached = per_turn_cached * projected_turns - (penalty if projected_turns else 0)

    break_even_turns: Optional[int] = 0
    verdict: CacheVerdictLiteral
    if first_mutated is None and len(cleaned_blocks) == len(report.blocks):
        verdict = "NO_OP"
        explanation = "上下文未变化，原始前缀完整保留。"
    elif not penalty:
        verdict = "CACHE_SAFE_IMMEDIATE"
        if first_mutated is None:
            reason = f"仅在尾部追加 {cleaned_tokens - orig_tokens:,} tokens，完整保留原始前缀"
        elif not busted_prefix_tokens:
            reason = f"仅删除尾部 {tokens_saved:,} tokens，保留原始前缀的 {prefix_preserved_pct:g}%"
        elif not hit:
            reason = "缓存命中率为 0%，按普通输入计费"
        else:
            reason = "缓存写入单价未高于读取单价"
        explanation = f"{reason}，无需摊销缓存重建成本。"
    else:
        explanation = f"从块 #{first_mutated} 起需重新处理 {busted_prefix_tokens:,} tokens，预计重建成本 ${penalty:.6g}。"
        if per_turn_cached <= 0:
            break_even_turns = None
            verdict = "CACHE_TRAP"
            explanation += "单轮输入费用未减少，无法回本。"
        else:
            break_even_turns = math.ceil(penalty / per_turn_cached)
            if break_even_turns > projected_turns:
                verdict = "CACHE_TRAP"
                explanation += f"需 {break_even_turns} 轮回本，超过预计的 {projected_turns} 轮。"
            else:
                verdict = "NET_WIN_FAST" if break_even_turns <= 3 else "AMORTIZES_IN_HORIZON"
                explanation += f"预计 {break_even_turns} 轮回本。"
        if verdict == "CACHE_TRAP":
            explanation += "建议优先保留前缀，必要时仅在尾部追加约束。"

    if verdict != "NO_OP":
        if projected_net_cached:
            direction = "节省" if projected_net_cached > 0 else "增加"
            explanation += f"预计 {projected_turns} 轮合计{direction} ${abs(projected_net_cached):.6g}。"
        else:
            explanation += f"预计 {projected_turns} 轮总费用不变。"

    return CacheEconomics(
        cache_mode=cache_mode,
        assumed_cache_hit_rate=hit_rate,
        telemetry_grounded=telemetry_grounded,
        first_mutated_block_index=first_mutated,
        preserved_prefix_tokens=preserved_prefix_tokens,
        busted_prefix_tokens=busted_prefix_tokens,
        prefix_preserved_pct=prefix_preserved_pct,
        cache_rebuild_penalty_usd=float(penalty),
        per_turn_uncached_savings_usd=float(per_turn_uncached),
        per_turn_cached_savings_usd=float(per_turn_cached),
        break_even_turns=break_even_turns,
        projected_turns=projected_turns,
        projected_uncached_savings_usd=float(projected_uncached),
        projected_net_cached_savings_usd=float(projected_net_cached),
        verdict=verdict,
        explanation=explanation,
        provider_native_config=build_provider_native_config(
            report,
            model_name=report.model_name,
            break_even_turns=break_even_turns,
            verdict=verdict,
        ),
    )
