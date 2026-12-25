"""KV Prompt Cache Economics Engine: prefix stability, cache bust penalty, and break-even horizon.

Models the real-world tension between client-side context surgery and provider KV prompt caching
(Anthropic 1.25x cache write / 0.10x cache read; OpenAI 1.0x write / 0.10x-0.50x read).
"""

from __future__ import annotations

import math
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
            "recommended_action": (
                "Prefer --cache-safe recency anchor until session crosses break-even threshold."
                if verdict == "CACHE_TRAP"
                else "Safe to apply surgery at this turn boundary."
            ),
            "break_even_turns": break_even_turns,
        }

    return {
        "provider": spec.provider,
        "strategy": "prefix_preserving_prompt_cache",
        "prompt_cache_key_hint": f"ctxmri:{report.session_id}:v1",
        "prefix_rule": "Keep system instructions + MCP tool definitions byte-identical at index 0; append recency reminders at tail.",
        "compaction_trigger_tokens": trigger_tokens,
        "recommended_action": (
            "Prefer --cache-safe recency anchor until session crosses break-even threshold."
            if verdict == "CACHE_TRAP"
            else "Safe to apply surgery at this turn boundary."
        ),
        "break_even_turns": break_even_turns,
    }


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
    """Compute exact KV cache invalidation cost, break-even turns, and net cached savings."""
    spec = get_model_spec(report.model_name)
    telemetry_grounded = bool(
        report.telemetry.has_ground_truth and report.telemetry.observed_cache_hit_rate is not None
    )
    if assumed_cache_hit_rate is not None:
        hit_rate = max(0.0, min(0.99, float(assumed_cache_hit_rate)))
    elif telemetry_grounded and report.telemetry.observed_cache_hit_rate is not None:
        hit_rate = max(0.10, min(0.99, float(report.telemetry.observed_cache_hit_rate)))
    else:
        hit_rate = report.cache_hit_rate_effective

    orig_tokens = report.total_tokens
    cleaned_tokens = sum(b.tokens for b in cleaned_blocks)
    tokens_saved = orig_tokens - cleaned_tokens

    if not applied_actions:
        return CacheEconomics(
            cache_mode=cache_mode,
            assumed_cache_hit_rate=round(hit_rate, 3),
            telemetry_grounded=telemetry_grounded,
            first_mutated_block_index=None,
            preserved_prefix_tokens=orig_tokens,
            busted_prefix_tokens=0,
            prefix_preserved_pct=100.0,
            cache_rebuild_penalty_usd=0.0,
            per_turn_uncached_savings_usd=0.0,
            per_turn_cached_savings_usd=0.0,
            break_even_turns=0,
            projected_turns=projected_turns,
            projected_uncached_savings_usd=0.0,
            projected_net_cached_savings_usd=0.0,
            verdict="NO_OP",
            explanation="未启用任何手术，原始 KV 前缀 100% 保持不变。",
            provider_native_config=build_provider_native_config(
                report, model_name=report.model_name, break_even_turns=0, verdict="NO_OP"
            ),
        )

    # Locate earliest mutated block in the original token stream
    first_mutated: Optional[int] = None
    if primacy_mutated:
        first_mutated = 0
    else:
        for blk in report.blocks:
            disp = block_dispositions.get(blk.index, "keep")
            if disp in {"excised", "collapsed", "trimmed"}:
                first_mutated = blk.index
                break

    if first_mutated is None:
        preserved_prefix_tokens = orig_tokens
        busted_prefix_tokens = 0
    else:
        preserved_prefix_tokens = sum(b.tokens for b in report.blocks if b.index < first_mutated)
        # Every surviving token at or after the earliest mutation must be re-prefilled & cached fresh
        busted_prefix_tokens = max(0, cleaned_tokens - preserved_prefix_tokens)

    prefix_preserved_pct = round(
        (preserved_prefix_tokens / orig_tokens) * 100.0, 2
    ) if orig_tokens > 0 else 100.0

    # Pricing rates ($ per 1M tokens)
    in_rate = spec.input_per_m
    read_rate = spec.cache_read_per_m
    write_rate = spec.effective_cache_write_per_m()

    # One-time incremental penalty of rebuilding warm cache on busted suffix tokens
    write_delta_per_m = max(0.0, write_rate - read_rate)
    cache_rebuild_penalty_usd = round((busted_prefix_tokens * hit_rate * write_delta_per_m) / 1_000_000.0, 6)

    # Blended steady-state per-token input rate under KV prompt caching
    blended_rate = hit_rate * read_rate + (1.0 - hit_rate) * in_rate
    per_turn_uncached_savings = round((tokens_saved * in_rate) / 1_000_000.0, 6)
    per_turn_cached_savings = round((tokens_saved * blended_rate) / 1_000_000.0, 6)

    projected_uncached = round(per_turn_uncached_savings * projected_turns, 6)
    projected_net_cached = round(per_turn_cached_savings * projected_turns - cache_rebuild_penalty_usd, 6)

    if busted_prefix_tokens == 0:
        break_even_turns: Optional[int] = 0
        verdict: CacheVerdictLiteral = "CACHE_SAFE_IMMEDIATE"
        explanation = (
            f"前缀 100% 保活（零 KV 缓存击穿，仅尾部追加锚点），无需摊销重写成本；"
            f"按 {hit_rate * 100:.0f}% 缓存命中率计，{projected_turns} 轮净变化 ${projected_net_cached:+.4f}。"
        )
    elif per_turn_cached_savings <= 0:
        break_even_turns = None
        verdict = "CACHE_TRAP"
        explanation = (
            f"缓存陷阱告警：改动块 #{first_mutated} 击穿 {busted_prefix_tokens:,} tokens 热缓存"
            f"（单次重写罚金 ${cache_rebuild_penalty_usd:.4f}），且手术后单轮 Token 未净减少，无法回本。"
            f"建议切换 --cache-safe 模式。"
        )
    else:
        break_even_turns = max(1, int(math.ceil(cache_rebuild_penalty_usd / per_turn_cached_savings)))
        if break_even_turns <= 3:
            verdict = "NET_WIN_FAST"
            explanation = (
                f"快速回本：改动块 #{first_mutated} 击穿 {busted_prefix_tokens:,} tokens 热缓存"
                f"（重写代价 ${cache_rebuild_penalty_usd:.4f}），仅需 {break_even_turns} 轮即可回本；"
                f"在 {hit_rate * 100:.0f}% 缓存命中率下 {projected_turns} 轮净省 ${projected_net_cached:.4f}"
                f"（未计缓存时虚高估值为 ${projected_uncached:.4f}）。"
            )
        elif break_even_turns <= projected_turns:
            verdict = "AMORTIZES_IN_HORIZON"
            explanation = (
                f"中长程回本：改动块 #{first_mutated} 导致 {busted_prefix_tokens:,} tokens 缓存重建"
                f"（${cache_rebuild_penalty_usd:.4f}），需连续再聊 {break_even_turns} 轮才回本；"
                f"{projected_turns} 轮净省 ${projected_net_cached:.4f}。"
            )
        else:
            verdict = "CACHE_TRAP"
            explanation = (
                f"缓存陷阱告警：改动块 #{first_mutated} 击穿 {busted_prefix_tokens:,} tokens 热缓存"
                f"（重写代价 ${cache_rebuild_penalty_usd:.4f}），需 {break_even_turns} 轮才能回本，"
                f"超过剩余预计 {projected_turns} 轮（净亏 ${projected_net_cached:.4f}）；建议开启 --cache-safe 或等自然压缩窗口。"
            )

    return CacheEconomics(
        cache_mode=cache_mode,
        assumed_cache_hit_rate=round(hit_rate, 3),
        telemetry_grounded=telemetry_grounded,
        first_mutated_block_index=first_mutated,
        preserved_prefix_tokens=preserved_prefix_tokens,
        busted_prefix_tokens=busted_prefix_tokens,
        prefix_preserved_pct=prefix_preserved_pct,
        cache_rebuild_penalty_usd=cache_rebuild_penalty_usd,
        per_turn_uncached_savings_usd=per_turn_uncached_savings,
        per_turn_cached_savings_usd=per_turn_cached_savings,
        break_even_turns=break_even_turns,
        projected_turns=projected_turns,
        projected_uncached_savings_usd=projected_uncached,
        projected_net_cached_savings_usd=projected_net_cached,
        verdict=verdict,
        explanation=explanation,
        provider_native_config=build_provider_native_config(
            report,
            model_name=report.model_name,
            break_even_turns=break_even_turns,
            verdict=verdict,
        ),
    )
