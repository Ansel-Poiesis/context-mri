"""KV Prompt Cache Economics Engine 4.0: 2026 Multi-Provider Cache Physics (Exact Decimal).

Models the real-world economics between client-side context surgery and provider KV prompt caching:
- OpenAI: 1,024-token minimum cacheable prefix & 128-token prefix stride quantization
- Anthropic: 5m ephemeral (1.25x write) vs 1h TTL (2.0x write) break-even + up to 4 cache_control breakpoints
- Google Gemini: Explicit hourly cache storage cost vs Implicit zero-storage caching
- DeepSeek: 0-token minimum prefix with 90% disk KV read discount (0.10x input)
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
import math
from typing import Any, Optional

from .models import (
    CacheEconomics,
    CacheModeLiteral,
    CacheTTLTierLiteral,
    CacheVerdictLiteral,
    ContextBlock,
    MRIScanReport,
)
from .tokenizer import ModelSpec, get_model_spec

_ONE_MILLION = Decimal(1_000_000)


def _provider_cache_defaults(spec: ModelSpec) -> tuple[int, int, int, Decimal, Decimal]:
    """Return `(min_cacheable, stride, max_breakpoints, write_1h_per_m, storage_per_m_hr)`.

    Uses safe `getattr` reads so Track 2A-2 runs identically both standalone and merged with
    Track 2A-1 `ModelSpec` extensions.
    """
    provider = getattr(spec, "provider", "openai")
    name_low = spec.name.lower()

    if provider == "openai":
        default_min = 1024
        default_stride = 128
        default_bp = 1
        default_w1h = spec.effective_cache_write_per_m()
        default_storage = 0.0
    elif provider == "anthropic":
        default_min = 1024
        default_stride = 1
        default_bp = 4
        default_w1h = round(spec.input_per_m * 2.0, 6)
        default_storage = 0.0
    elif provider == "gemini":
        default_min = 2048 if "pro" in name_low else 1024
        default_stride = 1
        default_bp = 1
        default_w1h = spec.effective_cache_write_per_m()
        default_storage = 4.50 if "pro" in name_low else 1.00
    elif provider == "deepseek":
        default_min = 0
        default_stride = 1
        default_bp = 1
        default_w1h = spec.effective_cache_write_per_m()
        default_storage = 0.0
    else:
        default_min = 0
        default_stride = 1
        default_bp = 1
        default_w1h = spec.effective_cache_write_per_m()
        default_storage = 0.0

    min_tok = int(getattr(spec, "min_cacheable_tokens", default_min))
    stride = max(1, int(getattr(spec, "prefix_stride_tokens", default_stride)))
    max_bp = max(1, int(getattr(spec, "max_cache_breakpoints", default_bp)))
    raw_w1h = getattr(spec, "cache_write_1h_per_m", 0.0)
    write_1h = Decimal(str(raw_w1h if raw_w1h and raw_w1h > 0 else default_w1h))
    raw_storage = getattr(spec, "cache_storage_per_m_hr", None)
    storage = Decimal(str(default_storage if raw_storage is None else raw_storage))
    return min_tok, stride, max_bp, write_1h, storage


def _parse_iso_timestamp(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    s = ts.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def _compute_inter_turn_gaps_seconds(blocks: list[ContextBlock]) -> list[float]:
    """Extract sorted positive inter-turn elapsed seconds from block timestamps."""
    ts_by_turn: dict[int, datetime] = {}
    for blk in blocks:
        dt = _parse_iso_timestamp(blk.timestamp)
        if dt is None:
            continue
        prev = ts_by_turn.get(blk.turn_index)
        if prev is None or dt > prev:
            ts_by_turn[blk.turn_index] = dt
    if len(ts_by_turn) < 2:
        return []
    ordered = [ts_by_turn[t] for t in sorted(ts_by_turn.keys())]
    gaps: list[float] = []
    for a, b in zip(ordered, ordered[1:]):
        try:
            delta = (b - a).total_seconds()
        except TypeError:
            # Handle mixed naive/aware timestamps gracefully
            delta = (b.replace(tzinfo=None) - a.replace(tzinfo=None)).total_seconds()
        if delta > 0:
            gaps.append(delta)
    return gaps


def _quantize_prefix_tokens(tokens: int, *, min_cacheable: int, stride: int) -> int:
    """Apply provider minimum-prefix and stride quantization (e.g., OpenAI 1024 + 128*k)."""
    if tokens <= 0:
        return 0
    if min_cacheable > 0 and tokens < min_cacheable:
        return 0
    if stride <= 1:
        return tokens
    base = min_cacheable if min_cacheable > 0 else 0
    return ((tokens - base) // stride) * stride + base


def build_provider_native_config(
    report: MRIScanReport,
    *,
    model_name: str,
    break_even_turns: Optional[int],
    verdict: CacheVerdictLiteral,
    ttl_tier: CacheTTLTierLiteral = "auto",
    ttl_recommendation: str = "",
) -> dict[str, Any]:
    """Emit copy-pasteable provider-native context management config aligned with cache stability."""
    spec = get_model_spec(model_name)
    min_tok, stride, max_bp, _write_1h, _storage = _provider_cache_defaults(spec)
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
        effective_ttl = (
            "1h"
            if (ttl_tier == "1h" or (ttl_tier == "auto" and "TTL_1H_WINS" in ttl_recommendation))
            else "5m"
        )
        cc_marker: dict[str, Any] = {"type": "ephemeral"}
        if effective_ttl == "1h":
            cc_marker["ttl"] = "1h"
        breakpoints: list[dict[str, Any]] = [
            {"slot": 1, "layer": "tools", "placement": "last_tool_definition", "cache_control": dict(cc_marker)},
            {"slot": 2, "layer": "system", "placement": "last_system_block", "cache_control": dict(cc_marker)},
            {"slot": 3, "layer": "messages", "placement": "stable_history_checkpoint", "cache_control": dict(cc_marker)},
            {"slot": 4, "layer": "messages", "placement": "latest_tool_result_turn", "cache_control": dict(cc_marker)},
        ][:max_bp]
        return {
            "provider": "anthropic",
            "strategy": "server_side_context_editing_with_ephemeral_cache",
            "ttl": effective_ttl,
            "max_cache_breakpoints": max_bp,
            "cache_hierarchy": ["tools", "system", "messages"],
            "cache_breakpoints": breakpoints,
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
            "cache_control_hint": (
                f"Place up to {max_bp} cache_control={cc_marker} breakpoints in tools -> system -> messages order; "
                "avoid mutating block #0 mid-session."
            ),
            "recommended_action": action,
            "break_even_turns": break_even_turns,
        }

    if spec.provider == "gemini":
        prefer_explicit = ttl_tier == "explicit" or (ttl_tier == "auto" and "EXPLICIT_WINS" in ttl_recommendation)
        return {
            "provider": "gemini",
            "strategy": "explicit_cached_content" if prefer_explicit else "implicit_prefix_caching",
            "caching_mode": "explicit" if prefer_explicit else "implicit",
            "min_cacheable_tokens": min_tok,
            "compaction_trigger_tokens": trigger_tokens,
            "recommended_action": action,
            "break_even_turns": break_even_turns,
        }

    return {
        "provider": spec.provider,
        "strategy": "prefix_preserving_prompt_cache",
        "prompt_cache_key_hint": f"ctxmri:{report.session_id}:v1",
        "min_cacheable_tokens": min_tok,
        "prefix_stride_tokens": stride,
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
    ttl_tier: CacheTTLTierLiteral = "auto",
    cache_ttl_hours: float = 1.0,
    enforce_provider_quantization: bool = False,
) -> CacheEconomics:
    """Estimate prefix rebuild cost from normalized blocks using exact Decimal arithmetic.

    Action names and disposition flags remain accepted for API compatibility. Only the
    resulting prompt determines the prefix, including edits made by direct SDK callers.
    """
    if projected_turns < 0:
        raise ValueError("projected_turns must be non-negative")
    if assumed_cache_hit_rate is not None and not math.isfinite(float(assumed_cache_hit_rate)):
        raise ValueError("assumed_cache_hit_rate must be finite")
    if not math.isfinite(float(cache_ttl_hours)) or float(cache_ttl_hours) < 0:
        raise ValueError("cache_ttl_hours must be finite and non-negative")

    spec = get_model_spec(report.model_name)
    min_tok, stride, _max_bp, write_1h_rate, storage_per_m_hr = _provider_cache_defaults(spec)

    observed = report.telemetry.observed_cache_hit_rate if report.telemetry.has_ground_truth else None
    telemetry_grounded = assumed_cache_hit_rate is None and observed is not None
    raw_hit = assumed_cache_hit_rate if assumed_cache_hit_rate is not None else observed
    if raw_hit is None:
        raw_hit = report.cache_hit_rate_effective
    if not math.isfinite(float(raw_hit)):
        raise ValueError("assumed_cache_hit_rate must be finite")
    hit_rate = max(0.0, min(1.0, float(raw_hit)))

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
    raw_busted_tokens = cleaned_tokens - preserved_prefix_tokens if first_mutated is not None else 0
    if enforce_provider_quantization and raw_busted_tokens > 0 and spec.provider in {"openai", "anthropic", "gemini"}:
        eff_stride = stride if spec.provider == "openai" else 1
        quantized_total = _quantize_prefix_tokens(
            cleaned_tokens,
            min_cacheable=min_tok,
            stride=eff_stride,
        )
        quantized_preserved = _quantize_prefix_tokens(
            preserved_prefix_tokens,
            min_cacheable=min_tok,
            stride=eff_stride,
        )
        busted_prefix_tokens = max(0, quantized_total - quantized_preserved)
    else:
        busted_prefix_tokens = raw_busted_tokens

    prefix_preserved_pct = round(100 * preserved_prefix_tokens / orig_tokens, 2) if orig_tokens else 100.0

    # Keep decimal rates exact through payback and projection, even below one microdollar.
    hit = Decimal(str(hit_rate))
    in_rate = Decimal(str(spec.input_per_m))
    read_rate = Decimal(str(spec.cache_read_per_m))
    write_5m_rate = Decimal(str(spec.effective_cache_write_per_m()))

    # Provider-specific 2026 rate physics
    if spec.provider == "deepseek":
        # DeepSeek automatic disk KV cache: 0-token minimum prefix, 90% read discount (0.10x input)
        read_rate = min(read_rate, in_rate * Decimal("0.10"))
        write_rate = in_rate
    elif spec.provider == "anthropic":
        write_rate = write_1h_rate if ttl_tier == "1h" else write_5m_rate
    else:
        write_rate = write_5m_rate

    # Compute provider TTL / storage economics & recommendations
    ttl_recommendation = ""
    storage_cost = Decimal(0)
    if spec.provider == "anthropic":
        gaps = _compute_inter_turn_gaps_seconds(report.blocks)
        if gaps:
            max_gap = max(gaps)
            expired_5m_gaps = sum(1 for g in gaps if 300.0 < g <= 3600.0)
            extra_write_1h = max(Decimal(0), write_1h_rate - write_5m_rate)
            single_5m_rebuild = max(Decimal(0), write_5m_rate - read_rate)
            if expired_5m_gaps > 0 and single_5m_rebuild * expired_5m_gaps > extra_write_1h:
                ttl_recommendation = (
                    f"TTL_1H_WINS: observed {expired_5m_gaps} inter-turn gap(s) > 5m "
                    f"(max {int(max_gap)}s); 1h TTL (${write_1h_rate}/M) beats repeated 5m rebuilds (${write_5m_rate}/M)."
                )
            else:
                ttl_recommendation = (
                    f"TTL_5M_WINS: max inter-turn gap {int(max_gap)}s stays within 5m ephemeral window "
                    f"(${write_5m_rate}/M vs 1h ${write_1h_rate}/M)."
                )
        else:
            ttl_recommendation = (
                "TTL_1H_ACTIVE: using 1h ephemeral write rate (2.0x input)."
                if ttl_tier == "1h"
                else "TTL_5M_DEFAULT: 5m ephemeral (1.25x) for active loops (<5m gap); upgrade to 1h (2.0x) if turn pauses exceed 5m."
            )
    elif spec.provider == "gemini":
        ttl_hours_dec = Decimal(str(cache_ttl_hours))
        cached_volume = cleaned_tokens if cleaned_tokens > 0 else orig_tokens
        explicit_storage = Decimal(cached_volume) * storage_per_m_hr * ttl_hours_dec / _ONE_MILLION
        if ttl_tier != "implicit":
            storage_cost = explicit_storage
        # Compare explicit guaranteed-hit savings against explicit hourly storage fee
        implicit_miss_cost = (
            Decimal(cached_volume)
            * (Decimal(1) - hit)
            * max(Decimal(0), in_rate - read_rate)
            * Decimal(max(1, projected_turns))
            / _ONE_MILLION
        )
        if explicit_storage > 0 and implicit_miss_cost > explicit_storage:
            ttl_recommendation = (
                f"EXPLICIT_WINS: explicit cache storage ${explicit_storage:.6g} ({cache_ttl_hours:g}h) "
                f"< implicit miss cost ${implicit_miss_cost:.6g} over {max(1, projected_turns)} turns."
            )
        else:
            ttl_recommendation = (
                f"IMPLICIT_WINS: zero-storage implicit caching beats explicit storage "
                f"${explicit_storage:.6g} ({cache_ttl_hours:g}h) at {hit_rate * 100:.0f}% hit rate."
            )
    elif spec.provider == "openai":
        ttl_recommendation = (
            f"OPENAI_PREFIX_QUANTIZED: min={min_tok:,} tok, stride={stride} tok "
            f"(raw_busted={raw_busted_tokens:,} -> effective={busted_prefix_tokens:,})."
            if enforce_provider_quantization
            else f"OPENAI_AUTO: automatic prefix caching activates at >={min_tok:,} tokens in {stride}-token increments."
        )
    elif spec.provider == "deepseek":
        ttl_recommendation = "DEEPSEEK_DISK_KV: 0-token minimum prefix, 90% disk KV read discount (0.10x input)."

    blended_rate = hit * read_rate + (Decimal(1) - hit) * in_rate
    penalty = Decimal(busted_prefix_tokens) * hit * max(Decimal(0), write_rate - read_rate) / _ONE_MILLION
    per_turn_uncached = Decimal(tokens_saved) * in_rate / _ONE_MILLION
    per_turn_cached = Decimal(tokens_saved) * blended_rate / _ONE_MILLION
    projected_uncached = per_turn_uncached * projected_turns
    explicit_storage_deduction = storage_cost if (spec.provider == "gemini" and ttl_tier == "explicit") else Decimal(0)
    projected_net_cached = (
        per_turn_cached * projected_turns
        - (penalty if projected_turns else Decimal(0))
        - (explicit_storage_deduction if projected_turns else Decimal(0))
    )

    break_even_turns: Optional[int] = 0
    verdict: CacheVerdictLiteral
    if first_mutated is None and len(cleaned_blocks) == len(report.blocks):
        verdict = "NO_OP"
        explanation = "上下文未变化，原始前缀完整保留。"
    elif not penalty:
        verdict = "CACHE_SAFE_IMMEDIATE"
        if first_mutated is None:
            reason = f"仅在尾部追加 {cleaned_tokens - orig_tokens:,} tokens，完整保留原始前缀"
        elif not raw_busted_tokens:
            reason = f"仅删除尾部 {tokens_saved:,} tokens，保留原始前缀的 {prefix_preserved_pct:g}%"
        elif enforce_provider_quantization and raw_busted_tokens > 0 and busted_prefix_tokens == 0:
            if cleaned_tokens < min_tok:
                reason = (
                    f"清理后总提示词 {cleaned_tokens:,} tokens 低于 {spec.provider} 最小可缓存阈值 "
                    f"{min_tok:,} tokens，未触发实际 KV 缓存击穿"
                )
            else:
                reason = (
                    f"受影响尾部 {raw_busted_tokens:,} tokens 落在 {spec.provider} {stride}-token 步长未缓存余量内，"
                    "未触发实际 KV 缓存击穿"
                )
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
                if projected_turns == 0:
                    explanation += f"需 {break_even_turns} 轮回本，剩余 0 轮，无法摊薄前缀重建成本。"
                else:
                    explanation += f"需 {break_even_turns} 轮回本，超过预计的 {projected_turns} 轮。"
            else:
                verdict = "NET_WIN_FAST" if break_even_turns <= 3 else "AMORTIZES_IN_HORIZON"
                explanation += f"预计 {break_even_turns} 轮回本。"
        if verdict == "CACHE_TRAP":
            explanation += "建议优先保留前缀，必要时仅在尾部追加约束。"

    if verdict != "NO_OP":
        if projected_turns == 0:
            explanation += "剩余 0 轮无后续调用，总费用增量 $0。"
        elif projected_net_cached:
            direction = "节省" if projected_net_cached > 0 else "增加"
            explanation += f"预计 {projected_turns} 轮合计{direction} ${abs(projected_net_cached):.6g}。"
        else:
            explanation += f"预计 {projected_turns} 轮总费用不变。"

    return CacheEconomics(
        cache_mode=cache_mode,
        ttl_tier=ttl_tier,
        assumed_cache_hit_rate=hit_rate,
        telemetry_grounded=telemetry_grounded,
        first_mutated_block_index=first_mutated,
        preserved_prefix_tokens=preserved_prefix_tokens,
        busted_prefix_tokens=busted_prefix_tokens,
        prefix_preserved_pct=prefix_preserved_pct,
        min_cacheable_tokens=min_tok,
        prefix_stride_tokens=stride,
        cache_rebuild_penalty_usd=float(penalty),
        storage_cost_usd=float(storage_cost),
        per_turn_uncached_savings_usd=float(per_turn_uncached),
        per_turn_cached_savings_usd=float(per_turn_cached),
        break_even_turns=break_even_turns,
        projected_turns=projected_turns,
        projected_uncached_savings_usd=float(projected_uncached),
        projected_net_cached_savings_usd=float(projected_net_cached),
        verdict=verdict,
        explanation=explanation,
        ttl_recommendation=ttl_recommendation,
        cache_cliffs=list(report.cache_cliffs),
        provider_native_config=build_provider_native_config(
            report,
            model_name=report.model_name,
            break_even_turns=break_even_turns,
            verdict=verdict,
            ttl_tier=ttl_tier,
            ttl_recommendation=ttl_recommendation,
        ),
    )
