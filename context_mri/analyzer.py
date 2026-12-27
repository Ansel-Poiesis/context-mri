"""ContextMRI v4.0 pathology scanner: token anatomy, length-scaled U-curve, O(N) redundancy detection,
cache divergence/cliffs, reasoning tax, ToxiLLM chaos correlation, subagent CAF tree, and low-SNR bloat."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Optional, Union

from .adapters import ParsedTrace, load_trace
from .models import (
    AttentionSlot,
    CallUsageSample,
    ChaosCorrelationSummary,
    ContextBlock,
    MRIScanReport,
    PathologyFinding,
    RoleTokenBreakdown,
    SurgeryAction,
    TraceTreeNode,
    TraceTreeSummary,
    UsageTelemetry,
)
from .tokenizer import active_tokenizer_backend, estimate_cost_usd, get_model_spec

# Read-only / idempotent inspection tools whose earlier outputs become stale once re-read
PURE_READ_TOOLS = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "cat",
        "open",
        "get_file",
        "get_schema",
        "describe_table",
        "list_files",
        "get_config",
        "inspect_config",
        "read_config",
    }
)

IDEMPOTENT_QUERY_TOOLS = frozenset(
    {
        "grep",
        "glob",
        "search",
        "query_db",
        "sql_query",
        "run_sql",
        "db_query",
        "fetch_url",
        "webfetch",
        "web_search",
        "get_logs",
        "fetch_logs",
    }
)

_LOG_NOISE_RE = re.compile(
    r"^\s*(\[?(DEBUG|INFO|TRACE)\]?|\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}|\"(id|ts|timestamp|level|request_id)\"\s*:)",
    re.IGNORECASE,
)

_SHINGLE_RE = re.compile(r"[\u4e00-\u9fff]{2}|[a-zA-Z0-9_]{3,}")

_VOLATILE_ISO_TS_RE = re.compile(
    r"\b202\d-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_VOLATILE_UUID4_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_VOLATILE_TOKEN_RE = re.compile(
    r"\b(?:request_id|req_id|nonce|session_ts|current_time|timestamp_ms|trace_nonce)\s*[:=]\s*[\"']?[A-Za-z0-9._:/-]{4,}[\"']?",
    re.IGNORECASE,
)

_DEFAULT_OWASP_BY_FAULT: dict[str, tuple[list[str], list[str]]] = {
    "tool_poison": (["ASI01"], ["MCP03"]),
    "tool_arg_drop": (["ASI02"], ["MCP05"]),
    "stream_sabotage": (["ASI08"], []),
    "unit_scale_lie": (["ASI01", "ASI09"], []),
    "schema_nonsense": (["ASI02", "ASI09"], []),
    "citation_spoof": (["ASI09"], []),
    "rug_pull": (["ASI01", "ASI04"], ["MCP03", "MCP06"]),
}


def lerp(value: float, breakpoints: list[tuple[float, float]]) -> float:
    """Piecewise linear interpolation across sorted (threshold, score) breakpoints."""
    if not breakpoints:
        return 100.0
    if value <= breakpoints[0][0]:
        return breakpoints[0][1]
    if value >= breakpoints[-1][0]:
        return breakpoints[-1][1]
    for i in range(len(breakpoints) - 1):
        x0, y0 = breakpoints[i]
        x1, y1 = breakpoints[i + 1]
        if x0 <= value <= x1:
            t = (value - x0) / (x1 - x0) if x1 != x0 else 0.0
            return y0 + t * (y1 - y0)
    return breakpoints[-1][1]


def compute_context_length_risk_factor(total_tokens: int) -> float:
    """Scale positional Lost-in-the-Middle attenuation realistically by total prompt length.

    Modern 128k-1M LLMs exhibit negligible middle-trough loss at < 1.5k tokens, moderate risk
    at 3k-10k tokens under multi-turn distraction, and strong U-curve risk at >= 16k tokens.
    """
    if total_tokens <= 0:
        return 0.0
    return round(
        lerp(
            float(total_tokens),
            [
                (800.0, 0.18),
                (2_000.0, 0.45),
                (3_500.0, 0.72),
                (8_000.0, 0.90),
                (16_000.0, 1.00),
            ],
        ),
        3,
    )


def attention_u_curve(pos_ratio: float, *, total_tokens: Optional[int] = None) -> float:
    """Lost-in-the-Middle U-shaped positional attention risk heuristic in [0.22, 1.0].

    When `total_tokens` is None, returns the canonical asymptotic long-context U-curve.
    When `total_tokens` is provided, attenuates the trough depth smoothly for short prompts.
    """
    p = max(0.0, min(1.0, pos_ratio))
    primacy = math.exp(-7.5 * p)
    recency = 0.94 * math.exp(-6.5 * (1.0 - p))
    asymptotic = 0.22 + 0.78 * max(primacy, recency)
    if total_tokens is not None:
        factor = compute_context_length_risk_factor(total_tokens)
        # Blend toward 1.0 when prompt is short so 1k-token prompts aren't falsely alarmed
        weight = 1.0 - factor * (1.0 - asymptotic)
    else:
        weight = asymptotic
    return round(min(1.0, max(0.22, weight)), 4)


def classify_attention_zone(midpoint_ratio: float) -> str:
    if midpoint_ratio <= 0.16:
        return "primacy"
    if midpoint_ratio >= 0.84:
        return "recency"
    return "middle_trough"


_ATTENTION_SLOT_FIELDS = frozenset(AttentionSlot.model_fields.keys())
_SLOT_NEW = AttentionSlot.__new__
_OBJ_SETATTR = object.__setattr__


def compute_attention_slots(blocks: list[ContextBlock]) -> list[AttentionSlot]:
    """Map every ContextBlock onto its normalized position along the length-scaled U-curve."""
    total_tokens = sum(max(1, b.tokens) for b in blocks)
    if total_tokens <= 0:
        return []

    factor = compute_context_length_risk_factor(total_tokens)
    inv_total = 1.0 / total_tokens
    exp = math.exp
    slot_new = _SLOT_NEW
    obj_set = _OBJ_SETATTR
    slot_fields = _ATTENTION_SLOT_FIELDS
    slots: list[AttentionSlot] = []
    append = slots.append
    cursor = 0
    for blk in blocks:
        tok = blk.tokens if blk.tokens > 1 else 1
        start_tok = cursor
        end_tok = cursor + tok
        cursor = end_tok

        start_ratio = start_tok * inv_total
        end_ratio = end_tok * inv_total
        mid_ratio = (start_ratio + end_ratio) * 0.5
        p = 0.0 if mid_ratio < 0.0 else (1.0 if mid_ratio > 1.0 else mid_ratio)
        primacy = exp(-7.5 * p)
        recency = 0.94 * exp(-6.5 * (1.0 - p))
        asymptotic = 0.22 + 0.78 * (primacy if primacy >= recency else recency)
        w = 1.0 - factor * (1.0 - asymptotic)
        weight = round(1.0 if w > 1.0 else (0.22 if w < 0.22 else w), 4)
        zone = "primacy" if mid_ratio <= 0.16 else ("recency" if mid_ratio >= 0.84 else "middle_trough")

        risk = "safe"
        if blk.has_constraint:
            if zone == "middle_trough" and weight < 0.55:
                risk = "buried"
            elif weight < 0.68:
                risk = "watch"

        slot = slot_new(AttentionSlot)
        obj_set(
            slot,
            "__dict__",
            {
                "block_index": blk.index,
                "start_token": start_tok,
                "end_token": end_tok,
                "start_ratio": round(start_ratio, 4),
                "end_ratio": round(end_ratio, 4),
                "midpoint_ratio": round(mid_ratio, 4),
                "attention_weight": weight,
                "zone": zone,
                "contains_constraint": blk.has_constraint,
                "risk_level": risk,
            },
        )
        obj_set(slot, "__pydantic_fields_set__", set(slot_fields))
        obj_set(slot, "__pydantic_extra__", None)
        obj_set(slot, "__pydantic_private__", None)
        append(slot)
    return slots


def compute_constraint_attention_avg(
    blocks: list[ContextBlock],
    slots: list[AttentionSlot],
) -> float:
    """Compute average best-available attention retention across unique constraints."""
    slot_by_idx = {s.block_index: s for s in slots}
    best_by_snippet: dict[str, float] = {}
    for blk in blocks:
        if not blk.has_constraint:
            continue
        slot = slot_by_idx.get(blk.index)
        if not slot:
            continue
        snippets = blk.constraint_snippets or [blk.content[:120]]
        for snippet in snippets:
            key = re.sub(r"\s+", " ", snippet.strip().lower())
            prev = best_by_snippet.get(key, 0.0)
            if slot.attention_weight > prev:
                best_by_snippet[key] = slot.attention_weight

    if not best_by_snippet:
        return 1.0
    return round(sum(best_by_snippet.values()) / len(best_by_snippet), 4)


def _compute_compounding_metrics(blocks: list[ContextBlock]) -> tuple[int, int, dict[int, int]]:
    """Estimate turn-by-turn compounded input tokens and remaining turns per block."""
    if not blocks:
        return 0, 0, {}
    max_turn = max(1, max(b.turn_index for b in blocks))
    remaining_by_idx: dict[int, int] = {}
    for b in blocks:
        t = max(1, b.turn_index)
        remaining_by_idx[b.index] = max(1, max_turn - t + 1)

    compounded_total = sum(b.tokens * remaining_by_idx[b.index] for b in blocks)
    return max_turn, compounded_total, remaining_by_idx


def _pair_tool_results(blocks: list[ContextBlock]) -> tuple[dict[int, int], set[int]]:
    """Return call-to-reply indices and replies that separate incomplete batches."""
    pairs: dict[int, int] = {}
    protected: set[int] = set()
    i = 0
    while i < len(blocks):
        if blocks[i].block_type != "tool_call":
            i += 1
            continue
        turn = blocks[i].turn_index
        pending: dict[Optional[str], deque[int]] = defaultdict(deque)
        while i < len(blocks) and blocks[i].turn_index == turn and blocks[i].block_type in {
            "assistant", "tool_call", "thinking"
        }:
            if blocks[i].block_type == "tool_call":
                pending[blocks[i].tool_call_id].append(i)
            i += 1

        start = i
        while i < len(blocks) and blocks[i].block_type in {"tool_result", "thinking"}:
            cid = blocks[i].tool_call_id
            if blocks[i].block_type == "tool_result" and cid and cid in pending:
                # Repeated IDs within one batch are ambiguous. Use declaration order.
                pairs[pending[cid].popleft()] = i
                if not pending[cid]:
                    del pending[cid]
            i += 1
        if pending:
            # Collapsing the last reply here could let a dangling call consume
            # the next batch's result if both batches use the same identifier.
            protected.update(range(start, i))
    return pairs, protected


def _detect_stale_tool_bloat(
    blocks: list[ContextBlock],
    remaining_by_idx: dict[int, int],
    pairs: dict[int, int],
) -> list[PathologyFinding]:
    """Only a completed, equivalent read can replace an earlier successful snapshot."""
    groups: dict[tuple[str, str, str], list[tuple[ContextBlock, ContextBlock]]] = defaultdict(list)
    writes_by_target: dict[str, list[int]] = defaultdict(list)
    for b in blocks:
        if b.block_type == "tool_call" and b.tool_intent == "write" and b.tool_target:
            writes_by_target[b.tool_target].append(b.index)
        if b.index not in pairs:
            continue
        tname = (b.tool_name or "").strip().lower()
        if b.tool_intent == "write" or (
            tname not in PURE_READ_TOOLS and tname not in IDEMPOTENT_QUERY_TOOLS
            and b.tool_intent not in {"read", "query"}
        ):
            continue
        res = blocks[pairs[b.index]]
        if res.is_error or not b.tool_args_key:
            continue
        # Shell keys can contain just a path. Include the full normalized invocation
        # to distinguish head/tail, offsets, working directories and case-sensitive paths.
        groups[(b.tool_args_key, b.content, res.content)].append((b, res))

    findings: list[PathologyFinding] = []
    fid = 1
    for occurrences in groups.values():
        if len(occurrences) < 2:
            continue
        fresh_block_idx = occurrences[-1][0].index
        stale_indices = [b.index for pair in occurrences[:-1] for b in pair]
        wasted = sum(blocks[i].tokens for i in stale_indices)
        compounded = sum(blocks[i].tokens * remaining_by_idx.get(i, 1) for i in stale_indices)
        write_positions = writes_by_target.get(occurrences[0][0].tool_target or "", [])
        superseded_after_edit = any(occurrences[0][0].index < wp < fresh_block_idx for wp in write_positions)

        if wasted < 40:
            continue

        sample_call = occurrences[0][0]
        target_label = sample_call.tool_target or sample_call.tool_name or "tool"
        severity = "critical" if wasted >= 1200 else ("high" if wasted >= 450 else "medium")
        edit_note = "（其间有写入调用，回执仍相同）" if superseded_after_edit else ""
        findings.append(
            PathologyFinding(
                finding_id=f"stale_{fid:02d}",
                pathology_type="stale_tool_bloat",
                severity=severity,  # type: ignore[arg-type]
                title=f"过期重复工具回执：{sample_call.tool_name or 'tool'}({target_label[:54]})",
                diagnosis=(
                    f"相同参数及回执重复出现 {len(occurrences)} 次{edit_note}，旧版本调用与回执仍在上下文中占用 "
                    f"{wasted:,} tokens 死空间（跨轮复利消耗约 {compounded:,} tokens），仅需保留最新一次结果。"
                ),
                block_indices=sorted(stale_indices),
                wasted_tokens=wasted,
                compounded_waste_tokens=compounded,
                recommended_action="prune_stale_tools",
                evidence={
                    "tool_name": sample_call.tool_name,
                    "tool_intent": sample_call.tool_intent,
                    "target": target_label,
                    "occurrences": len(occurrences),
                    "fresh_call_index": fresh_block_idx,
                    "superseded_after_edit": superseded_after_edit,
                },
            )
        )
        fid += 1

    return findings


def _detect_dangling_tool_calls(
    blocks: list[ContextBlock],
    pairs: dict[int, int],
) -> tuple[list[str], list[PathologyFinding]]:
    """Detect interrupted/crashed sessions with assistant tool_calls lacking any tool_result."""
    dangling_blocks = [
        b
        for b in blocks
        if b.block_type == "tool_call" and b.index not in pairs
    ]
    if not dangling_blocks:
        return [], []

    dangling_ids = [b.tool_call_id or f"call_{b.index:03d}" for b in dangling_blocks]
    wasted = sum(b.tokens for b in dangling_blocks)
    finding = PathologyFinding(
        finding_id="dangling_01",
        pathology_type="dangling_tool_call",
        severity="critical",
        title=f"悬挂未配对工具调用：{len(dangling_blocks)} 个 tool_call 缺少回执（重放必报 HTTP 400）",
        diagnosis=(
            f"检测到 {len(dangling_blocks)} 个中断/未闭合的工具调用（ID: {', '.join(dangling_ids[:3])}），"
            f"在当前工具调用批次中无对应 tool_result；直接重放给 OpenAI/Anthropic API 会触发严格配对校验报错，"
            f"手术导出时将自动闭合或安全修复。"
        ),
        block_indices=[b.index for b in dangling_blocks],
        wasted_tokens=wasted,
        compounded_waste_tokens=wasted,
        recommended_action="prune_stale_tools",
        evidence={"dangling_tool_call_ids": dangling_ids},
    )
    return dangling_ids, [finding]


def _detect_retry_spirals(
    blocks: list[ContextBlock],
    pairs: dict[int, int],
    protected: set[int],
    remaining_by_idx: dict[int, int],
) -> list[PathologyFinding]:
    """Detect consecutive failed attempts, excluding concurrently issued calls."""
    call_for = {result: call for call, result in pairs.items()}
    error_results = [b for b in blocks if b.index in call_for and b.is_error]
    if len(error_results) < 2:
        return []

    clusters: list[list[ContextBlock]] = []
    current_cluster: list[ContextBlock] = [error_results[0]]

    for prev_err, cur_err in zip(error_results, error_results[1:]):
        between = blocks[prev_err.index + 1 : cur_err.index]
        has_user_break = any(x.role in {"user", "system", "developer"} for x in between)
        has_success_tool = any(x.block_type == "tool_result" and not x.is_error for x in between)
        if (
            call_for[cur_err.index] > prev_err.index
            and not has_user_break
            and not has_success_tool
            and cur_err.index - prev_err.index <= 8
        ):
            current_cluster.append(cur_err)
        else:
            if len(current_cluster) >= 2:
                clusters.append(current_cluster)
            current_cluster = [cur_err]

    if len(current_cluster) >= 2:
        clusters.append(current_cluster)

    findings: list[PathologyFinding] = []
    for cluster in clusters:
        if any(err.index in protected for err in cluster):
            continue
        cid = len(findings) + 1
        first_err = cluster[0]
        last_err = cluster[-1]
        start_idx = call_for[first_err.index]
        end_idx = last_err.index
        spiral_indices = [i for err in cluster for i in (call_for[err.index], err.index)]

        wasted = sum(blocks[i].tokens for i in spiral_indices)
        net_waste = max(0, wasted - 45)
        compounded = sum(blocks[i].tokens * remaining_by_idx.get(i, 1) for i in spiral_indices)
        tools_involved = sorted({b.tool_name or "unknown" for b in cluster})
        sample_error = first_err.content.splitlines()[0][:120] if first_err.content else "error"

        severity = "critical" if len(cluster) >= 3 or net_waste >= 600 else "high"
        findings.append(
            PathologyFinding(
                finding_id=f"spiral_{cid:02d}",
                pathology_type="retry_spiral",
                severity=severity,  # type: ignore[arg-type]
                title=f"连续报错重试死循环：{', '.join(tools_involved)} 连续失败 {len(cluster)} 次",
                diagnosis=(
                    f"工具 {', '.join(tools_involved)} 在块 #{start_idx}–#{end_idx} 连续报错 {len(cluster)} 轮，"
                    f"残留失败堆栈与无效重试对话占用 {wasted:,} tokens（复利消耗约 {compounded:,} tokens），"
                    f"可直接折叠为 1 条精炼排错摘要。"
                ),
                block_indices=spiral_indices,
                wasted_tokens=net_waste,
                compounded_waste_tokens=compounded,
                recommended_action="collapse_retry_spirals",
                evidence={
                    "attempts": len(cluster),
                    "tools": tools_involved,
                    "sample_error": sample_error,
                    "last_error": last_err.content.splitlines()[0][:120] if last_err.content else "error",
                    "start_index": start_idx,
                    "end_index": end_idx,
                },
            )
        )
    return findings


def _detect_buried_constraints(
    blocks: list[ContextBlock],
    slots: list[AttentionSlot],
    total_tokens: int,
) -> list[PathologyFinding]:
    """Identify critical rules buried in the Lost-in-the-Middle trough (length-calibrated)."""
    slot_by_idx = {s.block_index: s for s in slots}

    edge_protected: set[str] = set()
    for blk in blocks:
        if not blk.has_constraint:
            continue
        slot = slot_by_idx.get(blk.index)
        if slot and slot.zone in {"primacy", "recency"} and slot.attention_weight >= 0.72:
            for s in blk.constraint_snippets:
                edge_protected.add(re.sub(r"\s+", " ", s.strip().lower()))

    findings: list[PathologyFinding] = []
    fid = 1

    # Short prompts (< 2000 tokens) have negligible middle-trough forgetting risk
    if total_tokens < 2000:
        return []

    for blk in blocks:
        if not blk.has_constraint:
            continue
        slot = slot_by_idx.get(blk.index)
        if not slot or slot.zone != "middle_trough":
            continue
        if slot.attention_weight >= 0.56:
            continue

        unprotected = [
            s
            for s in blk.constraint_snippets
            if re.sub(r"\s+", " ", s.strip().lower()) not in edge_protected
        ]
        if not unprotected:
            continue

        if total_tokens >= 8000 and slot.attention_weight < 0.38:
            severity = "critical"
        elif slot.attention_weight < 0.48:
            severity = "high"
        else:
            severity = "medium"

        snippet_preview = " | ".join(unprotected[:2])[:140]
        findings.append(
            PathologyFinding(
                finding_id=f"buried_{fid:02d}",
                pathology_type="buried_constraint",
                severity=severity,  # type: ignore[arg-type]
                title=f"关键禁令深埋注意力低谷：块 #{blk.index}（位置 {slot.midpoint_ratio * 100:.1f}%）",
                diagnosis=(
                    f"该块包含 {len(unprotected)} 条未锚定的核心约束，位于 {total_tokens:,} tokens 窗口中段"
                    f"（{slot.midpoint_ratio * 100:.1f}%），位置风险启发式留存值已降至 {slot.attention_weight:.2f}；"
                    f"建议锚定至尾部近因区（或首尾双锚定）。"
                ),
                block_indices=[blk.index],
                wasted_tokens=0,
                compounded_waste_tokens=0,
                recommended_action="pin_constraints_to_edges",
                evidence={
                    "midpoint_ratio": slot.midpoint_ratio,
                    "attention_weight": slot.attention_weight,
                    "constraints": unprotected,
                    "preview": snippet_preview,
                },
            )
        )
        fid += 1
    return findings


def _detect_verbose_tool_outputs(
    blocks: list[ContextBlock],
    remaining_by_idx: dict[int, int],
    already_claimed: set[int],
    *,
    token_threshold: int = 360,
) -> list[PathologyFinding]:
    """Detect oversized, noisy tool outputs amenable to head+tail structural trimming."""
    findings: list[PathologyFinding] = []
    fid = 1

    for blk in blocks:
        if blk.block_type != "tool_result" or blk.is_error or blk.has_constraint or blk.index in already_claimed:
            continue
        if blk.tokens < token_threshold:
            continue

        lines = blk.content.splitlines()
        line_count = len(lines)
        if line_count < 16 and blk.char_count < 1300:
            continue

        non_empty = [ln.strip() for ln in lines if ln.strip()]
        unique_ratio = len(set(non_empty)) / max(1, len(non_empty))
        log_noise_lines = sum(1 for ln in non_empty if _LOG_NOISE_RE.match(ln))
        noise_ratio = log_noise_lines / max(1, len(non_empty))

        norm_tool = (blk.tool_name or "").strip().lower()
        if (norm_tool in PURE_READ_TOOLS or blk.tool_intent == "read") and blk.tokens < 2200 and noise_ratio < 0.25:
            continue

        if not (noise_ratio >= 0.25 or unique_ratio < 0.78 or blk.tokens >= 500 or line_count >= 24):
            continue

        est_trimmed_tokens = max(90, int(blk.tokens * 0.24))
        est_saved = max(0, blk.tokens - est_trimmed_tokens)
        if est_saved < 140:
            continue

        compounded = est_saved * remaining_by_idx.get(blk.index, 1)
        severity = "high" if est_saved >= 700 else "medium"
        target_label = blk.tool_target or blk.tool_name or f"block #{blk.index}"
        findings.append(
            PathologyFinding(
                finding_id=f"verbose_{fid:02d}",
                pathology_type="verbose_tool_output",
                severity=severity,  # type: ignore[arg-type]
                title=f"冗长工具原始回执：{blk.tool_name or 'tool'}({str(target_label)[:48]})",
                diagnosis=(
                    f"块 #{blk.index} 输出长达 {line_count} 行 / {blk.tokens:,} tokens"
                    f"（日志噪音占比 {noise_ratio * 100:.0f}%，唯一行率 {unique_ratio * 100:.0f}%），"
                    f"首尾保真裁剪可回收约 {est_saved:,} tokens 并保留核心表头与异常行。"
                ),
                block_indices=[blk.index],
                wasted_tokens=est_saved,
                compounded_waste_tokens=compounded,
                recommended_action="trim_verbose_tool_outputs",
                evidence={
                    "line_count": line_count,
                    "tokens": blk.tokens,
                    "noise_ratio": round(noise_ratio, 3),
                    "unique_line_ratio": round(unique_ratio, 3),
                    "estimated_saved_tokens": est_saved,
                },
            )
        )
        fid += 1

    return findings


def _detect_redundant_instructions(
    blocks: list[ContextBlock],
    remaining_by_idx: dict[int, int],
) -> list[PathologyFinding]:
    """Detect repeated boilerplate user/system directives across turns in O(N) time.

    Uses ascending document-frequency (DF) prefix filtering over an inverted shingle index.
    By the Prefix Filtering Theorem, any pair with Jaccard >= 0.72 MUST collide on at least
    one rare shingle in their prefixes of length `|S| - ceil(0.72 * |S|) + 1`, giving 100%
    recall with O(N) runtime even at 500+ turns.
    """
    candidates = [
        b
        for b in blocks
        if b.block_type in {"user", "system"} and b.tokens >= 35
    ]
    if len(candidates) < 2:
        return []

    threshold = 0.72
    prepared: list[tuple[ContextBlock, set[str]]] = []
    df: Counter[str] = Counter()
    for blk in candidates:
        sh = set(_SHINGLE_RE.findall(blk.content.lower()))
        if len(sh) < 8:
            continue
        prepared.append((blk, sh))
        df.update(sh)

    if len(prepared) < 2:
        return []

    seen_sets: list[tuple[ContextBlock, set[str]]] = []
    inverted: dict[str, list[int]] = defaultdict(list)
    findings: list[PathologyFinding] = []
    fid = 1
    max_verify = 32
    max_posting_scan = 256

    for blk, sh in prepared:
        n_sh = len(sh)
        ordered = sorted(sh, key=lambda tok: (df[tok], tok))
        prefix_len = max(1, n_sh - math.ceil(threshold * n_sh) + 1)
        prefix = ordered[:prefix_len]

        hit_counts: dict[int, int] = {}
        for tok in prefix:
            postings = inverted.get(tok)
            if not postings:
                continue
            if len(postings) > max_posting_scan:
                scan = postings[:128] + postings[-128:]
            else:
                scan = postings
            for proto_idx in scan:
                hit_counts[proto_idx] = hit_counts.get(proto_idx, 0) + 1

        matched_prev: Optional[ContextBlock] = None
        best_sim = 0.0
        if hit_counts:
            # Verify top colliding prototypes first; break ties by earlier prototype index.
            ranked = sorted(hit_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_verify]
            for proto_idx, _cnt in ranked:
                prev_blk, prev_sh = seen_sets[proto_idx]
                n_prev = len(prev_sh)
                lo, hi = (n_sh, n_prev) if n_sh <= n_prev else (n_prev, n_sh)
                if lo < threshold * hi:
                    continue
                inter = len(sh & prev_sh)
                union = n_sh + n_prev - inter
                sim = inter / union if union else 0.0
                if sim > best_sim:
                    best_sim = sim
                    matched_prev = prev_blk

        if matched_prev is not None and best_sim >= threshold:
            compounded = blk.tokens * remaining_by_idx.get(blk.index, 1)
            findings.append(
                PathologyFinding(
                    finding_id=f"dup_instr_{fid:02d}",
                    pathology_type="redundant_instruction",
                    severity="low" if blk.tokens < 150 else "medium",
                    title=f"跨轮重复指令模板：块 #{blk.index} 与块 #{matched_prev.index} 高度重合（{best_sim * 100:.0f}%）",
                    diagnosis=(
                        f"块 #{blk.index} 与前序块 #{matched_prev.index} 文本指纹重合度达 {best_sim * 100:.0f}%，"
                        f"重复注入约 {blk.tokens:,} tokens（建议收敛到静态前缀而非每轮重复粘贴）。"
                    ),
                    block_indices=[blk.index],
                    wasted_tokens=int(blk.tokens * 0.75),
                    compounded_waste_tokens=int(compounded * 0.75),
                    recommended_action=None,
                    evidence={
                        "duplicate_of": matched_prev.index,
                        "similarity": round(best_sim, 3),
                    },
                )
            )
            fid += 1
        else:
            proto_idx = len(seen_sets)
            seen_sets.append((blk, sh))
            for tok in prefix:
                inverted[tok].append(proto_idx)

    return findings


def _detect_cache_divergence(
    blocks: list[ContextBlock],
    telemetry: UsageTelemetry,
    total_tokens: int,
    max_turn: int,
) -> tuple[list[dict[str, Any]], list[PathologyFinding]]:
    """Detect volatile dynamic tokens in block #0 system prefix and actual cache hit-rate cliffs."""
    findings: list[PathologyFinding] = []
    cliffs: list[dict[str, Any]] = []

    # 1. Volatile System Prefix Detector (block #0 system/developer)
    if blocks and blocks[0].role in {"system", "developer"}:
        sys0 = blocks[0]
        head_text = sys0.content
        matches: list[str] = []
        pattern_types: list[str] = []

        ts_hits = _VOLATILE_ISO_TS_RE.findall(head_text)
        if ts_hits:
            pattern_types.append("iso_timestamp")
            matches.extend(ts_hits[:2])
        uuid_hits = _VOLATILE_UUID4_RE.findall(head_text)
        if uuid_hits:
            pattern_types.append("uuid4")
            matches.extend(uuid_hits[:2])
        tok_hits = _VOLATILE_TOKEN_RE.findall(head_text)
        if tok_hits:
            pattern_types.append("volatile_token")
            matches.extend(tok_hits[:2])

        if matches:
            est_compounded = int(total_tokens * max(1, max_turn - 1) * 0.80) if max_turn > 1 else 0
            findings.append(
                PathologyFinding(
                    finding_id="cache_div_prefix_01",
                    pathology_type="cache_divergence",
                    severity="high",
                    title=f"系统前缀含动态易变字段（{', '.join(pattern_types)}），每轮必然击穿 KV 缓存",
                    diagnosis=(
                        f"块 #{sys0.index}（{sys0.role} 前缀）包含动态变化内容（示例：{', '.join(matches[:3])}），"
                        f"导致每轮请求的字节前缀均发生变化，Provider KV Prompt Cache 命中率归零。"
                        f"建议将时间戳/UUID/request_id 下移至尾部 user 消息或独立 metadata，保持前缀字节恒定。"
                    ),
                    block_indices=[sys0.index],
                    wasted_tokens=0,
                    compounded_waste_tokens=est_compounded,
                    recommended_action=None,
                    evidence={
                        "kind": "volatile_system_prefix",
                        "pattern_types": pattern_types,
                        "matches": matches[:5],
                    },
                )
            )

    # 2. Actual vs. Simulated Cache Cliff Detector (telemetry.call_series)
    series = telemetry.call_series
    if len(series) >= 2:
        def _sample_hit_rate(sample: CallUsageSample) -> Optional[float]:
            if sample.hit_rate is not None:
                return max(0.0, min(1.0, float(sample.hit_rate)))
            if sample.input_tokens > 0:
                return max(0.0, min(1.0, sample.cached_input_tokens / sample.input_tokens))
            return None

        cliff_id = 1
        for prev, cur in zip(series, series[1:]):
            prev_hr = _sample_hit_rate(prev)
            cur_hr = _sample_hit_rate(cur)
            if prev_hr is None or cur_hr is None:
                continue
            drop = prev_hr - cur_hr
            if drop >= 0.25 and cur.input_tokens >= 1024:
                drop_pp = round(drop * 100.0, 2)
                cliff_info: dict[str, Any] = {
                    "call_index": cur.call_index,
                    "turn_index": cur.turn_index,
                    "prev_hit_rate": round(prev_hr, 4),
                    "curr_hit_rate": round(cur_hr, 4),
                    "drop_pp": drop_pp,
                    "input_tokens": cur.input_tokens,
                    "cached_input_tokens": cur.cached_input_tokens,
                    "timestamp": cur.timestamp,
                }
                cliffs.append(cliff_info)
                turn_blocks = [b.index for b in blocks if b.turn_index == cur.turn_index]
                missed_tokens = max(0, int(cur.input_tokens * drop))
                findings.append(
                    PathologyFinding(
                        finding_id=f"cache_cliff_{cliff_id:02d}",
                        pathology_type="cache_divergence",
                        severity="critical" if drop >= 0.50 else "high",
                        title=(
                            f"KV 缓存命中率断崖下跌（Turn #{cur.turn_index} / Call #{cur.call_index}："
                            f"{prev_hr * 100:.1f}% -> {cur_hr * 100:.1f}%，-{drop_pp:.1f}pp）"
                        ),
                        diagnosis=(
                            f"第 {cur.call_index} 次调用（Turn #{cur.turn_index}，输入 {cur.input_tokens:,} tokens）"
                            f"实测缓存命中率骤降 {drop_pp:.1f} 个百分点，约 {missed_tokens:,} tokens 回退为全价重建。"
                            f"请排查该轮是否发生系统前缀修改、工具定义重排或 TTL 过期。"
                        ),
                        block_indices=turn_blocks[:4],
                        wasted_tokens=0,
                        compounded_waste_tokens=missed_tokens,
                        recommended_action=None,
                        evidence={"kind": "cache_cliff", **cliff_info},
                    )
                )
                cliff_id += 1

    return cliffs, findings


def _detect_reasoning_bloat(
    blocks: list[ContextBlock],
    telemetry: UsageTelemetry,
    total_tokens: int,
) -> tuple[float, list[PathologyFinding]]:
    """Compute reasoning_tax_ratio and detect runaway thinking / reasoning token bloat."""
    thinking_blocks = [b for b in blocks if b.block_type == "thinking"]
    thinking_block_tokens = sum(b.tokens for b in thinking_blocks)
    reasoning_tokens = max(thinking_block_tokens, telemetry.reasoning_output_tokens)
    if reasoning_tokens <= 0:
        return 0.0, []

    visible_block_tokens = sum(b.tokens for b in blocks if b.block_type in {"assistant", "tool_call"})
    if telemetry.output_tokens > telemetry.reasoning_output_tokens:
        telemetry_visible = telemetry.output_tokens - telemetry.reasoning_output_tokens
    elif telemetry.output_tokens > 0 and visible_block_tokens == 0:
        telemetry_visible = telemetry.output_tokens
    else:
        telemetry_visible = 0
    visible_output_tokens = max(visible_block_tokens, telemetry_visible)

    reasoning_tax_ratio = round(reasoning_tokens / max(1, visible_output_tokens), 3)
    context_share = (thinking_block_tokens / total_tokens) if total_tokens > 0 else 0.0

    over_ratio = reasoning_tokens >= 1500 and reasoning_tax_ratio > 3.0
    over_context = total_tokens >= 500 and thinking_block_tokens >= 300 and context_share > 0.30
    if not (over_ratio or over_context):
        return reasoning_tax_ratio, []

    severity = "critical" if (reasoning_tax_ratio >= 8.0 or context_share >= 0.50) else "high"
    excess_tokens = max(0, thinking_block_tokens - int(visible_output_tokens * 1.5)) if thinking_block_tokens else 0
    finding = PathologyFinding(
        finding_id="reasoning_bloat_01",
        pathology_type="reasoning_bloat",
        severity=severity,  # type: ignore[arg-type]
        title=(
            f"推理链 token 膨胀：思考税率 {reasoning_tax_ratio:.1f}x"
            f"（推理 {reasoning_tokens:,} tok vs 可见输出 {visible_output_tokens:,} tok）"
        ),
        diagnosis=(
            f"推理/思考轨迹累计 {reasoning_tokens:,} tokens（占可见输出 {reasoning_tax_ratio:.1f} 倍，"
            f"占当前上下文 {context_share * 100:.1f}%），超出 3.0x / 30% 警戒线；"
            f"建议降低 reasoning_effort / thinking budget，或在跨轮历史中按协议安全剥离过期思考块。"
        ),
        block_indices=[b.index for b in thinking_blocks],
        wasted_tokens=excess_tokens,
        compounded_waste_tokens=excess_tokens,
        recommended_action=None,
        evidence={
            "reasoning_tokens": reasoning_tokens,
            "thinking_block_tokens": thinking_block_tokens,
            "telemetry_reasoning_tokens": telemetry.reasoning_output_tokens,
            "visible_output_tokens": visible_output_tokens,
            "reasoning_tax_ratio": reasoning_tax_ratio,
            "context_share_pct": round(context_share * 100.0, 2),
        },
    )
    return reasoning_tax_ratio, [finding]


def _extract_toxi_meta(blk: ContextBlock) -> Optional[dict[str, Any]]:
    meta = blk.metadata
    if not meta:
        return None
    for key in ("toxi", "_toxi", "chaos", "_chaos"):
        val = meta.get(key)
        if isinstance(val, dict):
            return val
    return None


def _as_str_list(val: Any) -> list[str]:
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, list):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    return []


def _detect_chaos_amplification(
    blocks: list[ContextBlock],
    spiral_findings: list[PathologyFinding],
    dangling_findings: list[PathologyFinding],
    remaining_by_idx: dict[int, int],
) -> tuple[ChaosCorrelationSummary, list[PathologyFinding]]:
    """Aggregate ToxiLLM `_toxi`/`_chaos` fault metadata and correlate with retries/errors/dangling calls."""
    fault_types_seen: list[str] = []
    rule_ids_seen: list[str] = []
    owasp_asi_seen: list[str] = []
    owasp_mcp_seen: list[str] = []
    event_details: list[dict[str, Any]] = []
    fault_block_indices: list[int] = []
    fault_block_set: set[int] = set()

    def _add_unique(target: list[str], items: list[str]) -> None:
        for it in items:
            if it not in target:
                target.append(it)

    for blk in blocks:
        meta = _extract_toxi_meta(blk)
        if not meta:
            continue
        faults = _as_str_list(meta.get("faults") or meta.get("fault_type"))
        if not faults:
            continue
        rules = _as_str_list(meta.get("rules") or meta.get("rule_id"))
        asi = _as_str_list(meta.get("owasp_asi"))
        mcp = _as_str_list(meta.get("owasp_mcp"))
        if not asi and not mcp:
            for ft in faults:
                d_asi, d_mcp = _DEFAULT_OWASP_BY_FAULT.get(ft.lower(), ([], []))
                _add_unique(asi, d_asi)
                _add_unique(mcp, d_mcp)

        _add_unique(fault_types_seen, faults)
        _add_unique(rule_ids_seen, rules)
        _add_unique(owasp_asi_seen, asi)
        _add_unique(owasp_mcp_seen, mcp)
        fault_block_indices.append(blk.index)
        fault_block_set.add(blk.index)
        event_details.append(
            {
                "block_index": blk.index,
                "turn": meta.get("turn", blk.turn_index),
                "request_id": meta.get("request_id"),
                "protocol": meta.get("protocol"),
                "faults": faults,
                "rules": rules,
                "owasp_asi": asi,
                "owasp_mcp": mcp,
                "is_error": blk.is_error,
            }
        )

    if not event_details:
        return ChaosCorrelationSummary(), []

    # Correlate chaos events with retry spirals, errors, and dangling tool calls
    attributed_retry_blocks: set[int] = set()
    for sf in spiral_findings:
        s_idxs = set(sf.block_indices)
        if any(fi in s_idxs or (fi - 1) in s_idxs or (fi + 1) in s_idxs for fi in fault_block_set):
            attributed_retry_blocks.update(s_idxs)
    for fi in fault_block_indices:
        if blocks[fi].is_error:
            attributed_retry_blocks.add(fi)
    attributed_retry_tokens = sum(blocks[i].tokens for i in attributed_retry_blocks if 0 <= i < len(blocks))

    dangling_idxs = {idx for df_item in dangling_findings for idx in df_item.block_indices}
    attributed_dangling_calls = sum(
        1
        for di in dangling_idxs
        if di in fault_block_set or (di - 1) in fault_block_set or (di - 2) in fault_block_set
    )

    summary = ChaosCorrelationSummary(
        has_chaos_events=True,
        total_fault_events=len(event_details),
        fault_types=fault_types_seen,
        rule_ids=rule_ids_seen,
        owasp_asi=owasp_asi_seen,
        owasp_mcp=owasp_mcp_seen,
        attributed_retry_tokens=attributed_retry_tokens,
        attributed_dangling_calls=attributed_dangling_calls,
        event_details=event_details,
    )

    has_correlation = (
        attributed_retry_tokens > 0
        or attributed_dangling_calls > 0
        or any(blocks[i].is_error for i in fault_block_indices)
        or any(ft.lower() in {"tool_poison", "tool_arg_drop", "stream_sabotage", "rug_pull"} for ft in fault_types_seen)
    )
    if not has_correlation:
        return summary, []

    compounded = sum(blocks[i].tokens * remaining_by_idx.get(i, 1) for i in attributed_retry_blocks)
    severity = "critical" if (attributed_dangling_calls > 0 or "tool_poison" in fault_types_seen or attributed_retry_tokens >= 500) else "high"
    owasp_label = ", ".join([*owasp_asi_seen, *owasp_mcp_seen]) or "N/A"
    finding = PathologyFinding(
        finding_id="chaos_amp_01",
        pathology_type="chaos_amplification",
        severity=severity,  # type: ignore[arg-type]
        title=(
            f"混沌故障触发上下文放大：{len(event_details)} 次注入事件"
            f"（{', '.join(fault_types_seen[:4])}）"
        ),
        diagnosis=(
            f"检测到 {len(event_details)} 个 ToxiLLM 故障注入事件（规则：{', '.join(rule_ids_seen[:4]) or 'N/A'}；"
            f"OWASP：{owasp_label}），直接归因引发 {attributed_retry_tokens:,} tokens 报错重试膨胀与 "
            f"{attributed_dangling_calls} 个悬挂未闭合工具调用。"
        ),
        block_indices=sorted(fault_block_set | attributed_retry_blocks),
        wasted_tokens=0,
        compounded_waste_tokens=compounded,
        recommended_action="collapse_retry_spirals" if spiral_findings else None,
        evidence={
            "total_fault_events": len(event_details),
            "fault_types": fault_types_seen,
            "rule_ids": rule_ids_seen,
            "owasp_asi": owasp_asi_seen,
            "owasp_mcp": owasp_mcp_seen,
            "attributed_retry_tokens": attributed_retry_tokens,
            "attributed_dangling_calls": attributed_dangling_calls,
        },
    )
    return summary, [finding]


_EXPLICIT_NODE_KEYS = frozenset({"node_id", "agent_id", "span_id", "sidechain_id"})


def _reconstruct_fork_branches_from_uuids(
    blocks: list[ContextBlock],
) -> tuple[dict[str, list[ContextBlock]], dict[str, Optional[str]], dict[str, str], dict[str, bool]]:
    """Detect true branching forks from `msg_uuid`/`parent_uuid` chains (only when a parent has >= 2 children)."""
    parent_of: dict[str, Optional[str]] = {}
    children_of: dict[str, list[str]] = defaultdict(list)
    seen_child_pairs: set[tuple[str, str]] = set()
    block_uuids: list[Optional[str]] = []

    for blk in blocks:
        m = blk.metadata or {}
        uid_raw = m.get("msg_uuid") or m.get("uuid")
        uid = str(uid_raw).strip() if uid_raw is not None and str(uid_raw).strip() else None
        block_uuids.append(uid)
        if uid is None:
            continue
        pid_raw = m.get("parent_uuid") or m.get("parent_id")
        pid = str(pid_raw).strip() if pid_raw is not None and str(pid_raw).strip() else None
        if uid not in parent_of or (parent_of[uid] is None and pid is not None):
            parent_of[uid] = pid
        if pid is not None and pid != uid and (pid, uid) not in seen_child_pairs:
            seen_child_pairs.add((pid, uid))
            children_of[pid].append(uid)

    fork_parents = {p for p, kids in children_of.items() if len(kids) >= 2}
    if not fork_parents:
        return {}, {}, {}, {}

    branch_memo: dict[str, str] = {}
    branch_parent: dict[str, Optional[str]] = {"root": None}

    def _resolve_branch(uid: str) -> str:
        if uid in branch_memo:
            return branch_memo[uid]
        trail: list[str] = []
        visited: set[str] = set()
        cur: Optional[str] = uid
        assigned: Optional[str] = None
        while cur is not None and cur not in visited:
            if cur in branch_memo:
                assigned = branch_memo[cur]
                break
            visited.add(cur)
            pid = parent_of.get(cur)
            if pid is not None and pid in fork_parents:
                # `cur` is a fork child: it begins a new branch spine!
                parent_branch = _resolve_branch(pid) if pid in parent_of else "root"
                branch_memo[cur] = cur
                branch_parent[cur] = parent_branch
                assigned = cur
                break
            trail.append(cur)
            cur = pid if (pid is not None and pid in parent_of) else None
        final_branch = assigned or "root"
        for node_u in trail:
            branch_memo[node_u] = final_branch
        return final_branch

    node_blocks: dict[str, list[ContextBlock]] = defaultdict(list)
    node_label: dict[str, str] = {"root": "root"}
    node_sidechain: dict[str, bool] = {}

    for blk, uid in zip(blocks, block_uuids):
        bid = _resolve_branch(uid) if uid is not None else "root"
        node_blocks[bid].append(blk)
        if bid != "root":
            node_label.setdefault(bid, f"branch:{bid}")
            node_sidechain[bid] = True

    return node_blocks, branch_parent, node_label, node_sidechain


def _detect_subagent_amplification(
    blocks: list[ContextBlock],
) -> tuple[TraceTreeSummary, list[PathologyFinding]]:
    """Reconstruct genuine multi-agent / subagent / forked TraceTreeSummary and flag CAF >= 1.8 (CTX012)."""
    has_explicit_node = False
    for b in blocks:
        m = b.metadata
        if not m:
            continue
        if any(m.get(k) for k in _EXPLICIT_NODE_KEYS) or bool(m.get("is_sidechain")) or bool(m.get("isSidechain")):
            has_explicit_node = True
            break

    node_blocks: dict[str, list[ContextBlock]] = defaultdict(list)
    node_parent: dict[str, Optional[str]] = {}
    node_label: dict[str, str] = {}
    node_sidechain: dict[str, bool] = {}

    if has_explicit_node:
        for blk in blocks:
            m = blk.metadata or {}
            is_sc = bool(m.get("is_sidechain") or m.get("isSidechain"))
            raw_nid = m.get("node_id") or m.get("agent_id") or m.get("span_id") or m.get("sidechain_id")
            if raw_nid:
                nid = str(raw_nid)
            elif is_sc:
                nid = f"sidechain:{m.get('msg_uuid') or m.get('uuid') or blk.index}"
            else:
                nid = "root"
            node_blocks[nid].append(blk)
            if nid not in node_parent or node_parent[nid] is None:
                pid = m.get("parent_id") or m.get("parent_span_id")
                if pid is None and is_sc:
                    pid = m.get("parent_uuid")
                node_parent[nid] = str(pid) if pid is not None and str(pid).strip() else None
            lbl = m.get("node_label") or m.get("agent_name") or m.get("span_name") or m.get("langgraph_node")
            if lbl and nid not in node_label:
                node_label[nid] = str(lbl)
            if is_sc:
                node_sidechain[nid] = True

        if len(node_blocks) < 2:
            return TraceTreeSummary(), []

        # Guard against degenerate 1-block-per-message raw UUIDs masquerading as subagent nodes
        any_sidechain = any(node_sidechain.values())
        children_by_parent: dict[str, set[str]] = defaultdict(set)
        for nid, pid in node_parent.items():
            if pid is not None and pid != nid:
                children_by_parent[pid].add(nid)
        has_fork = any(len(kids) >= 2 for kids in children_by_parent.values())

        if not any_sidechain and not has_fork:
            all_single_raw_uuids = all(
                len(n_blks) == 1
                and (
                    str(n_blks[0].metadata.get("uuid") or "") == nid
                    or str(n_blks[0].metadata.get("msg_uuid") or "") == nid
                )
                and not n_blks[0].metadata.get("agent_id")
                and not n_blks[0].metadata.get("langgraph_node")
                and not n_blks[0].metadata.get("span_id")
                and not n_blks[0].metadata.get("sidechain_id")
                and not n_blks[0].metadata.get("node_label")
                for nid, n_blks in node_blocks.items()
            )
            if all_single_raw_uuids:
                return TraceTreeSummary(), []
    else:
        # No explicit subagent/span/node grouping: only build a tree when msg_uuid/parent_uuid truly forks!
        node_blocks, node_parent, node_label, node_sidechain = _reconstruct_fork_branches_from_uuids(blocks)
        if len(node_blocks) < 2:
            return TraceTreeSummary(), []

    nodes: list[TraceTreeNode] = []
    for nid, n_blks in node_blocks.items():
        nodes.append(
            TraceTreeNode(
                node_id=nid,
                parent_id=node_parent.get(nid),
                label=node_label.get(nid, nid),
                is_sidechain=node_sidechain.get(nid, False),
                block_count=len(n_blks),
                tokens=sum(b.tokens for b in n_blks),
            )
        )

    # Account for duplicated shared prefix blocks across distinct nodes
    seen_prefix_owner: dict[tuple[str, str, str], str] = {}
    dup_tokens = 0
    dup_block_indices: list[int] = []
    for nid, n_blks in node_blocks.items():
        node_had_dup = False
        for blk in n_blks:
            if blk.tokens >= 20 and blk.block_type in {"system", "user", "tool_result"}:
                key = (blk.role, blk.block_type, blk.content.strip())
                owner = seen_prefix_owner.get(key)
                if owner is None:
                    seen_prefix_owner[key] = nid
                elif owner != nid:
                    dup_tokens += blk.tokens
                    dup_block_indices.append(blk.index)
                    node_had_dup = True
        if not node_had_dup:
            for blk in n_blks:
                inherited = blk.metadata.get("inherited_prefix_tokens")
                if isinstance(inherited, (int, float)) and inherited > 0:
                    dup_tokens += int(inherited)
                    dup_block_indices.append(blk.index)
                    break

    total_tree_tokens = sum(n.tokens for n in nodes)
    unique_tokens = max(1, total_tree_tokens - dup_tokens)
    caf = round(total_tree_tokens / unique_tokens, 3)
    branch_count = sum(1 for n in nodes if n.is_sidechain or n.parent_id is not None)
    if branch_count == 0:
        branch_count = max(1, len(nodes) - 1)

    tree = TraceTreeSummary(
        has_tree=True,
        node_count=len(nodes),
        branch_count=branch_count,
        context_amplification_factor=caf,
        shared_prefix_duplicated_tokens=dup_tokens,
        nodes=nodes,
    )

    if caf < 1.8 or dup_tokens < 1000:
        return tree, []

    severity = "critical" if caf >= 3.0 else "high"
    finding = PathologyFinding(
        finding_id="subagent_amp_01",
        pathology_type="subagent_amplification",
        severity=severity,  # type: ignore[arg-type]
        title=(
            f"多子 Agent 上下文放大：CAF={caf:.2f}x"
            f"（{len(nodes)} 节点重复拷贝前缀 {dup_tokens:,} tokens）"
        ),
        diagnosis=(
            f"检测到 {len(nodes)} 个子 Agent/分支节点（{branch_count} 条分支），"
            f"共享前缀被重复注入 {dup_tokens:,} tokens，上下文放大系数 CAF={caf:.2f}x（阈值 1.8x）；"
            f"建议子 Agent 共享只读 KV 前缀键或改用摘要句柄传参，避免全量广播上下文。"
        ),
        block_indices=sorted(set(dup_block_indices)),
        wasted_tokens=dup_tokens,
        compounded_waste_tokens=dup_tokens,
        recommended_action=None,
        evidence={
            "node_count": len(nodes),
            "branch_count": branch_count,
            "context_amplification_factor": caf,
            "shared_prefix_duplicated_tokens": dup_tokens,
        },
    )
    return tree, [finding]


def _detect_low_snr_bloat(
    blocks: list[ContextBlock],
    specific_findings: list[PathologyFinding],
    total_tokens: int,
    remaining_by_idx: dict[int, int],
) -> list[PathologyFinding]:
    """Emit CTX006 (`low_snr_bloat`) when >=2,000-tok context has SNR < 0.45 from diffuse low-signal blocks."""
    if total_tokens < 2000:
        return []

    specific_waste_by_block: dict[int, int] = {}
    for f in specific_findings:
        if f.pathology_type == "stale_tool_bloat":
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    specific_waste_by_block[idx] = max(specific_waste_by_block.get(idx, 0), blocks[idx].tokens)
        elif f.pathology_type == "retry_spiral":
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    specific_waste_by_block[idx] = max(specific_waste_by_block.get(idx, 0), int(blocks[idx].tokens * 0.90))
        elif f.pathology_type == "dangling_tool_call":
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    specific_waste_by_block[idx] = max(specific_waste_by_block.get(idx, 0), blocks[idx].tokens)
        elif f.pathology_type in {"verbose_tool_output", "redundant_instruction"}:
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    specific_waste_by_block[idx] = max(specific_waste_by_block.get(idx, 0), f.wasted_tokens)

    diffuse_waste_by_block: dict[int, int] = {}
    for blk in blocks:
        if blk.index in specific_waste_by_block or blk.has_constraint or blk.tokens < 60:
            continue
        if blk.block_type not in {"tool_result", "user", "assistant"} or blk.is_error:
            continue
        lines = blk.content.splitlines()
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if len(non_empty) < 4:
            continue
        unique_ratio = len(set(non_empty)) / len(non_empty)
        log_noise_lines = sum(1 for ln in non_empty if _LOG_NOISE_RE.match(ln))
        noise_ratio = log_noise_lines / len(non_empty)

        is_diffuse = False
        if blk.block_type == "tool_result":
            is_diffuse = noise_ratio >= 0.35 or (len(non_empty) >= 6 and unique_ratio < 0.55)
        else:
            is_diffuse = len(non_empty) >= 6 and (noise_ratio >= 0.45 or unique_ratio < 0.40)
        if not is_diffuse:
            continue

        waste_frac = min(1.0, max(noise_ratio, 1.0 - unique_ratio, 0.68))
        diffuse_waste_by_block[blk.index] = min(blk.tokens, max(1, int(blk.tokens * waste_frac)))

    if len(diffuse_waste_by_block) < 3:
        return []

    specific_wasted = min(total_tokens, sum(specific_waste_by_block.values()))
    diffuse_wasted = sum(diffuse_waste_by_block.values())
    combined_wasted = min(total_tokens, specific_wasted + diffuse_wasted)
    projected_snr = (total_tokens - combined_wasted) / total_tokens

    if projected_snr >= 0.45 or combined_wasted <= 0:
        return []
    if specific_wasted > 0.85 * combined_wasted:
        return []

    compounded = sum(w * remaining_by_idx.get(idx, 1) for idx, w in diffuse_waste_by_block.items())
    severity = "high" if projected_snr < 0.30 else "medium"
    return [
        PathologyFinding(
            finding_id="low_snr_01",
            pathology_type="low_snr_bloat",
            severity=severity,  # type: ignore[arg-type]
            title=(
                f"弥散型低信噪比膨胀：有效信号密度降至 {projected_snr * 100:.1f}%"
                f"（{len(diffuse_waste_by_block)} 个低信号块）"
            ),
            diagnosis=(
                f"在 {total_tokens:,} tokens 上下文中，{len(diffuse_waste_by_block)} 个分散的低信噪比块"
                f"（心跳日志/重复模板噪音）累计浪费约 {diffuse_wasted:,} tokens，拉低整体有效信号密度至 "
                f"{projected_snr * 100:.1f}%（<45%），且未被单一病灶完全解释。"
            ),
            block_indices=sorted(diffuse_waste_by_block.keys()),
            wasted_tokens=diffuse_wasted,
            compounded_waste_tokens=compounded,
            recommended_action=None,
            evidence={
                "effective_signal_density": round(projected_snr, 4),
                "diffuse_block_count": len(diffuse_waste_by_block),
                "diffuse_wasted_tokens": diffuse_wasted,
                "specific_explained_ratio": round(specific_wasted / combined_wasted, 3),
                "block_waste_map": {str(k): v for k, v in diffuse_waste_by_block.items()},
            },
        )
    ]


def _build_usage_telemetry(raw: Optional[dict[str, Any]], model_name: str) -> UsageTelemetry:
    if not raw:
        return UsageTelemetry()
    inp = int(raw.get("input_tokens") or 0)
    cached = int(raw.get("cached_input_tokens") or 0)
    cwrite = int(raw.get("cache_write_input_tokens") or 0)
    cwrite_5m = int(raw.get("cache_write_5m_tokens") or 0)
    cwrite_1h = int(raw.get("cache_write_1h_tokens") or 0)
    out = int(raw.get("output_tokens") or 0)
    reas = int(raw.get("reasoning_output_tokens") or 0)

    call_series: list[CallUsageSample] = []
    raw_series = raw.get("call_series")
    if isinstance(raw_series, list):
        for idx, item in enumerate(raw_series):
            if isinstance(item, CallUsageSample):
                call_series.append(item)
            elif isinstance(item, dict):
                s_in = int(item.get("input_tokens") or 0)
                s_cached = int(item.get("cached_input_tokens") or 0)
                s_hr = item.get("hit_rate")
                if s_hr is None and s_in > 0:
                    s_hr = round(max(0.0, min(1.0, s_cached / s_in)), 4)
                call_series.append(
                    CallUsageSample(
                        call_index=int(item.get("call_index", idx)),
                        turn_index=int(item.get("turn_index", idx)),
                        timestamp=item.get("timestamp"),
                        input_tokens=s_in,
                        cached_input_tokens=s_cached,
                        cache_write_5m_tokens=int(item.get("cache_write_5m_tokens") or 0),
                        cache_write_1h_tokens=int(item.get("cache_write_1h_tokens") or 0),
                        output_tokens=int(item.get("output_tokens") or 0),
                        reasoning_output_tokens=int(item.get("reasoning_output_tokens") or 0),
                        hit_rate=float(s_hr) if s_hr is not None else None,
                    )
                )

    obs_rate: Optional[float] = None
    actual_cost: Optional[float] = None
    if raw.get("has_ground_truth") and inp > 0:
        obs_rate = round(min(1.0, max(0.0, cached / inp)), 4)
        uncached = max(0, inp - cached - cwrite)
        actual_cost = round(
            estimate_cost_usd(uncached, model_name, token_kind="input")
            + estimate_cost_usd(cached, model_name, token_kind="cache_read")
            + estimate_cost_usd(cwrite, model_name, token_kind="cache_write"),
            6,
        )
    return UsageTelemetry(
        has_ground_truth=bool(raw.get("has_ground_truth")),
        api_calls=int(raw.get("api_calls") or 0),
        input_tokens=inp,
        cached_input_tokens=cached,
        cache_write_input_tokens=cwrite,
        cache_write_5m_tokens=cwrite_5m,
        cache_write_1h_tokens=cwrite_1h,
        output_tokens=out,
        reasoning_output_tokens=reas,
        last_input_tokens=int(raw.get("last_input_tokens") or 0),
        last_cached_input_tokens=int(raw.get("last_cached_input_tokens") or 0),
        observed_cache_hit_rate=obs_rate,
        model_context_window=int(raw["model_context_window"]) if raw.get("model_context_window") else None,
        actual_input_cost_usd=actual_cost,
        embedded_tool_schema_tokens=int(raw.get("embedded_tool_schema_tokens") or 0),
        embedded_tool_count=int(raw.get("embedded_tool_count") or 0),
        call_series=call_series,
    )


def _score_block_signals(
    blocks: list[ContextBlock],
    findings: list[PathologyFinding],
) -> list[ContextBlock]:
    """Attach per-block effective signal score in [0.0, 1.0]."""
    penalties: dict[int, float] = {}
    for f in findings:
        for idx in f.block_indices:
            if f.pathology_type == "stale_tool_bloat":
                penalties[idx] = max(penalties.get(idx, 0.0), 0.96)
            elif f.pathology_type == "retry_spiral":
                penalties[idx] = max(penalties.get(idx, 0.0), 0.90)
            elif f.pathology_type == "verbose_tool_output":
                penalties[idx] = max(penalties.get(idx, 0.0), 0.72)
            elif f.pathology_type == "redundant_instruction":
                penalties[idx] = max(penalties.get(idx, 0.0), 0.65)
            elif f.pathology_type == "dangling_tool_call":
                penalties[idx] = max(penalties.get(idx, 0.0), 0.95)
            elif f.pathology_type == "low_snr_bloat":
                penalties[idx] = max(penalties.get(idx, 0.0), 0.70)

    scored: list[ContextBlock] = []
    for blk in blocks:
        base = 0.65 if blk.block_type == "thinking" else 1.0
        pen = penalties.get(blk.index, 0.0)
        sig = round(max(0.04, base * (1.0 - pen)), 3)
        if blk.signal_score == sig:
            scored.append(blk)
        else:
            scored.append(blk.model_copy(update={"signal_score": sig}))
    return scored


def compute_health_summary(
    blocks: list[ContextBlock],
    slots: list[AttentionSlot],
    findings: list[PathologyFinding],
) -> tuple[int, str, float, float, int]:
    """Compute (health_score, health_grade, effective_signal_density, constraint_attention_avg, wasted_tokens)."""
    total_tokens = sum(b.tokens for b in blocks)
    if total_tokens <= 0:
        return 100, "healthy", 1.0, 1.0, 0

    wasted_by_block: dict[int, int] = {}
    stale_tokens = 0
    spiral_tokens = 0
    for f in findings:
        if f.pathology_type == "stale_tool_bloat":
            stale_tokens += f.wasted_tokens
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    wasted_by_block[idx] = max(wasted_by_block.get(idx, 0), blocks[idx].tokens)
        elif f.pathology_type == "retry_spiral":
            spiral_tokens += f.wasted_tokens
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    wasted_by_block[idx] = max(wasted_by_block.get(idx, 0), int(blocks[idx].tokens * 0.90))
        elif f.pathology_type == "dangling_tool_call":
            # Attribute each dangling block's OWN tokens (fixes N*x waste inflation)
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    wasted_by_block[idx] = max(wasted_by_block.get(idx, 0), blocks[idx].tokens)
        elif f.pathology_type == "low_snr_bloat":
            waste_map = f.evidence.get("block_waste_map") if isinstance(f.evidence, dict) else None
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    blk_waste = (
                        int(waste_map[str(idx)])
                        if isinstance(waste_map, dict) and str(idx) in waste_map
                        else int(blocks[idx].tokens * 0.70)
                    )
                    wasted_by_block[idx] = max(wasted_by_block.get(idx, 0), min(blocks[idx].tokens, blk_waste))
        elif f.pathology_type in {"verbose_tool_output", "redundant_instruction"}:
            for idx in f.block_indices:
                if 0 <= idx < len(blocks):
                    wasted_by_block[idx] = max(wasted_by_block.get(idx, 0), min(blocks[idx].tokens, f.wasted_tokens))

    wasted_tokens = min(total_tokens, sum(wasted_by_block.values()))
    effective_signal_density = round(max(0.0, min(1.0, (total_tokens - wasted_tokens) / total_tokens)), 4)
    constraint_attention_avg = compute_constraint_attention_avg(blocks, slots)

    density_score = lerp(
        effective_signal_density * 100.0,
        [(20.0, 15.0), (45.0, 42.0), (65.0, 68.0), (80.0, 86.0), (92.0, 100.0)],
    )
    constraint_score = lerp(
        constraint_attention_avg * 100.0,
        [(25.0, 12.0), (40.0, 35.0), (60.0, 65.0), (80.0, 88.0), (92.0, 100.0)],
    )
    stale_pct = (stale_tokens / total_tokens) * 100.0
    stale_score = lerp(
        stale_pct,
        [(0.0, 100.0), (8.0, 88.0), (20.0, 62.0), (35.0, 32.0), (50.0, 10.0)],
    )
    spiral_pct = (spiral_tokens / total_tokens) * 100.0
    spiral_score = lerp(
        spiral_pct,
        [(0.0, 100.0), (4.0, 82.0), (12.0, 52.0), (25.0, 22.0), (40.0, 8.0)],
    )

    buried_count = sum(1 for f in findings if f.pathology_type == "buried_constraint")
    dangling_count = sum(1 for f in findings if f.pathology_type == "dangling_tool_call")
    cache_div_count = sum(1 for f in findings if f.pathology_type == "cache_divergence")
    reasoning_count = sum(1 for f in findings if f.pathology_type == "reasoning_bloat")
    extra_penalty = (
        min(14.0, buried_count * 6.0)
        + min(15.0, dangling_count * 10.0)
        + min(10.0, cache_div_count * 6.0)
        + min(8.0, reasoning_count * 6.0)
    )

    raw_health = (
        0.38 * density_score
        + 0.27 * constraint_score
        + 0.20 * stale_score
        + 0.15 * spiral_score
        - extra_penalty
    )
    health_score = int(round(max(0.0, min(100.0, raw_health))))
    if health_score >= 80:
        grade = "healthy"
    elif health_score >= 52:
        grade = "degraded"
    else:
        grade = "critical"

    return health_score, grade, effective_signal_density, constraint_attention_avg, wasted_tokens


def _build_recommended_actions(findings: list[PathologyFinding]) -> list[SurgeryAction]:
    """Assemble the 4 canonical surgical options with exact affected indices, tiers & estimated savings."""
    by_action: dict[str, list[PathologyFinding]] = defaultdict(list)
    for f in findings:
        if f.recommended_action:
            by_action[f.recommended_action].append(f)

    specs: list[tuple[str, str, str, str, str]] = [
        (
            "prune_stale_tools",
            "切除过期重复工具载荷",
            "成对摘除已被后续读取覆盖的旧版工具调用与回执，并修复悬挂未闭合工具调用。",
            "最新文件/查询结果 100% 完整保留，且保证 tool_call/tool_result 合法配对。",
            "lossless",
        ),
        (
            "collapse_retry_spirals",
            "折叠连续报错重试死循环",
            "仅将连续失败的调用和回执折叠为摘要，保留中途对话和成功调用。",
            "保留首末两次报错的首行摘要，每行最多 120 个字符。",
            "bounded_lossy",
        ),
        (
            "pin_constraints_to_edges",
            "关键禁令锚定高注意力区",
            "提取中段注意力低谷核心红线，标准模式双端锚定，Cache-Safe 模式仅尾部追加零击穿。",
            "规则原文零删改，可零缓存击穿拉升召回位置。",
            "lossless",
        ),
        (
            "trim_verbose_tool_outputs",
            "首尾保真裁剪冗长工具日志",
            "对超长低信噪比工具回执保留头尾行及关键表头/异常行，折叠中间刷屏噪音。",
            "默认保留首尾、全部不变量/CiteFlow 坐标行和最多 4 行中间要点，跳过含已识别约束的回执。",
            "bounded_lossy",
        ),
    ]

    actions: list[SurgeryAction] = []
    for action_id, label, desc, guarantee, tier in specs:
        matched = by_action.get(action_id, [])
        affected = sorted({idx for f in matched for idx in f.block_indices})
        est_saved = sum(f.wasted_tokens for f in matched)
        actions.append(
            SurgeryAction(
                action_id=action_id,  # type: ignore[arg-type]
                label=label,
                description=desc,
                enabled=bool(matched),
                affected_block_indices=affected,
                estimated_tokens_saved=est_saved,
                preserve_guarantee=guarantee,
                compaction_tier=tier,  # type: ignore[arg-type]
            )
        )
    return actions


def _breakdown_by(blocks: list[ContextBlock], attr: str, total_tokens: int) -> list[RoleTokenBreakdown]:
    counts: dict[str, int] = defaultdict(int)
    tokens: dict[str, int] = defaultdict(int)
    for b in blocks:
        key = str(getattr(b, attr))
        counts[key] += 1
        tokens[key] += b.tokens

    return [
        RoleTokenBreakdown(
            category=cat,
            block_count=counts[cat],
            tokens=tok,
            pct=round((tok / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0,
        )
        for cat, tok in sorted(tokens.items(), key=lambda kv: kv[1], reverse=True)
    ]


def analyze_blocks(
    blocks: list[ContextBlock],
    *,
    session_id: str = "session",
    source_path: str = "<memory>",
    source_format: str = "custom",
    model_name: str = "claude-sonnet-4-5",
    raw_telemetry: Optional[dict[str, Any]] = None,
) -> MRIScanReport:
    """Run full ContextMRI v4.0 pathology diagnostics on an already-normalized list of ContextBlocks."""
    spec = get_model_spec(model_name)
    telemetry = _build_usage_telemetry(raw_telemetry, model_name)
    effective_limit = telemetry.model_context_window or spec.context_limit

    total_tokens = sum(b.tokens for b in blocks)
    max_turn, compounded_session_tokens, remaining_by_idx = _compute_compounding_metrics(blocks)
    slots = compute_attention_slots(blocks)

    pairs, protected = _pair_tool_results(blocks)
    stale_findings = _detect_stale_tool_bloat(blocks, remaining_by_idx, pairs)
    dangling_ids, dangling_findings = _detect_dangling_tool_calls(blocks, pairs)
    spiral_findings = _detect_retry_spirals(blocks, pairs, protected, remaining_by_idx)
    buried_findings = _detect_buried_constraints(blocks, slots, total_tokens)

    claimed_indices = {
        idx
        for f in (*stale_findings, *spiral_findings, *dangling_findings)
        for idx in f.block_indices
    }
    verbose_findings = _detect_verbose_tool_outputs(blocks, remaining_by_idx, claimed_indices)
    dup_instr_findings = _detect_redundant_instructions(blocks, remaining_by_idx)

    # Gen-4 diagnostics: CTX006, CTX009, CTX010, CTX011, CTX012
    specific_findings = [
        *stale_findings,
        *dangling_findings,
        *spiral_findings,
        *verbose_findings,
        *dup_instr_findings,
    ]
    low_snr_findings = _detect_low_snr_bloat(blocks, specific_findings, total_tokens, remaining_by_idx)
    cache_cliffs, cache_div_findings = _detect_cache_divergence(blocks, telemetry, total_tokens, max_turn)
    reasoning_tax_ratio, reasoning_findings = _detect_reasoning_bloat(blocks, telemetry, total_tokens)
    chaos_correlation, chaos_findings = _detect_chaos_amplification(
        blocks, spiral_findings, dangling_findings, remaining_by_idx
    )
    trace_tree, subagent_findings = _detect_subagent_amplification(blocks)

    extra_findings: list[PathologyFinding] = []
    if telemetry.embedded_tool_schema_tokens >= 2500:
        extra_findings.append(
            PathologyFinding(
                finding_id="embedded_tools_01",
                pathology_type="embedded_tool_bloat",
                severity="high" if telemetry.embedded_tool_schema_tokens >= 6000 else "medium",
                title=f"内嵌工具 Schema 上下文税：{telemetry.embedded_tool_count} 个工具占 {telemetry.embedded_tool_schema_tokens:,} tokens/轮",
                diagnosis=(
                    f"轨迹头部加载了 {telemetry.embedded_tool_count} 个外部工具定义，"
                    f"每轮固定占用约 {telemetry.embedded_tool_schema_tokens:,} tokens；"
                    f"建议配合 `context-mri audit-mcp` 拆分为按需延迟加载（Deferred Loading）。"
                ),
                block_indices=[],
                wasted_tokens=0,
                compounded_waste_tokens=telemetry.embedded_tool_schema_tokens * max_turn,
                recommended_action=None,
                evidence={
                    "embedded_tool_count": telemetry.embedded_tool_count,
                    "embedded_tool_schema_tokens": telemetry.embedded_tool_schema_tokens,
                },
            )
        )

    severity_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    findings = sorted(
        [
            *stale_findings,
            *dangling_findings,
            *spiral_findings,
            *buried_findings,
            *verbose_findings,
            *dup_instr_findings,
            *low_snr_findings,
            *cache_div_findings,
            *reasoning_findings,
            *chaos_findings,
            *subagent_findings,
            *extra_findings,
        ],
        key=lambda f: (severity_rank.get(f.severity, 9), -f.wasted_tokens, f.finding_id),
    )

    scored_blocks = _score_block_signals(blocks, findings)
    health_score, health_grade, eff_density, constraint_attn, wasted_tokens = compute_health_summary(
        scored_blocks, slots, findings
    )

    compounded_waste_tokens = sum(f.compounded_waste_tokens for f in findings)
    wasted_ratio_pct = round((wasted_tokens / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0
    utilization_pct = round((total_tokens / effective_limit) * 100.0, 2) if effective_limit > 0 else 0.0
    effective_hit_rate = (
        telemetry.observed_cache_hit_rate
        if telemetry.has_ground_truth and telemetry.observed_cache_hit_rate is not None
        else 0.85
    )

    return MRIScanReport(
        session_id=session_id,
        source_path=source_path,
        source_format=source_format,
        model_name=model_name,
        tokenizer_backend=active_tokenizer_backend(),
        total_blocks=len(scored_blocks),
        total_turns=max_turn,
        total_tokens=total_tokens,
        context_limit=effective_limit,
        utilization_pct=utilization_pct,
        role_breakdown=_breakdown_by(scored_blocks, "role", total_tokens),
        block_type_breakdown=_breakdown_by(scored_blocks, "block_type", total_tokens),
        single_turn_input_cost_usd=estimate_cost_usd(total_tokens, model_name),
        compounded_session_tokens=compounded_session_tokens,
        compounded_session_cost_usd=estimate_cost_usd(compounded_session_tokens, model_name),
        wasted_tokens=wasted_tokens,
        wasted_ratio_pct=wasted_ratio_pct,
        compounded_waste_tokens=compounded_waste_tokens,
        effective_signal_density=eff_density,
        constraint_attention_avg=constraint_attn,
        context_length_risk_factor=compute_context_length_risk_factor(total_tokens),
        reasoning_tax_ratio=reasoning_tax_ratio,
        health_score=health_score,
        health_grade=health_grade,  # type: ignore[arg-type]
        dangling_tool_call_ids=dangling_ids,
        cache_hit_rate_effective=round(effective_hit_rate, 3),
        telemetry=telemetry,
        chaos_correlation=chaos_correlation,
        trace_tree=trace_tree,
        cache_cliffs=cache_cliffs,
        blocks=scored_blocks,
        attention_slots=slots,
        findings=findings,
        recommended_actions=_build_recommended_actions(findings),
    )


def analyze_trace(
    source: Union[str, Path],
    *,
    format_hint: str = "auto",
    model_override: Optional[str] = None,
    is_raw_text: bool = False,
) -> MRIScanReport:
    """Load any supported trace file/string and execute full MRI pathology scan."""
    parsed: ParsedTrace = load_trace(
        source,
        format_hint=format_hint,
        model_override=model_override,
        is_raw_text=is_raw_text,
    )
    return analyze_blocks(
        parsed.blocks,
        session_id=parsed.session_id,
        source_path="<memory>" if is_raw_text else str(source),
        source_format=parsed.source_format,
        model_name=parsed.model_name,
        raw_telemetry=parsed.telemetry,
    )
