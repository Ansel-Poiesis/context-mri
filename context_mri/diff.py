"""Trace-vs-Trace and MCP-vs-MCP Regression Diff Engine (`context-mri diff`).

Enables deterministic PR / CI regression checks across agent trace snapshots and MCP server
tool catalogs, returning structured deltas, human-readable Markdown summaries, and CI exit codes.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Union

from pydantic import BaseModel, Field

from .mcp_auditor import MCPAuditReport, MCPFleetAuditReport, MCPToolCollision, MCPToolMetrics
from .models import MRIScanReport, PathologyFinding

DiffVerdictLiteral = Literal["IMPROVED", "UNCHANGED", "REGRESSION"]

_NUM_STRIP_RE = re.compile(r"\b\d[\d,\.]*\b")


def _stable_finding_key(finding: PathologyFinding) -> tuple[str, str]:
    ev = finding.evidence or {}
    target = ev.get("target") or ev.get("tool_name") or ev.get("signature")
    if isinstance(target, str) and target.strip():
        return (finding.pathology_type, target.strip().lower())
    norm_title = _NUM_STRIP_RE.sub("#", finding.title.strip().lower())
    norm_title = re.sub(r"\s+", " ", norm_title)
    return (finding.pathology_type, norm_title)


def _finding_summary(finding: PathologyFinding) -> dict[str, Any]:
    return {
        "pathology_type": finding.pathology_type,
        "severity": finding.severity,
        "title": finding.title,
        "wasted_tokens": finding.wasted_tokens,
        "block_indices": list(finding.block_indices),
    }


class TraceDiffReport(BaseModel):
    """Structured delta between a baseline and candidate MRIScanReport."""

    kind: Literal["trace"] = "trace"
    baseline_session_id: str
    candidate_session_id: str
    baseline_source: str
    candidate_source: str
    model_name: str
    tokens_before: int
    tokens_after: int
    tokens_delta: int
    tokens_delta_pct: float
    wasted_tokens_before: int
    wasted_tokens_after: int
    wasted_tokens_delta: int
    health_before: int
    health_after: int
    health_delta: int
    signal_density_before: float
    signal_density_after: float
    signal_density_delta: float
    constraint_attention_before: float
    constraint_attention_after: float
    constraint_attention_delta: float
    single_turn_cost_before_usd: float
    single_turn_cost_after_usd: float
    single_turn_cost_delta_usd: float
    dangling_before: int = 0
    dangling_after: int = 0
    new_findings: list[dict[str, Any]] = Field(default_factory=list)
    resolved_findings: list[dict[str, Any]] = Field(default_factory=list)
    persisting_findings: list[dict[str, Any]] = Field(default_factory=list)
    regression_reasons: list[str] = Field(default_factory=list)
    verdict: DiffVerdictLiteral = "UNCHANGED"
    exit_code: int = 0
    summary: str = ""


class MCPDiffReport(BaseModel):
    """Structured delta between a baseline and candidate MCP audit (single server or fleet)."""

    kind: Literal["mcp"] = "mcp"
    baseline_name: str
    candidate_name: str
    model_name: str
    tool_count_before: int
    tool_count_after: int
    tool_count_delta: int
    tokens_before: int
    tokens_after: int
    tokens_delta: int
    tokens_delta_pct: float
    cost_20turn_before_usd: float
    cost_20turn_after_usd: float
    cost_20turn_delta_usd: float
    health_before: int
    health_after: int
    health_delta: int
    added_tools: list[dict[str, Any]] = Field(default_factory=list)
    removed_tools: list[dict[str, Any]] = Field(default_factory=list)
    changed_tools: list[dict[str, Any]] = Field(default_factory=list)
    new_collisions: list[dict[str, Any]] = Field(default_factory=list)
    resolved_collisions: list[dict[str, Any]] = Field(default_factory=list)
    new_unbounded_list_tools: list[str] = Field(default_factory=list)
    regression_reasons: list[str] = Field(default_factory=list)
    verdict: DiffVerdictLiteral = "UNCHANGED"
    exit_code: int = 0
    summary: str = ""


def diff_traces(
    baseline: MRIScanReport,
    candidate: MRIScanReport,
    *,
    max_token_growth_pct: float = 15.0,
    max_health_drop: int = 5,
    max_waste_growth_tokens: int = 500,
    fail_on_new_high_severity: bool = True,
) -> TraceDiffReport:
    """Compare two MRIScanReports and detect context bloat, waste, or protocol regressions."""
    tokens_delta = candidate.total_tokens - baseline.total_tokens
    tokens_delta_pct = round((tokens_delta / baseline.total_tokens * 100.0), 2) if baseline.total_tokens > 0 else (100.0 if tokens_delta > 0 else 0.0)
    wasted_delta = candidate.wasted_tokens - baseline.wasted_tokens
    health_delta = candidate.health_score - baseline.health_score
    signal_delta = round(candidate.effective_signal_density - baseline.effective_signal_density, 2)
    attn_delta = round(candidate.constraint_attention_avg - baseline.constraint_attention_avg, 2)
    cost_delta = round(candidate.single_turn_input_cost_usd - baseline.single_turn_input_cost_usd, 6)

    base_map: dict[tuple[str, str], PathologyFinding] = {}
    for f in baseline.findings:
        base_map[_stable_finding_key(f)] = f

    cand_map: dict[tuple[str, str], PathologyFinding] = {}
    for f in candidate.findings:
        cand_map[_stable_finding_key(f)] = f

    new_findings = [_finding_summary(f) for k, f in cand_map.items() if k not in base_map]
    resolved_findings = [_finding_summary(f) for k, f in base_map.items() if k not in cand_map]
    persisting_findings = [_finding_summary(f) for k, f in cand_map.items() if k in base_map]

    dangling_before = len(baseline.dangling_tool_call_ids)
    dangling_after = len(candidate.dangling_tool_call_ids)

    reasons: list[str] = []
    if health_delta <= -abs(max_health_drop):
        reasons.append(f"Health score dropped by {abs(health_delta)} pts ({baseline.health_score} -> {candidate.health_score}).")
    if tokens_delta >= 200 and tokens_delta_pct >= max_token_growth_pct:
        reasons.append(f"Total context grew by +{tokens_delta:,} tokens (+{tokens_delta_pct:.1f}% >= {max_token_growth_pct:.1f}%).")
    if wasted_delta >= max_waste_growth_tokens:
        reasons.append(f"Wasted tokens increased by +{wasted_delta:,} ({baseline.wasted_tokens:,} -> {candidate.wasted_tokens:,}).")
    if dangling_after > dangling_before:
        reasons.append(f"Introduced {dangling_after - dangling_before} new dangling tool_call(s) (HTTP 400 risk).")
    if fail_on_new_high_severity:
        new_severe = [f for f in new_findings if f["severity"] in {"critical", "high"}]
        if new_severe:
            titles = ", ".join(f["pathology_type"] for f in new_severe[:3])
            reasons.append(f"Introduced {len(new_severe)} new high/critical pathology finding(s): {titles}.")

    if reasons:
        verdict: DiffVerdictLiteral = "REGRESSION"
        exit_code = 2
    elif health_delta > 0 or tokens_delta <= -50 or wasted_delta <= -50 or len(resolved_findings) > len(new_findings):
        verdict = "IMPROVED"
        exit_code = 0
    else:
        verdict = "UNCHANGED"
        exit_code = 0

    sign_tok = "+" if tokens_delta >= 0 else ""
    sign_hp = "+" if health_delta >= 0 else ""
    summary = (
        f"[{verdict}] Tokens {baseline.total_tokens:,} -> {candidate.total_tokens:,} ({sign_tok}{tokens_delta:,}, {sign_tok}{tokens_delta_pct:.1f}%) | "
        f"Health {baseline.health_score} -> {candidate.health_score} ({sign_hp}{health_delta}) | "
        f"Findings +{len(new_findings)} / -{len(resolved_findings)}"
    )

    return TraceDiffReport(
        baseline_session_id=baseline.session_id,
        candidate_session_id=candidate.session_id,
        baseline_source=baseline.source_path,
        candidate_source=candidate.source_path,
        model_name=candidate.model_name,
        tokens_before=baseline.total_tokens,
        tokens_after=candidate.total_tokens,
        tokens_delta=tokens_delta,
        tokens_delta_pct=tokens_delta_pct,
        wasted_tokens_before=baseline.wasted_tokens,
        wasted_tokens_after=candidate.wasted_tokens,
        wasted_tokens_delta=wasted_delta,
        health_before=baseline.health_score,
        health_after=candidate.health_score,
        health_delta=health_delta,
        signal_density_before=baseline.effective_signal_density,
        signal_density_after=candidate.effective_signal_density,
        signal_density_delta=signal_delta,
        constraint_attention_before=baseline.constraint_attention_avg,
        constraint_attention_after=candidate.constraint_attention_avg,
        constraint_attention_delta=attn_delta,
        single_turn_cost_before_usd=baseline.single_turn_input_cost_usd,
        single_turn_cost_after_usd=candidate.single_turn_input_cost_usd,
        single_turn_cost_delta_usd=cost_delta,
        dangling_before=dangling_before,
        dangling_after=dangling_after,
        new_findings=new_findings,
        resolved_findings=resolved_findings,
        persisting_findings=persisting_findings,
        regression_reasons=reasons,
        verdict=verdict,
        exit_code=exit_code,
        summary=summary,
    )


def _normalize_mcp_snapshot(
    report: Union[MCPAuditReport, MCPFleetAuditReport],
) -> tuple[str, str, int, int, float, int, dict[str, MCPToolMetrics], dict[tuple[str, str], MCPToolCollision]]:
    if isinstance(report, MCPFleetAuditReport):
        name = f"fleet({report.server_count} servers)"
        tools: dict[str, MCPToolMetrics] = {}
        collisions: dict[tuple[str, str], MCPToolCollision] = {}
        for srv in report.servers:
            for t in srv.tools:
                tools[f"{srv.server_name}:{t.name}"] = t
            for c in srv.collisions:
                pair = tuple(sorted([f"{c.server_a}:{c.tool_a}", f"{c.server_b}:{c.tool_b}"]))
                collisions[(pair[0], pair[1])] = c
        for c in report.cross_server_collisions:
            pair = tuple(sorted([f"{c.server_a}:{c.tool_a}", f"{c.server_b}:{c.tool_b}"]))
            collisions[(pair[0], pair[1])] = c
        return (
            name,
            report.model_name,
            report.total_tool_count,
            report.total_schema_tokens,
            report.compounded_20turn_cost_usd,
            report.overall_health_score,
            tools,
            collisions,
        )

    tools = {t.name: t for t in report.tools}
    collisions = {}
    for c in report.collisions:
        pair = tuple(sorted([c.tool_a, c.tool_b]))
        collisions[(pair[0], pair[1])] = c
    return (
        report.server_name,
        report.model_name,
        report.tool_count,
        report.total_schema_tokens,
        report.compounded_20turn_cost_usd,
        report.health_score,
        tools,
        collisions,
    )


def diff_mcp_audits(
    baseline: Union[MCPAuditReport, MCPFleetAuditReport],
    candidate: Union[MCPAuditReport, MCPFleetAuditReport],
    *,
    max_token_growth: int = 250,
    max_token_growth_pct: float = 10.0,
    max_health_drop: int = 5,
    fail_on_new_collision: bool = True,
    fail_on_new_unbounded_list: bool = True,
) -> MCPDiffReport:
    """Compare two MCP server or fleet audits to catch schema tax creep and tool collisions in CI."""
    b_name, _b_model, b_cnt, b_tok, b_cost, b_hp, b_tools, b_colls = _normalize_mcp_snapshot(baseline)
    c_name, c_model, c_cnt, c_tok, c_cost, c_hp, c_tools, c_colls = _normalize_mcp_snapshot(candidate)

    tok_delta = c_tok - b_tok
    tok_delta_pct = round((tok_delta / b_tok * 100.0), 2) if b_tok > 0 else (100.0 if tok_delta > 0 else 0.0)
    hp_delta = c_hp - b_hp
    cost_delta = round(c_cost - b_cost, 6)

    added_tools = [
        {"name": k, "server_name": t.server_name, "tokens": t.tokens, "is_listy": t.is_listy, "has_pagination_cap": t.has_pagination_cap}
        for k, t in sorted(c_tools.items())
        if k not in b_tools
    ]
    removed_tools = [
        {"name": k, "server_name": t.server_name, "tokens": t.tokens}
        for k, t in sorted(b_tools.items())
        if k not in c_tools
    ]
    changed_tools: list[dict[str, Any]] = []
    for k in sorted(set(b_tools) & set(c_tools)):
        bt = b_tools[k]
        ct = c_tools[k]
        if bt.tokens != ct.tokens:
            changed_tools.append(
                {
                    "name": k,
                    "server_name": ct.server_name,
                    "tokens_before": bt.tokens,
                    "tokens_after": ct.tokens,
                    "delta": ct.tokens - bt.tokens,
                }
            )
    changed_tools.sort(key=lambda item: -abs(item["delta"]))

    new_collisions = [
        {
            "tool_a": f"{c.server_a}:{c.tool_a}",
            "tool_b": f"{c.server_b}:{c.tool_b}",
            "similarity": c.similarity,
            "shared_terms": list(c.shared_terms),
        }
        for k, c in c_colls.items()
        if k not in b_colls
    ]
    resolved_collisions = [
        {
            "tool_a": f"{c.server_a}:{c.tool_a}",
            "tool_b": f"{c.server_b}:{c.tool_b}",
            "similarity": c.similarity,
        }
        for k, c in b_colls.items()
        if k not in c_colls
    ]

    b_unbounded = {k for k, t in b_tools.items() if t.is_listy and not t.has_pagination_cap}
    c_unbounded = {k for k, t in c_tools.items() if t.is_listy and not t.has_pagination_cap}
    new_unbounded = sorted(c_unbounded - b_unbounded)

    reasons: list[str] = []
    if tok_delta >= max_token_growth and (b_tok == 0 or tok_delta_pct >= max_token_growth_pct):
        reasons.append(f"MCP eager schema tax grew by +{tok_delta:,} tok/turn (+{tok_delta_pct:.1f}% >= {max_token_growth_pct:.1f}%).")
    if hp_delta <= -abs(max_health_drop):
        reasons.append(f"MCP health score dropped by {abs(hp_delta)} pts ({b_hp} -> {c_hp}).")
    if fail_on_new_collision and new_collisions:
        reasons.append(f"Introduced {len(new_collisions)} new semantic tool collision(s).")
    if fail_on_new_unbounded_list and new_unbounded:
        reasons.append(f"Introduced {len(new_unbounded)} unbounded list/search tool(s): {', '.join(new_unbounded[:4])}.")

    if reasons:
        verdict: DiffVerdictLiteral = "REGRESSION"
        exit_code = 2
    elif hp_delta > 0 or tok_delta <= -30 or len(resolved_collisions) > len(new_collisions):
        verdict = "IMPROVED"
        exit_code = 0
    else:
        verdict = "UNCHANGED"
        exit_code = 0

    sign_tok = "+" if tok_delta >= 0 else ""
    sign_hp = "+" if hp_delta >= 0 else ""
    summary = (
        f"[{verdict}] MCP Schema Tax {b_tok:,} -> {c_tok:,} tok/turn ({sign_tok}{tok_delta:,}, {sign_tok}{tok_delta_pct:.1f}%) | "
        f"Tools {b_cnt} -> {c_cnt} | Health {b_hp} -> {c_hp} ({sign_hp}{hp_delta}) | "
        f"Collisions +{len(new_collisions)} / -{len(resolved_collisions)}"
    )

    return MCPDiffReport(
        baseline_name=b_name,
        candidate_name=c_name,
        model_name=c_model,
        tool_count_before=b_cnt,
        tool_count_after=c_cnt,
        tool_count_delta=c_cnt - b_cnt,
        tokens_before=b_tok,
        tokens_after=c_tok,
        tokens_delta=tok_delta,
        tokens_delta_pct=tok_delta_pct,
        cost_20turn_before_usd=b_cost,
        cost_20turn_after_usd=c_cost,
        cost_20turn_delta_usd=cost_delta,
        health_before=b_hp,
        health_after=c_hp,
        health_delta=hp_delta,
        added_tools=added_tools,
        removed_tools=removed_tools,
        changed_tools=changed_tools,
        new_collisions=new_collisions,
        resolved_collisions=resolved_collisions,
        new_unbounded_list_tools=new_unbounded,
        regression_reasons=reasons,
        verdict=verdict,
        exit_code=exit_code,
        summary=summary,
    )


def format_diff_markdown(diff: Union[TraceDiffReport, MCPDiffReport]) -> str:
    """Render a concise GitHub PR / terminal Markdown report for either diff kind."""
    if isinstance(diff, TraceDiffReport):
        lines = [
            f"## ContextMRI Trace Diff ({diff.verdict})",
            "",
            f"- **Baseline**: `{diff.baseline_source}` ({diff.tokens_before:,} tok, Health {diff.health_before}/100)",
            f"- **Candidate**: `{diff.candidate_source}` ({diff.tokens_after:,} tok, Health {diff.health_after}/100)",
            f"- **Delta**: `{diff.tokens_delta:+,}` tokens (`{diff.tokens_delta_pct:+.1f}%`), Waste `{diff.wasted_tokens_delta:+,}` tok, Health `{diff.health_delta:+d}`",
            f"- **Signal Density**: `{diff.signal_density_before:.1f}% -> {diff.signal_density_after:.1f}%` (`{diff.signal_density_delta:+.1f} pp`)",
            f"- **Single-Turn Input Cost**: `${diff.single_turn_cost_before_usd:.4f} -> ${diff.single_turn_cost_after_usd:.4f}` (`{diff.single_turn_cost_delta_usd:+.4f}`)",
        ]
        if diff.regression_reasons:
            lines.extend(["", "### Regression Triggers"])
            for r in diff.regression_reasons:
                lines.append(f"- {r}")
        if diff.new_findings:
            lines.extend(["", "### Newly Introduced Pathologies"])
            for f in diff.new_findings:
                lines.append(f"- `[{f['severity'].upper()}]` {f['title']} ({f['wasted_tokens']:,} tok)")
        if diff.resolved_findings:
            lines.extend(["", "### Resolved Pathologies"])
            for f in diff.resolved_findings:
                lines.append(f"- `{f['pathology_type']}` {f['title']}")
        return "\n".join(lines) + "\n"

    lines = [
        f"## ContextMRI MCP Schema Diff ({diff.verdict})",
        "",
        f"- **Baseline**: `{diff.baseline_name}` ({diff.tool_count_before} tools, {diff.tokens_before:,} tok/turn, Health {diff.health_before}/100)",
        f"- **Candidate**: `{diff.candidate_name}` ({diff.tool_count_after} tools, {diff.tokens_after:,} tok/turn, Health {diff.health_after}/100)",
        f"- **Delta**: `{diff.tokens_delta:+,}` tok/turn (`{diff.tokens_delta_pct:+.1f}%`), 20-turn cost `{diff.cost_20turn_delta_usd:+.4f}` USD, Health `{diff.health_delta:+d}`",
    ]
    if diff.regression_reasons:
        lines.extend(["", "### Regression Triggers"])
        for r in diff.regression_reasons:
            lines.append(f"- {r}")
    if diff.added_tools:
        lines.extend(["", "### Added Tools"])
        for t in diff.added_tools[:15]:
            lines.append(f"- `{t['name']}` (+{t['tokens']:,} tok/turn)")
    if diff.changed_tools:
        lines.extend(["", "### Modified Tool Schemas"])
        for t in diff.changed_tools[:15]:
            lines.append(f"- `{t['name']}`: {t['tokens_before']:,} -> {t['tokens_after']:,} tok (`{t['delta']:+,}`)")
    if diff.new_collisions:
        lines.extend(["", "### New Tool Collisions"])
        for c in diff.new_collisions:
            lines.append(f"- `{c['tool_a']}` vs `{c['tool_b']}` (similarity `{c['similarity']:.2f}`)")
    return "\n".join(lines) + "\n"
