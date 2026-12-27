"""Trace-vs-Trace and MCP-vs-MCP Regression Diff Engine (`context-mri diff`) & Offline Visual Diff HTML (v4.0).

Enables deterministic PR / CI regression checks across agent trace snapshots and MCP server
tool catalogs, returning structured deltas, injection-proof Markdown summaries, offline
single-file Visual Diff HTML reports, and CI exit codes.
"""

from __future__ import annotations

import functools
import html
import json
import re
from pathlib import Path
from typing import Any, Literal, Union

from pydantic import BaseModel, Field

from .io_utils import atomic_write_text
from .mcp_auditor import MCPAuditReport, MCPFleetAuditReport, MCPToolCollision, MCPToolMetrics
from .models import MRIScanReport, PathologyFinding
from .redactor import (
    escape_markdown_code,
    escape_markdown_prose,
    redact_text,
    redact_value,
    safe_display_source,
)

DiffVerdictLiteral = Literal["IMPROVED", "UNCHANGED", "REGRESSION"]

_NUM_STRIP_RE = re.compile(r"\b\d[\d,\.]*\b")
_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


def _redact_mcp_server_name(name: str) -> str:
    """Redact MCP server identifier while preserving scoped package names like @scope/pkg."""
    if not name:
        return name
    if (
        "://" in name
        or "\\" in name
        or name.startswith(("/", "./", "../", "~"))
        or _WIN_DRIVE_PREFIX_RE.match(name) is not None
    ):
        return safe_display_source(name)
    return redact_text(name)[0]


@functools.lru_cache(maxsize=1)
def _load_shared_tokens_css() -> str:
    tokens_path = Path(__file__).with_name("report_ui") / "tokens.css"
    return tokens_path.read_text(encoding="utf-8")


def _safe_json_for_html(obj: Any) -> str:
    """Serialize JSON safely for inline <script> blocks with complete tag/entity/separator escaping."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _safe_md_prose(text: str) -> str:
    """Escape untrusted prose for GitHub PR Markdown (zero HTML, backtick, heading, or link breakout)."""
    escaped = escape_markdown_prose(text)
    return escaped.replace("[", "\\[").replace("]", "\\]")


def _fmt_usd_delta(delta: float, decimals: int = 4) -> str:
    sign = "+" if delta >= 0 else "-"
    return f"{sign}${abs(delta):.{decimals}f}"


def _signal_density_pct(diff: "TraceDiffReport") -> tuple[float, float, float]:
    """Convert 0..1 signal density ratios to percentage values and percentage-point delta."""
    before_pct = round(diff.signal_density_before * 100.0, 2)
    after_pct = round(diff.signal_density_after * 100.0, 2)
    delta_pp = round((diff.signal_density_after - diff.signal_density_before) * 100.0, 2)
    return before_pct, after_pct, delta_pp


def _stable_finding_key(finding: PathologyFinding) -> tuple[str, str]:
    """Build a collision-resistant identity key that preserves multi-instance findings (e.g. buried_constraint)."""
    ev = finding.evidence or {}
    tool_name = ev.get("tool_name")
    target = ev.get("target") or ev.get("signature") or ev.get("tool_call_id") or ev.get("call_id")
    if isinstance(target, str) and target.strip():
        prefix = f"{tool_name.strip().lower()}:" if isinstance(tool_name, str) and tool_name.strip() else ""
        return (finding.pathology_type, f"{prefix}{target.strip().lower()}")

    if isinstance(tool_name, str) and tool_name.strip():
        blk = f"@b{finding.block_indices[0]}-{finding.block_indices[-1]}" if finding.block_indices else ""
        return (finding.pathology_type, f"{tool_name.strip().lower()}{blk}")

    # Disambiguate multiple buried_constraint findings by normalized constraint content / preview / block range
    constraints = ev.get("constraints")
    if isinstance(constraints, list):
        clean_c = sorted(
            {
                re.sub(r"\s+", " ", c.strip().lower())[:120]
                for c in constraints
                if isinstance(c, str) and c.strip()
            }
        )
        if clean_c:
            return (finding.pathology_type, "|".join(clean_c))

    preview = ev.get("preview")
    if isinstance(preview, str) and preview.strip():
        norm_prev = re.sub(r"\s+", " ", preview.strip().lower())[:120]
        return (finding.pathology_type, norm_prev)

    # Disambiguate retry spirals by tool sequence + sample error + block span
    tools = ev.get("tools")
    if isinstance(tools, list) and tools:
        t_sig = ",".join(str(x).strip().lower() for x in tools if str(x).strip())
        err = re.sub(r"\s+", " ", str(ev.get("sample_error") or "").strip().lower())[:80]
        blk = f"@b{finding.block_indices[0]}-{finding.block_indices[-1]}" if finding.block_indices else ""
        return (finding.pathology_type, f"{t_sig}|{err}{blk}")

    norm_title = _NUM_STRIP_RE.sub("#", finding.title.strip().lower())
    norm_title = re.sub(r"\s+", " ", norm_title)
    if finding.pathology_type == "buried_constraint":
        if finding.block_indices:
            blk = f"b{finding.block_indices[0]}-{finding.block_indices[-1]}"
            return (finding.pathology_type, f"{norm_title}@{blk}")
        if finding.finding_id:
            return (finding.pathology_type, f"{norm_title}#{finding.finding_id.strip().lower()}")
    return (finding.pathology_type, norm_title)


def _index_findings(findings: list[PathologyFinding]) -> dict[tuple[str, str, int], PathologyFinding]:
    """Index findings with an occurrence ordinal so duplicate instances are never silently overwritten."""
    counts: dict[tuple[str, str], int] = {}
    indexed: dict[tuple[str, str, int], PathologyFinding] = {}
    for f in findings:
        base = _stable_finding_key(f)
        occ = counts.get(base, 0)
        counts[base] = occ + 1
        indexed[(base[0], base[1], occ)] = f
    return indexed


def _finding_summary(finding: PathologyFinding) -> dict[str, Any]:
    return {
        "finding_id": finding.finding_id,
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
    signal_density_delta_pp: float = 0.0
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
    redact: bool = False,
) -> TraceDiffReport:
    """Compare two MRIScanReports and detect context bloat, waste, or protocol regressions."""
    tokens_delta = candidate.total_tokens - baseline.total_tokens
    tokens_delta_pct = (
        round((tokens_delta / baseline.total_tokens * 100.0), 2)
        if baseline.total_tokens > 0
        else (100.0 if tokens_delta > 0 else 0.0)
    )
    wasted_delta = candidate.wasted_tokens - baseline.wasted_tokens
    health_delta = candidate.health_score - baseline.health_score
    signal_delta = round(candidate.effective_signal_density - baseline.effective_signal_density, 4)
    signal_delta_pp = round((candidate.effective_signal_density - baseline.effective_signal_density) * 100.0, 2)
    attn_delta = round(candidate.constraint_attention_avg - baseline.constraint_attention_avg, 2)
    cost_delta = round(candidate.single_turn_input_cost_usd - baseline.single_turn_input_cost_usd, 6)

    base_map = _index_findings(baseline.findings)
    cand_map = _index_findings(candidate.findings)

    new_findings = [_finding_summary(f) for k, f in cand_map.items() if k not in base_map]
    resolved_findings = [_finding_summary(f) for k, f in base_map.items() if k not in cand_map]
    persisting_findings = [_finding_summary(f) for k, f in cand_map.items() if k in base_map]

    dangling_before = len(baseline.dangling_tool_call_ids)
    dangling_after = len(candidate.dangling_tool_call_ids)

    reasons: list[str] = []
    if health_delta <= -abs(max_health_drop):
        reasons.append(f"Health score dropped by {abs(health_delta)} pts ({baseline.health_score} → {candidate.health_score}).")
    if tokens_delta >= 200 and tokens_delta_pct >= max_token_growth_pct:
        reasons.append(f"Total context grew by +{tokens_delta:,} tokens (+{tokens_delta_pct:.1f}% >= {max_token_growth_pct:.1f}%).")
    if wasted_delta >= max_waste_growth_tokens:
        reasons.append(f"Wasted tokens increased by +{wasted_delta:,} ({baseline.wasted_tokens:,} → {candidate.wasted_tokens:,}).")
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
        f"[{verdict}] Tokens {baseline.total_tokens:,} → {candidate.total_tokens:,} ({sign_tok}{tokens_delta:,}, {sign_tok}{tokens_delta_pct:.1f}%) | "
        f"Health {baseline.health_score} → {candidate.health_score} ({sign_hp}{health_delta}) | "
        f"Findings +{len(new_findings)} / -{len(resolved_findings)}"
    )

    b_sid = baseline.session_id
    c_sid = candidate.session_id
    b_src = baseline.source_path
    c_src = candidate.source_path
    if redact:
        b_sid = redact_text(b_sid)[0]
        c_sid = redact_text(c_sid)[0]
        b_src = safe_display_source(b_src)
        c_src = safe_display_source(c_src)
        new_findings = redact_value(new_findings)[0]
        resolved_findings = redact_value(resolved_findings)[0]
        persisting_findings = redact_value(persisting_findings)[0]
        reasons = redact_value(reasons)[0]
        summary = redact_text(summary)[0]

    return TraceDiffReport(
        baseline_session_id=b_sid,
        candidate_session_id=c_sid,
        baseline_source=b_src,
        candidate_source=c_src,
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
        signal_density_delta_pp=signal_delta_pp,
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
    redact: bool = False,
) -> MCPDiffReport:
    """Compare two MCP server or fleet audits to catch schema tax creep and tool collisions in CI."""
    b_name, _b_model, b_cnt, b_tok, b_cost, b_hp, b_tools, b_colls = _normalize_mcp_snapshot(baseline)
    c_name, c_model, c_cnt, c_tok, c_cost, c_hp, c_tools, c_colls = _normalize_mcp_snapshot(candidate)

    tok_delta = c_tok - b_tok
    tok_delta_pct = round((tok_delta / b_tok * 100.0), 2) if b_tok > 0 else (100.0 if tok_delta > 0 else 0.0)
    hp_delta = c_hp - b_hp
    cost_delta = round(c_cost - b_cost, 6)

    added_tools = [
        {
            "name": k,
            "server_name": t.server_name,
            "tokens": t.tokens,
            "is_listy": t.is_listy,
            "has_pagination_cap": t.has_pagination_cap,
        }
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
        reasons.append(f"MCP health score dropped by {abs(hp_delta)} pts ({b_hp} → {c_hp}).")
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
        f"[{verdict}] MCP Schema Tax {b_tok:,} → {c_tok:,} tok/turn ({sign_tok}{tok_delta:,}, {sign_tok}{tok_delta_pct:.1f}%) | "
        f"Tools {b_cnt} → {c_cnt} | Health {b_hp} → {c_hp} ({sign_hp}{hp_delta}) | "
        f"Collisions +{len(new_collisions)} / -{len(resolved_collisions)}"
    )

    if redact:
        b_name = _redact_mcp_server_name(b_name)
        c_name = _redact_mcp_server_name(c_name)
        added_tools = redact_value(added_tools)[0]
        removed_tools = redact_value(removed_tools)[0]
        changed_tools = redact_value(changed_tools)[0]
        new_collisions = redact_value(new_collisions)[0]
        resolved_collisions = redact_value(resolved_collisions)[0]
        new_unbounded = redact_value(new_unbounded)[0]
        reasons = redact_value(reasons)[0]
        summary = redact_text(summary)[0]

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


def _redact_diff_for_export(
    diff: Union[TraceDiffReport, MCPDiffReport],
) -> Union[TraceDiffReport, MCPDiffReport]:
    """Return a redacted copy of TraceDiffReport or MCPDiffReport safe for sharing/PR/HTML."""
    if isinstance(diff, TraceDiffReport):
        return diff.model_copy(
            update={
                "baseline_session_id": redact_text(diff.baseline_session_id)[0],
                "candidate_session_id": redact_text(diff.candidate_session_id)[0],
                "baseline_source": safe_display_source(diff.baseline_source),
                "candidate_source": safe_display_source(diff.candidate_source),
                "new_findings": redact_value(diff.new_findings)[0],
                "resolved_findings": redact_value(diff.resolved_findings)[0],
                "persisting_findings": redact_value(diff.persisting_findings)[0],
                "regression_reasons": redact_value(diff.regression_reasons)[0],
                "summary": redact_text(diff.summary)[0],
            }
        )
    b_name = _redact_mcp_server_name(diff.baseline_name)
    c_name = _redact_mcp_server_name(diff.candidate_name)
    return diff.model_copy(
        update={
            "baseline_name": b_name,
            "candidate_name": c_name,
            "added_tools": redact_value(diff.added_tools)[0],
            "removed_tools": redact_value(diff.removed_tools)[0],
            "changed_tools": redact_value(diff.changed_tools)[0],
            "new_collisions": redact_value(diff.new_collisions)[0],
            "resolved_collisions": redact_value(diff.resolved_collisions)[0],
            "new_unbounded_list_tools": redact_value(diff.new_unbounded_list_tools)[0],
            "regression_reasons": redact_value(diff.regression_reasons)[0],
            "summary": redact_text(diff.summary)[0],
        }
    )


def format_diff_markdown(diff: Union[TraceDiffReport, MCPDiffReport], *, redact: bool = False) -> str:
    """Render an injection-proof GitHub PR / terminal Markdown report for either diff kind."""
    view = _redact_diff_for_export(diff) if redact else diff

    if isinstance(view, TraceDiffReport):
        sd_before_pct, sd_after_pct, sd_delta_pp = _signal_density_pct(view)
        lines = [
            f"## ContextMRI Trace Diff ({view.verdict})",
            "",
            f"- **Baseline**: {escape_markdown_code(view.baseline_source)} ({view.tokens_before:,} tok, Health {view.health_before}/100)",
            f"- **Candidate**: {escape_markdown_code(view.candidate_source)} ({view.tokens_after:,} tok, Health {view.health_after}/100)",
            f"- **Delta**: `{view.tokens_delta:+,}` tokens (`{view.tokens_delta_pct:+.1f}%`), Waste `{view.wasted_tokens_delta:+,}` tok, Health `{view.health_delta:+d}`",
            f"- **Signal Density**: `{sd_before_pct:.1f}% → {sd_after_pct:.1f}%` (`{sd_delta_pp:+.1f} pp`)",
            f"- **Single-Turn Input Cost**: `${view.single_turn_cost_before_usd:.4f} → ${view.single_turn_cost_after_usd:.4f}` (`{_fmt_usd_delta(view.single_turn_cost_delta_usd)}`)",
        ]
        if view.regression_reasons:
            lines.extend(["", "### Regression Triggers"])
            for r in view.regression_reasons:
                lines.append(f"- {_safe_md_prose(r)}")
        if view.new_findings:
            lines.extend(["", "### Newly Introduced Pathologies"])
            for f in view.new_findings:
                sev_code = escape_markdown_code(f"[{str(f.get('severity', '')).upper()}]")
                title_safe = _safe_md_prose(str(f.get("title", "")))
                wasted = int(f.get("wasted_tokens", 0) or 0)
                lines.append(f"- {sev_code} {title_safe} ({wasted:,} tok)")
        if view.resolved_findings:
            lines.extend(["", "### Resolved Pathologies"])
            for f in view.resolved_findings:
                ptype_code = escape_markdown_code(str(f.get("pathology_type", "")))
                title_safe = _safe_md_prose(str(f.get("title", "")))
                lines.append(f"- {ptype_code} {title_safe}")
        return "\n".join(lines) + "\n"

    lines = [
        f"## ContextMRI MCP Schema Diff ({view.verdict})",
        "",
        f"- **Baseline**: {escape_markdown_code(view.baseline_name)} ({view.tool_count_before} tools, {view.tokens_before:,} tok/turn, Health {view.health_before}/100)",
        f"- **Candidate**: {escape_markdown_code(view.candidate_name)} ({view.tool_count_after} tools, {view.tokens_after:,} tok/turn, Health {view.health_after}/100)",
        f"- **Delta**: `{view.tokens_delta:+,}` tok/turn (`{view.tokens_delta_pct:+.1f}%`), 20-turn cost `{_fmt_usd_delta(view.cost_20turn_delta_usd)}` USD, Health `{view.health_delta:+d}`",
    ]
    if view.regression_reasons:
        lines.extend(["", "### Regression Triggers"])
        for r in view.regression_reasons:
            lines.append(f"- {_safe_md_prose(r)}")
    if view.added_tools:
        lines.extend(["", "### Added Tools"])
        for t in view.added_tools[:15]:
            lines.append(f"- {escape_markdown_code(str(t.get('name', '')))} (+{int(t.get('tokens', 0)):,} tok/turn)")
    if view.changed_tools:
        lines.extend(["", "### Modified Tool Schemas"])
        for t in view.changed_tools[:15]:
            lines.append(
                f"- {escape_markdown_code(str(t.get('name', '')))}: "
                f"{int(t.get('tokens_before', 0)):,} → {int(t.get('tokens_after', 0)):,} tok (`{int(t.get('delta', 0)):+,}`)"
            )
    if view.new_collisions:
        lines.extend(["", "### New Tool Collisions"])
        for c in view.new_collisions:
            lines.append(
                f"- {escape_markdown_code(str(c.get('tool_a', '')))} vs {escape_markdown_code(str(c.get('tool_b', '')))} "
                f"(similarity `{float(c.get('similarity', 0.0)):.2f}`)"
            )
    return "\n".join(lines) + "\n"


def render_diff_html_report(
    diff: Union[TraceDiffReport, MCPDiffReport],
    *,
    redact: bool = True,
    embed: bool = False,
) -> str:
    """Render an offline, zero-CDN, single-file Visual Diff HTML report for Trace or MCP diffs."""
    view = _redact_diff_for_export(diff) if redact else diff
    pr_markdown = format_diff_markdown(view, redact=False)
    tokens_css = _load_shared_tokens_css()

    if isinstance(view, TraceDiffReport):
        sd_b, sd_a, sd_pp = _signal_density_pct(view)
        payload: dict[str, Any] = {
            "kind": "trace",
            "verdict": view.verdict,
            "model_name": view.model_name,
            "baseline_label": view.baseline_source,
            "candidate_label": view.candidate_source,
            "metrics": [
                {
                    "label": "总 Token 数",
                    "before": f"{view.tokens_before:,}",
                    "after": f"{view.tokens_after:,}",
                    "delta": f"{view.tokens_delta:+,} ({view.tokens_delta_pct:+.1f}%)",
                    "tone": "good" if view.tokens_delta < 0 else ("bad" if view.tokens_delta > 0 else "neutral"),
                },
                {
                    "label": "单轮输入成本",
                    "before": f"${view.single_turn_cost_before_usd:.4f}",
                    "after": f"${view.single_turn_cost_after_usd:.4f}",
                    "delta": _fmt_usd_delta(view.single_turn_cost_delta_usd),
                    "tone": "good" if view.single_turn_cost_delta_usd < 0 else ("bad" if view.single_turn_cost_delta_usd > 0 else "neutral"),
                },
                {
                    "label": "有效信号密度",
                    "before": f"{sd_b:.1f}%",
                    "after": f"{sd_a:.1f}%",
                    "delta": f"{sd_pp:+.1f} pp",
                    "tone": "good" if sd_pp > 0 else ("bad" if sd_pp < 0 else "neutral"),
                },
                {
                    "label": "健康评分",
                    "before": f"{view.health_before}",
                    "after": f"{view.health_after}",
                    "delta": f"{view.health_delta:+d} / 100",
                    "tone": "good" if view.health_delta > 0 else ("bad" if view.health_delta < 0 else "neutral"),
                },
            ],
            "regression_reasons": list(view.regression_reasons),
            "added_or_regressed": [
                {
                    "tag": str(f.get("severity", "info")),
                    "code": str(f.get("pathology_type", "")),
                    "title": str(f.get("title", "")),
                    "detail": f"浪费 {int(f.get('wasted_tokens', 0)):,} tok",
                }
                for f in view.new_findings
            ],
            "resolved_or_improved": [
                {
                    "tag": "resolved",
                    "code": str(f.get("pathology_type", "")),
                    "title": str(f.get("title", "")),
                    "detail": f"原浪费 {int(f.get('wasted_tokens', 0)):,} tok",
                }
                for f in view.resolved_findings
            ],
            "persisting": [
                {
                    "tag": str(f.get("severity", "info")),
                    "code": str(f.get("pathology_type", "")),
                    "title": str(f.get("title", "")),
                    "detail": f"{int(f.get('wasted_tokens', 0)):,} tok",
                }
                for f in view.persisting_findings
            ],
            "markdown": pr_markdown,
        }
        title_str = f"ContextMRI Trace Diff | {view.verdict}"
    else:
        regressed_items: list[dict[str, Any]] = []
        for t in view.added_tools:
            regressed_items.append(
                {
                    "tag": "high" if (t.get("is_listy") and not t.get("has_pagination_cap")) else "medium",
                    "code": "added_tool",
                    "title": str(t.get("name", "")),
                    "detail": f"+{int(t.get('tokens', 0)):,} tok/轮",
                }
            )
        for t in view.changed_tools:
            if int(t.get("delta", 0)) > 0:
                regressed_items.append(
                    {
                        "tag": "medium",
                        "code": "schema_growth",
                        "title": str(t.get("name", "")),
                        "detail": f"{int(t.get('tokens_before', 0)):,} → {int(t.get('tokens_after', 0)):,} tok (+{int(t.get('delta', 0)):,})",
                    }
                )
        for c in view.new_collisions:
            regressed_items.append(
                {
                    "tag": "high",
                    "code": "new_collision",
                    "title": f"{c.get('tool_a', '')} vs {c.get('tool_b', '')}",
                    "detail": f"相似度 {float(c.get('similarity', 0.0)) * 100:.0f}%",
                }
            )
        for name in view.new_unbounded_list_tools:
            regressed_items.append(
                {
                    "tag": "critical",
                    "code": "unbounded_list",
                    "title": str(name),
                    "detail": "缺少 limit / page_size 分页上限",
                }
            )

        improved_items: list[dict[str, Any]] = []
        for t in view.removed_tools:
            improved_items.append(
                {
                    "tag": "resolved",
                    "code": "removed_tool",
                    "title": str(t.get("name", "")),
                    "detail": f"-{int(t.get('tokens', 0)):,} tok/轮",
                }
            )
        for t in view.changed_tools:
            if int(t.get("delta", 0)) < 0:
                improved_items.append(
                    {
                        "tag": "resolved",
                        "code": "schema_slimmed",
                        "title": str(t.get("name", "")),
                        "detail": f"{int(t.get('tokens_before', 0)):,} → {int(t.get('tokens_after', 0)):,} tok ({int(t.get('delta', 0)):,})",
                    }
                )
        for c in view.resolved_collisions:
            improved_items.append(
                {
                    "tag": "resolved",
                    "code": "resolved_collision",
                    "title": f"{c.get('tool_a', '')} vs {c.get('tool_b', '')}",
                    "detail": "语义碰撞已消除",
                }
            )

        payload = {
            "kind": "mcp",
            "verdict": view.verdict,
            "model_name": view.model_name,
            "baseline_label": view.baseline_name,
            "candidate_label": view.candidate_name,
            "metrics": [
                {
                    "label": "Schema Token / 轮",
                    "before": f"{view.tokens_before:,}",
                    "after": f"{view.tokens_after:,}",
                    "delta": f"{view.tokens_delta:+,} ({view.tokens_delta_pct:+.1f}%)",
                    "tone": "good" if view.tokens_delta < 0 else ("bad" if view.tokens_delta > 0 else "neutral"),
                },
                {
                    "label": "20 轮复利成本",
                    "before": f"${view.cost_20turn_before_usd:.4f}",
                    "after": f"${view.cost_20turn_after_usd:.4f}",
                    "delta": _fmt_usd_delta(view.cost_20turn_delta_usd),
                    "tone": "good" if view.cost_20turn_delta_usd < 0 else ("bad" if view.cost_20turn_delta_usd > 0 else "neutral"),
                },
                {
                    "label": "工具总数",
                    "before": f"{view.tool_count_before}",
                    "after": f"{view.tool_count_after}",
                    "delta": f"{view.tool_count_delta:+d} 工具",
                    "tone": "good" if view.tool_count_delta < 0 else ("bad" if view.tool_count_delta > 0 else "neutral"),
                },
                {
                    "label": "健康评分",
                    "before": f"{view.health_before}",
                    "after": f"{view.health_after}",
                    "delta": f"{view.health_delta:+d} / 100",
                    "tone": "good" if view.health_delta > 0 else ("bad" if view.health_delta < 0 else "neutral"),
                },
            ],
            "regression_reasons": list(view.regression_reasons),
            "added_or_regressed": regressed_items,
            "resolved_or_improved": improved_items,
            "persisting": [],
            "markdown": pr_markdown,
        }
        title_str = f"ContextMRI MCP Diff | {view.verdict}"

    json_blob = _safe_json_for_html(payload)
    safe_title = html.escape(title_str, quote=True)
    body_cls = ' class="embed-mode"' if embed else ""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
{tokens_css}

::selection {{
  background: var(--accent-soft);
  color: var(--ink);
}}

body {{
  scrollbar-width: none;
}}
body::-webkit-scrollbar {{ display: none; }}
body.embed-mode header h1,
body.embed-mode #themeToggle {{ display: none; }}
body.embed-mode .wrap {{ padding-top: 14px; }}

.wrap {{
  max-width: 1120px;
  margin: 0 auto;
  padding: 24px 20px 56px;
  min-width: 0;
}}

header {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding-bottom: 18px;
  border-bottom: 1px solid var(--border);
}}

.head-copy {{
  min-width: 0;
  flex: 1 1 300px;
}}

h1 {{
  font-size: 1.375rem;
  font-weight: 700;
  letter-spacing: -0.02em;
}}

.head-sub {{
  margin-top: 6px;
  font-family: var(--mono);
  font-size: 0.875rem;
  color: var(--ink-muted);
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  max-width: 100%;
}}

.theme-btn {{
  min-width: 96px;
}}

/* Release Verdict Banner */
.verdict-banner {{
  margin-top: 18px;
  padding: 18px 20px;
  border-radius: var(--radius-lg);
  border: 1px solid var(--border);
  background: var(--surface);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  box-shadow: var(--shadow-sm);
}}

.verdict-banner.is-improved {{
  background: var(--ok-soft);
  border-color: var(--ok-border);
}}

.verdict-banner.is-regression {{
  background: var(--danger-soft);
  border-color: var(--danger-border);
}}

.verdict-banner.is-unchanged {{
  background: var(--info-soft);
  border-color: var(--info-border);
}}

.verdict-left {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  min-width: 0;
  flex: 1 1 280px;
}}

.verdict-pill {{
  display: inline-flex;
  align-items: center;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 0.9375rem;
  font-weight: 700;
  border: 1px solid currentColor;
  background: var(--surface);
  white-space: nowrap;
}}

.verdict-banner.is-improved .verdict-pill {{ color: var(--ok); }}
.verdict-banner.is-regression .verdict-pill {{ color: var(--danger); }}
.verdict-banner.is-unchanged .verdict-pill {{ color: var(--info); }}

.verdict-title {{
  font-size: 1.0625rem;
  font-weight: 700;
  color: var(--ink);
  overflow-wrap: break-word;
}}

.verdict-pair {{
  font-family: var(--mono);
  font-size: 0.875rem;
  color: var(--ink-muted);
  overflow-wrap: anywhere;
  word-break: break-word;
}}

/* Flat 4-Metric Hairline Delta Grid (zero card-in-card) */
.delta-strip {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  margin-top: 16px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  overflow: hidden;
  box-shadow: var(--shadow-sm);
}}

.delta-cell {{
  padding: 16px 18px;
  border-right: 1px solid var(--border);
  min-width: 0;
}}

.delta-cell:last-child {{
  border-right: none;
}}

.delta-lbl {{
  font-size: 0.875rem;
  font-weight: 500;
  color: var(--ink-muted);
}}

.delta-flow {{
  margin-top: 6px;
  font-size: 1.125rem;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.3;
  overflow-wrap: break-word;
}}

.delta-arrow {{
  color: var(--ink-muted);
  margin: 0 4px;
  font-weight: 500;
}}

.delta-change {{
  margin-top: 6px;
  font-family: var(--mono);
  font-size: 0.875rem;
  font-weight: 600;
}}

.delta-change.good {{ color: var(--ok); }}
.delta-change.bad {{ color: var(--danger); }}
.delta-change.neutral {{ color: var(--ink-muted); }}

/* Prioritized Triage Sections */
.triage-sheet {{
  margin-top: 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  overflow: hidden;
  box-shadow: var(--shadow-sm);
}}

.triage-group {{
  padding: 18px 20px;
  border-bottom: 1px solid var(--border);
  min-width: 0;
}}

.triage-group:last-child {{
  border-bottom: none;
}}

.triage-head {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 12px;
}}

.triage-title {{
  font-size: 1.0625rem;
  font-weight: 700;
  color: var(--ink);
}}

.triage-list {{
  list-style: none;
  margin: 0;
  padding: 0;
}}

.triage-item {{
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px 14px;
  padding: 10px 0;
  border-top: 1px solid var(--border);
  min-width: 0;
}}

.triage-item:first-child {{
  border-top: none;
  padding-top: 2px;
}}

.triage-main {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  min-width: 0;
  flex: 1 1 260px;
}}

.triage-main .badge {{
  max-width: 100%;
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.triage-text {{
  font-size: 0.9375rem;
  color: var(--ink);
  overflow-wrap: anywhere;
  word-break: break-word;
}}

.triage-detail {{
  font-family: var(--mono);
  font-size: 0.875rem;
  color: var(--ink-muted);
  white-space: nowrap;
}}

.badge.sev-critical,
.badge.sev-high {{
  background: var(--danger-soft);
  border-color: var(--danger-border);
  color: var(--danger);
  font-weight: 600;
}}

.badge.sev-medium {{
  background: var(--warn-soft);
  border-color: var(--warn-border);
  color: var(--warn);
  font-weight: 600;
}}

.badge.sev-low,
.badge.sev-info {{
  background: var(--info-soft);
  border-color: var(--info-border);
  color: var(--info);
  font-weight: 600;
}}

.badge.sev-resolved {{
  background: var(--ok-soft);
  border-color: var(--ok-border);
  color: var(--ok);
  font-weight: 600;
}}

.empty-line {{
  font-size: 0.9375rem;
  color: var(--ink-muted);
  padding: 4px 0;
}}

details.md-details {{
  padding: 16px 20px;
}}

details.md-details summary {{
  cursor: pointer;
  font-size: 0.9375rem;
  font-weight: 600;
  color: var(--ink);
  padding: 4px 0;
}}

.md-pre {{
  margin: 12px 0 0;
  padding: 14px 16px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: var(--surface-subtle);
  color: var(--ink);
  font-family: var(--mono);
  font-size: 0.875rem;
  line-height: 1.55;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  word-break: break-word;
  overflow-x: auto;
  scrollbar-width: none;
}}
.md-pre::-webkit-scrollbar {{ display: none; }}

@media (hover: hover) {{
  details.md-details summary:hover {{
    color: var(--accent);
  }}
}}

@media (max-width: 860px) {{
  .delta-strip {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .delta-cell {{
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }}
  .delta-cell:nth-child(2n) {{
    border-right: none;
  }}
  .delta-cell:nth-last-child(-n+2) {{
    border-bottom: none;
  }}
}}

@media (max-width: 480px) {{
  .wrap {{
    padding: 16px 14px 44px;
  }}
  .controls {{
    width: 100%;
  }}
  .controls .btn {{
    max-width: 100%;
    white-space: normal;
    text-align: center;
    padding: 6px 12px;
  }}
  .delta-strip {{
    grid-template-columns: minmax(0, 1fr);
  }}
  .delta-cell {{
    border-right: none;
    border-bottom: 1px solid var(--border);
  }}
  .delta-cell:last-child {{
    border-bottom: none;
  }}
  .triage-detail {{
    white-space: normal;
  }}
}}
</style>
</head>
<body{body_cls}>
<div class="wrap">
  <header>
    <div class="head-copy">
      <h1 id="pageTitle">ContextMRI 回归对比报告</h1>
      <div class="head-sub" id="headSub"></div>
    </div>
    <div class="controls">
      <button id="copyMdBtn" class="btn primary" type="button">复制 PR Markdown 摘要</button>
      <button id="themeToggle" class="btn theme-btn" type="button" aria-label="切换深浅主题">切换深色</button>
    </div>
  </header>

  <section id="verdictBanner" class="verdict-banner" aria-label="发布对比判定">
    <div class="verdict-left">
      <span id="verdictPill" class="verdict-pill">无变化</span>
      <div>
        <div id="verdictTitle" class="verdict-title"></div>
        <div id="verdictPair" class="verdict-pair"></div>
      </div>
    </div>
  </section>

  <section id="deltaStrip" class="delta-strip" aria-label="核心指标变化"></section>

  <section id="triageSheet" class="triage-sheet" aria-label="优先级分诊清单"></section>
</div>

<div id="diffToast" class="toast" role="status" aria-live="polite" hidden></div>

<script>
const DIFF_DATA = {json_blob};

const VERDICT_META = {{
  IMPROVED: {{ label: "改善", cls: "is-improved", headline: "上下文效率或健康分已改善，可安全合入" }},
  REGRESSION: {{ label: "回退", cls: "is-regression", headline: "检测到上下文膨胀或高危病灶回退，建议先处置" }},
  UNCHANGED: {{ label: "无变化", cls: "is-unchanged", headline: "核心指标基本持平，未引入新回退" }}
}};

const SEV_LABELS = {{
  critical: "严重",
  high: "高危",
  medium: "中危",
  low: "低危",
  info: "提示",
  resolved: "已修复"
}};

function readStoredTheme() {{
  try {{
    return window.localStorage ? window.localStorage.getItem("contextmri_theme") : null;
  }} catch (_err) {{
    return null;
  }}
}}

function writeStoredTheme(theme) {{
  try {{
    if (!window.localStorage) return;
    if (theme === "light" || theme === "dark") {{
      window.localStorage.setItem("contextmri_theme", theme);
    }} else {{
      window.localStorage.removeItem("contextmri_theme");
    }}
  }} catch (_err) {{
    // Sandboxed iframe: ignore storage errors cleanly
  }}
}}

function systemPrefersDark() {{
  return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
}}

function applyTheme(theme) {{
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") {{
    root.dataset.theme = theme;
  }} else {{
    delete root.dataset.theme;
  }}
  const isDark = theme === "dark" || (theme !== "light" && systemPrefersDark());
  const btn = document.getElementById("themeToggle");
  if (btn) btn.textContent = isDark ? "切换浅色" : "切换深色";
}}

(function initTheme() {{
  const params = new URLSearchParams(window.location.search);
  const qTheme = params.get("theme");
  const initial = (qTheme === "light" || qTheme === "dark") ? qTheme : readStoredTheme();
  applyTheme(initial);
  const btn = document.getElementById("themeToggle");
  if (btn) {{
    btn.addEventListener("click", () => {{
      const cur = document.documentElement.dataset.theme;
      const next = (cur === "dark" || (!cur && systemPrefersDark())) ? "light" : "dark";
      writeStoredTheme(next);
      applyTheme(next);
    }});
  }}
  window.addEventListener("message", (ev) => {{
    const data = ev && ev.data;
    if (!data || typeof data !== "object") return;
    const t = data.theme;
    if ((data.type === "contextmri-theme" || data.type === "theme" || !data.type) && (t === "light" || t === "dark" || t === "auto")) {{
      applyTheme(t);
    }}
  }});
}})();

let toastTimer = null;
function showToast(msg) {{
  const el = document.getElementById("diffToast");
  if (!el) return;
  el.textContent = String(msg || "");
  el.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {{ el.hidden = true; }}, 2600);
}}

function renderDiff() {{
  const kindLabel = DIFF_DATA.kind === "mcp" ? "MCP Schema 回归对比报告" : "Trace 上下文回归对比报告";
  document.getElementById("pageTitle").textContent = `ContextMRI ${{kindLabel}}`;
  document.getElementById("headSub").textContent = `model=${{DIFF_DATA.model_name}}  kind=${{DIFF_DATA.kind}}`;

  const vm = VERDICT_META[DIFF_DATA.verdict] || VERDICT_META.UNCHANGED;
  const banner = document.getElementById("verdictBanner");
  banner.className = `verdict-banner ${{vm.cls}}`;
  document.getElementById("verdictPill").textContent = vm.label;
  document.getElementById("verdictTitle").textContent = vm.headline;
  document.getElementById("verdictPair").textContent = `${{DIFF_DATA.baseline_label}} → ${{DIFF_DATA.candidate_label}}`;

  // 4-Metric Delta Grid
  const strip = document.getElementById("deltaStrip");
  strip.textContent = "";
  (DIFF_DATA.metrics || []).forEach(m => {{
    const cell = document.createElement("div");
    cell.className = "delta-cell";

    const lbl = document.createElement("div");
    lbl.className = "delta-lbl";
    lbl.textContent = String(m.label || "");

    const flow = document.createElement("div");
    flow.className = "delta-flow num";
    const beforeSpan = document.createElement("span");
    beforeSpan.textContent = String(m.before || "");
    const arrowSpan = document.createElement("span");
    arrowSpan.className = "delta-arrow";
    arrowSpan.textContent = "→";
    const afterSpan = document.createElement("span");
    afterSpan.textContent = String(m.after || "");
    flow.append(beforeSpan, arrowSpan, afterSpan);

    const delta = document.createElement("div");
    delta.className = `delta-change num ${{m.tone || "neutral"}}`;
    delta.textContent = String(m.delta || "");

    cell.append(lbl, flow, delta);
    strip.appendChild(cell);
  }});

  // Prioritized Triage Groups
  const sheet = document.getElementById("triageSheet");
  sheet.textContent = "";

  function appendGroup(title, countBadge, items, emptyMsg, isReasonList) {{
    const sec = document.createElement("div");
    sec.className = "triage-group";

    const head = document.createElement("div");
    head.className = "triage-head";
    const h2 = document.createElement("h2");
    h2.className = "triage-title";
    h2.textContent = title;
    const cnt = document.createElement("span");
    cnt.className = "badge num";
    cnt.textContent = countBadge;
    head.append(h2, cnt);
    sec.appendChild(head);

    if (!items || !items.length) {{
      const empty = document.createElement("div");
      empty.className = "empty-line";
      empty.textContent = emptyMsg;
      sec.appendChild(empty);
    }} else {{
      const ul = document.createElement("ul");
      ul.className = "triage-list";
      items.forEach(it => {{
        const li = document.createElement("li");
        li.className = "triage-item";
        if (isReasonList) {{
          const main = document.createElement("div");
          main.className = "triage-main";
          const b = document.createElement("span");
          b.className = "badge sev-high";
          b.textContent = "触发条件";
          const txt = document.createElement("span");
          txt.className = "triage-text";
          txt.textContent = String(it || "");
          main.append(b, txt);
          li.appendChild(main);
        }} else {{
          const main = document.createElement("div");
          main.className = "triage-main";
          const tagKey = String(it.tag || "info").toLowerCase();
          const sevBadge = document.createElement("span");
          sevBadge.className = `badge sev-${{tagKey}}`;
          sevBadge.textContent = SEV_LABELS[tagKey] || tagKey;
          const codeBadge = document.createElement("span");
          codeBadge.className = "badge mono";
          codeBadge.textContent = String(it.code || "");
          const txt = document.createElement("span");
          txt.className = "triage-text";
          txt.textContent = String(it.title || "");
          main.append(sevBadge, codeBadge, txt);

          const det = document.createElement("span");
          det.className = "triage-detail num";
          det.textContent = String(it.detail || "");
          li.append(main, det);
        }}
        ul.appendChild(li);
      }});
      sec.appendChild(ul);
    }}
    sheet.appendChild(sec);
  }}

  const added = DIFF_DATA.added_or_regressed || [];
  const resolved = DIFF_DATA.resolved_or_improved || [];
  const reasons = DIFF_DATA.regression_reasons || [];

  appendGroup("新增 / 恶化项", `${{added.length}} 项`, added, "未检出新增病灶或膨胀工具。", false);
  appendGroup("已修复 / 改善项", `${{resolved.length}} 项`, resolved, "本次对比无已消除的旧病灶。", false);
  appendGroup("回退原因", `${{reasons.length}} 条`, reasons, "未触发 CI 回退门禁。", true);

  // Collapsible PR Markdown preview
  const det = document.createElement("details");
  det.className = "md-details";
  const sum = document.createElement("summary");
  sum.textContent = "查看 PR Markdown 摘要源码";
  const pre = document.createElement("pre");
  pre.className = "md-pre";
  pre.id = "prMarkdownPre";
  pre.textContent = String(DIFF_DATA.markdown || "");
  det.append(sum, pre);
  sheet.appendChild(det);
}}

async function copyPrMarkdown() {{
  const text = String(DIFF_DATA.markdown || "");
  try {{
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      await navigator.clipboard.writeText(text);
      showToast("已复制 PR Markdown 摘要到剪贴板");
      return;
    }}
  }} catch (_err) {{
    // Fallback below for file:// or sandboxed frames
  }}
  try {{
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    showToast("已复制 PR Markdown 摘要到剪贴板");
  }} catch (_err2) {{
    showToast("当前环境限制剪贴板访问，请展开下方源码手动复制");
  }}
}}

document.getElementById("copyMdBtn").addEventListener("click", copyPrMarkdown);

if (new URLSearchParams(window.location.search).get("embed") === "1") {{
  document.body.classList.add("embed-mode");
}}
renderDiff();
</script>
</body>
</html>
"""


def write_diff_html_report(
    diff: Union[TraceDiffReport, MCPDiffReport],
    output_path: Union[str, Path],
    *,
    redact: bool = True,
    embed: bool = False,
) -> Path:
    """Atomically write an offline single-file Visual Diff HTML report as UTF-8 without BOM."""
    return atomic_write_text(output_path, render_diff_html_report(diff, redact=redact, embed=embed))
