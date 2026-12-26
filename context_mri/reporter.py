"""Rich terminal report, JSON export, and slim zero-CDN interactive HTML MRI simulator (v2.0)."""

from __future__ import annotations

import base64
import gzip
import html
import json
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .io_utils import atomic_write_text
from .models import CacheModeLiteral, MRIScanReport, SurgeryResult
from .surgeon import ALL_SURGERY_ACTIONS, apply_surgery, blocks_to_openai_messages, build_surgery_matrix
from .tokenizer import MODEL_SPECS, get_model_spec


def _grade_style(grade: str) -> str:
    if grade == "healthy":
        return "bold green"
    if grade == "degraded":
        return "bold yellow"
    return "bold red"


def _severity_style(severity: str) -> str:
    return {
        "critical": "bold red",
        "high": "red",
        "medium": "yellow",
        "low": "cyan",
    }.get(severity, "white")


def render_terminal_report(
    report: MRIScanReport,
    surgery: Optional[SurgeryResult] = None,
    *,
    console: Optional[Console] = None,
) -> None:
    """Render a crisp, high-SNR ContextMRI v3.0 diagnostic report to the terminal via Rich."""
    con = console or Console()

    header = Text()
    header.append("ContextMRI Scan Report", style="bold white")
    header.append(f"  |  session={report.session_id}  format={report.source_format}  model={report.model_name}", style="dim")

    summary_lines = [
        f"Health Score: [{_grade_style(report.health_grade)}]{report.health_score}/100 ({report.health_grade.upper()})[/]   "
        f"Context Tokens: [bold]{report.total_tokens:,}[/] / {report.context_limit:,} ({report.utilization_pct:.2f}%)   "
        f"Turns: [bold]{report.total_turns}[/]   Blocks: [bold]{report.total_blocks}[/]",
        f"Effective Signal Density: [bold]{report.effective_signal_density * 100:.1f}%[/]   "
        f"Dead/Wasted Tokens: [bold red]{report.wasted_tokens:,}[/] ({report.wasted_ratio_pct:.1f}%)   "
        f"Constraint Attention Avg: [bold]{report.constraint_attention_avg:.2f}[/] (len_factor={report.context_length_risk_factor:.2f})",
        f"Single-Turn Input Cost: [bold]${report.single_turn_input_cost_usd:.5f}[/]   "
        f"Compounded Tokens: [bold]{report.compounded_session_tokens:,}[/]   "
        f"KV Cache Hit: [bold]{report.cache_hit_rate_effective * 100:.1f}%[/] ({'telemetry' if report.telemetry.has_ground_truth else 'assumed'})   "
        f"Tokenizer: {report.tokenizer_backend}",
    ]
    if report.telemetry.has_ground_truth:
        tel = report.telemetry
        summary_lines.append(
            f"Ground-Truth Telemetry: calls={tel.api_calls}  input={tel.input_tokens:,}  "
            f"cached={tel.cached_input_tokens:,} ({(tel.observed_cache_hit_rate or 0) * 100:.1f}%)  "
            f"actual_input_cost=${tel.actual_input_cost_usd or 0:.4f}  "
            f"embedded_tools={tel.embedded_tool_count} ({tel.embedded_tool_schema_tokens:,} tok)"
        )
    if report.dangling_tool_call_ids:
        summary_lines.append(
            f"[bold red]Dangling Tool Calls:[/] {len(report.dangling_tool_call_ids)} unclosed call(s) "
            f"({', '.join(report.dangling_tool_call_ids[:3])}) - will auto-repair on surgery export."
        )
    con.print(Panel("\n".join(summary_lines), title=header, border_style="cyan", expand=True))

    anat_table = Table(title="Token Anatomy by Block Type", show_header=True, header_style="bold cyan", expand=True)
    anat_table.add_column("Block Type", style="bold")
    anat_table.add_column("Blocks", justify="right")
    anat_table.add_column("Tokens", justify="right")
    anat_table.add_column("Share", justify="right")
    anat_table.add_column("Visual Bar", ratio=2)

    for row in report.block_type_breakdown:
        filled = max(1, int(round(row.pct / 3.0))) if row.tokens > 0 else 0
        bar = "#" * min(34, filled)
        anat_table.add_row(
            row.category,
            str(row.block_count),
            f"{row.tokens:,}",
            f"{row.pct:.1f}%",
            f"[cyan]{bar}[/]",
        )
    con.print(anat_table)

    if report.findings:
        find_table = Table(title=f"Pathology Findings ({len(report.findings)})", show_header=True, header_style="bold magenta", expand=True)
        find_table.add_column("Sev", no_wrap=True)
        find_table.add_column("Type", no_wrap=True)
        find_table.add_column("Lesion & Diagnosis", ratio=4)
        find_table.add_column("Blocks", no_wrap=True)
        find_table.add_column("Waste", justify="right", no_wrap=True)

        for f in report.findings[:25]:
            if not f.block_indices:
                blk_span = "-"
            elif len(f.block_indices) == 1:
                blk_span = f"#{f.block_indices[0]}"
            else:
                blk_span = f"#{f.block_indices[0]}-#{f.block_indices[-1]}({len(f.block_indices)})"
            find_table.add_row(
                f"[{_severity_style(f.severity)}]{f.severity.upper()}[/]",
                f.pathology_type,
                f"[bold]{f.title}[/]\n[dim]{f.diagnosis}[/]",
                blk_span,
                f"{f.wasted_tokens:,}" if f.wasted_tokens else "-",
            )
        con.print(find_table)
    else:
        con.print("[green]No significant context pathologies detected.[/]")

    if surgery is not None:
        surg_table = Table(
            title=f"Context Surgery Simulation Outcome (mode={surgery.cache_mode})",
            show_header=True,
            header_style="bold green",
            expand=True,
        )
        surg_table.add_column("Metric", style="bold")
        surg_table.add_column("Before", justify="right")
        surg_table.add_column("After Surgery", justify="right")
        surg_table.add_column("Delta", justify="right", style="bold green")

        surg_table.add_row(
            "Context Tokens",
            f"{surgery.original_tokens:,}",
            f"{surgery.cleaned_tokens:,}",
            f"-{surgery.tokens_saved:,} (-{surgery.reduction_pct:.1f}%)",
        )
        surg_table.add_row(
            "Single-Turn Uncached Input Cost",
            f"${surgery.single_turn_cost_before_usd:.5f}",
            f"${surgery.single_turn_cost_after_usd:.5f}",
            f"-${surgery.single_turn_savings_usd:.5f}",
        )
        surg_table.add_row(
            f"Projected {surgery.projected_turns}-Turn Uncached Savings",
            "-",
            "-",
            f"-${surgery.projected_session_savings_usd:.4f}",
        )
        if surgery.cache_economics is not None:
            ce = surgery.cache_economics
            be_str = f"{ce.break_even_turns} turns" if ce.break_even_turns is not None else "Never"
            surg_table.add_row(
                f"KV Cache Prefix Preserved ({ce.assumed_cache_hit_rate * 100:.0f}% hit)",
                "100.0%",
                f"{ce.prefix_preserved_pct:.1f}%",
                f"bust={ce.busted_prefix_tokens:,} tok (penalty ${ce.cache_rebuild_penalty_usd:.4f})",
            )
            surg_table.add_row(
                f"KV Cache Net Savings ({ce.projected_turns}t) / Break-Even",
                "-",
                f"${ce.projected_net_cached_savings_usd:+.4f}",
                f"{ce.verdict} ({be_str})",
            )
        surg_table.add_row(
            "Effective Signal Density",
            f"{surgery.signal_density_before * 100:.1f}%",
            f"{surgery.signal_density_after * 100:.1f}%",
            f"+{surgery.signal_density_gain_pp:.1f} pp",
        )
        surg_table.add_row(
            "Constraint Attention Avg",
            f"{surgery.constraint_attention_before:.2f}",
            f"{surgery.constraint_attention_after:.2f}",
            f"+{surgery.constraint_attention_after - surgery.constraint_attention_before:.2f}",
        )
        surg_table.add_row(
            "Context Health Score",
            f"{surgery.health_score_before}/100",
            f"{surgery.health_score_after}/100",
            f"+{surgery.health_score_after - surgery.health_score_before}",
        )
        con.print(surg_table)
        if surgery.action_notes:
            for note in surgery.action_notes:
                con.print(f"  [green]>[/] {note}")
        if surgery.cache_economics and surgery.cache_economics.explanation:
            style = "bold yellow" if surgery.cache_economics.verdict == "CACHE_TRAP" else "cyan"
            con.print(f"  [{style}]KV Cache:[/] {surgery.cache_economics.explanation}")


def export_report_json(
    report: MRIScanReport,
    output_path: str | Path,
    *,
    surgery: Optional[SurgeryResult] = None,
) -> Path:
    """Atomically write machine-readable JSON scan report (+ optional surgery result)."""
    payload: dict[str, Any] = {"scan_report": report.model_dump(mode="json")}
    if surgery is not None:
        payload["surgery_result"] = surgery.model_dump(mode="json")
    return atomic_write_text(output_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _serialize_matrix_entry(
    res: SurgeryResult,
    *,
    msg_refs: list[int],
) -> dict[str, Any]:
    post_slot_by_idx = {s.block_index: s for s in res.cleaned_attention_slots}
    cleaned_band = []
    cleaned_constraint_pts = []
    for cb in res.cleaned_blocks:
        cs = post_slot_by_idx.get(cb.index)
        origin = cb.metadata.get("surgery_origin", "")
        cleaned_band.append(
            {
                "type": cb.block_type,
                "tokens": cb.tokens,
                "origin": origin,
            }
        )
        if cb.has_constraint and cs:
            cleaned_constraint_pts.append(
                {
                    "x": cs.midpoint_ratio,
                    "y": cs.attention_weight,
                    "zone": cs.zone,
                    "pinned": origin == "pin_constraints_to_edges",
                    "label": (cb.constraint_snippets[0][:42] if cb.constraint_snippets else cb.block_id),
                }
            )

    ce = res.cache_economics
    return {
        "applied_actions": res.applied_actions,
        "cache_mode": res.cache_mode,
        "original_tokens": res.original_tokens,
        "cleaned_tokens": res.cleaned_tokens,
        "tokens_saved": res.tokens_saved,
        "reduction_pct": res.reduction_pct,
        "projected_turns": res.projected_turns,
        "signal_density_before": res.signal_density_before,
        "signal_density_after": res.signal_density_after,
        "signal_density_gain_pp": res.signal_density_gain_pp,
        "constraint_attention_before": res.constraint_attention_before,
        "constraint_attention_after": res.constraint_attention_after,
        "health_score_before": res.health_score_before,
        "health_score_after": res.health_score_after,
        "dangling_calls_repaired": res.dangling_calls_repaired,
        "cache": {
            "first_mutated": ce.first_mutated_block_index if ce else None,
            "preserved_prefix_tokens": ce.preserved_prefix_tokens if ce else res.original_tokens,
            "busted_prefix_tokens": ce.busted_prefix_tokens if ce else 0,
            "prefix_preserved_pct": ce.prefix_preserved_pct if ce else 100.0,
            "hit_rate": ce.assumed_cache_hit_rate if ce else 0.85,
            "telemetry_grounded": ce.telemetry_grounded if ce else False,
            "verdict": ce.verdict if ce else "NO_OP",
            "break_even_turns": ce.break_even_turns if ce else 0,
            "explanation": ce.explanation if ce else "",
        },
        "dispositions": {str(k): v for k, v in res.block_dispositions.items()},
        "notes": res.action_notes,
        "cleaned_band": cleaned_band,
        "constraint_points": cleaned_constraint_pts,
        "msg_refs": msg_refs,
    }


def _build_html_payload(
    report: MRIScanReport,
    *,
    default_actions: Optional[list[str]] = None,
    default_cache_mode: CacheModeLiteral = "standard",
) -> dict[str, Any]:
    """Build slim embedded JSON payload with standard + cache_safe 16-state surgery matrices."""
    is_mega_trace = report.total_tokens > 35_000 or len(report.blocks) > 160
    trim_cache: dict[int, tuple[str, int]] = {}
    std_matrix = build_surgery_matrix(
        report, cache_mode="standard", _trim_cache=trim_cache, skip_messages=is_mega_trace
    )
    # Reuse the 8 masks where pin_constraints_to_edges (bit 2) is OFF or no buried constraints exist
    has_buried = any(f.pathology_type == "buried_constraint" for f in report.findings)
    safe_matrix: dict[str, SurgeryResult] = {}
    if not has_buried:
        safe_matrix = std_matrix
    else:
        safe_matrix_all = build_surgery_matrix(
            report, cache_mode="cache_safe", _trim_cache=trim_cache, skip_messages=is_mega_trace
        )
        for bits, std_res in std_matrix.items():
            safe_matrix[bits] = safe_matrix_all[bits] if bits[2] == "1" else std_res

    slot_by_idx = {s.block_index: s for s in report.attention_slots}
    finding_by_block: dict[int, list[str]] = {}
    for f in report.findings:
        for idx in f.block_indices:
            finding_by_block.setdefault(idx, []).append(f.pathology_type)

    # Collect trimmed preview text keyed by original block index from shared trim_cache
    trimmed_text_by_orig: dict[int, str] = {
        orig_idx: trimmed_text
        for orig_idx, (trimmed_text, saved_tok) in trim_cache.items()
        if saved_tok > 0
    }

    preview_cap = 1200 if is_mega_trace else 3000

    text_pool: list[str] = []
    text_pool_idx: dict[str, int] = {}

    def _intern(val: Optional[str]) -> Optional[int]:
        if val is None:
            return None
        existing = text_pool_idx.get(val)
        if existing is not None:
            return existing
        new_id = len(text_pool)
        text_pool.append(val)
        text_pool_idx[val] = new_id
        return new_id

    blocks_data = []
    for b in report.blocks:
        slot = slot_by_idx.get(b.index)
        preview = b.content[:220].replace("\n", " ")
        clipped = b.content[:preview_cap] + ("\n... [界面仅显示部分原文]" if len(b.content) > preview_cap else "")
        t_raw = trimmed_text_by_orig.get(b.index)
        t_clip = (
            t_raw[:preview_cap] + ("\n... [界面仅显示部分原文]" if len(t_raw) > preview_cap else "")
            if t_raw is not None
            else None
        )
        blocks_data.append(
            {
                "index": b.index,
                "block_id": b.block_id,
                "turn": b.turn_index,
                "role": b.role,
                "type": b.block_type,
                "tokens": b.tokens,
                "tool_name": b.tool_name,
                "tool_call_id": b.tool_call_id,
                "tool_target": b.tool_target,
                "tool_input": b.metadata.get("tool_input") if b.block_type == "tool_call" else None,
                "is_error": b.is_error,
                "has_constraint": b.has_constraint,
                "constraints": b.constraint_snippets,
                "signal_score": b.signal_score,
                "start_ratio": slot.start_ratio if slot else 0.0,
                "end_ratio": slot.end_ratio if slot else 0.0,
                "mid_ratio": slot.midpoint_ratio if slot else 0.0,
                "attention": slot.attention_weight if slot else 0.5,
                "zone": slot.zone if slot else "middle_trough",
                "risk": slot.risk_level if slot else "safe",
                "pathologies": finding_by_block.get(b.index, []),
                "preview": preview,
                "c_ref": _intern(clipped),
                "tc_ref": _intern(t_clip) if t_clip is not None else None,
            }
        )

    init_set = set(default_actions) if default_actions is not None else set(ALL_SURGERY_ACTIONS)
    default_bits = "".join("1" if a in init_set else "0" for a in ALL_SURGERY_ACTIONS)

    # Browser previews are deliberately clipped. Exports always use complete, repaired
    # messages. Share identical envelopes across all masks, including large sessions.
    message_pool: list[dict[str, Any]] = []
    message_ids: dict[str, int] = {}
    sequences: dict[int, list[int]] = {}

    def serialize(res: SurgeryResult) -> dict[str, Any]:
        key = id(res.cleaned_blocks)  # aliased masks share the same immutable result
        if key not in sequences:
            messages = (
                blocks_to_openai_messages(res.cleaned_blocks, repair_dangling_calls=True)[0]
                if is_mega_trace else res.cleaned_messages
            )
            refs = []
            for msg in messages:
                entry = {k: v for k, v in msg.items() if k != "content"}
                entry["c"] = _intern(msg.get("content"))
                sig = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
                if sig not in message_ids:
                    message_ids[sig] = len(message_pool)
                    message_pool.append(entry)
                refs.append(message_ids[sig])
            sequences[key] = refs
        return _serialize_matrix_entry(res, msg_refs=sequences[key])

    std_compact: dict[str, Any] = {}
    safe_compact: dict[str, Any] = {}
    for bits, res in std_matrix.items():
        std_compact[bits] = serialize(res)
    for bits, res in safe_matrix.items():
        if bits[2] == "0":
            safe_compact[bits] = std_compact[bits]
        else:
            safe_compact[bits] = serialize(res)

    models_pricing = {
        name: {
            "input_per_m": spec.input_per_m,
            "cache_read_per_m": spec.cache_read_per_m,
            "cache_write_per_m": spec.effective_cache_write_per_m(),
            "output_per_m": spec.output_per_m,
            "context_limit": spec.context_limit,
        }
        for name, spec in {**MODEL_SPECS, report.model_name: get_model_spec(report.model_name)}.items()
    }

    return {
        "meta": {
            "session_id": report.session_id,
            "source_format": report.source_format,
            "model_name": report.model_name,
            "tokenizer_backend": report.tokenizer_backend,
            "total_blocks": report.total_blocks,
            "total_turns": report.total_turns,
            "total_tokens": report.total_tokens,
            "context_limit": report.context_limit,
            "wasted_tokens": report.wasted_tokens,
            "compounded_session_tokens": report.compounded_session_tokens,
            "compounded_waste_tokens": report.compounded_waste_tokens,
            "health_score": report.health_score,
            "health_grade": report.health_grade,
            "length_risk_factor": report.context_length_risk_factor,
            "cache_hit_rate": report.cache_hit_rate_effective,
            "telemetry_ground_truth": report.telemetry.has_ground_truth,
            "telemetry_api_calls": report.telemetry.api_calls,
            "telemetry_actual_cost_usd": report.telemetry.actual_input_cost_usd,
            "dangling_count": len(report.dangling_tool_call_ids),
            "is_mega_trace": is_mega_trace,
        },
        "default_bits": default_bits,
        "default_cache_mode": default_cache_mode,
        "action_order": list(ALL_SURGERY_ACTIONS),
        "actions": [a.model_dump(mode="json") for a in report.recommended_actions],
        "breakdown": [r.model_dump(mode="json") for r in report.block_type_breakdown],
        "findings": [f.model_dump(mode="json") for f in report.findings],
        "blocks": blocks_data,
        "text_pool": text_pool,
        "message_pool": message_pool,
        "matrix": std_compact,
        "matrix_cache_safe": safe_compact,
        "models": models_pricing,
    }


def render_html_report(
    report: MRIScanReport,
    *,
    default_actions: Optional[list[str]] = None,
    default_cache_mode: CacheModeLiteral = "standard",
    embed: bool = False,
    projected_turns: Optional[int] = None,
) -> str:
    """Render a self-contained, zero-CDN interactive HTML MRI heatmap, KV cache analyzer, and surgery simulator.

    Large payloads are gzip-compressed and hydrated locally with DecompressionStream.
    """
    payload = _build_html_payload(
        report,
        default_actions=default_actions,
        default_cache_mode=default_cache_mode,
    )
    if projected_turns is not None:
        if projected_turns < 0:
            raise ValueError("projected_turns must be non-negative")
        payload["meta"]["projected_turns"] = projected_turns
    json_blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    use_gzip = bool(payload["meta"]["is_mega_trace"]) or len(json_blob) > 450_000
    if use_gzip:
        gz_b64 = base64.b64encode(gzip.compress(json_blob.encode("utf-8"), compresslevel=6)).decode("ascii")
        data_bootstrap = f'let MRI_DATA = null;\nconst __MRI_GZIP_B64 = "{gz_b64}";'
    else:
        data_bootstrap = f"const MRI_DATA = {json_blob};\nconst __MRI_GZIP_B64 = null;"

    ui = Path(__file__).with_name("report_ui")
    budget_js = (ui / "budget.js").read_text(encoding="utf-8")
    budget_css = (ui / "budget.css").read_text(encoding="utf-8")
    safe_title = html.escape(f"ContextMRI v3.1 | {report.session_id}")
    body_cls = ' class="embed-mode"' if embed else ""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: oklch(0.985 0.004 240);
    --surface: oklch(1 0 0);
    --surface-subtle: oklch(0.968 0.006 240);
    --border: oklch(0.885 0.01 240);
    --border-strong: oklch(0.79 0.015 240);
    --ink: oklch(0.20 0.018 245);
    --ink-muted: oklch(0.47 0.016 245);
    --healthy: oklch(0.54 0.13 168);
    --healthy-bg: oklch(0.94 0.04 168);
    --warn: oklch(0.60 0.15 72);
    --warn-bg: oklch(0.95 0.045 80);
    --critical: oklch(0.55 0.19 25);
    --critical-bg: oklch(0.95 0.04 25);
    --accent: oklch(0.49 0.14 255);
    --accent-bg: oklch(0.94 0.035 255);
    --excised: oklch(0.76 0.01 240);
    --radius: 8px;
    --mono: "JetBrains Mono", "Cascadia Mono", Consolas, ui-monospace, monospace;
    --sans: "Segoe UI", "PingFang SC", "Microsoft YaHei UI", system-ui, -apple-system, sans-serif;
  }}

  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: oklch(0.16 0.014 245);
      --surface: oklch(0.205 0.015 245);
      --surface-subtle: oklch(0.24 0.015 245);
      --border: oklch(0.32 0.014 245);
      --border-strong: oklch(0.42 0.018 245);
      --ink: oklch(0.93 0.008 240);
      --ink-muted: oklch(0.70 0.012 240);
      --healthy: oklch(0.72 0.14 168);
      --healthy-bg: oklch(0.27 0.05 168);
      --warn: oklch(0.78 0.14 75);
      --warn-bg: oklch(0.28 0.05 75);
      --critical: oklch(0.72 0.18 25);
      --critical-bg: oklch(0.28 0.06 25);
      --accent: oklch(0.72 0.15 255);
      --accent-bg: oklch(0.27 0.06 255);
      --excised: oklch(0.42 0.01 240);
    }}
  }}

  * {{ box-sizing: border-box; }}

  ::selection {{
    background: var(--accent-bg);
    color: var(--ink);
  }}

  :focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
    scrollbar-width: none;
  }}
  html::-webkit-scrollbar, body::-webkit-scrollbar {{ display: none; }}

  body.embed-mode .brand h1 {{ display: none; }}
  body.embed-mode .shell {{ padding-top: 14px; }}
  body.embed-mode .topbar {{ padding-bottom: 12px; }}

  @media (hover: hover) {{
    .btn:hover {{ background: var(--surface-subtle); }}
    .btn-primary:hover {{ filter: brightness(0.92); }}
    .surgery-toggle:hover {{ border-color: var(--border-strong); }}
    .list-row:hover {{ background: var(--surface-subtle); }}
  }}
  .btn:active {{ transform: scale(0.97); }}

  .num {{
    font-variant-numeric: tabular-nums;
    font-family: var(--mono);
  }}

  .shell {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 24px 28px 56px;
  }}

  .topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }}

  .brand {{ display: flex; flex-direction: column; gap: 4px; }}
  .brand h1 {{ margin: 0; font-size: 22px; line-height: 1.2; font-weight: 700; letter-spacing: -0.02em; }}

  .meta-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 12.5px;
    color: var(--ink-muted);
    font-family: var(--mono);
  }}

  .controls-right {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}

  select, button {{
    font-family: inherit;
    font-size: 13.5px;
    line-height: 1.2;
    border-radius: var(--radius);
    white-space: nowrap;
  }}

  .model-select {{
    height: 36px;
    padding: 0 10px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    font-family: var(--mono);
    font-size: 12.5px;
  }}

  .btn {{
    height: 36px;
    padding: 0 13px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }}
  .btn:hover {{ background: var(--surface-subtle); }}
  .btn:active {{ transform: scale(0.97); }}
  .btn-active {{ background: var(--accent-bg); border-color: var(--accent); color: var(--accent); font-weight: 600; }}
  .btn-primary {{ background: var(--ink); border-color: var(--ink); color: var(--surface); }}
  .btn-primary:hover {{ background: oklch(0.28 0.02 245); }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background: var(--surface);
    margin-top: 18px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }}

  .kpi {{ padding: 15px 17px; border-right: 1px solid var(--border); }}
  .kpi:last-child {{ border-right: none; }}
  .kpi-label {{ font-size: 12.5px; color: var(--ink-muted); margin-bottom: 5px; }}
  .kpi-value {{ font-size: 23px; line-height: 1.2; font-weight: 700; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  .kpi-delta {{ margin-top: 5px; font-size: 12.5px; font-family: var(--mono); font-variant-numeric: tabular-nums; color: var(--ink-muted); }}

  .delta-good {{ color: var(--healthy); font-weight: 600; }}
  .delta-warn {{ color: var(--warn); font-weight: 600; }}
  .delta-bad {{ color: var(--critical); font-weight: 600; }}

  /* KV Prompt Cache Economics Strip */

  .section {{
    margin-top: 18px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px 22px;
  }}

  .section-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }}
  .section-title {{ margin: 0; font-size: 16px; line-height: 1.25; font-weight: 650; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--ink-muted); }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .swatch {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}

  .mri-stage {{ width: 100%; }}
  .curve-svg {{ width: 100%; height: 196px; display: block; }}
  .band-row {{ margin-top: 12px; }}
  .band-meta {{ display: flex; justify-content: space-between; font-size: 13px; color: var(--ink-muted); margin-bottom: 6px; }}

  .band-track {{
    display: flex;
    width: 100%;
    height: 34px;
    border-radius: 5px;
    overflow: hidden;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
  }}
  .band-track-after {{ height: 28px; }}

  .slice {{
    height: 100%;
    box-shadow: inset -0.5px 0 0 #ffffff70;
    cursor: pointer;
    position: relative;
    min-width: 0;
  }}
  .slice:last-child {{ border-right: none; }}
  .slice:hover {{ filter: brightness(0.92); }}
  .slice.selected {{ outline: 2px solid var(--ink); outline-offset: -2px; z-index: 2; }}

  .slice-excised {{
    background: repeating-linear-gradient(
      -45deg,
      oklch(0.90 0.008 240),
      oklch(0.90 0.008 240) 4px,
      oklch(0.96 0.004 240) 4px,
      oklch(0.96 0.004 240) 8px
    ) !important;
    opacity: 0.72;
  }}

  .slice-collapsed {{
    background: repeating-linear-gradient(
      45deg,
      oklch(0.86 0.07 25),
      oklch(0.86 0.07 25) 4px,
      oklch(0.95 0.03 25) 4px,
      oklch(0.95 0.03 25) 8px
    ) !important;
  }}

  .surgery-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 16px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
  }}

  .surgery-toggle {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 12px 14px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--surface-subtle);
    cursor: pointer;
    user-select: none;
  }}
  .surgery-toggle.active {{ background: var(--accent-bg); border-color: var(--accent); }}
  .surgery-toggle-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .surgery-toggle input[type="checkbox"] {{ width: 16px; height: 16px; accent-color: var(--accent); margin: 0; cursor: pointer; }}
  .surgery-name {{ font-weight: 600; font-size: 14px; line-height: 1.3; }}
  .surgery-impact {{ font-family: var(--mono); font-size: 12px; color: var(--ink-muted); font-variant-numeric: tabular-nums; }}

  .preset-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
  }}
  .preset-group {{ display: flex; gap: 8px; flex-wrap: wrap; }}

  .split-grid {{
    display: grid;
    grid-template-columns: minmax(0, 0.95fr) minmax(0, 1.35fr);
    gap: 20px;
    margin-top: 20px;
    align-items: start;
  }}

  .panel-flat {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }}

  .pager:not([hidden]) {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    background: var(--surface-subtle);
    padding: 10px 14px;
    font-variant-numeric: tabular-nums;
  }}
  .pager button:disabled {{ opacity: .5; cursor: default; }}
  .panel-header {{
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}

  .list-row {{ padding: 14px 18px; border-bottom: 1px solid var(--border); cursor: pointer; }}
  .list-row:last-child {{ border-bottom: none; }}
  .list-row:hover {{ background: var(--surface-subtle); }}
  .list-row.active-row {{ background: var(--accent-bg); }}
  .row-head {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 4px; }}

  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
    font-family: var(--mono);
    white-space: nowrap;
  }}
  .b-critical {{ background: var(--critical-bg); color: var(--critical); }}
  .b-high {{ background: var(--warn-bg); color: var(--warn); }}
  .b-medium {{ background: var(--accent-bg); color: var(--accent); }}
  .b-low {{ background: var(--surface-subtle); color: var(--ink-muted); }}
  .b-keep {{ background: var(--healthy-bg); color: var(--healthy); }}
  .b-excised {{ background: oklch(0.92 0.008 240); color: var(--ink-muted); text-decoration: line-through; }}
  .b-collapsed {{ background: var(--critical-bg); color: var(--critical); }}
  .b-trimmed {{ background: var(--warn-bg); color: var(--warn); }}
  .b-pinned_source {{ background: var(--accent-bg); color: var(--accent); }}

  .finding-title {{ font-weight: 600; font-size: 14px; line-height: 1.35; }}
  .finding-diag {{ font-size: 13px; color: var(--ink-muted); margin-top: 4px; }}
  .block-preview {{
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--ink-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-top: 4px;
  }}
  .block-detail {{
    margin-top: 10px;
    padding: 12px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 1.55;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 280px;
    overflow-y: auto;
  }}

  .filter-bar {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .filter-btn {{
    height: 28px;
    padding: 0 10px;
    font-size: 12.5px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-muted);
    cursor: pointer;
    border-radius: 5px;
  }}
  .filter-btn.active {{ background: var(--ink); border-color: var(--ink); color: var(--surface); }}

  .anatomy-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    padding-top: 12px;
    margin-top: 12px;
    border-top: 1px solid var(--border);
    font-size: 13px;
    font-family: var(--mono);
    color: var(--ink-muted);
  }}

  @media (max-width: 1024px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .kpi {{ border-bottom: 1px solid var(--border); }}
    .kpi:nth-child(2n) {{ border-right: none; }}
    .kpi:last-child {{ grid-column: 1 / -1; border-bottom: 0; }}
    .surgery-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .split-grid {{ grid-template-columns: 1fr; }}
  }}
  @media (max-width: 640px) {{
    .shell {{ padding: 16px; }}
    .surgery-grid {{ grid-template-columns: 1fr; }}
    .controls-right, .model-select {{ max-width: 100%; }}
    .kpi {{ padding: 12px; }}
    .kpi-value {{ font-size: 20px; }}
    .meta-strip, .kpi, .row-head {{ overflow-wrap: anywhere; }}
    .panel-header, .row-head, .row-head > div {{ flex-wrap: wrap; }}
    .row-head {{ gap: 5px; }}
    .btn, .filter-btn {{ min-height: 36px; }}
    .split-grid {{ grid-template-columns: minmax(0, 1fr); }}
  }}
{budget_css}
</style>
</head>
<body{body_cls}>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <h1><svg aria-hidden="true" viewBox="0 0 40 40" width="36" height="36"><rect width="40" height="40" rx="11" fill="#163c57"/><path d="M6 20H13L17 9L23 31L27 20H34" fill="none" stroke="#72efd1" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>ContextMRI</h1>
      <div class="meta-strip" id="metaStrip"></div>
    </div>
    <div class="controls-right">
      <span class="disclosure">报告含完整会话，分享前请脱敏</span>
      <select id="exportFmt" class="model-select" aria-label="导出协议格式">
        <option value="openai">OpenAI Chat</option>
        <option value="anthropic">Anthropic Messages</option>
        <option value="responses">OpenAI Responses</option>
      </select>
      <button type="button" class="btn btn-primary" id="exportBtn">导出 JSON</button>
    </div>
  </header>

  <section class="budget" aria-labelledby="budgetTitle">
    <div class="assumptions">
      <h2 id="budgetTitle">现在裁剪，划算吗？</h2>
      <div class="field"><label for="futureTurns">还要用几轮</label>
        <div class="adjust">
          <input id="futureTurns" type="number" required min="0" step="1" max="9007199254740991" />
          <button type="button" class="btn" data-turns="1">1 轮</button>
          <button type="button" class="btn" data-turns="5">5 轮</button>
          <button type="button" class="btn" data-turns="20">20 轮</button>
        </div>
      </div>
      <div class="field"><label for="hitRate">缓存命中率</label>
        <div class="adjust">
          <input id="hitRate" type="number" required min="0" max="100" step="any" />
          <span>%</span>
          <button type="button" class="btn" id="autoRate">默认估算</button>
        </div>
      </div>
      <div class="field"><label for="modelSelect">计价模型</label>
        <select id="modelSelect" class="model-select"></select>
      </div>
      <div id="prices"></div>
    </div>
    <div class="projection">
      <div class="reading" aria-live="polite" aria-atomic="true">
        <div><div id="costLabel"></div><strong id="netCost"></strong></div>
        <span id="payback"></span>
      </div>
      <div class="plot">
        <svg id="costChart" role="slider" tabindex="0" aria-valuemin="0"></svg>
        <span id="pointInfo" hidden></span>
      </div>
      <div id="forecastReason"></div>
      <div class="drivers">
        <span>缓存重建费 <b id="rewrite"></b></span>
        <span>每轮节省 <b id="unitDelta"></b></span>
        <span>保留前缀 <b id="prefix"></b></span>
      </div>
    </div>
  </section>

  <section class="section plans" aria-label="裁剪方案">
    <div class="plan-head">
      <h2 class="section-title">裁剪方案</h2>
      <button type="button" class="btn" id="cacheSafeBtn">约束放在首尾</button>
    </div>
    <div class="surgery-grid" id="surgeryGrid"></div>

    <div class="preset-row">
      <div class="preset-group">
        <button type="button" class="btn" id="presetAll">全部启用</button>
        <button type="button" class="btn" id="presetCacheSafe">仅在末尾提醒</button>
        <button type="button" class="btn" id="presetSafe">去重并提醒</button>
        <button type="button" class="btn" id="presetReset">关闭裁剪</button>
        <button type="button" class="btn" id="undoBtn" disabled title="快捷键 Ctrl+Z">撤销</button>
        <button type="button" class="btn" id="redoBtn" disabled title="快捷键 Ctrl+Y">重做</button>
      </div>
      <div class="meta-strip" id="surgeryNote"></div>
    </div>
  </section>

  <section class="kpi-grid" aria-label="核心诊断与手术指标">
    <div class="kpi">
      <div class="kpi-label">裁剪后 Token</div>
      <div class="kpi-value" id="kpiTokens">-</div>
      <div class="kpi-delta" id="kpiTokensDelta">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">预计净节省</div>
      <div class="kpi-value" id="kpiCost">-</div>
      <div class="kpi-delta" id="kpiCostDelta">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">有效信号密度</div>
      <div class="kpi-value" id="kpiDensity">-</div>
      <div class="kpi-delta" id="kpiDensityDelta">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">约束位置评分</div>
      <div class="kpi-value" id="kpiAttention">-</div>
      <div class="kpi-delta" id="kpiAttentionDelta">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">健康分（规则估算）</div>
      <div class="kpi-value" id="kpiHealth">-</div>
      <div class="kpi-delta" id="kpiHealthDelta">-</div>
    </div>
  </section>


  <section class="section">
    <div class="section-head">
      <h2 class="section-title"><span title="Lost-in-the-Middle">位置风险估算与消息分布</span></h2>
      <div class="legend">
        <span class="legend-item"><span class="swatch" style="background:oklch(0.54 0.13 168)"></span>系统 / 用户 / 有效信号</span>
        <span class="legend-item"><span class="swatch" style="background:oklch(0.62 0.15 72)"></span>冗长工具回执</span>
        <span class="legend-item"><span class="swatch" style="background:oklch(0.55 0.19 25)"></span>重复失败 / 中段约束</span>
        <span class="legend-item"><span class="swatch" style="background:oklch(0.49 0.14 255)"></span>约束提醒</span>
        <span class="legend-item"><span class="swatch" style="background:oklch(0.76 0.01 240)"></span>已移除</span>
      </div>
    </div>

    <div class="mri-stage">
      <svg id="attentionSvg" class="curve-svg" viewBox="0 0 1000 196" preserveAspectRatio="none" role="img" aria-label="位置注意力风险曲线"></svg>

      <div class="band-row">
        <div class="band-meta">
          <span>原始会话</span>
          <span class="num" id="beforeBandStat">-</span>
        </div>
        <div class="band-track" id="beforeBand"></div>
      </div>

      <div class="band-row">
        <div class="band-meta">
          <span>裁剪结果</span>
          <span class="num" id="afterBandStat">-</span>
        </div>
        <div style="width:100%;background:var(--surface-subtle);border-radius:5px;padding:0;border:1px solid var(--border);overflow:hidden;">
          <div class="band-track band-track-after" id="afterBand" style="border:none;border-radius:0;"></div>
        </div>
      </div>

      <div class="anatomy-strip" id="anatomyStrip"></div>
    </div>

  </section>

  <section class="split-grid">
    <div class="panel-flat">
      <div class="panel-header">
        <h2 class="section-title" id="findingsHeading">诊断结果</h2>
        <span class="num" style="font-size:13px;color:var(--ink-muted);" id="wasteSummary"></span>
      </div>
      <nav id="findingsPager" aria-label="病灶翻页" class="pager" hidden></nav>
      <div id="findingsList"></div>
    </div>

    <div class="panel-flat">
      <div class="panel-header">
        <h2 class="section-title">消息明细</h2>
        <div class="filter-bar" id="filterBar">
          <button type="button" class="filter-btn active" data-filter="all">全部</button>
          <button type="button" class="filter-btn" data-filter="changed">只看改动</button>
          <button type="button" class="filter-btn" data-filter="pathology">有风险</button>
          <button type="button" class="filter-btn" data-filter="constraint">含约束</button>
          <button type="button" class="filter-btn" data-filter="tool">工具</button>
        </div>
      </div>
      <nav id="blocksPager" aria-label="切片翻页" class="pager" hidden></nav>
      <div id="blocksList"></div>
    </div>
  </section>
</div>

<script>
{data_bootstrap}

if (new URLSearchParams(window.location.search).get("embed") === "1") {{
  document.body.classList.add("embed-mode");
}}

const PAGE_SIZE = 20;
const state = {{
  bits: ["1", "1", "1", "1"],
  cacheMode: "standard",
  model: "claude-sonnet-4-5",
  selectedBlock: null,
  turns: 0,
  hit: null,
  blockFilter: "all",
  blockPage: 0,
  findingPage: 0,
  undoStack: [],
  redoStack: [],
}};

function snapshotControls() {{
  return {{ bits: [...state.bits], cacheMode: state.cacheMode, model: state.model, turns: state.turns, hit: state.hit }};
}}

function pushUndo() {{
  state.undoStack.push(snapshotControls());
  if (state.undoStack.length > 50) state.undoStack.shift();
  state.redoStack.length = 0;
  updateUndoButton();
}}

function updateUndoButton() {{
  const btn = document.getElementById("undoBtn");
  if (!btn) return;
  btn.disabled = state.undoStack.length === 0;
  btn.textContent = state.undoStack.length ? `撤销 (${{state.undoStack.length}})` : "撤销";
}}

function restoreSnapshot(snap) {{
  state.bits = [...snap.bits];
  state.cacheMode = snap.cacheMode;
  state.model = snap.model;
  state.turns = snap.turns;
  state.hit = snap.hit;
  const sel = document.getElementById("modelSelect");
  if (sel) sel.value = state.model;
  const csBtn = document.getElementById("cacheSafeBtn");
  if (csBtn) {{
    csBtn.classList.toggle("btn-active", state.cacheMode === "cache_safe");
    csBtn.textContent = state.cacheMode === "cache_safe" ? "约束只加在末尾" : "约束放在首尾";
  }}
  syncCheckboxes();
  updateUndoButton();
  renderDynamic();
}}

function undoSurgery() {{
  if (!state.undoStack.length) return;
  state.redoStack.push(snapshotControls());
  restoreSnapshot(state.undoStack.pop());
}}

function redoSurgery() {{
  if (!state.redoStack.length) return;
  state.undoStack.push(snapshotControls());
  restoreSnapshot(state.redoStack.pop());
}}

function attnCurve(p) {{
  const primacy = Math.exp(-7.5 * p);
  const recency = 0.94 * Math.exp(-6.5 * (1 - p));
  const asym = 0.22 + 0.78 * Math.max(primacy, recency);
  const lf = MRI_DATA.meta.length_risk_factor || 1.0;
  return Math.min(1.0, Math.max(0.22, 1.0 - lf * (1.0 - asym)));
}}

function currentKey() {{ return state.bits.join(""); }}

function currentSim() {{
  const tbl = state.cacheMode === "cache_safe" ? MRI_DATA.matrix_cache_safe : MRI_DATA.matrix;
  return tbl[currentKey()] || tbl["0000"];
}}

function modelSpec(model) {{
  return MRI_DATA.models[model] || {{ input_per_m: 3.0, cache_read_per_m: 0.30, cache_write_per_m: 3.75, context_limit: 200000 }};
}}

{budget_js}
function escapeHtml(str) {{
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function sliceColor(blk, disp) {{
  if (disp === "excised") return "oklch(0.84 0.01 240)";
  if (disp === "collapsed") return "oklch(0.68 0.14 25)";
  if (blk.has_constraint && blk.zone === "middle_trough") {{
    return disp === "pinned_source" ? "oklch(0.55 0.14 255)" : "oklch(0.55 0.19 25)";
  }}
  if (blk.pathologies.includes("retry_spiral") || blk.pathologies.includes("dangling_tool_call") || blk.is_error) return "oklch(0.58 0.18 25)";
  if (blk.pathologies.includes("stale_tool_bloat")) return "oklch(0.68 0.13 55)";
  if (blk.pathologies.includes("verbose_tool_output") || disp === "trimmed") return "oklch(0.66 0.14 78)";
  if (blk.type === "system") return "oklch(0.49 0.14 255)";
  if (blk.type === "tool_result" || blk.type === "tool_call") return "oklch(0.64 0.07 205)";
  return "oklch(0.58 0.11 168)";
}}

function reconstructMessagesForExport(sim) {{
  return sim.msg_refs.map(id => {{
    const {{ c, ...message }} = MRI_DATA.message_pool[id];
    return {{ ...message, content: c === null ? null : MRI_DATA.text_pool[c] }};
  }});
}}

function toAnthropicExport(openaiMsgs) {{
  const system = [];
  const messages = [];
  const pushMsg = (role, blocks) => {{
    if (!blocks.length) return;
    if (messages.length && messages[messages.length - 1].role === role) {{
      messages[messages.length - 1].content.push(...blocks);
    }} else {{
      messages.push({{ role, content: [...blocks] }});
    }}
  }};
  for (const m of openaiMsgs) {{
    const text = (m.content || "").trim();
    if (m.role === "system" || m.role === "developer") {{
      if (text) system.push({{ type: "text", text }});
    }} else if (m.role === "user") {{
      if (text) pushMsg("user", [{{ type: "text", text }}]);
    }} else if (m.role === "assistant") {{
      const blks = [];
      if (text) blks.push({{ type: "text", text }});
      for (const tc of (m.tool_calls || [])) {{
        let parsed = {{}};
        try {{ parsed = JSON.parse(tc.function.arguments || "{{}}"); }} catch {{ parsed = {{ raw: tc.function.arguments }}; }}
        blks.push({{ type: "tool_use", id: tc.id, name: tc.function.name, input: parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {{ value: parsed }} }});
      }}
      pushMsg("assistant", blks);
    }} else if (m.role === "tool") {{
      pushMsg("user", [{{ type: "tool_result", tool_use_id: m.tool_call_id, content: m.content || "" }}]);
    }}
  }}
  if (system.length) system[system.length - 1].cache_control = {{ type: "ephemeral" }};
  if (messages.length && messages[0].role !== "user") {{
    messages.unshift({{ role: "user", content: [{{ type: "text", text: "[ContextMRI: Session context resumed]" }}] }});
  }}
  return {{ schema: "context-mri/sanitized-messages/v2-anthropic", model: state.model, system, messages }};
}}

function toResponsesExport(openaiMsgs) {{
  const instructions = [];
  const input = [];
  for (const m of openaiMsgs) {{
    const text = (m.content || "").trim();
    if (m.role === "system" || m.role === "developer") {{
      if (text) instructions.push(text);
    }} else if (m.role === "user") {{
      input.push({{ type: "message", role: "user", content: [{{ type: "input_text", text: m.content || "" }}] }});
    }} else if (m.role === "assistant") {{
      if (text) input.push({{ type: "message", role: "assistant", content: [{{ type: "output_text", text }}] }});
      for (const tc of (m.tool_calls || [])) {{
        input.push({{ type: "function_call", call_id: tc.id, name: tc.function.name, arguments: tc.function.arguments || "{{}}" }});
      }}
    }} else if (m.role === "tool") {{
      input.push({{ type: "function_call_output", call_id: m.tool_call_id, output: m.content || "" }});
    }}
  }}
  return {{ schema: "context-mri/sanitized-messages/v2-responses", model: state.model, instructions: instructions.join("\\n\\n"), input }};
}}

function initStaticControls() {{
  const meta = MRI_DATA.meta;
  byId("metaStrip").textContent = `${{meta.session_id}}　${{meta.total_turns}} 轮 / ${{meta.total_blocks}} 块　${{meta.tokenizer_backend === "hybrid-zero-dep" ? "本地估算" : meta.tokenizer_backend}}`;

  const sel = document.getElementById("modelSelect");
  const modelNames = Object.keys(MRI_DATA.models);
  if (!modelNames.includes(state.model)) modelNames.unshift(state.model);
  for (const m of modelNames) {{
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    if (m === state.model) opt.selected = true;
    sel.appendChild(opt);
  }}
  sel.addEventListener("change", () => {{ pushUndo(); state.model = sel.value; renderDynamic(); }});

  const csBtn = document.getElementById("cacheSafeBtn");
  const syncCacheBtn = () => {{
    csBtn.classList.toggle("btn-active", state.cacheMode === "cache_safe");
    csBtn.textContent = state.cacheMode === "cache_safe" ? "约束只加在末尾" : "约束放在首尾";
  }};
  syncCacheBtn();
  csBtn.addEventListener("click", () => {{
    pushUndo();
    state.cacheMode = state.cacheMode === "cache_safe" ? "standard" : "cache_safe";
    syncCacheBtn();
    renderDynamic();
  }});

  document.getElementById("anatomyStrip").innerHTML = MRI_DATA.breakdown
    .map(r => `<span>${{escapeHtml(r.category)}}: <strong>${{r.tokens.toLocaleString()}}</strong> (${{r.pct}}%)</span>`)
    .join("");

  const grid = document.getElementById("surgeryGrid");
  MRI_DATA.actions.forEach((act, idx) => {{
    const label = document.createElement("label");
    label.className = "surgery-toggle";
    label.dataset.idx = String(idx);
    const names = ["去重与清理中断", "合并失败重试", "提醒关键约束", "精简冗长回执"];
    label.innerHTML = `
      <div class="surgery-toggle-top">
        <span class="surgery-name">${{names[idx] || escapeHtml(act.label)}}</span>
        <input type="checkbox" data-bit="${{idx}}" ${{state.bits[idx] === "1" ? "checked" : ""}} />
      </div>
      <div class="surgery-impact"></div>
    `;
    const cb = label.querySelector("input");
    cb.addEventListener("change", () => {{
      pushUndo();
      state.bits[idx] = cb.checked ? "1" : "0";
      renderDynamic();
    }});
    grid.appendChild(label);
  }});

  document.getElementById("presetAll").addEventListener("click", () => {{
    pushUndo();
    state.cacheMode = "standard";
    syncCacheBtn();
    state.bits = ["1", "1", "1", "1"];
    syncCheckboxes();
    renderDynamic();
  }});
  document.getElementById("presetCacheSafe").addEventListener("click", () => {{
    pushUndo();
    state.cacheMode = "cache_safe";
    state.bits = ["0", "0", "1", "0"];
    syncCacheBtn();
    syncCheckboxes();
    renderDynamic();
  }});
  document.getElementById("presetSafe").addEventListener("click", () => {{
    pushUndo();
    state.cacheMode = "standard";
    syncCacheBtn();
    state.bits = ["1", "0", "1", "0"];
    syncCheckboxes();
    renderDynamic();
  }});
  document.getElementById("presetReset").addEventListener("click", () => {{
    pushUndo();
    state.bits = ["0", "0", "0", "0"];
    syncCheckboxes();
    renderDynamic();
  }});
  document.getElementById("undoBtn").addEventListener("click", undoSurgery);
  document.addEventListener("keydown", (e) => {{
    if (e.target.matches("input, textarea, [contenteditable]")) return;
    if ((e.ctrlKey || e.metaKey) && !e.altKey) {{
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) {{
        e.preventDefault();
        undoSurgery();
      }} else if (k === "y" || (k === "z" && e.shiftKey)) {{
        e.preventDefault();
        redoSurgery();
      }}
    }}
  }});

  document.querySelectorAll(".filter-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.blockFilter = btn.dataset.filter;
      state.blockPage = 0;
      renderBlocks();
    }});
  }});

  document.getElementById("exportBtn").addEventListener("click", () => {{
    const sim = currentSim();
    const fmt = document.getElementById("exportFmt").value;
    const baseMsgs = reconstructMessagesForExport(sim);
    let out;
    if (fmt === "anthropic") out = toAnthropicExport(baseMsgs);
    else if (fmt === "responses") out = toResponsesExport(baseMsgs);
    else out = {{ schema: "context-mri/sanitized-messages/v1", model: state.model, messages: baseMsgs }};
    const ce = computeDynamicCacheEcon(sim, state.model);
    out.applied_surgeries = sim.applied_actions;
    out.metrics = {{
      original_tokens: sim.original_tokens, cleaned_tokens: sim.cleaned_tokens,
      tokens_saved: sim.tokens_saved, reduction_pct: sim.reduction_pct,
      signal_density_before: sim.signal_density_before, signal_density_after: sim.signal_density_after,
      constraint_attention_before: sim.constraint_attention_before,
      constraint_attention_after: sim.constraint_attention_after,
      health_score_before: sim.health_score_before, health_score_after: sim.health_score_after,
      dangling_calls_repaired: sim.dangling_calls_repaired, cache_mode: state.cacheMode,
      cache_verdict: ce.verdict, break_even_turns: ce.breakEven
    }};
    const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: "application/json;charset=utf-8" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${{MRI_DATA.meta.session_id}}_${{fmt}}_${{currentKey()}}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }});
}}

function syncCheckboxes() {{
  document.querySelectorAll("#surgeryGrid input[type='checkbox']").forEach(cb => {{
    const bit = Number(cb.dataset.bit);
    cb.checked = state.bits[bit] === "1";
  }});
}}

function renderAttentionCurve(sim) {{
  const svg = document.getElementById("attentionSvg");
  const W = Math.max(225, svg.clientWidth), H = 196, padL = 36, padR = 10, padT = 18, padB = 26;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const xOf = p => padL + p * plotW;
  const yOf = a => padT + (1 - a) * plotH;

  const pts = [];
  for (let i = 0; i <= 100; i++) {{
    const p = i / 100;
    pts.push(`${{xOf(p).toFixed(1)}},${{yOf(attnCurve(p)).toFixed(1)}}`);
  }}
  const areaPts = `${{xOf(0).toFixed(1)}},${{yOf(0).toFixed(1)}} ${{pts.join(" ")}} ${{xOf(1).toFixed(1)}},${{yOf(0).toFixed(1)}}`;

  const origConstraintDots = MRI_DATA.blocks
    .filter(b => b.has_constraint)
    .map(b => {{
      const cx = xOf(b.mid_ratio);
      const cy = yOf(b.attention);
      const isBuried = b.zone === "middle_trough" && b.attention < 0.56;
      return `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="5" fill="${{isBuried ? "oklch(0.55 0.19 25)" : "oklch(0.54 0.13 168)"}}" opacity="0.38" />`;
    }}).join("");

  const postConstraintDots = sim.constraint_points
    .map(pt => {{
      const cx = xOf(pt.x);
      const cy = yOf(pt.y);
      const color = pt.pinned
        ? "oklch(0.49 0.14 255)"
        : (pt.zone === "middle_trough" && pt.y < 0.56 ? "oklch(0.55 0.19 25)" : "oklch(0.54 0.13 168)");
      return `
        <g>
          <circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="6.5" fill="${{color}}" stroke="#ffffff" stroke-width="2" />
          <title>${{escapeHtml(pt.label)}} (pos=${{(pt.x*100).toFixed(1)}}%, risk_weight=${{pt.y.toFixed(2)}})</title>
        </g>`;
    }}).join("");

  svg.innerHTML = `
    <rect x="${{xOf(0)}}" y="${{padT}}" width="${{(xOf(0.16)-xOf(0)).toFixed(1)}}" height="${{plotH}}" fill="var(--healthy-bg)" opacity="0.65" />
    <rect x="${{xOf(0.16)}}" y="${{padT}}" width="${{(xOf(0.84)-xOf(0.16)).toFixed(1)}}" height="${{plotH}}" fill="var(--critical-bg)" opacity="0.50" />
    <rect x="${{xOf(0.84)}}" y="${{padT}}" width="${{(xOf(1.0)-xOf(0.84)).toFixed(1)}}" height="${{plotH}}" fill="var(--healthy-bg)" opacity="0.65" />

    <line x1="${{padL}}" y1="${{yOf(0.5)}}" x2="${{W-padR}}" y2="${{yOf(0.5)}}" stroke="var(--border-strong)" stroke-dasharray="4 4" />
    <line x1="${{padL}}" y1="${{yOf(0.25)}}" x2="${{W-padR}}" y2="${{yOf(0.25)}}" stroke="var(--border)" stroke-dasharray="2 4" />

    <polygon points="${{areaPts}}" fill="var(--accent)" opacity="0.12" />
    <polyline points="${{pts.join(" ")}}" fill="none" stroke="var(--accent)" stroke-width="2.4" />

    ${{origConstraintDots}}
    ${{postConstraintDots}}

    <text x="${{xOf(0.08)}}" y="${{padT + 14}}" text-anchor="middle" font-size="14" fill="var(--healthy)" font-family="var(--mono)">开头</text>
    <text x="${{xOf(0.50)}}" y="${{padT + 14}}" text-anchor="middle" font-size="14" fill="var(--critical)" font-family="var(--mono)">中段低谷（估算）</text>
    <text x="${{xOf(0.92)}}" y="${{padT + 14}}" text-anchor="middle" font-size="14" fill="var(--healthy)" font-family="var(--mono)">结尾</text>

    <text x="${{padL - 8}}" y="${{yOf(1.0) + 4}}" text-anchor="end" font-size="14" fill="var(--ink-muted)" font-family="var(--mono)">1.0</text>
    <text x="${{padL - 8}}" y="${{yOf(0.5) + 4}}" text-anchor="end" font-size="14" fill="var(--ink-muted)" font-family="var(--mono)">0.5</text>
    <text x="${{padL - 8}}" y="${{yOf(0.22) + 4}}" text-anchor="end" font-size="14" fill="var(--ink-muted)" font-family="var(--mono)">0.2</text>

    <text x="${{xOf(0)}}" y="${{H - 6}}" text-anchor="start" font-size="14" fill="var(--ink-muted)" font-family="var(--mono)">0%</text>
    <text x="${{xOf(0.5)}}" y="${{H - 6}}" text-anchor="middle" font-size="14" fill="var(--ink-muted)" font-family="var(--mono)">50%</text>
    <text x="${{xOf(1)}}" y="${{H - 6}}" text-anchor="end" font-size="14" fill="var(--ink-muted)" font-family="var(--mono)">100%</text>
  `;
}}

function renderBands(sim) {{
  const totalBefore = Math.max(1, MRI_DATA.meta.total_tokens);
  const beforeBand = document.getElementById("beforeBand");
  beforeBand.innerHTML = MRI_DATA.blocks.map(b => {{
    const disp = sim.dispositions[String(b.index)] || "keep";
    const pct = (b.tokens / totalBefore) * 100;
    const cls = ["slice"];
    if (disp === "excised") cls.push("slice-excised");
    if (disp === "collapsed") cls.push("slice-collapsed");
    if (state.selectedBlock === b.index) cls.push("selected");
    const color = sliceColor(b, disp);
    return `<div class="${{cls.join(" ")}}" data-block="${{b.index}}" style="width:${{pct.toFixed(3)}}%;background:${{color}};" title="#${{b.index}} ${{b.type}} (${{b.tokens}} tok) [${{disp}}]"></div>`;
  }}).join("");

  beforeBand.querySelectorAll(".slice").forEach(el => {{
    el.addEventListener("click", () => {{
      const idx = Number(el.dataset.block);
      jumpToBlock(idx, true);
    }});
  }});

  document.getElementById("beforeBandStat").textContent = `${{sim.original_tokens.toLocaleString()}} tok (100.0%)`;

  const afterWidthPct = Math.min(100, Math.max(2, (sim.cleaned_tokens / totalBefore) * 100));
  const afterBand = document.getElementById("afterBand");
  afterBand.style.width = `${{afterWidthPct.toFixed(2)}}%`;
  const totalAfter = Math.max(1, sim.cleaned_tokens);
  afterBand.innerHTML = sim.cleaned_band.map(cb => {{
    const pct = (cb.tokens / totalAfter) * 100;
    let color = "oklch(0.58 0.11 168)";
    if (cb.origin === "pin_constraints_to_edges" || cb.type === "system") color = "oklch(0.49 0.14 255)";
    else if (cb.origin === "trim_verbose_tool_outputs") color = "oklch(0.64 0.12 145)";
    else if (cb.origin === "collapse_retry_spirals") color = "oklch(0.62 0.12 85)";
    else if (cb.type === "tool_result" || cb.type === "tool_call") color = "oklch(0.64 0.07 205)";
    return `<div class="slice" style="width:${{pct.toFixed(3)}}%;background:${{color}};" title="${{cb.type}} (${{cb.tokens}} tok)"></div>`;
  }}).join("");

  document.getElementById("afterBandStat").textContent =
    `${{sim.cleaned_tokens.toLocaleString()}} tok (${{(100 - sim.reduction_pct).toFixed(1)}}%)`;
}}

function jumpToBlock(idx, toggle = false) {{
  const position = MRI_DATA.blocks.findIndex(b => b.index === idx);
  if (position < 0) return;
  state.blockFilter = "all";
  state.blockPage = Math.floor(position / PAGE_SIZE);
  state.selectedBlock = toggle && state.selectedBlock === idx ? null : idx;
  document.querySelectorAll(".filter-btn").forEach(b => b.classList.toggle("active", b.dataset.filter === "all"));
  renderDynamic();
  byId("blocksList").querySelector("[aria-expanded=true]")?.focus({{preventScroll:true}});
  document.querySelector(`[data-row-block="${{idx}}"]`).scrollIntoView({{ block: "center" }});
}}

function pageItems(items, pagerId, pageKey, rerender) {{
  const pager = document.getElementById(pagerId);
  const maxPage = Math.max(0, Math.ceil(items.length / PAGE_SIZE) - 1);
  if (state[pageKey] > maxPage) state[pageKey] = maxPage;
  if (state[pageKey] < 0) state[pageKey] = 0;
  const start = state[pageKey] * PAGE_SIZE;
  const end = Math.min(start + PAGE_SIZE, items.length);
  pager.hidden = items.length <= PAGE_SIZE;
  if (!pager.hidden) {{
    if (!pager.childElementCount) {{
      pager.innerHTML = '<button type="button" class="btn">上一页</button><span role="status"></span><button type="button" class="btn">下一页</button>';
      pager.firstElementChild.onclick = () => {{ state[pageKey]--; rerender(); }};
      pager.lastElementChild.onclick = () => {{ state[pageKey]++; rerender(); }};
    }}
    pager.firstElementChild.disabled = start === 0;
    pager.lastElementChild.disabled = end === items.length;
    pager.querySelector("span").textContent = `${{start + 1}}–${{end}} / ${{items.length}}`;
  }}
  return items.slice(start, end);
}}

function renderFindings() {{
  const list = document.getElementById("findingsList");
  document.getElementById("findingsHeading").textContent = `诊断结果 (${{MRI_DATA.findings.length}})`;
  document.getElementById("wasteSummary").textContent = `潜在冗余 ${{MRI_DATA.meta.wasted_tokens.toLocaleString()}} tok`;

  if (!MRI_DATA.findings.length) {{
    list.innerHTML = `<div class="list-row">未检出明显风险。</div>`;
    return;
  }}

  list.innerHTML = pageItems(MRI_DATA.findings, "findingsPager", "findingPage", renderFindings).map(f => {{
    const blkText = !f.block_indices.length
      ? "Global"
      : (f.block_indices.length === 1
        ? `#${{f.block_indices[0]}}`
        : `#${{f.block_indices[0]}}–#${{f.block_indices[f.block_indices.length - 1]}} (${{f.block_indices.length}} blocks)`);
    const wasteBadge = f.wasted_tokens > 0 ? `<span class="num">-${{f.wasted_tokens.toLocaleString()}} tok</span>` : `<span class="num">结构风险</span>`;
    return `
      <div class="list-row" data-jump="${{f.block_indices[0] ?? 0}}">
        <div class="row-head">
          <div>
            <span class="badge b-${{f.severity}}">${{f.severity.toUpperCase()}}</span>
            <span class="num" style="font-size:12px;color:var(--ink-muted);margin-left:6px;">${{escapeHtml(f.pathology_type)}}</span>
          </div>
          <div style="font-size:12.5px;color:var(--ink-muted);">${{blkText}} | ${{wasteBadge}}</div>
        </div>
        <div class="finding-title">${{escapeHtml(f.title)}}</div>
        <div class="finding-diag">${{escapeHtml(f.diagnosis)}}</div>
      </div>
    `;
  }}).join("");

  list.querySelectorAll("[data-jump]").forEach(row => {{
    bindRowKeys(row);
    row.addEventListener("click", () => jumpToBlock(Number(row.dataset.jump)));
  }});
}}

function bindRowKeys(row) {{
  row.setAttribute("role", "button");
  row.tabIndex = 0;
  row.onkeydown = e => {{
    if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); row.click(); }}
  }};
}}

function renderBlocks() {{
  const sim = currentSim();
  const container = document.getElementById("blocksList");
  const filtered = MRI_DATA.blocks.filter(b => {{
    if (state.blockFilter === "changed") return (sim.dispositions[b.index] || "keep") !== "keep";
    if (state.blockFilter === "pathology") return b.pathologies.length > 0;
    if (state.blockFilter === "constraint") return b.has_constraint;
    if (state.blockFilter === "tool") return b.type === "tool_call" || b.type === "tool_result";
    return true;
  }});

  container.innerHTML = pageItems(filtered, "blocksPager", "blockPage", renderBlocks).map(b => {{
    const disp = sim.dispositions[String(b.index)] || "keep";
    const isSel = state.selectedBlock === b.index;
    const tagExtra = b.tool_name ? ` ${{escapeHtml(b.tool_name)}}${{b.tool_target ? "(" + escapeHtml(b.tool_target.slice(0, 38)) + ")" : ""}}` : "";
    const comparison = disp === "trimmed" && b.tc_ref !== null
      ? `<div><strong>裁剪后预览</strong><div class="block-detail" tabindex="0">${{escapeHtml(MRI_DATA.text_pool[b.tc_ref])}}</div></div>` : "";
    const detailHtml = isSel ? `<div class="message-detail"><div><strong>原文预览</strong><div class="block-detail" tabindex="0">${{escapeHtml(MRI_DATA.text_pool[b.c_ref])}}</div></div>${{comparison}}</div>` : "";
    const status = {{keep:"保留", excised:"移除", collapsed:"合并", pinned_source:"提醒来源", trimmed:"精简"}}[disp];
    return `
      <div class="list-row ${{isSel ? "active-row" : ""}}" data-row-block="${{b.index}}">
        <div class="row-head">
          <div>
            <span class="num" style="font-weight:600;">#${{b.index}}</span>
            <span class="num" style="font-size:12.5px;color:var(--ink-muted);margin-left:6px;">T${{b.turn}} ${{escapeHtml(b.type)}}${{tagExtra}}</span>
          </div>
          <div style="display:flex;align-items:center;gap:8px;">
            <span class="num" style="font-size:12.5px;color:var(--ink-muted);">attn=${{b.attention.toFixed(2)}}</span>
            <span class="num" style="font-size:13px;font-weight:600;">${{b.tokens.toLocaleString()}} tok</span>
            <span class="badge b-${{disp}}">${{status || disp.toUpperCase()}}</span>
          </div>
        </div>
        <div class="block-preview">${{escapeHtml(b.preview)}}</div>
        ${{detailHtml}}
      </div>
    `;
  }}).join("");

  if (!filtered.length) container.innerHTML = '<div class="list-row">没有符合条件的切片。</div>';
  container.querySelectorAll("[data-row-block]").forEach(row => {{
    bindRowKeys(row);
    row.setAttribute("aria-expanded", state.selectedBlock === Number(row.dataset.rowBlock));
    row.addEventListener("click", () => {{
      const idx = Number(row.dataset.rowBlock);
      state.selectedBlock = state.selectedBlock === idx ? null : idx;
      renderBlocks();
      renderBands(currentSim());
      container.querySelector(`[data-row-block="${{idx}}"]`)?.focus({{preventScroll:true}});
    }});
  }});
}}

function renderDynamic() {{
  const sim = currentSim();
  const ce = computeDynamicCacheEcon(sim, state.model);

  document.querySelectorAll("#surgeryGrid .surgery-toggle").forEach(el => {{
    const idx = Number(el.dataset.idx);
    const enabled = state.bits[idx] === "1";
    el.classList.toggle("active", enabled);
    const table = state.cacheMode === "cache_safe" ? MRI_DATA.matrix_cache_safe : MRI_DATA.matrix;
    const other = table[state.bits.map((v,i) => i === idx ? (enabled ? "0" : "1") : v).join("")];
    const diff = (other.cleaned_tokens - sim.cleaned_tokens) * (enabled ? 1 : -1);
    el.querySelector(".surgery-impact").textContent = (enabled ? "" : "启用后") +
      (diff ? (diff > 0 ? "减少 " : "增加 ") + Math.abs(diff).toLocaleString() + " Token" : "数量不变");

  }});

  document.getElementById("kpiTokens").textContent = sim.cleaned_tokens.toLocaleString();
  const tokDeltaEl = document.getElementById("kpiTokensDelta");
  if (sim.tokens_saved > 0) {{
    tokDeltaEl.className = "kpi-delta delta-good";
    tokDeltaEl.textContent = `-${{sim.tokens_saved.toLocaleString()}} tok (-${{sim.reduction_pct.toFixed(1)}}%)`;
  }} else if (sim.tokens_saved < 0) {{
    tokDeltaEl.className = "kpi-delta delta-warn";
    const addTag = sim.applied_actions.includes("pin_constraints_to_edges") ? "锚点开销" : "协议补全";
    tokDeltaEl.textContent = `+${{Math.abs(sim.tokens_saved).toLocaleString()}} tok (${{addTag}})`;
  }} else {{
    tokDeltaEl.className = "kpi-delta";
    tokDeltaEl.textContent = `原始输入 ${{sim.original_tokens.toLocaleString()}} tok`;
  }}

  const costEl = document.getElementById("kpiCost");
  costEl.textContent = fmtUsd(ce.netCached, true);
  costEl.className = ce.netCached < 0 ? "kpi-value delta-bad" : (ce.netCached > 0 ? "kpi-value delta-good" : "kpi-value");
  const costDeltaEl = document.getElementById("kpiCostDelta");
  costDeltaEl.className = "kpi-delta";
  costDeltaEl.textContent = `无缓存 ${{fmtUsd(ce.uncachedTotal, true)}} / ${{ce.turns}} 轮`;

  document.getElementById("kpiDensity").textContent = `${{(sim.signal_density_after * 100).toFixed(1)}}%`;
  const densEl = document.getElementById("kpiDensityDelta");
  densEl.className = sim.signal_density_gain_pp > 0 ? "kpi-delta delta-good" : "kpi-delta";
  densEl.textContent = `原 ${{(sim.signal_density_before * 100).toFixed(1)}}% (${{sim.signal_density_gain_pp >= 0 ? "+" : ""}}${{sim.signal_density_gain_pp.toFixed(1)}} pp)`;

  document.getElementById("kpiAttention").textContent = sim.constraint_attention_after.toFixed(2);
  const attnDiff = sim.constraint_attention_after - sim.constraint_attention_before;
  const attnEl = document.getElementById("kpiAttentionDelta");
  attnEl.className = attnDiff > 0.05 ? "kpi-delta delta-good" : (sim.constraint_attention_after < 0.56 ? "kpi-delta delta-bad" : "kpi-delta");
  attnEl.textContent = `原 ${{sim.constraint_attention_before.toFixed(2)}} (${{attnDiff >= 0 ? "+" : ""}}${{attnDiff.toFixed(2)}})`;

  document.getElementById("kpiHealth").textContent = `${{sim.health_score_after}} / 100`;
  const hDiff = sim.health_score_after - sim.health_score_before;
  const hEl = document.getElementById("kpiHealthDelta");
  hEl.className = hDiff > 0 ? "kpi-delta delta-good" : (sim.health_score_after < 52 ? "kpi-delta delta-bad" : "kpi-delta");
  hEl.textContent = `原 ${{sim.health_score_before}} (${{hDiff >= 0 ? "+" : ""}}${{hDiff}} 分)`;

  renderBudget(sim, ce);
  const changes = Object.values(sim.dispositions).filter(d => d !== "keep").length;
  byId("surgeryNote").textContent = `涉及 ${{changes}} 个原始块，处理 ${{sim.dangling_calls_repaired}} 个未闭合调用`;

  renderAttentionCurve(sim);
  renderBands(sim);
  renderBlocks();
}}

async function __bootMRI() {{
  if (!MRI_DATA && __MRI_GZIP_B64) {{
    const bin = atob(__MRI_GZIP_B64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const ds = new DecompressionStream("gzip");
    const text = await new Response(new Blob([bytes]).stream().pipeThrough(ds)).text();
    MRI_DATA = JSON.parse(text);
  }}
  state.bits = MRI_DATA.default_bits.split("");
  state.cacheMode = MRI_DATA.default_cache_mode || "standard";
  state.model = MRI_DATA.meta.model_name;
  state.turns = MRI_DATA.meta.projected_turns ?? currentSim().projected_turns;
  initStaticControls();
  initBudget();
  renderFindings();
  renderDynamic();
}}
__bootMRI();
</script>
</body>
</html>
"""


def write_html_report(
    report: MRIScanReport,
    output_path: str | Path,
    *,
    default_actions: Optional[list[str]] = None,
    default_cache_mode: CacheModeLiteral = "standard",
    projected_turns: Optional[int] = None,
) -> Path:
    """Atomically render and write the single-file interactive HTML report as UTF-8 without BOM."""
    html_text = render_html_report(
        report,
        default_actions=default_actions,
        default_cache_mode=default_cache_mode,
        projected_turns=projected_turns,
    )
    return atomic_write_text(output_path, html_text)
