"""Typer CLI entrypoint for ContextMRI v4.0 (`scan`, `surgery`, `replay`, `diff`, `discover`, `watch`, `serve`, `audit-mcp`, `mcp-proxy`, `demo`, `mcp`)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .analyzer import analyze_trace
from .diff import diff_mcp_audits, diff_traces, format_diff_markdown, write_diff_html_report
from .discover import discover_local_sessions
from .io_utils import atomic_write_text
from .mcp_auditor import (
    MCPAuditReport,
    MCPFleetAuditReport,
    audit_cached_schema_dir,
    audit_live_http_mcp_server,
    audit_live_stdio_mcp_server,
    audit_mcp_tool_definitions,
    discover_local_mcp_fleet,
    evaluate_mcp_ci_gate,
    export_deferred_manifest,
)
from .mcp_proxy import DownstreamServerSpec, load_proxy_specs_from_config, serve_proxy_stdio
from .mcp_reporter import write_mcp_html_report
from .mcp_server import serve_stdio
from .redactor import redact_report, redact_surgery_result, redact_text
from .replay import run_ab_replay
from .reporter import export_report_json, render_terminal_report, write_html_report
from .sarif import mcp_audit_to_sarif, report_to_sarif, write_sarif
from .server import run_cockpit_server
from .surgeon import (
    ALL_SURGERY_ACTIONS,
    apply_surgery,
    blocks_to_gemini_payload,
    export_messages_json,
    load_invariants_terms,
)
from .watcher import run_watch_loop

_VALID_TTL_TIERS = ("auto", "5m", "1h", "implicit", "explicit")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

app = typer.Typer(
    name="context-mri",
    help="ContextMRI v4.0: Agent Context MRI, KV Cache Economics, DriftRadar Invariants, Runtime Guard, Hardened MCP Proxy, Visual Diff, SARIF 2.1.0 & Local Cockpit.",
    add_completion=False,
    no_args_is_help=True,
)


def _default_demo_trace() -> Path:
    packaged = Path(__file__).resolve().parent / "data" / "bloated_agent_session.jsonl"
    if packaged.is_file():
        return packaged
    return Path(__file__).resolve().parent.parent / "examples" / "bloated_agent_session.jsonl"


def _parse_actions(actions_csv: Optional[str]) -> list[str]:
    if not actions_csv or actions_csv.strip().lower() == "all":
        return list(ALL_SURGERY_ACTIONS)
    if actions_csv.strip().lower() == "none":
        return []
    parsed = [a.strip() for a in actions_csv.split(",") if a.strip()]
    valid = set(ALL_SURGERY_ACTIONS)
    invalid = [a for a in parsed if a not in valid]
    if invalid:
        raise typer.BadParameter(f"Unknown action(s): {invalid}. Valid options: {', '.join(ALL_SURGERY_ACTIONS)}")
    return parsed


def _parse_ttl_tier(ttl_tier: str) -> str:
    norm = (ttl_tier or "auto").strip().lower()
    if norm not in _VALID_TTL_TIERS:
        raise typer.BadParameter(f"Unknown --ttl-tier '{ttl_tier}'. Valid options: {', '.join(_VALID_TTL_TIERS)}")
    return norm


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn`, forwarding optional v4 kwargs only when accepted by its signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


@app.command("scan")
def cmd_scan(
    trace_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to agent JSON/JSONL trace file."),
    fmt: str = typer.Option("auto", "--format", "-f", help="Trace format: auto|openai|anthropic|claude|codex|gemini|langgraph|otel|langfuse."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override pricing/context-limit model name."),
    projected_turns: Optional[int] = typer.Option(None, "--turns", min=0, help="Future turns for projected session cost savings in HTML report."),
    invariants: Optional[Path] = typer.Option(None, "--invariants", exists=True, readable=True, help="Optional DriftRadar invariants.v1.json for zero-drop constraint protection."),
    ttl_tier: str = typer.Option("auto", "--ttl-tier", help="Prompt cache TTL tier: auto|5m|1h|implicit|explicit."),
    strict_cache_physics: bool = typer.Option(False, "--strict-cache-physics", help="Enforce strict provider KV cache quantization physics."),
    redact: bool = typer.Option(False, "--redact", help="Scrub API keys, emails, phones, and local user paths before export."),
    fail_below: Optional[int] = typer.Option(None, "--fail-below", help="CI gate: exit with code 2 if health_score < threshold."),
    html_out: Optional[Path] = typer.Option(None, "--html", help="Write interactive single-file HTML MRI simulator."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write machine-readable JSON scan report."),
    sarif_out: Optional[Path] = typer.Option(None, "--sarif", help="Write SARIF 2.1.0 JSON for GitHub Code Scanning."),
) -> None:
    """Run a full ContextMRI v4.0 pathology scan on an agent session trace."""
    console = Console()
    parsed_ttl = _parse_ttl_tier(ttl_tier)
    report = analyze_trace(trace_path, format_hint=fmt, model_override=model)
    if redact:
        report, scrubbed = redact_report(report)
        console.print(f"[dim]PII/secret redaction applied ({scrubbed} replacements).[/dim]")

    preview_surgery = None
    if invariants is not None:
        inv_terms = load_invariants_terms(invariants)
        console.print(f"[dim]Loaded {len(inv_terms)} DriftRadar invariant term(s) from {invariants.name}.[/dim]")
    if invariants is not None or parsed_ttl != "auto" or strict_cache_physics:
        preview_surgery = apply_surgery(
            report,
            list(ALL_SURGERY_ACTIONS),
            projected_turns=projected_turns,
            ttl_tier=parsed_ttl,  # type: ignore[arg-type]
            enforce_provider_quantization=strict_cache_physics,
            invariants_path=invariants,
        )
        if redact:
            preview_surgery, _ = redact_surgery_result(preview_surgery)

    render_terminal_report(report, surgery=preview_surgery, console=console)

    if html_out is not None:
        written = write_html_report(
            report,
            html_out,
            projected_turns=projected_turns,
            ttl_tier=parsed_ttl,  # type: ignore[arg-type]
            enforce_provider_quantization=strict_cache_physics,
            invariants_path=invariants,
        )
        console.print(f"[cyan]Interactive HTML MRI written:[/] {written}")
    if json_out is not None:
        written = export_report_json(report, json_out, surgery=preview_surgery)
        console.print(f"[cyan]JSON scan report written:[/] {written}")
    if sarif_out is not None:
        written = write_sarif(report_to_sarif(report), sarif_out)
        console.print(f"[cyan]SARIF 2.1.0 report written:[/] {written}")

    if fail_below is not None and report.health_score < fail_below:
        console.print(f"[bold red]CI Gate FAILED:[/] health_score={report.health_score} < --fail-below={fail_below}")
        raise typer.Exit(code=2)


@app.command("surgery")
def cmd_surgery(
    trace_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to agent JSON/JSONL trace file."),
    actions: str = typer.Option(
        "all",
        "--actions",
        "-a",
        help="Comma-separated surgery actions or 'all': prune_stale_tools,collapse_retry_spirals,pin_constraints_to_edges,trim_verbose_tool_outputs",
    ),
    fmt: str = typer.Option("auto", "--format", "-f", help="Trace format hint."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override pricing model name."),
    projected_turns: Optional[int] = typer.Option(None, "--turns", min=0, help="Future turns for projected session cost savings."),
    cache_safe: bool = typer.Option(False, "--cache-safe", help="Preserve block #0 static prefix (recency-only constraint anchor, zero prefix bust)."),
    invariants: Optional[Path] = typer.Option(None, "--invariants", exists=True, readable=True, help="Optional DriftRadar invariants.v1.json for zero-drop constraint protection."),
    ttl_tier: str = typer.Option("auto", "--ttl-tier", help="Prompt cache TTL tier: auto|5m|1h|implicit|explicit."),
    strict_cache_physics: bool = typer.Option(False, "--strict-cache-physics", help="Enforce strict provider KV cache quantization physics."),
    export_format: str = typer.Option("openai", "--export-format", help="Export protocol: openai | anthropic | responses | gemini."),
    redact: bool = typer.Option(False, "--redact", help="Scrub secrets and PII before exporting reports/messages."),
    messages_out: Optional[Path] = typer.Option(None, "--out", "-o", help="Export sanitized replay-ready messages JSON."),
    html_out: Optional[Path] = typer.Option(None, "--html", help="Write interactive single-file HTML surgery simulator."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write JSON scan + surgery report."),
) -> None:
    """Simulate context surgery, compute KV cache break-even ROI, and export protocol-valid messages."""
    console = Console()
    exp_fmt = export_format.strip().lower()
    if exp_fmt not in {"openai", "anthropic", "responses", "gemini"}:
        raise typer.BadParameter("export-format must be one of: openai, anthropic, responses, gemini")
    parsed_ttl = _parse_ttl_tier(ttl_tier)
    selected = _parse_actions(actions)
    report = analyze_trace(trace_path, format_hint=fmt, model_override=model)
    if redact:
        report, _ = redact_report(report)
    cmode = "cache_safe" if cache_safe else "standard"
    result = apply_surgery(
        report,
        selected,
        projected_turns=projected_turns,
        cache_mode=cmode,  # type: ignore[arg-type]
        ttl_tier=parsed_ttl,  # type: ignore[arg-type]
        enforce_provider_quantization=strict_cache_physics,
        invariants_path=invariants,
    )
    if redact:
        result, _ = redact_surgery_result(result)
    render_terminal_report(report, surgery=result, console=console)

    if messages_out is not None:
        if exp_fmt == "gemini":
            gem_payload = blocks_to_gemini_payload(result.cleaned_blocks, model_name=result.model_name)
            envelope = {
                "schema": "context-mri/sanitized-messages/v4-gemini",
                "model": result.model_name,
                "applied_surgeries": result.applied_actions,
                **gem_payload,
            }
            written = atomic_write_text(messages_out, json.dumps(envelope, ensure_ascii=False, indent=2) + "\n")
        else:
            written = export_messages_json(result, messages_out, export_format=exp_fmt)  # type: ignore[arg-type]
        console.print(f"[green]Sanitized {exp_fmt} payload written:[/] {written}")
    if html_out is not None:
        written = write_html_report(
            report,
            html_out,
            default_actions=selected,
            default_cache_mode=cmode,  # type: ignore[arg-type]
            projected_turns=projected_turns,
            ttl_tier=parsed_ttl,  # type: ignore[arg-type]
            enforce_provider_quantization=strict_cache_physics,
            invariants_path=invariants,
        )
        console.print(f"[cyan]Interactive HTML simulator written:[/] {written}")
    if json_out is not None:
        written = export_report_json(report, json_out, surgery=result)
        console.print(f"[cyan]JSON report written:[/] {written}")


@app.command("replay")
def cmd_replay(
    trace_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to agent JSON/JSONL trace file."),
    actions: str = typer.Option("all", "--actions", "-a", help="Surgery actions to verify against baseline."),
    cache_safe: bool = typer.Option(False, "--cache-safe", help="Verify Cache-Safe prefix-preserving surgery."),
    invariants: Optional[Path] = typer.Option(None, "--invariants", exists=True, readable=True, help="Optional DriftRadar invariants.v1.json for zero-drop constraint protection."),
    ttl_tier: str = typer.Option("auto", "--ttl-tier", help="Prompt cache TTL tier: auto|5m|1h|implicit|explicit."),
    strict_cache_physics: bool = typer.Option(False, "--strict-cache-physics", help="Enforce strict provider KV cache quantization physics."),
    live_model: Optional[str] = typer.Option(None, "--live-model", help="Optional live OpenAI-compatible model for A/B prompt replay."),
    probe: Optional[str] = typer.Option(None, "--probe", help="Optional follow-up probe question for live A/B replay."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Optional output path for A/B replay JSON."),
) -> None:
    """Run Pre- vs Post-Surgery protocol invariant, KV cache ROI, and optional live LLM A/B verification."""
    console = Console()
    parsed_ttl = _parse_ttl_tier(ttl_tier)
    selected = _parse_actions(actions)
    report = analyze_trace(trace_path)
    cmode = "cache_safe" if cache_safe else "standard"
    precomputed = None
    if invariants is not None or parsed_ttl != "auto" or strict_cache_physics:
        precomputed = apply_surgery(
            report,
            selected,
            cache_mode=cmode,  # type: ignore[arg-type]
            ttl_tier=parsed_ttl,  # type: ignore[arg-type]
            enforce_provider_quantization=strict_cache_physics,
            invariants_path=invariants,
        )
    ab = run_ab_replay(
        report,
        actions=selected,
        surgery=precomputed,
        cache_mode=cmode,  # type: ignore[arg-type]
        live_model=live_model,
        probe_question=probe,
    )

    tbl = Table(title=f"ContextMRI v4.0 A/B Replay ({ab.verdict} | {ab.mode} | cache={ab.cache_verdict})", show_header=True)
    tbl.add_column("Metric")
    tbl.add_column("Before Surgery", justify="right")
    tbl.add_column("After Surgery", justify="right")
    tbl.add_row("Prompt Tokens", f"{ab.before.prompt_tokens:,}", f"{ab.after.prompt_tokens:,} (-{ab.token_reduction_pct:.1f}%)")
    tbl.add_row("OpenAI Tool Pairing", str(ab.before.tool_pairing_valid), str(ab.after.tool_pairing_valid))
    tbl.add_row("Anthropic Messages Protocol", str(ab.before.anthropic_protocol_valid), str(ab.after.anthropic_protocol_valid))
    tbl.add_row("Responses API Protocol", str(ab.before.responses_protocol_valid), str(ab.after.responses_protocol_valid))
    tbl.add_row("Preserved Constraints", f"{ab.before.preserved_constraints}/{ab.before.total_constraints}", f"{ab.after.preserved_constraints}/{ab.after.total_constraints}")
    tbl.add_row("Constraint Attention Avg", f"{ab.before.constraint_attention_avg:.2f}", f"{ab.after.constraint_attention_avg:.2f} ({ab.attention_gain:+.2f})")
    tbl.add_row("KV Cache Break-Even", "-", f"{ab.break_even_turns} turns (net ${ab.projected_net_cached_savings_usd:+.4f})")
    tbl.add_row("Health Score", f"{ab.before.health_score}/100", f"{ab.after.health_score}/100 ({ab.health_gain:+d})")
    console.print(tbl)

    if json_out is not None:
        atomic_write_text(json_out, json.dumps(ab.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n")
        console.print(f"[cyan]A/B replay JSON written:[/] {json_out}")


@app.command("discover")
def cmd_discover(
    extra_dir: Optional[list[Path]] = typer.Option(None, "--dir", help="Additional directory to search for JSON/JSONL traces."),
    sort_by: str = typer.Option("size", "--sort", help="Rank sessions by: size | recent."),
    limit: int = typer.Option(15, "--limit", "-n", help="Max sessions to display."),
    deep: int = typer.Option(0, "--deep", help="Run full MRI scan on top N discovered sessions to show exact health & waste."),
    min_kb: float = typer.Option(20.0, "--min-kb", help="Skip tiny trace files smaller than this KB threshold."),
    redact: bool = typer.Option(False, "--redact", help="Mask local user paths in terminal output."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Export discovered sessions as JSON."),
) -> None:
    """Auto-discover local Codex CLI & Claude Code sessions ranked by size or recency."""
    console = Console()
    mode = "recent" if sort_by.strip().lower() == "recent" else "size"
    sessions = discover_local_sessions(
        extra_dirs=extra_dir,
        min_size_kb=min_kb,
        limit=limit,
        sort_by=mode,  # type: ignore[arg-type]
        deep_scan_top=deep,
    )
    if not sessions:
        console.print("[yellow]No local Codex / Claude Code sessions found matching filter.[/yellow]")
        return

    tbl = Table(title=f"Discovered Local Agent Sessions ({len(sessions)}, sorted by {mode})", show_header=True)
    tbl.add_column("Source", style="cyan")
    tbl.add_column("Size", justify="right")
    tbl.add_column("Modified")
    tbl.add_column("Tokens / Est", justify="right")
    tbl.add_column("Health", justify="right")
    tbl.add_column("File")
    for s in sessions:
        disp_path = redact_text(s.path)[0] if redact else s.filename
        tok_col = f"{s.total_tokens:,}" if s.total_tokens is not None else f"~{s.estimated_rough_tokens:,}"
        h_col = f"{s.health_score}/100" if s.health_score is not None else "-"
        tbl.add_row(s.source, f"{s.size_kb:,.1f} KB", s.modified_iso, tok_col, h_col, disp_path)
    console.print(tbl)

    if json_out is not None:
        rows = [s.model_dump(mode="json") for s in sessions]
        if redact:
            for r in rows:
                r["path"] = redact_text(r["path"])[0]
        atomic_write_text(json_out, json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        console.print(f"[cyan]Discovery JSON written:[/] {json_out}")


@app.command("audit-mcp")
def cmd_audit_mcp(
    discover: bool = typer.Option(False, "--discover", help="Auto-discover & audit all local cached MCP schemas + inventory local configs."),
    tools_json: Optional[Path] = typer.Option(None, "--tools-json", exists=True, help="Audit a static tools/list JSON file."),
    schema_dir: Optional[Path] = typer.Option(None, "--schema-dir", exists=True, help="Audit a directory of per-tool JSON schema files."),
    http_url: Optional[str] = typer.Option(None, "--http-url", help="Audit a live Streamable HTTP / JSON-RPC HTTP MCP server URL."),
    cwd: Optional[Path] = typer.Option(None, "--cwd", help="Working directory when spawning a live stdio MCP command."),
    model: str = typer.Option("claude-sonnet-4-5", "--model", "-m", help="Pricing model for 20-turn schema tax projection."),
    html_out: Optional[Path] = typer.Option(None, "--html", help="Write dedicated interactive single-file MCP HTML audit report."),
    manifest_out: Optional[Path] = typer.Option(None, "--export-manifest", help="Write ready-to-use deferred_manifest.json."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Optional output path for MCP audit JSON."),
    sarif_out: Optional[Path] = typer.Option(None, "--sarif", help="Write SARIF 2.1.0 JSON for GitHub Code Scanning."),
    max_schema_tokens: Optional[int] = typer.Option(None, "--max-schema-tokens", help="CI gate: fail (exit 2) if total schema tokens exceed limit."),
    max_collisions: Optional[int] = typer.Option(None, "--max-collisions", help="CI gate: fail (exit 2) if semantic collisions exceed limit."),
    min_health: Optional[int] = typer.Option(None, "--min-health", help="CI gate: fail (exit 2) if health score is below limit."),
    max_unbounded: Optional[int] = typer.Option(None, "--max-unbounded", help="CI gate: fail (exit 2) if unbounded list tools exceed limit."),
    command: Optional[list[str]] = typer.Argument(None, help="Live stdio MCP server command (placed after --)."),
) -> None:
    """Audit live stdio/HTTP MCP servers, static schemas, or your entire local MCP fleet with CI gates."""
    console = Console()
    result: MCPAuditReport | MCPFleetAuditReport

    if discover:
        result = discover_local_mcp_fleet(project_dir=Path.cwd(), model_name=model)
    elif http_url:
        result = audit_live_http_mcp_server(http_url, model_name=model)
    elif schema_dir is not None:
        rep = audit_cached_schema_dir(schema_dir, model_name=model)
        if rep is None:
            raise typer.BadParameter(f"No valid tool schema JSON files found in: {schema_dir}")
        result = rep
    elif tools_json is not None:
        raw = json.loads(tools_json.read_text(encoding="utf-8-sig"))
        tools_list = raw if isinstance(raw, list) else (raw.get("tools") or [])
        result = audit_mcp_tool_definitions(tools_list, server_name=tools_json.stem, model_name=model)
    elif command:
        result = audit_live_stdio_mcp_server(command, cwd=cwd, model_name=model)
    else:
        raise typer.BadParameter("Provide --discover, --http-url, --schema-dir, --tools-json, or a live stdio command after --.")

    if isinstance(result, MCPFleetAuditReport):
        plan = result.fleet_deferred_plan
        def_line = (
            f"  |  Deferred Tax: [bold green]{plan.post_deferral_tokens_per_turn:,} tok/turn (-{plan.savings_pct:.1f}%)[/bold green]"
            if plan
            else ""
        )
        console.print(
            Panel(
                f"Local MCP Fleet: [bold]{result.server_count} servers[/bold] / [bold]{result.total_tool_count} tools[/bold]  |  "
                f"Eager Tax: [bold red]{result.total_schema_tokens:,} tok/turn[/bold red] ({result.window_share_pct:.1f}% window)  |  "
                f"20-Turn: {result.compounded_20turn_tokens:,} tok (cached ${result.compounded_20turn_cached_cost_usd:.3f} / uncached ${result.compounded_20turn_cost_usd:.3f})"
                f"{def_line}  |  Health: [bold]{result.overall_health_score}/100[/bold]",
                title="ContextMRI v4.0 MCP Fleet Audit",
                border_style="cyan",
            )
        )
        tbl = Table(show_header=True)
        tbl.add_column("Server", style="cyan")
        tbl.add_column("Tools", justify="right")
        tbl.add_column("Tokens/Turn", justify="right")
        tbl.add_column("Window %", justify="right")
        tbl.add_column("Collisions", justify="right")
        tbl.add_column("Health", justify="right")
        for s in result.servers:
            tbl.add_row(
                s.server_name,
                str(s.tool_count),
                f"{s.total_schema_tokens:,}",
                f"{s.window_share_pct:.1f}%",
                str(len(s.collisions)),
                f"{s.health_score}/100",
            )
        console.print(tbl)
        if result.cross_server_collisions:
            console.print(f"[yellow]Cross-server semantic collisions detected: {len(result.cross_server_collisions)}[/yellow]")
    else:
        console.print(
            Panel(
                f"Server: [bold]{result.server_name}[/bold] (v{result.server_version})  |  "
                f"Tools: [bold]{result.tool_count}[/bold]  |  "
                f"Schema Tax: [bold cyan]{result.total_schema_tokens:,} tokens/turn[/bold cyan] ({result.window_share_pct:.1f}% window)  |  "
                f"20-Turn: {result.compounded_20turn_tokens:,} tok (cached ${result.compounded_20turn_cached_cost_usd:.4f})  |  "
                f"Health: [bold green]{result.health_score}/100[/bold green]",
                title="ContextMRI v4.0 MCP Schema Audit",
                border_style="cyan",
            )
        )
        tbl = Table(show_header=True)
        tbl.add_column("Tool Name", style="cyan")
        tbl.add_column("Tokens", justify="right")
        tbl.add_column("Params", justify="right")
        tbl.add_column("Bounded Cap")
        tbl.add_column("Tier")
        tbl.add_column("Notes")
        for t in result.tools:
            tbl.add_row(
                t.name,
                str(t.tokens),
                str(t.param_count),
                "Yes" if t.has_pagination_cap else "-",
                t.tier_recommendation,
                "; ".join(t.warnings) or "OK",
            )
        console.print(tbl)

    if html_out is not None:
        written_html = write_mcp_html_report(result, html_out)
        console.print(f"[cyan]Interactive MCP HTML report written:[/] {written_html}")
    if manifest_out is not None:
        written_m = export_deferred_manifest(result, manifest_out)
        console.print(f"[green]Deferred loading manifest written:[/] {written_m}")
    if json_out is not None:
        atomic_write_text(json_out, json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n")
        console.print(f"[cyan]MCP audit JSON written:[/] {json_out}")
    if sarif_out is not None:
        written_sarif = write_sarif(mcp_audit_to_sarif(result), sarif_out)
        console.print(f"[cyan]MCP SARIF 2.1.0 report written:[/] {written_sarif}")

    if any(x is not None for x in (max_schema_tokens, max_collisions, min_health, max_unbounded)):
        gate = evaluate_mcp_ci_gate(
            result,
            max_schema_tokens=max_schema_tokens,
            max_collisions=max_collisions,
            min_health=min_health,
            max_unbounded_list_tools=max_unbounded,
        )
        if not gate.passed:
            console.print(f"[bold red]{gate.summary}[/bold red]")
            raise typer.Exit(code=gate.exit_code)
        console.print(f"[bold green]{gate.summary}[/bold green]")


@app.command("demo")
def cmd_demo(
    out_dir: Path = typer.Option(
        Path(".runtime/demo"),
        "--out-dir",
        help="Output directory for generated HTML simulator, JSON report, A/B replay, and cleaned messages.",
    ),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override demo pricing model name."),
) -> None:
    """Run end-to-end MRI scan, KV cache surgery, and A/B verification on the built-in 20-turn trace."""
    console = Console()
    demo_trace = _default_demo_trace()
    if not demo_trace.is_file():
        raise typer.BadParameter(f"Built-in demo trace missing: {demo_trace}")

    report = analyze_trace(demo_trace, format_hint="auto", model_override=model)
    result = apply_surgery(report, list(ALL_SURGERY_ACTIONS))
    ab = run_ab_replay(report, surgery=result)
    render_terminal_report(report, surgery=result, console=console)

    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = write_html_report(report, out_dir / "context_mri_report.html", default_actions=list(ALL_SURGERY_ACTIONS))
    json_path = export_report_json(report, out_dir / "context_mri_report.json", surgery=result)
    msg_path = export_messages_json(result, out_dir / "cleaned_messages.json", export_format="openai")
    anth_path = export_messages_json(result, out_dir / "cleaned_anthropic.json", export_format="anthropic")
    ab_path = out_dir / "ab_replay_report.json"
    atomic_write_text(ab_path, json.dumps(ab.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n")

    console.print("")
    console.print(f"[bold green]ContextMRI v4.0 demo artifacts generated in:[/] {out_dir.resolve()}")
    console.print(f"  HTML MRI Simulator  : {html_path}")
    console.print(f"  JSON Scan Report    : {json_path}")
    console.print(f"  OpenAI Messages     : {msg_path}")
    console.print(f"  Anthropic Payload   : {anth_path}")
    console.print(f"  A/B Replay Proof    : {ab_path} ({ab.verdict} | cache={ab.cache_verdict})")


@app.command("watch")
def cmd_watch(
    trace_path: Optional[Path] = typer.Argument(None, help="Active trace JSON/JSONL file to watch (or pass --latest)."),
    latest: bool = typer.Option(False, "--latest", help="Auto-attach to the newest local Codex CLI / Claude Code session."),
    interval: float = typer.Option(2.0, "--interval", "-i", help="Polling interval in seconds."),
    once: bool = typer.Option(False, "--once", help="Print a single live diagnostic snapshot and exit."),
    json_stream: bool = typer.Option(False, "--json", help="Emit newline-delimited JSON snapshots instead of Rich TUI."),
    redact: bool = typer.Option(False, "--redact", help="Scrub secrets, PII, and local host paths from watch snapshots."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override pricing model name."),
) -> None:
    """Zero-proxy live watcher for active Codex CLI / Claude Code / OpenAI sessions."""
    if trace_path is None and not latest:
        raise typer.BadParameter("Provide TRACE_PATH or pass --latest to auto-attach to your newest local session.")
    try:
        run_watch_loop(
            trace_path=trace_path,
            latest=latest,
            interval=interval,
            once=once,
            json_stream=json_stream,
            model_override=model,
            redact=redact,
        )
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("mcp-proxy")
def cmd_mcp_proxy(
    config: Optional[Path] = typer.Option(None, "--config", exists=True, help="JSON config (`mcpServers`) to multiplex multiple downstream stdio MCP servers."),
    cwd: Optional[Path] = typer.Option(None, "--cwd", help="Working directory for the wrapped downstream MCP command."),
    eager_tools: Optional[str] = typer.Option(None, "--eager-tools", help="Comma-separated downstream tool names to keep directly exposed alongside the 2 meta-tools."),
    max_output_tokens: int = typer.Option(2500, "--max-output-tokens", help="Head+salient+tail token cap on oversized downstream tool outputs."),
    model: str = typer.Option("claude-sonnet-4-5", "--model", "-m", help="Tokenizer/pricing model hint."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Disable default secret/PII redaction on downstream tool outputs."),
    no_pin_schemas: bool = typer.Option(False, "--no-pin-schemas", help="Disable default tool schema rug-pull SHA-256 pinning."),
    command: Optional[list[str]] = typer.Argument(None, help="Downstream stdio MCP server command (placed after --)."),
) -> None:
    """Wrap 1..N bloated stdio MCP servers behind 2 compact deferred-loading meta-tools (~280 tok/turn) + output capping + rug-pull pinning."""
    specs: list[DownstreamServerSpec] = []
    if config is not None:
        specs.extend(load_proxy_specs_from_config(config))
    elif command:
        specs.append(DownstreamServerSpec(name="wrapped", command=list(command), cwd=str(cwd) if cwd else None))
    else:
        raise typer.BadParameter("Provide either --config PATH or a downstream stdio MCP command after --.")
    if not specs:
        raise typer.BadParameter("No valid downstream stdio MCP servers found in config.")
    eager_list = [x.strip() for x in eager_tools.split(",") if x.strip()] if eager_tools else None
    serve_proxy_stdio(
        specs,
        eager_tools=eager_list,
        max_output_tokens=max_output_tokens,
        model_name=model,
        redact=not no_redact,
        pin_schemas=not no_pin_schemas,
    )


@app.command("diff")
def cmd_diff(
    baseline: Path = typer.Argument(..., exists=True, readable=True, help="Baseline trace file or MCP tools JSON."),
    candidate: Path = typer.Argument(..., exists=True, readable=True, help="Candidate trace file or MCP tools JSON."),
    mcp: bool = typer.Option(False, "--mcp", help="Diff two MCP tools/list JSON snapshots instead of agent traces."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override pricing model name."),
    redact: bool = typer.Option(False, "--redact", help="Scrub secrets, PII, and local host paths from diff outputs."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="CI gate: exit with code 2 on detected regression."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write structured diff JSON."),
    markdown_out: Optional[Path] = typer.Option(None, "--markdown", help="Write safe Markdown PR comment summary."),
    html_out: Optional[Path] = typer.Option(None, "--html", help="Write offline single-file Visual Diff HTML report."),
) -> None:
    """Compare two agent traces or two MCP tool catalogs to catch context/schema regressions in CI."""
    console = Console()
    if mcp:
        m_name = model or "claude-sonnet-4-5"
        raw_b = json.loads(baseline.read_text(encoding="utf-8-sig"))
        raw_c = json.loads(candidate.read_text(encoding="utf-8-sig"))
        tools_b = raw_b if isinstance(raw_b, list) else (raw_b.get("tools") or [])
        tools_c = raw_c if isinstance(raw_c, list) else (raw_c.get("tools") or [])
        rep_b = audit_mcp_tool_definitions(tools_b, server_name=baseline.stem, model_name=m_name)
        rep_c = audit_mcp_tool_definitions(tools_c, server_name=candidate.stem, model_name=m_name)
        result = diff_mcp_audits(rep_b, rep_c, redact=redact)
    else:
        rep_b = analyze_trace(baseline, model_override=model)
        rep_c = analyze_trace(candidate, model_override=model)
        result = diff_traces(rep_b, rep_c, redact=redact)

    style = "bold red" if result.verdict == "REGRESSION" else ("bold green" if result.verdict == "IMPROVED" else "cyan")
    console.print(Panel(f"[{style}]{result.summary}[/{style}]", title="ContextMRI v4.0 Regression Diff", border_style="cyan"))
    if result.regression_reasons:
        for reason in result.regression_reasons:
            console.print(f"  [red]- {reason}[/red]")

    if json_out is not None:
        atomic_write_text(json_out, json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n")
        console.print(f"[cyan]Diff JSON written:[/] {json_out}")
    if markdown_out is not None:
        atomic_write_text(markdown_out, format_diff_markdown(result, redact=redact))
        console.print(f"[cyan]Diff Markdown written:[/] {markdown_out}")
    if html_out is not None:
        written_html = write_diff_html_report(result, html_out, redact=True)
        console.print(f"[cyan]Visual Diff HTML written:[/] {written_html}")

    if fail_on_regression and result.verdict == "REGRESSION":
        raise typer.Exit(code=result.exit_code)


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address (strictly loopback 127.0.0.1 by default)."),
    port: int = typer.Option(8787, "--port", "-p", help="Local HTTP port."),
    extra_dir: Optional[list[Path]] = typer.Option(None, "--dir", help="Additional trace directory to browse."),
    model: str = typer.Option("claude-sonnet-4-5", "--model", "-m", help="Default pricing model."),
    redact: bool = typer.Option(False, "--redact", help="Automatically redact secrets/PII in rendered cockpit views."),
    control_token: Optional[str] = typer.Option(
        None,
        "--control-token",
        envvar="CONTEXT_MRI_CONTROL_TOKEN",
        help="Control token required when binding non-loopback hosts (env: CONTEXT_MRI_CONTROL_TOKEN).",
    ),
    allow_insecure_remote: bool = typer.Option(
        False,
        "--allow-insecure-remote",
        help="Explicitly allow unauthenticated non-loopback binding (unsafe on untrusted networks).",
    ),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open the system web browser."),
) -> None:
    """Launch the zero-dependency local ContextMRI v4.0 Web Cockpit (Sessions, MCP Fleet, Diff, Upload Inspector)."""
    effective_token = (control_token or "").strip() or None
    norm_host = (host or "").strip().lower()
    if norm_host not in _LOOPBACK_HOSTS and not effective_token and not allow_insecure_remote:
        err_console = Console(stderr=True)
        err_console.print(
            "[bold red]Security Error:[/] Refusing to bind non-loopback host "
            f"'{host}' without authentication. Pass a non-empty --control-token "
            "(or set CONTEXT_MRI_CONTROL_TOKEN), or explicitly opt in with --allow-insecure-remote."
        )
        raise typer.Exit(code=2)

    _call_with_supported_kwargs(
        run_cockpit_server,
        host=host,
        port=port,
        extra_dirs=extra_dir,
        model_name=model,
        redact=redact,
        control_token=effective_token,
        allow_insecure_remote=allow_insecure_remote,
        open_browser=not no_browser,
    )


@app.command("mcp")
def cmd_mcp() -> None:
    """Run zero-dependency read-only JSON-RPC 2.0 stdio MCP Server."""
    serve_stdio()
