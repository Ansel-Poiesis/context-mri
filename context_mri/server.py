"""Zero-dependency Local Live Web Cockpit (`context-mri serve`) built on stdlib ThreadingHTTPServer.

Security, Performance & FE-4.0 Craft:
- Binds strictly to `127.0.0.1` by default with `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: SAMEORIGIN`.
- Strict opaque-ID session allowlist: `/api/session/<id>/*` and `/api/diff` never accept raw filesystem paths (zero path traversal).
- LRU render cache keyed by `(session_id, mtime_ns, size, redact, embed)` + per-key singleflight deduplication lock (<5ms repeat opens).
- Built-in Session Diff workbench (`POST /api/diff`), one-click SARIF 2.1.0 download (`/api/session/<id>/sarif`), light/dark oklch themes,
  narrow responsive layout, `aria-busy` loading guard, race cancellation, and keyboard shortcuts (`/` search, `j`/`k` step sessions).
"""

from __future__ import annotations

import hashlib
import html
import json
import threading
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, urlparse

from .adapters import load_trace
from .analyzer import analyze_blocks, analyze_trace
from .diff import diff_traces, format_diff_markdown
from .discover import DiscoveredSession, discover_local_sessions
from .mcp_auditor import (
    MCPAuditReport,
    MCPFleetAuditReport,
    audit_mcp_tool_definitions,
    build_fleet_report,
    discover_local_mcp_fleet,
)
from .mcp_reporter import render_mcp_html_report
from .models import MRIScanReport
from .redactor import redact_report
from .reporter import render_html_report
from .sarif import report_to_sarif

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
COCKPIT_VERSION = "3.1.0"
CACHE_MAX_ENTRIES = 12


def _bundled_demo_trace() -> Path:
    packaged = Path(__file__).resolve().parent / "data" / "bloated_agent_session.jsonl"
    if packaged.is_file():
        return packaged
    return Path(__file__).resolve().parent.parent / "examples" / "bloated_agent_session.jsonl"


def _sample_showcase_fleet(model_name: str = "claude-sonnet-4-5") -> MCPFleetAuditReport:
    """Clean, privacy-free synthetic 4-server MCP fleet used when local MCP cache is disabled or empty."""
    github_tools = [
        {
            "name": "search_issues",
            "description": "Search GitHub issues across organization repositories with optional state and label filters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."},
                    "repo": {"type": "string", "description": "owner/name repository slug."},
                    "limit": {"type": "integer", "default": 20},
                },
                "required": ["query"],
            },
        },
        {
            "name": "list_pull_requests",
            "description": "List all open and historical pull requests with complete diffs, comments, and review threads.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/name repository slug."},
                    "state": {"type": "string", "enum": ["open", "closed", "all"]},
                },
                "required": ["repo"],
            },
        },
        {
            "name": "get_file_contents",
            "description": "Read a single source file from a repository branch.",
            "inputSchema": {
                "type": "object",
                "properties": {"repo": {"type": "string"}, "path": {"type": "string"}, "ref": {"type": "string"}},
                "required": ["repo", "path"],
            },
        },
        {
            "name": "list_issues",
            "description": "List GitHub issues across organization repositories with optional state and label filters.",
            "inputSchema": {
                "type": "object",
                "properties": {"repo": {"type": "string"}, "state": {"type": "string"}},
                "required": ["repo"],
            },
        },
        {
            "name": "create_pull_request",
            "description": "Open a pull request comparing head branch against base branch with title and body.",
            "inputSchema": {
                "type": "object",
                "properties": {"repo": {"type": "string"}, "title": {"type": "string"}, "head": {"type": "string"}, "base": {"type": "string"}},
                "required": ["repo", "title", "head", "base"],
            },
        },
    ]
    jira_tools = [
        {
            "name": "search_issues",
            "description": "Search Jira project issues and tickets matching JQL keywords or assignee filters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "JQL or keyword search string."},
                    "project": {"type": "string", "description": "Jira project key."},
                    "limit": {"type": "integer", "default": 25},
                },
                "required": ["query"],
            },
        },
        {
            "name": "list_sprint_tickets",
            "description": "List every ticket in the active and archived sprints without pagination limits.",
            "inputSchema": {
                "type": "object",
                "properties": {"board_id": {"type": "string"}},
                "required": ["board_id"],
            },
        },
        {
            "name": "update_issue_fields",
            "description": "Update priority, assignee, sprint, or custom metadata fields on a Jira issue.",
            "inputSchema": {
                "type": "object",
                "properties": {"issue_key": {"type": "string"}, "fields": {"type": "object"}},
                "required": ["issue_key", "fields"],
            },
        },
    ]
    postgres_tools = [
        {
            "name": "run_readonly_sql",
            "description": "Execute a read-only PostgreSQL SELECT query against analytics tables.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Read-only SQL statement."},
                    "max_rows": {"type": "integer", "default": 100},
                },
                "required": ["sql"],
            },
        },
        {
            "name": "describe_table_schema",
            "description": "Inspect columns, indexes, and foreign keys for one PostgreSQL table.",
            "inputSchema": {
                "type": "object",
                "properties": {"table": {"type": "string"}},
                "required": ["table"],
            },
        },
        {
            "name": "explain_query_plan",
            "description": "Run EXPLAIN ANALYZE on a read-only SQL statement to diagnose sequential scans.",
            "inputSchema": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    ]
    obs_tools = [
        {
            "name": "query_logs",
            "description": "Query production service logs by service name, trace ID, and severity window.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 50},
                },
                "required": ["service"],
            },
        },
        {
            "name": "list_alerts",
            "description": "List all firing and historical incident alerts across clusters.",
            "inputSchema": {
                "type": "object",
                "properties": {"cluster": {"type": "string"}},
            },
        },
        {
            "name": "measure_p99_latency",
            "description": "Compute HTTP endpoint p99 tail latency histogram over a time slice.",
            "inputSchema": {
                "type": "object",
                "properties": {"route": {"type": "string"}, "window": {"type": "string"}},
                "required": ["route"],
            },
        },
        {
            "name": "inspect_cpu_throttling",
            "description": "Read Kubernetes container CFS CPU throttling ratios for a service pod.",
            "inputSchema": {
                "type": "object",
                "properties": {"pod_name": {"type": "string"}, "namespace": {"type": "string"}},
                "required": ["pod_name"],
            },
        },
    ]
    servers = [
        audit_mcp_tool_definitions(github_tools, server_name="github-mcp", model_name=model_name),
        audit_mcp_tool_definitions(jira_tools, server_name="jira-mcp", model_name=model_name),
        audit_mcp_tool_definitions(postgres_tools, server_name="postgres-mcp", model_name=model_name),
        audit_mcp_tool_definitions(obs_tools, server_name="observability-mcp", model_name=model_name),
    ]
    return build_fleet_report(servers, model_name=model_name)


class CockpitState:
    """Thread-safe server state with opaque session allowlist, LRU render cache, and singleflight locks."""

    def __init__(
        self,
        *,
        extra_dirs: Optional[Sequence[Path]] = None,
        include_defaults: bool = True,
        model_name: str = "claude-sonnet-4-5",
        redact: bool = False,
        mcp_fleet_override: Optional[MCPAuditReport | MCPFleetAuditReport] = None,
    ) -> None:
        self.extra_dirs = [Path(d) for d in (extra_dirs or [])]
        self.include_defaults = include_defaults
        self.model_name = model_name
        self.redact = redact
        self.mcp_fleet_override = mcp_fleet_override
        self._lock = threading.Lock()
        self._registry: dict[str, dict[str, Any]] = {}
        self._report_cache: OrderedDict[tuple[Any, ...], MRIScanReport] = OrderedDict()
        self._html_cache: OrderedDict[tuple[Any, ...], str] = OrderedDict()
        self._inflight_locks: dict[tuple[Any, ...], threading.Lock] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.refresh_sessions()

    def _get_key_lock(self, key: tuple[Any, ...]) -> threading.Lock:
        with self._lock:
            lk = self._inflight_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._inflight_locks[key] = lk
            return lk

    def _lru_get(self, cache: OrderedDict[tuple[Any, ...], Any], key: tuple[Any, ...]) -> Any:
        with self._lock:
            val = cache.get(key)
            if val is not None:
                cache.move_to_end(key)
            return val

    def _lru_put(self, cache: OrderedDict[tuple[Any, ...], Any], key: tuple[Any, ...], val: Any) -> None:
        with self._lock:
            cache[key] = val
            cache.move_to_end(key)
            while len(cache) > CACHE_MAX_ENTRIES:
                cache.popitem(last=False)

    def refresh_sessions(self) -> list[dict[str, Any]]:
        """Rebuild the opaque session allowlist from bundled demo + discovered local/custom traces."""
        items: list[dict[str, Any]] = []
        reg: dict[str, dict[str, Any]] = {}

        demo_path = _bundled_demo_trace()
        demo_sig: Optional[tuple[str, int]] = None
        if demo_path.is_file():
            st = demo_path.stat()
            demo_sig = ("bloated_agent_session.jsonl", st.st_size)
            entry = {
                "id": "demo",
                "source": "demo",
                "filename": "bloated_agent_session.jsonl",
                "size_kb": round(st.st_size / 1024.0, 1),
                "modified_iso": "Built-in Sample",
                "estimated_rough_tokens": max(1, int(st.st_size / 22)),
                "path": str(demo_path.resolve()),
            }
            reg["demo"] = entry
            items.append({k: v for k, v in entry.items() if k != "path"})

        discovered: list[DiscoveredSession] = discover_local_sessions(
            extra_dirs=self.extra_dirs,
            include_defaults=self.include_defaults,
            min_size_kb=0.2 if not self.include_defaults else 20.0,
            limit=40,
            sort_by="recent",
        )
        for sess in discovered:
            if demo_path.is_file() and Path(sess.path).resolve() == demo_path.resolve():
                continue
            if demo_sig is not None and (sess.filename, sess.size_bytes) == demo_sig:
                continue
            digest = hashlib.sha1(sess.path.encode("utf-8", errors="ignore")).hexdigest()[:10]
            sid = f"s_{digest}"
            entry = {
                "id": sid,
                "source": sess.source,
                "filename": sess.filename,
                "size_kb": sess.size_kb,
                "modified_iso": sess.modified_iso,
                "estimated_rough_tokens": sess.estimated_rough_tokens,
                "path": sess.path,
            }
            reg[sid] = entry
            items.append({k: v for k, v in entry.items() if k != "path"})

        with self._lock:
            self._registry = reg
        return items

    def get_session_path(self, session_id: str) -> Optional[Path]:
        with self._lock:
            entry = self._registry.get(session_id)
        if not entry:
            return None
        p = Path(entry["path"])
        return p if p.is_file() else None

    def get_session_report(self, session_id: str) -> Optional[MRIScanReport]:
        """Load and analyze one allowlisted session with mtime+size LRU cache & singleflight dedup."""
        p = self.get_session_path(session_id)
        if p is None:
            return None
        st = p.stat()
        key = ("rep", session_id, st.st_mtime_ns, st.st_size, self.redact)
        cached = self._lru_get(self._report_cache, key)
        if cached is not None:
            return cached

        with self._get_key_lock(key):
            cached = self._lru_get(self._report_cache, key)
            if cached is not None:
                return cached
            report = analyze_trace(p, format_hint="auto")
            if self.redact:
                report, _ = redact_report(report)
            self._lru_put(self._report_cache, key, report)
            return report

    def render_session_html(self, session_id: str, *, embed: bool = False) -> tuple[Optional[str], bool]:
        """Return `(html, cache_hit)` for one allowlisted session with singleflight LRU caching."""
        p = self.get_session_path(session_id)
        if p is None:
            return None, False
        st = p.stat()
        key = ("html", session_id, st.st_mtime_ns, st.st_size, self.redact, embed)
        cached = self._lru_get(self._html_cache, key)
        if cached is not None:
            with self._lock:
                self.cache_hits += 1
            return cached, True

        with self._get_key_lock(key):
            cached = self._lru_get(self._html_cache, key)
            if cached is not None:
                with self._lock:
                    self.cache_hits += 1
                return cached, True
            report = self.get_session_report(session_id)
            if report is None:
                return None, False
            doc = render_html_report(report, embed=embed)
            self._lru_put(self._html_cache, key, doc)
            with self._lock:
                self.cache_misses += 1
            return doc, False

    def render_session_json(self, session_id: str) -> Optional[dict[str, Any]]:
        rep = self.get_session_report(session_id)
        return rep.model_dump(mode="json") if rep is not None else None

    def render_session_sarif(self, session_id: str) -> Optional[dict[str, Any]]:
        rep = self.get_session_report(session_id)
        return report_to_sarif(rep) if rep is not None else None

    def diff_sessions(self, baseline_id: str, candidate_id: str) -> Optional[dict[str, Any]]:
        base_rep = self.get_session_report(baseline_id)
        cand_rep = self.get_session_report(candidate_id)
        if base_rep is None or cand_rep is None:
            return None
        diff = diff_traces(base_rep, cand_rep)
        return {"diff": diff.model_dump(mode="json"), "markdown": format_diff_markdown(diff)}

    def render_uploaded_html(self, raw_text: str, *, model_override: Optional[str] = None, embed: bool = True) -> str:
        parsed = load_trace(raw_text, format_hint="auto", model_override=model_override, is_raw_text=True)
        report = analyze_blocks(
            parsed.blocks,
            session_id=parsed.session_id,
            source_path="uploaded_trace.jsonl",
            source_format=parsed.source_format,
            model_name=parsed.model_name or model_override or self.model_name,
            raw_telemetry=parsed.telemetry,
        )
        if self.redact:
            report, _ = redact_report(report)
        return render_html_report(report, embed=embed)

    def render_mcp_html(self, *, embed: bool = False) -> str:
        if self.mcp_fleet_override is not None:
            return render_mcp_html_report(self.mcp_fleet_override, embed=embed)
        if self.include_defaults:
            fleet = discover_local_mcp_fleet(project_dir=Path.cwd(), model_name=self.model_name)
            if fleet.server_count > 0:
                return render_mcp_html_report(fleet, embed=embed)
        return render_mcp_html_report(_sample_showcase_fleet(model_name=self.model_name), embed=embed)


def render_cockpit_shell_html() -> str:
    """Render the zero-CDN, FE-4.0 ContextMRI Local Live Cockpit shell (light/dark, Diff, SARIF, a11y)."""
    safe_ver = html.escape(COCKPIT_VERSION)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%232563eb'/%3E%3Cpath d='M9 16h14M16 9v14' stroke='%23fff' stroke-width='3' stroke-linecap='round'/%3E%3C/svg%3E" />
<title>ContextMRI {safe_ver} Local Cockpit</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: oklch(0.985 0.004 240);
    --surface: oklch(1 0 0);
    --surface-muted: oklch(0.962 0.006 240);
    --border: oklch(0.89 0.01 240);
    --ink: oklch(0.20 0.016 240);
    --ink-muted: oklch(0.46 0.015 240);
    --accent: oklch(0.50 0.16 250);
    --accent-soft: oklch(0.94 0.03 250);
    --ok: oklch(0.50 0.14 155);
    --ok-soft: oklch(0.94 0.035 155);
    --danger: oklch(0.54 0.19 25);
    --danger-soft: oklch(0.95 0.035 25);
    --radius: 10px;
    --mono: ui-monospace, "Cascadia Code", "SFMono-Regular", Menlo, Consolas, monospace;
    --sans: "Inter", "PingFang SC", "Microsoft YaHei UI", system-ui, -apple-system, sans-serif;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: oklch(0.16 0.014 245);
      --surface: oklch(0.205 0.015 245);
      --surface-muted: oklch(0.24 0.015 245);
      --border: oklch(0.32 0.014 245);
      --ink: oklch(0.93 0.008 240);
      --ink-muted: oklch(0.70 0.012 240);
      --accent: oklch(0.72 0.15 250);
      --accent-soft: oklch(0.27 0.06 250);
      --ok: oklch(0.72 0.14 155);
      --ok-soft: oklch(0.27 0.05 155);
      --danger: oklch(0.72 0.18 25);
      --danger-soft: oklch(0.28 0.06 25);
    }}
  }}
  * {{ box-sizing: border-box; }}
  ::selection {{ background: var(--accent-soft); color: var(--ink); }}
  :focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
  html, body {{
    margin: 0;
    padding: 0;
    height: 100%;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .num {{ font-variant-numeric: tabular-nums; }}
  .app {{
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px 16px;
    padding: 12px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }}
  .brand {{
    display: flex;
    align-items: baseline;
    gap: 10px;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
  }}
  .ver-pill {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    background: var(--accent-soft);
    color: var(--accent);
  }}
  .nav-group {{
    display: flex;
    align-items: center;
    gap: 4px;
    background: var(--surface-muted);
    padding: 4px;
    border-radius: 9px;
    border: 1px solid var(--border);
  }}
  .nav-btn {{
    appearance: none;
    border: 1px solid transparent;
    background: transparent;
    color: var(--ink-muted);
    font: inherit;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 7px;
    cursor: pointer;
    white-space: nowrap;
  }}
  .nav-btn.active {{
    background: var(--surface);
    color: var(--ink);
    border-color: var(--border);
    box-shadow: 0 1px 2px oklch(0.2 0.01 240 / 0.06);
  }}
  .actions {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    font: inherit;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 8px;
    cursor: pointer;
    white-space: nowrap;
  }}
  .btn:disabled {{
    opacity: 0.5;
    cursor: not-allowed;
  }}
  .btn:active:not(:disabled) {{
    transform: scale(0.97);
  }}
  .btn-primary {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}
  @media (hover: hover) {{
    .nav-btn:hover {{ color: var(--ink); }}
    .btn:hover:not(:disabled) {{ background: var(--surface-muted); }}
    .btn-primary:hover:not(:disabled) {{ filter: brightness(0.94); background: var(--accent); }}
    .session-item:hover {{ background: var(--surface-muted); }}
  }}
  main {{
    flex: 1;
    min-height: 0;
    display: flex;
    position: relative;
  }}
  .panel {{
    display: none;
    width: 100%;
    height: 100%;
    min-height: 0;
  }}
  .panel.active {{
    display: flex;
  }}
  .sidebar {{
    width: 316px;
    flex-shrink: 0;
    background: var(--surface);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}
  .sidebar-top {{
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .search-input {{
    width: 100%;
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    font: inherit;
  }}
  .session-count {{
    display: flex;
    justify-content: space-between;
    color: var(--ink-muted);
    font-size: 13px;
  }}
  .session-list {{
    flex: 1;
    overflow-y: auto;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    scrollbar-width: none;
  }}
  .session-list::-webkit-scrollbar {{ display: none; }}
  .session-item {{
    width: 100%;
    text-align: left;
    appearance: none;
    border: 1px solid transparent;
    background: transparent;
    border-radius: 8px;
    padding: 10px 12px;
    cursor: pointer;
    color: var(--ink);
    font: inherit;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .session-item.active {{
    background: var(--accent-soft);
    border-color: var(--accent);
  }}
  .sess-title {{
    font-weight: 600;
    font-family: var(--mono);
    font-size: 13px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .sess-meta {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    color: var(--ink-muted);
    font-size: 12px;
  }}
  .src-tag {{
    padding: 1px 7px;
    border-radius: 5px;
    background: var(--surface-muted);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink);
  }}
  .viewport {{
    flex: 1;
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
    background: var(--bg);
    position: relative;
  }}
  .busy-banner {{
    display: none;
    position: absolute;
    top: 12px;
    right: 16px;
    z-index: 10;
    padding: 6px 12px;
    border-radius: 8px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--ink);
    font-size: 13px;
    font-weight: 600;
    box-shadow: 0 4px 12px oklch(0.15 0.01 240 / 0.12);
  }}
  .viewport[aria-busy="true"] .busy-banner {{
    display: block;
  }}
  iframe.frame {{
    width: 100%;
    height: 100%;
    border: 0;
    background: var(--bg);
  }}
  .diff-wrap {{
    width: 100%;
    height: 100%;
    overflow-y: auto;
    padding: 20px 24px 40px;
    scrollbar-width: none;
  }}
  .diff-wrap::-webkit-scrollbar {{ display: none; }}
  .diff-inner {{
    max-width: 1080px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .diff-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
  }}
  .diff-field {{
    flex: 1;
    min-width: 220px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .diff-field label {{
    font-size: 13px;
    font-weight: 600;
    color: var(--ink-muted);
  }}
  .diff-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
  }}
  .diff-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 14px;
  }}
  .diff-metric {{
    background: var(--surface-muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }}
  .diff-metric .lbl {{ font-size: 12px; color: var(--ink-muted); }}
  .diff-metric .val {{ margin-top: 4px; font-size: 20px; font-weight: 700; font-family: var(--mono); }}
  .verdict-badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 700;
  }}
  .verdict-IMPROVED {{ background: var(--ok-soft); color: var(--ok); }}
  .verdict-REGRESSION {{ background: var(--danger-soft); color: var(--danger); }}
  .verdict-UNCHANGED {{ background: var(--surface-muted); color: var(--ink-muted); }}
  .diff-md {{
    margin-top: 14px;
    padding: 12px;
    border-radius: 8px;
    background: var(--bg);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 13px;
    white-space: pre-wrap;
    overflow-x: auto;
  }}
  .upload-wrap {{
    width: 100%;
    height: 100%;
    display: flex;
    min-height: 0;
  }}
  .upload-form {{
    width: 390px;
    flex-shrink: 0;
    background: var(--surface);
    border-right: 1px solid var(--border);
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    overflow-y: auto;
  }}
  .upload-form h2 {{
    margin: 0;
    font-size: 16px;
    font-weight: 700;
  }}
  .dropzone {{
    border: 1.5px dashed var(--border);
    border-radius: var(--radius);
    background: var(--bg);
    padding: 18px 14px;
    text-align: center;
    cursor: pointer;
    color: var(--ink-muted);
  }}
  .dropzone.dragover {{
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--ink);
  }}
  textarea.trace-box {{
    flex: 1;
    min-height: 220px;
    width: 100%;
    resize: vertical;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    font-family: var(--mono);
    font-size: 13px;
    line-height: 1.5;
  }}
  .field-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .status-line {{
    font-size: 13px;
    color: var(--ink-muted);
    min-height: 20px;
  }}
  .status-line.err {{ color: var(--danger); }}
  .status-line.ok {{ color: var(--ok); }}
  .empty-pane {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--ink-muted);
    font-size: 15px;
    padding: 24px;
  }}
  @media (max-width: 880px) {{
    #panel-sessions.active, .upload-wrap {{ flex-direction: column; }}
    .sidebar {{ width: 100%; max-height: 220px; border-right: none; border-bottom: 1px solid var(--border); }}
    .upload-form {{ width: 100%; max-height: 360px; border-right: none; border-bottom: 1px solid var(--border); }}
    .diff-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .nav-group {{ flex-wrap: wrap; width: 100%; }}
    .nav-btn {{ flex: 1 1 auto; text-align: center; padding: 6px 10px; }}
  }}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <h1>ContextMRI</h1>
      <span class="ver-pill num">v{safe_ver}</span>
    </div>
    <nav class="nav-group" aria-label="Workspace Views">
      <button type="button" class="nav-btn active" data-tab="sessions">Local Sessions</button>
      <button type="button" class="nav-btn" data-tab="diff">Compare Diff</button>
      <button type="button" class="nav-btn" data-tab="mcp">MCP Fleet</button>
      <button type="button" class="nav-btn" data-tab="upload">Inspect Upload</button>
    </nav>
    <div class="actions">
      <button type="button" class="btn" id="btnSarif" disabled>Export SARIF</button>
      <button type="button" class="btn" id="btnRefresh">Refresh</button>
    </div>
  </header>

  <main>
    <section class="panel active" id="panel-sessions">
      <aside class="sidebar">
        <div class="sidebar-top">
          <input type="search" id="sessionFilter" class="search-input" placeholder="Filter traces (/ to search, j/k to step)" />
          <div class="session-count num">
            <span id="sessionCount">Loading sessions...</span>
            <span id="cacheTag"></span>
          </div>
        </div>
        <div class="session-list" id="sessionList"></div>
      </aside>
      <div class="viewport" id="mriViewport" aria-busy="false">
        <div class="busy-banner" role="status">Analyzing trace...</div>
        <iframe id="mriFrame" class="frame" title="ContextMRI Interactive Report"></iframe>
      </div>
    </section>

    <section class="panel" id="panel-diff">
      <div class="diff-wrap">
        <div class="diff-inner">
          <div class="diff-bar">
            <div class="diff-field">
              <label for="diffBase">Baseline Session</label>
              <select id="diffBase" class="search-input"></select>
            </div>
            <div class="diff-field">
              <label for="diffCand">Candidate Session</label>
              <select id="diffCand" class="search-input"></select>
            </div>
            <button type="button" class="btn btn-primary" id="btnRunDiff">Run Regression Diff</button>
          </div>
          <div class="diff-card" id="diffOutput">
            <div style="color:var(--ink-muted)">Select two sessions and click Run Regression Diff to compare token bloat, health score, and newly introduced pathologies.</div>
          </div>
        </div>
      </div>
    </section>

    <section class="panel" id="panel-mcp">
      <div class="viewport">
        <iframe id="mcpFrame" class="frame" title="ContextMRI MCP Fleet Audit"></iframe>
      </div>
    </section>

    <section class="panel" id="panel-upload">
      <div class="upload-wrap">
        <div class="upload-form">
          <h2>Inspect Any Trace Locally</h2>
          <label class="dropzone" id="dropzone">
            <input type="file" id="fileInput" accept=".json,.jsonl,.txt" style="display:none" />
            <strong>Choose file or drop JSON / JSONL here</strong>
            <div style="margin-top:4px;font-size:12px">OpenAI, Codex, Anthropic, Claude Code, Gemini, LangGraph, OTel GenAI</div>
          </label>
          <textarea id="traceInput" class="trace-box" placeholder='Paste JSON or JSONL trace payload here...'></textarea>
          <div class="field-row">
            <select id="modelSelect" class="search-input" style="flex:1">
              <option value="">Auto-detect model</option>
              <option value="claude-sonnet-4-5">claude-sonnet-4-5</option>
              <option value="claude-opus-4-6">claude-opus-4-6</option>
              <option value="gpt-5">gpt-5</option>
              <option value="gpt-4o">gpt-4o</option>
              <option value="gemini-2.5-pro">gemini-2.5-pro</option>
            </select>
            <button type="button" class="btn btn-primary" id="btnAnalyze">Run MRI Scan</button>
          </div>
          <div class="status-line" id="uploadStatus">Ready for offline local analysis.</div>
        </div>
        <div class="viewport">
          <div class="empty-pane" id="uploadEmpty">Upload or paste a trace on the left to inspect its interactive MRI report.</div>
          <iframe id="uploadFrame" class="frame" title="Uploaded Trace MRI Report" style="display:none"></iframe>
        </div>
      </div>
    </section>
  </main>
</div>

<script>
const state = {{
  sessions: [],
  filtered: [],
  activeId: null,
  mcpLoaded: false,
  loadSeq: 0,
}};

function switchTab(tab) {{
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${{tab}}`));
  if (tab === "mcp" && !state.mcpLoaded) {{
    document.getElementById("mcpFrame").src = "/api/mcp/html?embed=1";
    state.mcpLoaded = true;
  }}
}}

document.querySelectorAll(".nav-btn").forEach((btn) => {{
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
}});

async function selectSession(id) {{
  state.activeId = id;
  const seq = ++state.loadSeq;
  document.getElementById("btnSarif").disabled = !id;
  document.querySelectorAll(".session-item").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
  const vp = document.getElementById("mriViewport");
  vp.setAttribute("aria-busy", "true");
  try {{
    const res = await fetch(`/api/session/${{encodeURIComponent(id)}}/html?embed=1`);
    if (seq !== state.loadSeq) return;
    const hit = res.headers.get("X-ContextMRI-Cache") || "";
    document.getElementById("cacheTag").textContent = hit ? `cache:${{hit}}` : "";
    const htmlDoc = await res.text();
    if (seq !== state.loadSeq) return;
    document.getElementById("mriFrame").srcdoc = htmlDoc;
  }} finally {{
    if (seq === state.loadSeq) vp.setAttribute("aria-busy", "false");
  }}
}}

function populateDiffSelects() {{
  const bSel = document.getElementById("diffBase");
  const cSel = document.getElementById("diffCand");
  const prevB = bSel.value;
  const prevC = cSel.value;
  bSel.innerHTML = "";
  cSel.innerHTML = "";
  state.sessions.forEach((s) => {{
    const label = `${{s.filename}} (${{s.source}}, ${{s.size_kb.toFixed(1)}} KB)`;
    const ob = document.createElement("option");
    ob.value = s.id;
    ob.textContent = label;
    bSel.appendChild(ob);
    const oc = document.createElement("option");
    oc.value = s.id;
    oc.textContent = label;
    cSel.appendChild(oc);
  }});
  if (prevB && state.sessions.some((s) => s.id === prevB)) bSel.value = prevB;
  if (prevC && state.sessions.some((s) => s.id === prevC)) cSel.value = prevC;
  else if (state.sessions.length > 1) cSel.value = state.sessions[1].id;
}}

function renderSessionList() {{
  const q = document.getElementById("sessionFilter").value.trim().toLowerCase();
  const listEl = document.getElementById("sessionList");
  const filtered = state.sessions.filter((s) =>
    !q || s.filename.toLowerCase().includes(q) || s.source.toLowerCase().includes(q)
  );
  state.filtered = filtered;
  document.getElementById("sessionCount").textContent = `${{filtered.length}} of ${{state.sessions.length}} sessions`;
  listEl.innerHTML = "";
  filtered.forEach((s) => {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "session-item" + (s.id === state.activeId ? " active" : "");
    btn.dataset.id = s.id;
    const titleDiv = document.createElement("div");
    titleDiv.className = "sess-title";
    titleDiv.title = s.filename;
    titleDiv.textContent = s.filename;
    const metaDiv = document.createElement("div");
    metaDiv.className = "sess-meta";
    const srcSpan = document.createElement("span");
    srcSpan.className = "src-tag";
    srcSpan.textContent = s.source;
    const kbSpan = document.createElement("span");
    kbSpan.className = "num";
    kbSpan.textContent = `${{s.size_kb.toFixed(1)}} KB`;
    const tokSpan = document.createElement("span");
    tokSpan.className = "num";
    tokSpan.textContent = `~${{s.estimated_rough_tokens.toLocaleString()}} tok`;
    metaDiv.append(srcSpan, kbSpan, tokSpan);
    btn.append(titleDiv, metaDiv);
    btn.addEventListener("click", () => selectSession(s.id));
    listEl.appendChild(btn);
  }});
}}

async function loadSessions(autoOpen) {{
  const res = await fetch("/api/sessions");
  const data = await res.json();
  state.sessions = data.sessions || [];
  renderSessionList();
  populateDiffSelects();
  if (autoOpen && state.sessions.length > 0 && !state.activeId) {{
    selectSession(state.sessions[0].id);
  }}
}}

document.getElementById("sessionFilter").addEventListener("input", renderSessionList);
document.getElementById("btnRefresh").addEventListener("click", async () => {{
  await loadSessions(false);
  if (state.mcpLoaded) {{
    document.getElementById("mcpFrame").src = "/api/mcp/html?embed=1&ts=" + Date.now();
  }}
}});

document.getElementById("btnSarif").addEventListener("click", () => {{
  if (!state.activeId) return;
  window.location.href = `/api/session/${{encodeURIComponent(state.activeId)}}/sarif`;
}});

document.getElementById("btnRunDiff").addEventListener("click", async () => {{
  const baseId = document.getElementById("diffBase").value;
  const candId = document.getElementById("diffCand").value;
  const outEl = document.getElementById("diffOutput");
  if (!baseId || !candId) return;
  outEl.textContent = "Computing regression diff...";
  const res = await fetch("/api/diff", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ baseline_id: baseId, candidate_id: candId }}),
  }});
  if (!res.ok) {{
    outEl.textContent = "Diff failed: " + (await res.text());
    return;
  }}
  const payload = await res.json();
  const d = payload.diff;
  outEl.innerHTML = "";
  const head = document.createElement("div");
  head.style.display = "flex";
  head.style.alignItems = "center";
  head.style.justifyContent = "space-between";
  head.style.gap = "12px";
  const badge = document.createElement("span");
  badge.className = `verdict-badge verdict-${{d.verdict}}`;
  badge.textContent = d.verdict;
  const sum = document.createElement("div");
  sum.className = "num";
  sum.style.fontWeight = "600";
  sum.textContent = d.summary;
  head.append(sum, badge);

  const grid = document.createElement("div");
  grid.className = "diff-grid";
  const metrics = [
    ["Tokens Delta", `${{d.tokens_delta >= 0 ? "+" : ""}}${{d.tokens_delta.toLocaleString()}} (${{d.tokens_delta_pct >= 0 ? "+" : ""}}${{d.tokens_delta_pct.toFixed(1)}}%)`],
    ["Health Score", `${{d.health_before}} -> ${{d.health_after}} (${{d.health_delta >= 0 ? "+" : ""}}${{d.health_delta}})`],
    ["Wasted Tokens", `${{d.wasted_tokens_delta >= 0 ? "+" : ""}}${{d.wasted_tokens_delta.toLocaleString()}}`],
    ["New / Resolved Findings", `+${{d.new_findings.length}} / -${{d.resolved_findings.length}}`],
  ];
  metrics.forEach(([lbl, val]) => {{
    const box = document.createElement("div");
    box.className = "diff-metric";
    const l = document.createElement("div");
    l.className = "lbl";
    l.textContent = lbl;
    const v = document.createElement("div");
    v.className = "val num";
    v.textContent = val;
    box.append(l, v);
    grid.appendChild(box);
  }});

  const pre = document.createElement("pre");
  pre.className = "diff-md";
  pre.textContent = payload.markdown;
  outEl.append(head, grid, pre);
}});

async function runUploadScan() {{
  const raw = document.getElementById("traceInput").value.trim();
  const statusEl = document.getElementById("uploadStatus");
  if (!raw) {{
    statusEl.className = "status-line err";
    statusEl.textContent = "Paste or select a JSON/JSONL trace first.";
    return;
  }}
  statusEl.className = "status-line";
  statusEl.textContent = "Scanning trace locally...";
  const model = document.getElementById("modelSelect").value;
  const qs = model ? `?model=${{encodeURIComponent(model)}}` : "";
  try {{
    const res = await fetch("/api/analyze-html" + qs, {{
      method: "POST",
      headers: {{ "Content-Type": "text/plain; charset=utf-8" }},
      body: raw,
    }});
    if (!res.ok) {{
      const errText = await res.text();
      statusEl.className = "status-line err";
      statusEl.textContent = `Scan error (${{res.status}}): ${{errText.slice(0, 140)}}`;
      return;
    }}
    const htmlDoc = await res.text();
    document.getElementById("uploadEmpty").style.display = "none";
    const frame = document.getElementById("uploadFrame");
    frame.style.display = "block";
    frame.srcdoc = htmlDoc;
    statusEl.className = "status-line ok";
    statusEl.textContent = "Interactive MRI report ready.";
  }} catch (err) {{
    statusEl.className = "status-line err";
    statusEl.textContent = "Failed to analyze trace: " + String(err);
  }}
}}

document.getElementById("btnAnalyze").addEventListener("click", runUploadScan);

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
fileInput.addEventListener("change", async (e) => {{
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  document.getElementById("traceInput").value = await file.text();
  await runUploadScan();
}});
dropzone.addEventListener("dragover", (e) => {{
  e.preventDefault();
  dropzone.classList.add("dragover");
}});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", async (e) => {{
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (!file) return;
  document.getElementById("traceInput").value = await file.text();
  await runUploadScan();
}});

// Keyboard navigation: / to focus filter, Escape to clear, j/k or Up/Down to step sessions
document.addEventListener("keydown", (e) => {{
  const tag = (e.target && e.target.tagName || "").toLowerCase();
  const inInput = tag === "input" || tag === "textarea" || tag === "select";
  if (e.key === "/" && !inInput) {{
    e.preventDefault();
    switchTab("sessions");
    document.getElementById("sessionFilter").focus();
    return;
  }}
  if (e.key === "Escape" && document.activeElement === document.getElementById("sessionFilter")) {{
    document.getElementById("sessionFilter").value = "";
    renderSessionList();
    document.getElementById("sessionFilter").blur();
    return;
  }}
  if (inInput) return;
  if (!document.getElementById("panel-sessions").classList.contains("active")) return;
  if (e.key === "j" || e.key === "ArrowDown" || e.key === "k" || e.key === "ArrowUp") {{
    if (!state.filtered.length) return;
    e.preventDefault();
    const cur = state.filtered.findIndex((s) => s.id === state.activeId);
    const delta = (e.key === "j" || e.key === "ArrowDown") ? 1 : -1;
    const nextIdx = cur < 0 ? 0 : Math.max(0, Math.min(state.filtered.length - 1, cur + delta));
    if (state.filtered[nextIdx].id !== state.activeId) {{
      selectSession(state.filtered[nextIdx].id);
    }}
  }}
}});

loadSessions(true);
</script>
</body>
</html>
"""


def _make_handler(state: CockpitState) -> type[BaseHTTPRequestHandler]:
    class CockpitHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(
            self,
            status: int,
            payload: Any,
            *,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw, extra_headers=extra_headers)

        def _send_html(
            self,
            status: int,
            html_text: str,
            *,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            self._send_bytes(status, "text/html; charset=utf-8", html_text.encode("utf-8"), extra_headers=extra_headers)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            embed = (qs.get("embed") or [""])[0] == "1"

            if path == "/" or path == "/index.html":
                self._send_html(HTTPStatus.OK, render_cockpit_shell_html())
                return

            if path == "/favicon.ico":
                self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"")
                return

            if path == "/api/health":
                sessions = state.refresh_sessions()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "version": COCKPIT_VERSION,
                        "sessions": len(sessions),
                        "cache_hits": state.cache_hits,
                        "cache_misses": state.cache_misses,
                    },
                )
                return

            if path == "/api/sessions":
                sessions = state.refresh_sessions()
                self._send_json(HTTPStatus.OK, {"sessions": sessions})
                return

            if path == "/api/mcp/html":
                try:
                    self._send_html(HTTPStatus.OK, state.render_mcp_html(embed=embed))
                except Exception as exc:
                    self._send_bytes(HTTPStatus.INTERNAL_SERVER_ERROR, "text/plain; charset=utf-8", str(exc).encode("utf-8"))
                return

            if path.startswith("/api/session/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "session":
                    sid = parts[2]
                    kind = parts[3]
                    if ".." in sid or "/" in sid or "\\" in sid:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid session id"})
                        return
                    try:
                        if kind == "html":
                            doc, hit = state.render_session_html(sid, embed=embed)
                            if doc is None:
                                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown session id"})
                                return
                            self._send_html(
                                HTTPStatus.OK,
                                doc,
                                extra_headers={"X-ContextMRI-Cache": "HIT" if hit else "MISS"},
                            )
                            return
                        if kind == "json":
                            data = state.render_session_json(sid)
                            if data is None:
                                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown session id"})
                                return
                            self._send_json(HTTPStatus.OK, data)
                            return
                        if kind == "sarif":
                            sarif = state.render_session_sarif(sid)
                            if sarif is None:
                                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown session id"})
                                return
                            self._send_json(
                                HTTPStatus.OK,
                                sarif,
                                extra_headers={
                                    "Content-Disposition": f'attachment; filename="{sid}.sarif.json"'
                                },
                            )
                            return
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path not in {"/api/analyze-html", "/api/analyze-json", "/api/diff"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            if content_len <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty request body"})
                return
            if content_len > MAX_UPLOAD_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload exceeds 20 MB cap"})
                return

            raw_bytes = self.rfile.read(content_len)
            raw_text = raw_bytes.decode("utf-8-sig", errors="replace")

            if path == "/api/diff":
                try:
                    req_obj = json.loads(raw_text)
                    base_id = str(req_obj.get("baseline_id") or "")
                    cand_id = str(req_obj.get("candidate_id") or "")
                    if not base_id or not cand_id:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "baseline_id and candidate_id are required"})
                        return
                    diff_payload = state.diff_sessions(base_id, cand_id)
                    if diff_payload is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown baseline_id or candidate_id"})
                        return
                    self._send_json(HTTPStatus.OK, diff_payload)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            qs = parse_qs(parsed.query)
            model_override = (qs.get("model") or [""])[0].strip() or None

            try:
                if path == "/api/analyze-html":
                    doc = state.render_uploaded_html(raw_text, model_override=model_override, embed=True)
                    self._send_html(HTTPStatus.OK, doc)
                else:
                    parsed_trace = load_trace(raw_text, format_hint="auto", model_override=model_override, is_raw_text=True)
                    rep = analyze_blocks(
                        parsed_trace.blocks,
                        session_id=parsed_trace.session_id,
                        source_path="uploaded_trace.jsonl",
                        source_format=parsed_trace.source_format,
                        model_name=parsed_trace.model_name or model_override or state.model_name,
                        raw_telemetry=parsed_trace.telemetry,
                    )
                    if state.redact:
                        rep, _ = redact_report(rep)
                    self._send_json(HTTPStatus.OK, rep.model_dump(mode="json"))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return CockpitHandler


def create_cockpit_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    extra_dirs: Optional[Sequence[Path]] = None,
    include_defaults: bool = True,
    model_name: str = "claude-sonnet-4-5",
    redact: bool = False,
    mcp_fleet_override: Optional[MCPAuditReport | MCPFleetAuditReport] = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` for the ContextMRI Local Cockpit."""
    state = CockpitState(
        extra_dirs=extra_dirs,
        include_defaults=include_defaults,
        model_name=model_name,
        redact=redact,
        mcp_fleet_override=mcp_fleet_override,
    )
    handler = _make_handler(state)
    server = ThreadingHTTPServer((host, int(port)), handler)
    server.daemon_threads = True
    return server


def run_cockpit_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    extra_dirs: Optional[Sequence[Path]] = None,
    include_defaults: bool = True,
    model_name: str = "claude-sonnet-4-5",
    redact: bool = False,
    open_browser: bool = True,
) -> None:
    """Start the local ContextMRI web cockpit and serve until Ctrl+C."""
    server = create_cockpit_server(
        host=host,
        port=port,
        extra_dirs=extra_dirs,
        include_defaults=include_defaults,
        model_name=model_name,
        redact=redact,
    )
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}"
    print(f"ContextMRI v{COCKPIT_VERSION} Local Cockpit running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
