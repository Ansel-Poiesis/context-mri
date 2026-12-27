"""Zero-Trust Local Live Web Cockpit 4.0 (`context-mri serve`) built on stdlib ThreadingHTTPServer.

Security, Concurrency & Unified Clinical UI 4.0:
- Fail-closed non-loopback bind refusal unless `control_token` or explicit `allow_insecure_remote=True` is provided.
- Constant-time `hmac.compare_digest` token auth (`X-ContextMRI-Token` / `Authorization: Bearer`) on all `/api/*` endpoints
  with zero HTTP 401 polling storms while locked.
- DNS-rebinding `Host` allowlist (`127.0.0.1`, `localhost`, `::1`), `Sec-Fetch-Site: cross-site` block,
  and strict `Origin` matching on every `/api/*` request (plus Host validation on `GET /`) even when `control_token` is unset.
- Strict Zero-CDN `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`,
  `X-Frame-Options`, and `sandbox="allow-scripts allow-downloads"` (no `allow-same-origin`) on all embedded report iframes.
- Live SSE watch endpoint (`GET /api/watch/stream`) with graceful shutdown wakeup (never hangs `server.shutdown()`).
- Reference-counted singleflight lock eviction (zero unbounded growth), 30s Slowloris socket timeout, sanitized 400/500 errors,
  redacted MCP HTML & path-sanitized Diff outputs, and shared `tokens.css` Light+Dark oklch design tokens.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import hmac
import html
import json
import re
import socket
import threading
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence
from urllib.parse import parse_qs, urlparse, urlsplit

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
from .redactor import redact_report, redact_text, redact_value, safe_display_source
from .reporter import render_html_report
from .sarif import report_to_sarif

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
COCKPIT_VERSION = "3.1.0"
COCKPIT_UI_VERSION = "4.0.0"
CACHE_MAX_ENTRIES = 12
SOCKET_TIMEOUT_SEC = 30.0
DEFAULT_SSE_POLL_SEC = 1.5

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_ALLOWED_API_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LOCAL_EQUIV_HOSTS = frozenset({"127.0.0.1", "localhost"})
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TOKENS_CSS_PATH = Path(__file__).resolve().parent / "report_ui" / "tokens.css"

_SHELL_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-src 'self' blob:; "
    "base-uri 'none'; "
    "form-action 'self'"
)

_EMBED_HTML_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'none'; "
    "frame-ancestors 'self'; "
    "base-uri 'none'; "
    "form-action 'none'"
)


@functools.lru_cache(maxsize=1)
def _load_shared_tokens_css() -> str:
    """Load the frozen shared oklch design tokens stylesheet (UTF-8, zero-CDN)."""
    return _TOKENS_CSS_PATH.read_text(encoding="utf-8")


def _is_loopback_host(host: str) -> bool:
    norm = str(host or "").strip().lower()
    if norm.startswith("[") and norm.endswith("]"):
        norm = norm[1:-1]
    return norm in _LOOPBACK_HOSTS


def _parse_host_header(raw_host: str, *, default_port: int = 80) -> Optional[tuple[str, int]]:
    """Parse an HTTP Host header into `(lowercase_hostname, port)`, returning None if malformed."""
    raw = str(raw_host or "").strip()
    if not raw or any(ch.isspace() for ch in raw) or "/" in raw or "@" in raw or "\\" in raw:
        return None
    try:
        parsed = urlsplit(f"http://{raw}")
    except ValueError:
        return None
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return None
    try:
        port = parsed.port if parsed.port is not None else default_port
    except ValueError:
        return None
    return hostname, port


def _parse_origin_header(raw_origin: str) -> Optional[tuple[str, int]]:
    """Parse an HTTP Origin header into `(lowercase_hostname, port)`, rejecting `null` and non-HTTP(S)."""
    raw = str(raw_origin or "").strip()
    if not raw or raw.lower() == "null":
        return None
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return None
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.username or parsed.password:
        return None
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return None
    try:
        default_port = 443 if scheme == "https" else 80
        port = parsed.port if parsed.port is not None else default_port
    except ValueError:
        return None
    return hostname, port


def _hosts_compatible_for_origin(origin_host: str, req_host: str) -> bool:
    if origin_host == req_host:
        return True
    return origin_host in _LOCAL_EQUIV_HOSTS and req_host in _LOCAL_EQUIV_HOSTS


def _redact_mcp_report(report: MCPAuditReport | MCPFleetAuditReport) -> MCPAuditReport | MCPFleetAuditReport:
    """Deep-scrub secrets, URL credentials, and local host paths across any MCP audit report."""
    raw = report.model_dump(mode="python")
    if isinstance(raw, dict) and isinstance(raw.get("unprobed_configs"), list):
        for cfg in raw["unprobed_configs"]:
            if isinstance(cfg, dict) and cfg.get("config_path"):
                cfg["config_path"] = safe_display_source(str(cfg["config_path"]))
    cleaned, _ = redact_value(raw)
    return type(report).model_validate(cleaned)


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
    """Thread-safe server state with opaque session allowlist, LRU render cache, and ref-counted singleflight locks."""

    def __init__(
        self,
        *,
        extra_dirs: Optional[Sequence[Path]] = None,
        include_defaults: bool = True,
        model_name: str = "claude-sonnet-4-5",
        redact: bool = False,
        mcp_fleet_override: Optional[MCPAuditReport | MCPFleetAuditReport] = None,
        control_token: Optional[str] = None,
        sse_poll_interval: float = DEFAULT_SSE_POLL_SEC,
    ) -> None:
        self.extra_dirs = [Path(d) for d in (extra_dirs or [])]
        self.include_defaults = include_defaults
        self.model_name = model_name
        self.redact = redact
        self.mcp_fleet_override = mcp_fleet_override
        self.control_token: Optional[str] = (control_token or "").strip() or None
        self.sse_poll_interval = max(0.1, float(sse_poll_interval))
        self._lock = threading.Lock()
        self._cache_lock = self._lock
        self._registry: dict[str, dict[str, Any]] = {}
        self._report_cache: OrderedDict[tuple[Any, ...], MRIScanReport] = OrderedDict()
        self._html_cache: OrderedDict[tuple[Any, ...], str] = OrderedDict()
        self._inflight_locks: dict[tuple[Any, ...], list[Any]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.refresh_sessions()

    @property
    def auth_required(self) -> bool:
        return self.control_token is not None

    @contextlib.contextmanager
    def _acquire_key_lock(self, key: tuple[Any, ...]) -> Iterator[None]:
        """Per-key singleflight lock with reference-counted eviction so `_inflight_locks` never leaks."""
        with self._cache_lock:
            entry = self._inflight_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._inflight_locks[key] = entry
            entry[1] += 1
            lk: threading.Lock = entry[0]
        lk.acquire()
        try:
            yield
        finally:
            lk.release()
            with self._cache_lock:
                cur = self._inflight_locks.get(key)
                if cur is entry:
                    cur[1] -= 1
                    if cur[1] <= 0:
                        self._inflight_locks.pop(key, None)

    def _lru_get(self, cache: OrderedDict[tuple[Any, ...], Any], key: tuple[Any, ...]) -> Any:
        with self._cache_lock:
            val = cache.get(key)
            if val is not None:
                cache.move_to_end(key)
            return val

    def _lru_put(self, cache: OrderedDict[tuple[Any, ...], Any], key: tuple[Any, ...], val: Any) -> None:
        with self._cache_lock:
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
                "size_bytes": st.st_size,
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime_ns": st.st_mtime_ns,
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
            try:
                mtime_ns = Path(sess.path).stat().st_mtime_ns
            except OSError:
                mtime_ns = 0
            digest = hashlib.sha1(sess.path.encode("utf-8", errors="ignore")).hexdigest()[:10]
            sid = f"s_{digest}"
            display_filename = redact_text(sess.filename)[0] if self.redact else sess.filename
            display_source = redact_text(sess.source)[0] if self.redact else sess.source
            entry = {
                "id": sid,
                "source": display_source,
                "filename": display_filename,
                "size_bytes": sess.size_bytes,
                "size_kb": sess.size_kb,
                "mtime_ns": mtime_ns,
                "modified_iso": sess.modified_iso,
                "estimated_rough_tokens": sess.estimated_rough_tokens,
                "path": sess.path,
            }
            reg[sid] = entry
            items.append({k: v for k, v in entry.items() if k != "path"})

        with self._cache_lock:
            self._registry = reg
        return items

    def session_signature_snapshot(self) -> tuple[list[dict[str, Any]], tuple[tuple[str, int, int], ...]]:
        """Return `(sessions, deterministic_signature)` for live SSE change detection."""
        sessions = self.refresh_sessions()
        sig = tuple(
            (str(s["id"]), int(s.get("mtime_ns", 0)), int(s.get("size_bytes", 0)))
            for s in sessions
        )
        return sessions, sig

    def get_session_path(self, session_id: str) -> Optional[Path]:
        with self._cache_lock:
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
        model_override = self.model_name.strip() if self.model_name else None
        key = ("rep", session_id, st.st_mtime_ns, st.st_size, self.redact, model_override)
        cached = self._lru_get(self._report_cache, key)
        if cached is not None:
            return cached

        with self._acquire_key_lock(key):
            cached = self._lru_get(self._report_cache, key)
            if cached is not None:
                return cached
            report = analyze_trace(p, format_hint="auto", model_override=model_override)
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
        model_override = self.model_name.strip() if self.model_name else None
        key = ("html", session_id, st.st_mtime_ns, st.st_size, self.redact, embed, model_override)
        cached = self._lru_get(self._html_cache, key)
        if cached is not None:
            with self._cache_lock:
                self.cache_hits += 1
            return cached, True

        with self._acquire_key_lock(key):
            cached = self._lru_get(self._html_cache, key)
            if cached is not None:
                with self._cache_lock:
                    self.cache_hits += 1
                return cached, True
            report = self.get_session_report(session_id)
            if report is None:
                return None, False
            doc = render_html_report(report, embed=embed)
            self._lru_put(self._html_cache, key, doc)
            with self._cache_lock:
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
        diff = diff.model_copy(
            update={
                "baseline_source": safe_display_source(diff.baseline_source),
                "candidate_source": safe_display_source(diff.candidate_source),
            }
        )
        markdown = format_diff_markdown(diff)
        diff_data = diff.model_dump(mode="json")
        if self.redact:
            diff_data, _ = redact_value(diff_data)
            markdown, _ = redact_text(markdown)
        return {"diff": diff_data, "markdown": markdown}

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
            target = _redact_mcp_report(self.mcp_fleet_override) if self.redact else self.mcp_fleet_override
            return render_mcp_html_report(target, embed=embed)
        if self.include_defaults:
            fleet = discover_local_mcp_fleet(
                project_dir=Path.cwd(),
                model_name=self.model_name,
                redact=self.redact,
            )
            if fleet.server_count > 0:
                target_fleet = _redact_mcp_report(fleet) if self.redact else fleet
                return render_mcp_html_report(target_fleet, embed=embed)
        return render_mcp_html_report(_sample_showcase_fleet(model_name=self.model_name), embed=embed)


class _CockpitHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with a shutdown event so SSE connections terminate immediately."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        state: CockpitState,
        shutdown_event: threading.Event,
    ) -> None:
        self._cockpit_state = state
        self._shutdown_event = shutdown_event
        super().__init__(server_address, handler_cls)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        super().shutdown()


def render_cockpit_shell_html(*, auth_required: bool = False) -> str:
    """Render the zero-CDN, Unified Clinical Cockpit 4.0 shell (tokens.css, zh-CN, sandboxed iframes, live SSE)."""
    safe_ui_ver = html.escape(COCKPIT_UI_VERSION)
    tokens_css = _load_shared_tokens_css()
    auth_js = "true" if auth_required else "false"
    auth_gate_hidden = "" if auth_required else " hidden"
    locked_disabled = " disabled" if auth_required else ""
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 40'%3E%3Crect width='40' height='40' rx='11' fill='%23163c57'/%3E%3Cpath d='M6 20H13L17 9L23 31L27 20H34' fill='none' stroke='%2372efd1' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E" />
<title>ContextMRI v{safe_ui_ver} 本地工作台</title>
<style>
{tokens_css}

  ::selection {{
    background: var(--accent-soft);
    color: var(--ink);
  }}

  [hidden] {{
    display: none !important;
  }}

  html, body {{
    height: 100%;
    font-size: 16px;
    line-height: 1.55;
  }}

  .app {{
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
    background: var(--bg);
    color: var(--ink);
  }}

  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 16px;
    padding: 10px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }}

  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}

  .brand h1 {{
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
  }}

  .ver-pill {{
    display: inline-flex;
    align-items: center;
    min-height: 28px;
    padding: 2px 9px;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent);
    font-family: var(--mono);
    font-size: 0.875rem;
    font-weight: 600;
    line-height: 1.2;
  }}

  .live-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    min-height: 28px;
    padding: 2px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    color: var(--ink-muted);
    font-size: 0.875rem;
    font-weight: 500;
    line-height: 1.2;
    white-space: nowrap;
  }}

  .live-pill.online {{
    border-color: var(--ok-border);
    background: var(--ok-soft);
    color: var(--ok);
  }}

  .live-pill.locked {{
    border-color: var(--warn-border);
    background: var(--warn-soft);
    color: var(--warn);
  }}

  .live-dot {{
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: currentColor;
    flex-shrink: 0;
  }}

  .nav-group {{
    display: flex;
    align-items: center;
    gap: 4px;
    background: var(--surface-subtle);
    padding: 4px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
  }}

  .nav-btn {{
    appearance: none;
    border: 1px solid transparent;
    background: transparent;
    color: var(--ink-muted);
    font-family: inherit;
    font-size: 0.9375rem;
    font-weight: 600;
    min-height: 38px;
    padding: 0 14px;
    border-radius: var(--radius-sm);
    cursor: pointer;
    white-space: nowrap;
    transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
  }}

  .nav-btn.active {{
    background: var(--surface);
    color: var(--ink);
    border-color: var(--border);
    box-shadow: var(--shadow-sm);
  }}

  .nav-btn:disabled,
  .nav-btn.active:disabled {{
    color: var(--ink-disabled);
    background: transparent;
    border-color: transparent;
    box-shadow: none;
    cursor: not-allowed;
  }}

  .actions {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}

  #btnTheme {{
    min-width: 72px;
  }}

  .auth-gate {{
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px 16px;
    flex: 1;
    min-height: 0;
    background: var(--bg);
  }}

  .auth-gate[hidden] {{
    display: none;
  }}

  .auth-card {{
    width: 100%;
    max-width: 520px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px;
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}

  .auth-card h2 {{
    font-size: 1.25rem;
    font-weight: 700;
  }}

  .auth-card p {{
    margin: 0;
    color: var(--ink-muted);
    font-size: 0.9375rem;
  }}

  .auth-form {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }}

  .auth-form .search-input {{
    flex: 1 1 220px;
  }}

  main {{
    flex: 1;
    min-height: 0;
    display: flex;
    position: relative;
  }}

  main[hidden] {{
    display: none;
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

  .sidebar-drawer {{
    display: flex;
    flex-direction: column;
    flex: 1;
    min-height: 0;
  }}

  .sidebar-summary {{
    display: none;
    list-style: none;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    min-height: 44px;
    padding: 10px 14px;
    font-size: 0.9375rem;
    font-weight: 600;
    color: var(--ink);
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    user-select: none;
  }}

  .sidebar-summary::-webkit-details-marker {{
    display: none;
  }}

  #drawerSummaryText {{
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
    flex: 1;
  }}

  .summary-caret {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-right: 2px solid currentColor;
    border-bottom: 2px solid currentColor;
    transform: rotate(45deg);
    transition: transform 140ms ease;
    flex-shrink: 0;
  }}

  .sidebar-drawer:not([open]) .summary-caret {{
    transform: rotate(-45deg);
  }}

  .sidebar-body {{
    display: flex;
    flex-direction: column;
    flex: 1;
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
    min-height: 40px;
    padding: 8px 12px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    font-family: inherit;
    font-size: 0.9375rem;
    line-height: 1.35;
    transition: background-color 120ms ease, border-color 120ms ease;
  }}

  .session-count {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    color: var(--ink-muted);
    font-size: 0.875rem;
  }}

  .session-list {{
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}

  .session-item {{
    width: 100%;
    text-align: left;
    appearance: none;
    border: 1px solid transparent;
    background: transparent;
    border-radius: var(--radius-sm);
    padding: 10px 12px;
    cursor: pointer;
    color: var(--ink);
    font-family: inherit;
    font-size: 0.9375rem;
    display: flex;
    flex-direction: column;
    gap: 6px;
    transition: background-color 120ms ease, border-color 120ms ease;
  }}

  .session-item.active {{
    background: var(--accent-soft);
    border-color: var(--accent-border);
  }}

  .sess-title {{
    font-weight: 600;
    font-family: var(--mono);
    font-size: 0.9375rem;
    line-height: 1.35;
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
    font-size: 0.875rem;
  }}

  .src-tag {{
    display: inline-flex;
    align-items: center;
    padding: 1px 8px;
    border-radius: 6px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 0.875rem;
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
    padding: 7px 14px;
    border-radius: var(--radius-sm);
    background: var(--surface);
    border: 1px solid var(--border-strong);
    color: var(--ink);
    font-size: 0.875rem;
    font-weight: 600;
    box-shadow: var(--shadow-md);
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
  }}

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
    border-radius: var(--radius-lg);
    padding: 16px;
  }}

  .diff-field {{
    flex: 1 1 220px;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}

  .field-label {{
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--ink-muted);
  }}

  .diff-sheet {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    overflow: hidden;
  }}

  .diff-placeholder {{
    padding: 20px;
    color: var(--ink-muted);
    font-size: 0.9375rem;
  }}

  .diff-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 16px 20px;
  }}

  .diff-head-main {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    min-width: 0;
    flex: 1 1 320px;
  }}

  .diff-summary {{
    font-size: 0.9375rem;
    font-weight: 600;
    color: var(--ink);
    overflow-wrap: break-word;
  }}

  .verdict-badge {{
    display: inline-flex;
    align-items: center;
    min-height: 28px;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.875rem;
    font-weight: 600;
    border: 1px solid transparent;
    white-space: nowrap;
  }}

  .verdict-IMPROVED {{
    background: var(--ok-soft);
    border-color: var(--ok-border);
    color: var(--ok);
  }}

  .verdict-REGRESSION {{
    background: var(--danger-soft);
    border-color: var(--danger-border);
    color: var(--danger);
  }}

  .verdict-UNCHANGED {{
    background: var(--surface-subtle);
    border-color: var(--border);
    color: var(--ink-muted);
  }}

  .diff-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }}

  .diff-cell {{
    padding: 14px 18px;
    border-right: 1px solid var(--border);
    min-width: 0;
  }}

  .diff-cell:last-child {{
    border-right: none;
  }}

  .diff-cell .lbl {{
    font-size: 0.875rem;
    color: var(--ink-muted);
  }}

  .diff-cell .val {{
    margin-top: 4px;
    font-size: 1.1875rem;
    font-weight: 700;
    font-family: var(--mono);
    color: var(--ink);
    overflow-wrap: break-word;
  }}

  .diff-md-section {{
    padding: 16px 20px 20px;
    background: var(--surface-subtle);
  }}

  .diff-md-title {{
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--ink-muted);
    margin-bottom: 10px;
  }}

  .diff-md {{
    margin: 0;
    padding: 14px 16px;
    border-radius: var(--radius-sm);
    background: var(--bg);
    color: var(--ink);
    font-family: var(--mono);
    font-size: 0.875rem;
    line-height: 1.55;
    white-space: pre-wrap;
    overflow-wrap: break-word;
    overflow-x: auto;
  }}

  .upload-wrap {{
    width: 100%;
    height: 100%;
    display: flex;
    min-height: 0;
  }}

  .upload-form {{
    width: 396px;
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
    font-size: 1.0625rem;
    font-weight: 700;
  }}

  .dropzone {{
    border: 1.5px dashed var(--border-strong);
    border-radius: var(--radius-md);
    background: var(--bg);
    padding: 14px 12px;
    text-align: center;
    cursor: pointer;
    color: var(--ink);
    font-size: 0.9375rem;
    transition: background-color 120ms ease, border-color 120ms ease;
  }}

  .dropzone-hint {{
    margin-top: 4px;
    font-size: 0.875rem;
    color: var(--ink-muted);
  }}

  .dropzone.dragover {{
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--ink);
  }}

  textarea.trace-box {{
    flex: 1 1 180px;
    min-height: 180px;
    width: 100%;
    resize: vertical;
    padding: 10px 12px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    font-family: var(--mono);
    font-size: 0.875rem;
    line-height: 1.5;
  }}

  .field-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }}

  .field-row select {{
    flex: 1 1 170px;
    min-width: 0;
  }}

  .status-line {{
    font-size: 0.875rem;
    color: var(--ink-muted);
    min-height: 22px;
  }}

  .status-line.err {{
    color: var(--danger);
  }}

  .status-line.ok {{
    color: var(--ok);
  }}

  .empty-pane {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    color: var(--ink-muted);
    font-size: 0.9375rem;
    padding: 24px;
  }}

  .session-list,
  .diff-wrap,
  .upload-form,
  textarea.trace-box,
  pre.diff-md {{
    scrollbar-width: thin;
    scrollbar-color: var(--border-strong) transparent;
  }}

  .session-list::-webkit-scrollbar,
  .diff-wrap::-webkit-scrollbar,
  .upload-form::-webkit-scrollbar,
  textarea.trace-box::-webkit-scrollbar,
  pre.diff-md::-webkit-scrollbar {{
    width: 6px;
    height: 6px;
  }}

  .session-list::-webkit-scrollbar-track,
  .diff-wrap::-webkit-scrollbar-track,
  .upload-form::-webkit-scrollbar-track,
  textarea.trace-box::-webkit-scrollbar-track,
  pre.diff-md::-webkit-scrollbar-track {{
    background: transparent;
  }}

  .session-list::-webkit-scrollbar-thumb,
  .diff-wrap::-webkit-scrollbar-thumb,
  .upload-form::-webkit-scrollbar-thumb,
  textarea.trace-box::-webkit-scrollbar-thumb,
  pre.diff-md::-webkit-scrollbar-thumb {{
    background: var(--border-strong);
    border-radius: 999px;
  }}

  @media (hover: hover) {{
    .nav-btn:hover:not(:disabled) {{
      background: var(--surface-hover);
      color: var(--ink);
    }}
    .nav-btn.active:hover:not(:disabled) {{
      background: var(--accent-soft);
      border-color: var(--accent-border);
      color: var(--accent);
    }}
    .session-item:hover {{
      background: var(--surface-hover);
      border-color: var(--border-strong);
    }}
    .session-item.active:hover {{
      background: var(--surface-hover);
      border-color: var(--accent);
    }}
    .search-input:hover,
    select.search-input:hover {{
      border-color: var(--accent);
      background: var(--surface-hover);
    }}
    .dropzone:hover {{
      border-color: var(--accent);
      background: var(--accent-soft);
    }}
    .sidebar-summary:hover {{
      background: var(--surface-hover);
    }}
  }}

  @media (max-width: 880px) {{
    html, body {{
      height: auto;
    }}
    .app {{
      height: auto;
      min-height: 100dvh;
      overflow: visible;
    }}
    header {{
      padding: 10px 12px;
      gap: 8px 10px;
    }}
    main, .panel, .viewport {{
      height: auto;
      overflow: visible;
    }}
    #panel-sessions.active,
    .upload-wrap {{
      flex-direction: column;
      height: auto;
    }}
    .sidebar {{
      width: 100%;
      border-right: none;
      border-bottom: 1px solid var(--border);
    }}
    .sidebar-summary {{
      display: flex;
    }}
    .session-list {{
      max-height: 196px;
    }}
    #mriFrame,
    #mcpFrame {{
      min-height: 540px;
      height: 76dvh;
    }}
    #uploadFrame {{
      min-height: 520px;
      height: 74dvh;
    }}
    .upload-form {{
      width: 100%;
      max-height: none;
      overflow: visible;
      border-right: none;
      border-bottom: 1px solid var(--border);
      padding: 12px;
      gap: 10px;
    }}
    .dropzone {{
      padding: 10px 12px;
    }}
    textarea.trace-box {{
      flex: none;
      min-height: 92px;
      max-height: 160px;
    }}
    .diff-wrap {{
      height: auto;
      overflow: visible;
      padding: 12px 12px 28px;
    }}
    .diff-strip {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .diff-cell {{
      border-bottom: 1px solid var(--border);
    }}
    .diff-cell:nth-child(2n) {{
      border-right: none;
    }}
    .diff-cell:nth-last-child(-n+2) {{
      border-bottom: none;
    }}
    .nav-group {{
      width: 100%;
    }}
    .nav-btn {{
      flex: 1 1 auto;
      text-align: center;
      padding: 0 8px;
    }}
  }}

  @media (max-width: 560px) {{
    .brand {{
      width: 100%;
      justify-content: space-between;
    }}
    .actions {{
      width: 100%;
      justify-content: space-between;
    }}
    .actions .btn {{
      padding: 0 10px;
      min-height: 38px;
    }}
    .nav-group {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      width: 100%;
      gap: 4px;
    }}
    .nav-btn {{
      width: 100%;
      min-height: 38px;
      padding: 0 6px;
    }}
    .diff-strip {{
      grid-template-columns: minmax(0, 1fr);
    }}
    .diff-cell {{
      border-right: none;
      border-bottom: 1px solid var(--border);
    }}
    .diff-cell:last-child {{
      border-bottom: none;
    }}
    .field-row .btn-primary {{
      width: 100%;
    }}
  }}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div style="display:flex;align-items:center;gap:8px;min-width:0">
        <h1>ContextMRI</h1>
        <span class="ver-pill num">v4.0</span>
      </div>
      <span class="live-pill" id="liveBadge" aria-live="polite">
        <span class="live-dot" aria-hidden="true"></span>
        <span id="liveText">准备连接</span>
      </span>
    </div>
    <nav class="nav-group" aria-label="工作台视图">
      <button type="button" class="nav-btn active" data-tab="sessions" data-label-en="Local Sessions"{locked_disabled}>会话体检</button>
      <button type="button" class="nav-btn" data-tab="mcp"{locked_disabled}>MCP 审计</button>
      <button type="button" class="nav-btn" data-tab="diff"{locked_disabled}>回归对比</button>
      <button type="button" class="nav-btn" data-tab="upload"{locked_disabled}>上传分析</button>
    </nav>
    <div class="actions">
      <button type="button" class="btn" id="btnSarif" disabled>导出 SARIF</button>
      <button type="button" class="btn" id="btnRefresh"{locked_disabled}>刷新</button>
      <button type="button" class="btn" id="btnTheme" aria-label="切换浅色或深色主题">深色</button>
      <button type="button" class="btn" id="btnLock" hidden>锁定</button>
    </div>
  </header>

  <section class="auth-gate" id="authGate"{auth_gate_hidden}>
    <div class="auth-card">
      <h2>工作台已启用令牌访问控制</h2>
      <p>当前 ContextMRI 本地工作台已开启 Zero-Trust 令牌校验。请输入启动时配置的 Control Token 解锁会话体检、MCP 审计与实时监听。</p>
      <form class="auth-form" id="authForm">
        <input type="password" id="tokenInput" class="search-input" placeholder="输入 Control Token..." autocomplete="off" />
        <button type="submit" class="btn btn-primary" id="btnUnlock">解锁工作台</button>
      </form>
      <div class="status-line" id="authStatus" role="status">未解锁时不会发起任何后台 API 或 SSE 请求。</div>
    </div>
  </section>

  <main id="workspaceMain"{' hidden' if auth_required else ''}>
    <section class="panel active" id="panel-sessions">
      <aside class="sidebar">
        <details class="sidebar-drawer" id="sessionDrawer" open>
          <summary class="sidebar-summary">
            <span id="drawerSummaryText">本地会话列表</span>
            <span class="summary-caret" aria-hidden="true"></span>
          </summary>
          <div class="sidebar-body">
            <div class="sidebar-top">
              <input type="search" id="sessionFilter" class="search-input" placeholder="筛选会话（/ 搜索，j/k 切换）" />
              <div class="session-count num">
                <span id="sessionCount">正在载入会话...</span>
                <span id="cacheTag"></span>
              </div>
            </div>
            <div class="session-list" id="sessionList"></div>
          </div>
        </details>
      </aside>
      <div class="viewport" id="mriViewport" aria-busy="false">
        <div class="busy-banner" role="status">正在生成 MRI 体检报告...</div>
        <iframe id="mriFrame" class="frame" title="ContextMRI 交互式体检报告" sandbox="allow-scripts allow-downloads"></iframe>
      </div>
    </section>

    <section class="panel" id="panel-mcp">
      <div class="viewport" id="mcpViewport" aria-busy="false">
        <div class="busy-banner" role="status">正在加载 MCP 审计报告...</div>
        <iframe id="mcpFrame" class="frame" title="ContextMRI MCP 审计报告" sandbox="allow-scripts allow-downloads"></iframe>
      </div>
    </section>

    <section class="panel" id="panel-diff">
      <div class="diff-wrap">
        <div class="diff-inner">
          <div class="diff-bar">
            <div class="diff-field">
              <label class="field-label" for="diffBase">基线会话</label>
              <select id="diffBase" class="search-input"></select>
            </div>
            <div class="diff-field">
              <label class="field-label" for="diffCand">候选会话</label>
              <select id="diffCand" class="search-input"></select>
            </div>
            <button type="button" class="btn btn-primary" id="btnRunDiff">运行回归对比</button>
          </div>
          <div class="diff-sheet" id="diffOutput">
            <div class="diff-placeholder">选择两个会话并点击「运行回归对比」，即可对比 Token 膨胀、健康分变化与新增病灶。</div>
          </div>
        </div>
      </div>
    </section>

    <section class="panel" id="panel-upload">
      <div class="upload-wrap">
        <div class="upload-form">
          <h2>本地离线上传分析</h2>
          <label class="dropzone" id="dropzone">
            <input type="file" id="fileInput" accept=".json,.jsonl,.txt" style="display:none" />
            <strong>选择或拖入 JSON / JSONL 文件</strong>
            <div class="dropzone-hint">支持 OpenAI / Codex / Anthropic / Claude Code / Gemini / LangGraph / OTel</div>
          </label>
          <textarea id="traceInput" class="trace-box" placeholder="粘贴 JSON 或 JSONL 会话轨迹内容..."></textarea>
          <div class="field-row">
            <select id="modelSelect" class="search-input" aria-label="选择计价模型">
              <option value="">自动识别模型</option>
              <option value="claude-sonnet-4-5">claude-sonnet-4-5</option>
              <option value="claude-opus-4-6">claude-opus-4-6</option>
              <option value="gpt-5">gpt-5</option>
              <option value="gpt-4o">gpt-4o</option>
              <option value="gemini-2.5-pro">gemini-2.5-pro</option>
            </select>
            <button type="button" class="btn btn-primary" id="btnAnalyze">开始 MRI 体检</button>
          </div>
          <div class="status-line" id="uploadStatus">本地离线解析就绪，数据不会离开本机。</div>
        </div>
        <div class="viewport">
          <div class="empty-pane" id="uploadEmpty">选择文件或粘贴会话轨迹 JSON/JSONL，点击下方按钮立即生成体检报告。</div>
          <iframe id="uploadFrame" class="frame" title="上传会话 MRI 体检报告" sandbox="allow-scripts allow-downloads" style="display:none"></iframe>
        </div>
      </div>
    </section>
  </main>
</div>

<div class="toast" id="cockpitToast" role="status" aria-live="polite" hidden></div>

<script>
const AUTH_REQUIRED = {auth_js};

const state = {{
  token: null,
  unlocked: !AUTH_REQUIRED,
  sessions: [],
  filtered: [],
  activeId: null,
  activeSig: null,
  mcpLoaded: false,
  loadSeq: 0,
  mcpSeq: 0,
  themeOverride: null,
  sseController: null,
  sseReconnectTimer: null,
  toastTimer: null,
}};

function showToast(msg) {{
  const el = document.getElementById("cockpitToast");
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {{
    el.hidden = true;
  }}, 2600);
}}

function setLiveStatus(mode, label) {{
  const badge = document.getElementById("liveBadge");
  const txt = document.getElementById("liveText");
  if (!badge || !txt) return;
  badge.classList.remove("online", "locked");
  if (mode === "online") badge.classList.add("online");
  if (mode === "locked") badge.classList.add("locked");
  txt.textContent = label;
}}

function authHeaders(extra) {{
  const headers = Object.assign({{}}, extra || {{}});
  if (state.token) {{
    headers["X-ContextMRI-Token"] = state.token;
  }}
  return headers;
}}

function currentEffectiveTheme() {{
  if (state.themeOverride) return state.themeOverride;
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}}

function updateThemeButton() {{
  const btn = document.getElementById("btnTheme");
  if (!btn) return;
  const eff = currentEffectiveTheme();
  btn.textContent = eff === "dark" ? "浅色" : "深色";
  btn.setAttribute("aria-label", eff === "dark" ? "切换为浅色主题" : "切换为深色主题");
}}

function applyThemeToHtml(htmlDoc) {{
  if (!state.themeOverride || typeof htmlDoc !== "string") return htmlDoc;
  if (/<html[^>]*data-theme=/i.test(htmlDoc)) {{
    return htmlDoc.replace(/(<html[^>]*data-theme=)["'][^"']*["']/i, `$1"${{state.themeOverride}}"`);
  }}
  return htmlDoc.replace(/<html\\b/i, `<html data-theme="${{state.themeOverride}}"`);
}}

function broadcastThemeToFrames(theme) {{
  ["mriFrame", "mcpFrame", "uploadFrame"].forEach((fid) => {{
    const fr = document.getElementById(fid);
    if (fr && fr.contentWindow) {{
      try {{
        fr.contentWindow.postMessage({{ type: "contextmri-theme", theme }}, "*");
      }} catch (_e) {{}}
    }}
  }});
}}

function toggleTheme() {{
  const next = currentEffectiveTheme() === "dark" ? "light" : "dark";
  state.themeOverride = next;
  document.documentElement.setAttribute("data-theme", next);
  updateThemeButton();
  broadcastThemeToFrames(next);
}}

document.getElementById("btnTheme").addEventListener("click", toggleTheme);
if (window.matchMedia) {{
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  if (mq.addEventListener) {{
    mq.addEventListener("change", () => {{
      if (!state.themeOverride) updateThemeButton();
    }});
  }}
}}
updateThemeButton();

function formatFileSize(sizeKb, sizeBytes) {{
  const bytes = Number.isFinite(sizeBytes) ? sizeBytes : Math.round((sizeKb || 0) * 1024);
  if (bytes >= 1024 * 1024) {{
    return `${{(bytes / (1024 * 1024)).toFixed(2)}} MB`;
  }}
  return `${{(bytes / 1024).toFixed(1)}} KB`;
}}

function sessionSig(s) {{
  if (!s) return null;
  return `${{s.mtime_ns || 0}}:${{s.size_bytes || 0}}`;
}}

function updateDrawerSummary() {{
  const el = document.getElementById("drawerSummaryText");
  if (!el) return;
  const cur = state.sessions.find((s) => s.id === state.activeId);
  el.textContent = cur ? `当前会话：${{cur.filename}}` : `本地会话列表（${{state.sessions.length}}）`;
}}

function stopSseWatch() {{
  if (state.sseReconnectTimer) {{
    clearTimeout(state.sseReconnectTimer);
    state.sseReconnectTimer = null;
  }}
  if (state.sseController) {{
    try {{
      state.sseController.abort();
    }} catch (_e) {{}}
    state.sseController = null;
  }}
}}

function setAuthLocked(locked) {{
  const isLocked = !!locked;
  const btnRefresh = document.getElementById("btnRefresh");
  if (btnRefresh) btnRefresh.disabled = isLocked;
  if (isLocked) {{
    const btnSarif = document.getElementById("btnSarif");
    if (btnSarif) btnSarif.disabled = true;
  }}
  document.querySelectorAll(".nav-btn").forEach((b) => {{
    b.disabled = isLocked;
  }});
}}

function lockWorkspace(reason) {{
  stopSseWatch();
  state.unlocked = false;
  state.token = null;
  state.sessions = [];
  state.filtered = [];
  state.activeId = null;
  state.activeSig = null;
  state.mcpLoaded = false;
  setAuthLocked(true);
  document.getElementById("btnLock").hidden = true;
  document.getElementById("workspaceMain").hidden = true;
  document.getElementById("authGate").hidden = false;
  const st = document.getElementById("authStatus");
  st.className = reason ? "status-line err" : "status-line";
  st.textContent = reason || "已锁定工作台，未解锁时不会发起后台请求。";
  setLiveStatus("locked", "已锁定");
}}

async function startSseWatch() {{
  if (!state.unlocked) return;
  stopSseWatch();
  const controller = new AbortController();
  state.sseController = controller;
  try {{
    const res = await fetch("/api/watch/stream", {{
      method: "GET",
      headers: authHeaders({{ Accept: "text/event-stream" }}),
      signal: controller.signal,
    }});
    if (res.status === 401) {{
      lockWorkspace("令牌已失效，请重新输入 Control Token 解锁。");
      return;
    }}
    if (!res.ok || !res.body) {{
      setLiveStatus("idle", "监听重连中");
      scheduleSseReconnect();
      return;
    }}
    setLiveStatus("online", "实时监听");
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    while (true) {{
      const {{ done, value }} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {{ stream: true }}).replace(/\\r\\n/g, "\\n");
      const chunks = buf.split("\\n\\n");
      buf = chunks.pop() || "";
      chunks.forEach((chunk) => handleSseChunk(chunk));
    }}
    if (state.unlocked && !controller.signal.aborted) {{
      setLiveStatus("idle", "监听重连中");
      scheduleSseReconnect();
    }}
  }} catch (err) {{
    if (controller.signal.aborted || !state.unlocked) return;
    setLiveStatus("idle", "监听重连中");
    scheduleSseReconnect();
  }}
}}

function scheduleSseReconnect() {{
  if (!state.unlocked || state.sseReconnectTimer) return;
  state.sseReconnectTimer = setTimeout(() => {{
    state.sseReconnectTimer = null;
    if (state.unlocked) startSseWatch();
  }}, 2500);
}}

function handleSseChunk(rawChunk) {{
  let eventName = "message";
  const dataLines = [];
  rawChunk.split("\\n").forEach((line) => {{
    if (!line || line.startsWith(":")) return;
    if (line.startsWith("event:")) {{
      eventName = line.slice(6).trim();
    }} else if (line.startsWith("data:")) {{
      dataLines.push(line.slice(5).trim());
    }}
  }});
  if (!dataLines.length) return;
  try {{
    const payload = JSON.parse(dataLines.join("\\n"));
    if (eventName === "ready") {{
      setLiveStatus("online", "实时监听");
    }} else if (eventName === "sessions_updated" && Array.isArray(payload.sessions)) {{
      applySessionsUpdate(payload.sessions, {{ autoOpen: false, checkActiveChange: true, fromLiveWatch: true }});
    }}
  }} catch (_e) {{}}
}}

async function loadMcpReport(force) {{
  if (!state.unlocked) return;
  if (state.mcpLoaded && !force) return;
  const seq = ++state.mcpSeq;
  const vp = document.getElementById("mcpViewport");
  vp.setAttribute("aria-busy", "true");
  try {{
    const res = await fetch("/api/mcp/html?embed=1", {{ headers: authHeaders() }});
    if (seq !== state.mcpSeq) return;
    if (res.status === 401) {{
      lockWorkspace("访问令牌无效，请重新解锁。");
      return;
    }}
    if (!res.ok) {{
      showToast("加载 MCP 审计报告失败");
      return;
    }}
    const htmlDoc = await res.text();
    if (seq !== state.mcpSeq) return;
    document.getElementById("mcpFrame").srcdoc = applyThemeToHtml(htmlDoc);
    state.mcpLoaded = true;
  }} finally {{
    if (seq === state.mcpSeq) vp.setAttribute("aria-busy", "false");
  }}
}}

function switchTab(tab) {{
  if (!state.unlocked) return;
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${{tab}}`));
  if (tab === "mcp" && !state.mcpLoaded && state.unlocked) {{
    loadMcpReport(false);
  }}
}}

document.querySelectorAll(".nav-btn").forEach((btn) => {{
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
}});

async function selectSession(id) {{
  if (!state.unlocked || !id) return;
  const sess = state.sessions.find((s) => s.id === id);
  state.activeId = id;
  state.activeSig = sessionSig(sess);
  updateDrawerSummary();
  const seq = ++state.loadSeq;
  document.getElementById("btnSarif").disabled = !id;
  document.querySelectorAll(".session-item").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
  const vp = document.getElementById("mriViewport");
  vp.setAttribute("aria-busy", "true");
  try {{
    const res = await fetch(`/api/session/${{encodeURIComponent(id)}}/html?embed=1`, {{ headers: authHeaders() }});
    if (seq !== state.loadSeq) return;
    if (res.status === 401) {{
      lockWorkspace("访问令牌无效，请重新解锁。");
      return;
    }}
    if (!res.ok) {{
      showToast("加载会话报告失败");
      return;
    }}
    const hit = res.headers.get("X-ContextMRI-Cache") || "";
    document.getElementById("cacheTag").textContent = hit === "HIT" ? "缓存命中" : hit === "MISS" ? "实时扫描" : "";
    const htmlDoc = await res.text();
    if (seq !== state.loadSeq) return;
    document.getElementById("mriFrame").srcdoc = applyThemeToHtml(htmlDoc);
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
    const label = `${{s.filename}} (${{s.source}}, ${{formatFileSize(s.size_kb, s.size_bytes)}})`;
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
  const prevScroll = listEl.scrollTop;
  const filtered = state.sessions.filter((s) =>
    !q || s.filename.toLowerCase().includes(q) || s.source.toLowerCase().includes(q)
  );
  state.filtered = filtered;
  document.getElementById("sessionCount").textContent = `共 ${{filtered.length}} / ${{state.sessions.length}} 条会话`;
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
    const sizeSpan = document.createElement("span");
    sizeSpan.className = "num";
    sizeSpan.textContent = formatFileSize(s.size_kb, s.size_bytes);
    metaDiv.append(srcSpan, sizeSpan);
    btn.append(titleDiv, metaDiv);
    btn.addEventListener("click", () => selectSession(s.id));
    listEl.appendChild(btn);
  }});
  listEl.scrollTop = prevScroll;
  updateDrawerSummary();
}}

function applySessionsUpdate(sessions, opts) {{
  const options = opts || {{}};
  state.sessions = sessions || [];
  renderSessionList();
  populateDiffSelects();
  if (options.autoOpen && state.sessions.length > 0 && !state.activeId) {{
    selectSession(state.sessions[0].id);
    return;
  }}
  if (options.checkActiveChange && state.activeId) {{
    const cur = state.sessions.find((s) => s.id === state.activeId);
    const curSig = sessionSig(cur);
    if (cur && curSig && state.activeSig && curSig !== state.activeSig) {{
      selectSession(state.activeId);
      if (options.fromLiveWatch) {{
        showToast("检测到当前会话文件变化，已同步刷新");
      }}
    }}
  }}
}}

async function loadSessions(autoOpen) {{
  if (!state.unlocked) return false;
  const res = await fetch("/api/sessions", {{ headers: authHeaders() }});
  if (res.status === 401) {{
    lockWorkspace("访问令牌无效，请核对后重试。");
    return false;
  }}
  if (!res.ok) {{
    showToast("刷新会话列表失败");
    return false;
  }}
  const data = await res.json();
  applySessionsUpdate(data.sessions || [], {{ autoOpen: !!autoOpen, checkActiveChange: !autoOpen }});
  return true;
}}

document.getElementById("sessionFilter").addEventListener("input", renderSessionList);

document.getElementById("btnRefresh").addEventListener("click", async () => {{
  if (!state.unlocked) return;
  await loadSessions(false);
  if (state.mcpLoaded) {{
    await loadMcpReport(true);
  }}
}});

document.getElementById("btnSarif").addEventListener("click", async () => {{
  if (!state.unlocked || !state.activeId) return;
  try {{
    const res = await fetch(`/api/session/${{encodeURIComponent(state.activeId)}}/sarif`, {{ headers: authHeaders() }});
    if (res.status === 401) {{
      lockWorkspace("访问令牌无效，请重新解锁。");
      return;
    }}
    if (!res.ok) {{
      showToast("导出 SARIF 失败");
      return;
    }}
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeId = String(state.activeId).replace(/[^A-Za-z0-9._-]+/g, "_");
    a.href = url;
    a.download = `${{safeId}}.sarif.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast("已导出 SARIF 2.1.0 报告");
  }} catch (_e) {{
    showToast("导出 SARIF 失败");
  }}
}});

function localizeVerdict(verdict) {{
  if (verdict === "IMPROVED") return "改善";
  if (verdict === "REGRESSION") return "回退";
  return "无变化";
}}

function cleanDiffSummary(summary) {{
  return String(summary || "")
    .replace(/^\\[(IMPROVED|REGRESSION|UNCHANGED)\\]\\s*/i, "")
    .replaceAll(" -> ", " \u2192 ")
    .replaceAll("->", "\u2192");
}}

async function copyMarkdownText(text) {{
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    try {{
      await navigator.clipboard.writeText(text);
      return true;
    }} catch (_e) {{}}
  }}
  try {{
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }} catch (_e) {{
    return false;
  }}
}}

document.getElementById("btnRunDiff").addEventListener("click", async () => {{
  if (!state.unlocked) return;
  const baseId = document.getElementById("diffBase").value;
  const candId = document.getElementById("diffCand").value;
  const outEl = document.getElementById("diffOutput");
  if (!baseId || !candId) return;
  outEl.innerHTML = "";
  const loadingDiv = document.createElement("div");
  loadingDiv.className = "diff-placeholder";
  loadingDiv.textContent = "正在计算回归对比...";
  outEl.appendChild(loadingDiv);

  const res = await fetch("/api/diff", {{
    method: "POST",
    headers: authHeaders({{ "Content-Type": "application/json" }}),
    body: JSON.stringify({{ baseline_id: baseId, candidate_id: candId }}),
  }});
  if (res.status === 401) {{
    lockWorkspace("访问令牌无效，请重新解锁。");
    return;
  }}
  if (!res.ok) {{
    outEl.innerHTML = "";
    const errDiv = document.createElement("div");
    errDiv.className = "diff-placeholder";
    errDiv.textContent = "回归对比失败，请检查所选会话后重试。";
    outEl.appendChild(errDiv);
    return;
  }}
  const payload = await res.json();
  const d = payload.diff;
  const mdText = String(payload.markdown || "");
  outEl.innerHTML = "";

  const head = document.createElement("div");
  head.className = "diff-head";
  const headMain = document.createElement("div");
  headMain.className = "diff-head-main";
  const badge = document.createElement("span");
  badge.className = `verdict-badge verdict-${{d.verdict}}`;
  badge.textContent = localizeVerdict(d.verdict);
  const sum = document.createElement("div");
  sum.className = "diff-summary num";
  sum.textContent = cleanDiffSummary(d.summary);
  headMain.append(badge, sum);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "btn";
  copyBtn.id = "btnCopyDiffMd";
  copyBtn.textContent = "复制 Markdown";
  copyBtn.addEventListener("click", async () => {{
    const ok = await copyMarkdownText(mdText);
    showToast(ok ? "已复制 Markdown 对比报告" : "复制失败，请手动选中复制");
  }});
  head.append(headMain, copyBtn);

  const strip = document.createElement("div");
  strip.className = "diff-strip";
  const metrics = [
    ["Token 变化", `${{d.tokens_delta >= 0 ? "+" : ""}}${{d.tokens_delta.toLocaleString()}} (${{d.tokens_delta_pct >= 0 ? "+" : ""}}${{d.tokens_delta_pct.toFixed(1)}}%)`],
    ["健康分", `${{d.health_before}} \u2192 ${{d.health_after}} (${{d.health_delta >= 0 ? "+" : ""}}${{d.health_delta}})`],
    ["浪费 Token 变化", `${{d.wasted_tokens_delta >= 0 ? "+" : ""}}${{d.wasted_tokens_delta.toLocaleString()}}`],
    ["新增 / 消除病灶", `+${{d.new_findings.length}} / -${{d.resolved_findings.length}}`],
  ];
  metrics.forEach(([lbl, val]) => {{
    const cell = document.createElement("div");
    cell.className = "diff-cell";
    const l = document.createElement("div");
    l.className = "lbl";
    l.textContent = lbl;
    const v = document.createElement("div");
    v.className = "val num";
    v.textContent = val;
    cell.append(l, v);
    strip.appendChild(cell);
  }});

  const mdSec = document.createElement("div");
  mdSec.className = "diff-md-section";
  const mdTitle = document.createElement("div");
  mdTitle.className = "diff-md-title";
  mdTitle.textContent = "PR Markdown 预览";
  const pre = document.createElement("pre");
  pre.className = "diff-md";
  pre.textContent = mdText.replaceAll(" -> ", " \u2192 ");
  mdSec.append(mdTitle, pre);

  outEl.append(head, strip, mdSec);
}});

async function runUploadScan() {{
  if (!state.unlocked) return;
  const raw = document.getElementById("traceInput").value.trim();
  const statusEl = document.getElementById("uploadStatus");
  if (!raw) {{
    statusEl.className = "status-line err";
    statusEl.textContent = "请先选择文件或粘贴 JSON/JSONL 会话轨迹。";
    return;
  }}
  statusEl.className = "status-line";
  statusEl.textContent = "正在本地离线扫描...";
  const model = document.getElementById("modelSelect").value;
  const qs = model ? `?model=${{encodeURIComponent(model)}}` : "";
  try {{
    const res = await fetch("/api/analyze-html" + qs, {{
      method: "POST",
      headers: authHeaders({{ "Content-Type": "text/plain; charset=utf-8" }}),
      body: raw,
    }});
    if (res.status === 401) {{
      lockWorkspace("访问令牌无效，请重新解锁。");
      return;
    }}
    if (!res.ok) {{
      statusEl.className = "status-line err";
      statusEl.textContent = `解析失败（HTTP ${{res.status}}），请确认轨迹格式为合法 JSON 或 JSONL。`;
      return;
    }}
    const htmlDoc = await res.text();
    document.getElementById("uploadEmpty").style.display = "none";
    const frame = document.getElementById("uploadFrame");
    frame.style.display = "block";
    frame.srcdoc = applyThemeToHtml(htmlDoc);
    statusEl.className = "status-line ok";
    statusEl.textContent = "交互式 MRI 体检报告已就绪。";
  }} catch (_err) {{
    statusEl.className = "status-line err";
    statusEl.textContent = "分析请求失败，请检查本地工作台连接。";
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

document.getElementById("authForm").addEventListener("submit", async (e) => {{
  e.preventDefault();
  const inp = document.getElementById("tokenInput");
  const st = document.getElementById("authStatus");
  const candidate = (inp.value || "").trim();
  if (!candidate) {{
    st.className = "status-line err";
    st.textContent = "请输入有效的 Control Token。";
    return;
  }}
  st.className = "status-line";
  st.textContent = "正在验证访问令牌...";
  try {{
    const res = await fetch("/api/sessions", {{
      headers: {{ "X-ContextMRI-Token": candidate }},
    }});
    if (res.status === 401 || res.status === 403) {{
      st.className = "status-line err";
      st.textContent = "令牌校验未通过，请核对后重试。";
      return;
    }}
    if (!res.ok) {{
      st.className = "status-line err";
      st.textContent = `服务响应异常（HTTP ${{res.status}}）。`;
      return;
    }}
    const data = await res.json();
    state.token = candidate;
    state.unlocked = true;
    inp.value = "";
    setAuthLocked(false);
    document.getElementById("authGate").hidden = true;
    document.getElementById("workspaceMain").hidden = false;
    document.getElementById("btnLock").hidden = false;
    applySessionsUpdate(data.sessions || [], {{ autoOpen: true, checkActiveChange: false }});
    startSseWatch();
    showToast("工作台已解锁");
  }} catch (_err) {{
    st.className = "status-line err";
    st.textContent = "无法连接本地服务，请稍后重试。";
  }}
}});

document.getElementById("btnLock").addEventListener("click", () => {{
  lockWorkspace("已手动锁定工作台。");
}});

// Keyboard navigation: / to focus filter, Escape to clear, j/k or Up/Down to step sessions
document.addEventListener("keydown", (e) => {{
  if (!state.unlocked) return;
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

window.addEventListener("beforeunload", () => stopSseWatch());

if (state.unlocked) {{
  setAuthLocked(false);
  loadSessions(true).then((ok) => {{
    if (ok) startSseWatch();
  }});
}} else {{
  setAuthLocked(true);
  setLiveStatus("locked", "等待解锁");
}}
</script>
</body>
</html>
"""


def _validate_upload_trace_payload(raw_text: str) -> Optional[str]:
    """Ensure upload payload is either a single JSON object (dict) or valid JSONL of JSON objects.

    Returns an error message on rejection, or None if structurally valid.
    """
    stripped = raw_text.strip()
    if not stripped:
        return "Empty request body"
    try:
        parsed_single = json.loads(stripped)
    except json.JSONDecodeError:
        # Multi-line JSONL: verify at least one non-empty line and first non-empty line is a JSON dict.
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if not lines:
            return "Invalid JSON object"
        try:
            first_obj = json.loads(lines[0])
        except json.JSONDecodeError:
            return "Invalid JSON object"
        if not isinstance(first_obj, dict):
            return "Invalid JSON object"
        return None
    if not isinstance(parsed_single, dict):
        return "Invalid JSON object"
    return None


def _make_handler(
    state: CockpitState,
    shutdown_event: threading.Event,
) -> type[BaseHTTPRequestHandler]:
    class CockpitHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            if self.request is not None:
                self.request.settimeout(SOCKET_TIMEOUT_SEC)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            frame_options: str = "DENY",
            csp: Optional[str] = None,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", frame_options)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            if csp:
                self.send_header("Content-Security-Policy", csp)
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _send_json(
            self,
            status: int,
            payload: Any,
            *,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(
                status,
                "application/json; charset=utf-8",
                raw,
                frame_options="DENY",
                extra_headers=extra_headers,
            )

        def _send_html(
            self,
            status: int,
            html_text: str,
            *,
            frame_options: str = "DENY",
            csp: str = _SHELL_CSP,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            self._send_bytes(
                status,
                "text/html; charset=utf-8",
                html_text.encode("utf-8"),
                frame_options=frame_options,
                csp=csp,
                extra_headers=extra_headers,
            )

        def _extract_request_token(self) -> Optional[str]:
            tok = (self.headers.get("X-ContextMRI-Token") or "").strip()
            if tok:
                return tok
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                bearer = auth[7:].strip()
                if bearer:
                    return bearer
            return None

        def _check_host_allowed(self) -> tuple[bool, Optional[tuple[str, int]]]:
            """Enforce loopback Host allowlist (DNS-rebinding defense) on shell and API routes."""
            effective_token = state.control_token
            raw_host = self.headers.get("Host")
            if raw_host is None:
                return True, None
            req_host_port = _parse_host_header(raw_host)
            if req_host_port is None:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden host header"})
                return False, None
            req_host, _req_port = req_host_port
            if not effective_token and req_host not in _ALLOWED_API_HOSTS:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden host header"})
                return False, None
            return True, req_host_port

        def _check_api_security(self) -> bool:
            """Enforce Host allowlist (DNS-rebinding), Sec-Fetch-Site, Origin, and constant-time control_token."""
            effective_token = state.control_token
            ok_host, req_host_port = self._check_host_allowed()
            if not ok_host:
                return False

            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-site request forbidden"})
                return False

            raw_origin = self.headers.get("Origin")
            if raw_origin is not None:
                origin_hp = _parse_origin_header(raw_origin)
                if origin_hp is None:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden origin"})
                    return False
                orig_host, orig_port = origin_hp
                if not effective_token and orig_host not in _ALLOWED_API_HOSTS:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden origin"})
                    return False
                if req_host_port is not None:
                    req_host, req_port = req_host_port
                    if orig_port != req_port or not _hosts_compatible_for_origin(orig_host, req_host):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Origin does not match host"})
                        return False
                else:
                    server_port = int(self.server.server_address[1])
                    if orig_port != server_port or orig_host not in _ALLOWED_API_HOSTS:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Origin does not match host"})
                        return False

            if effective_token is not None:
                candidate = self._extract_request_token()
                if not candidate or not hmac.compare_digest(
                    candidate.encode("utf-8"),
                    effective_token.encode("utf-8"),
                ):
                    self._send_json(
                        HTTPStatus.UNAUTHORIZED,
                        {"error": "Unauthorized", "auth_required": True},
                        extra_headers={"WWW-Authenticate": 'Bearer realm="ContextMRI"'},
                    )
                    return False

            return True

        def _handle_sse_stream(self) -> None:
            sessions, prev_sig = state.session_signature_snapshot()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.close_connection = True

            def _write_sse(chunk: str) -> bool:
                try:
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                    return False

            ready_data = json.dumps({"sessions": len(sessions), "version": COCKPIT_VERSION}, ensure_ascii=False)
            if not _write_sse(f"event: ready\ndata: {ready_data}\n\n"):
                return

            idle_ticks = 0
            while not shutdown_event.is_set():
                if shutdown_event.wait(timeout=state.sse_poll_interval):
                    break
                try:
                    sessions, sig = state.session_signature_snapshot()
                except Exception:
                    continue
                if sig != prev_sig:
                    prev_sig = sig
                    idle_ticks = 0
                    upd = json.dumps({"sessions": sessions, "count": len(sessions)}, ensure_ascii=False)
                    if not _write_sse(f"event: sessions_updated\ndata: {upd}\n\n"):
                        break
                else:
                    idle_ticks += 1
                    if idle_ticks >= 10:
                        idle_ticks = 0
                        if not _write_sse(": ping\n\n"):
                            break

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            embed = (qs.get("embed") or [""])[0] == "1"

            if path == "/" or path == "/index.html":
                ok_host, _ = self._check_host_allowed()
                if not ok_host:
                    return
                self._send_html(
                    HTTPStatus.OK,
                    render_cockpit_shell_html(auth_required=state.auth_required),
                    frame_options="DENY",
                    csp=_SHELL_CSP,
                )
                return

            if path == "/favicon.ico":
                self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"", frame_options="DENY")
                return

            if path.startswith("/api/"):
                if not self._check_api_security():
                    return

            if path == "/api/health":
                try:
                    sessions = state.refresh_sessions()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "version": COCKPIT_VERSION,
                            "cockpit_version": COCKPIT_UI_VERSION,
                            "auth_required": state.auth_required,
                            "sessions": len(sessions),
                            "cache_hits": state.cache_hits,
                            "cache_misses": state.cache_misses,
                        },
                    )
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
                return

            if path == "/api/sessions":
                try:
                    sessions = state.refresh_sessions()
                    self._send_json(HTTPStatus.OK, {"sessions": sessions})
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
                return

            if path == "/api/watch/stream":
                self._handle_sse_stream()
                return

            if path == "/api/mcp/html":
                try:
                    self._send_html(
                        HTTPStatus.OK,
                        state.render_mcp_html(embed=embed),
                        frame_options="SAMEORIGIN",
                        csp=_EMBED_HTML_CSP,
                    )
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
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
                                frame_options="SAMEORIGIN",
                                csp=_EMBED_HTML_CSP,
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
                            safe_sid = _SAFE_FILENAME_RE.sub("_", sid)[:64] or "session"
                            self._send_json(
                                HTTPStatus.OK,
                                sarif,
                                extra_headers={
                                    "Content-Disposition": f'attachment; filename="{safe_sid}.sarif.json"'
                                },
                            )
                            return
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Failed to analyze session"})
                        return
                    except Exception:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
                        return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path.startswith("/api/"):
                if not self._check_api_security():
                    return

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

            try:
                raw_bytes = self.rfile.read(content_len)
            except (TimeoutError, socket.timeout):
                self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "Request body read timed out"})
                return
            except OSError:
                return

            raw_text = raw_bytes.decode("utf-8-sig", errors="replace")

            if path == "/api/diff":
                try:
                    req_obj = json.loads(raw_text)
                except json.JSONDecodeError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON object"})
                    return
                if not isinstance(req_obj, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON object"})
                    return
                base_id = str(req_obj.get("baseline_id") or "").strip()
                cand_id = str(req_obj.get("candidate_id") or "").strip()
                if not base_id or not cand_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "baseline_id and candidate_id are required"})
                    return
                try:
                    diff_payload = state.diff_sessions(base_id, cand_id)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Failed to compare sessions"})
                    return
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
                    return
                if diff_payload is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown baseline_id or candidate_id"})
                    return
                self._send_json(HTTPStatus.OK, diff_payload)
                return

            payload_err = _validate_upload_trace_payload(raw_text)
            if payload_err is not None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": payload_err})
                return

            qs = parse_qs(parsed.query)
            model_override = (qs.get("model") or [""])[0].strip() or None

            try:
                if path == "/api/analyze-html":
                    doc = state.render_uploaded_html(raw_text, model_override=model_override, embed=True)
                    self._send_html(
                        HTTPStatus.OK,
                        doc,
                        frame_options="SAMEORIGIN",
                        csp=_EMBED_HTML_CSP,
                    )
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
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unable to parse trace payload"})
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})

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
    control_token: Optional[str] = None,
    allow_insecure_remote: bool = False,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` for the ContextMRI Zero-Trust Local Cockpit."""
    effective_token = (control_token or "").strip() or None
    if not _is_loopback_host(host) and not effective_token and not allow_insecure_remote:
        raise ValueError(
            "Refusing to bind ContextMRI Cockpit to non-loopback host without "
            "control_token or allow_insecure_remote=True"
        )
    state = CockpitState(
        extra_dirs=extra_dirs,
        include_defaults=include_defaults,
        model_name=model_name,
        redact=redact,
        mcp_fleet_override=mcp_fleet_override,
        control_token=effective_token,
    )
    shutdown_event = threading.Event()
    handler = _make_handler(state, shutdown_event)
    server = _CockpitHTTPServer((host, int(port)), handler, state=state, shutdown_event=shutdown_event)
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
    control_token: Optional[str] = None,
    allow_insecure_remote: bool = False,
) -> None:
    """Start the local ContextMRI web cockpit and serve until Ctrl+C."""
    server = create_cockpit_server(
        host=host,
        port=port,
        extra_dirs=extra_dirs,
        include_defaults=include_defaults,
        model_name=model_name,
        redact=redact,
        control_token=control_token,
        allow_insecure_remote=allow_insecure_remote,
    )
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}"
    print(f"ContextMRI v{COCKPIT_UI_VERSION} Local Cockpit running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(server, "_shutdown_event"):
            server._shutdown_event.set()
        server.server_close()
