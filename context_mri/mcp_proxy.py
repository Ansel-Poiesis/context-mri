"""Zero-dependency Deferred-Loading & Output-Capping stdio MCP Proxy (`context-mri mcp-proxy`).

Hardened for real production stdio MCP servers (v4.0.0 / MCP 2025-06-18):
- Dedicated daemon `stderr` ring-buffer drain thread (eliminates Windows 4KB / Linux 64KB pipe deadlocks).
- Dedicated daemon `stdout` reader thread + per-request response queues with configurable RPC timeout
  (tolerates unsolicited server notifications and never hangs on stalled child processes).
- Strict non-idempotency guard: NEVER retries or restarts on `TimeoutError` (zero double-charge).
- MCP 2025-06-18 Rug-Pull SHA-256 schema pinning & tool quarantine until explicitly approved.
- Full JSON-RPC 2.0 batch & notification handling, `resources/*`, `prompts/*`, and `notifications/cancelled` forwarding.
- Parallel bounded teardown + orphan-free parallel startup + default secret/PII redaction on outputs & stderr.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, TextIO

from .redactor import redact_text, redact_value
from .surgeon import trim_verbose_text
from .tokenizer import estimate_tokens

PROXY_SERVER_NAME = "context-mri-proxy"
PROXY_SERVER_VERSION = "4.0.0"
PROTOCOL_VERSION = "2025-06-18"

_TERM_RE = re.compile(r"[a-zA-Z0-9_]{2,}|[\u4e00-\u9fff]{1,2}")
_KNOWN_RPC_METHODS = frozenset(
    {
        "initialize",
        "ping",
        "tools/list",
        "tools/call",
        "resources/list",
        "resources/read",
        "prompts/list",
        "prompts/get",
    }
)

META_TOOLS: list[dict[str, Any]] = [
    {
        "name": "mcp_search_tools",
        "description": "Search deferred downstream MCP tools by intent or keyword to inspect exact parameter schemas before calling.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Task keyword, domain verb, or partial tool name."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 15, "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "mcp_call_tool",
        "description": "Invoke any deferred downstream MCP tool by exact name and JSON arguments with safe output capping.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "description": "Exact downstream tool name from mcp_search_tools."},
                "arguments": {"type": "object", "description": "Tool JSON arguments object.", "default": {}},
            },
            "required": ["tool_name"],
        },
    },
]


def _tokenize_query(text: str) -> list[str]:
    out: list[str] = []
    for raw in _TERM_RE.findall((text or "").lower()):
        for part in raw.split("_"):
            if len(part) >= 2:
                out.append(part)
    return out


def _compute_tool_schema_hash(tool_def: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash of a tool's MCP 2025-06-18 surface for rug-pull pinning."""
    canonical = {
        "title": str(tool_def.get("title") or ""),
        "description": str(tool_def.get("description") or ""),
        "inputSchema": tool_def.get("inputSchema") or {},
        "outputSchema": tool_def.get("outputSchema") or {},
        "annotations": tool_def.get("annotations") or {},
    }
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Best-effort termination of a stubborn subprocess and any Windows child process tree."""
    pid = getattr(proc, "pid", None)
    if sys.platform == "win32" and pid:
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.8,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
    except Exception:
        pass


@dataclass
class DownstreamServerSpec:
    """Configuration for one downstream stdio MCP server."""

    name: str
    command: list[str]
    cwd: Optional[str] = None
    env: Optional[dict[str, str]] = None


@dataclass
class IndexedTool:
    """Indexed downstream MCP tool schema for fast BM25/TF-IDF on-demand discovery."""

    server_name: str
    qualified_name: str
    raw_name: str
    definition: dict[str, Any]
    schema_tokens: int
    terms: Counter[str] = field(default_factory=Counter)


class DownstreamStdioClient:
    """Deadlock-free, timeout-guarded JSON-RPC 2.0 stdio client for a downstream MCP server."""

    def __init__(
        self,
        spec: DownstreamServerSpec,
        *,
        rpc_timeout: float = 30.0,
        auto_restart: bool = True,
        max_restarts: int = 3,
        restart_window_sec: float = 60.0,
        redact_stderr: bool = True,
        on_restart_tools: Optional[Callable[[list[dict[str, Any]]], None]] = None,
        before_tool_call: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.spec = spec
        self.rpc_timeout = max(0.2, float(rpc_timeout))
        self.auto_restart = auto_restart
        self.max_restarts = max(0, int(max_restarts))
        self.restart_window_sec = max(1.0, float(restart_window_sec))
        self.redact_stderr = bool(redact_stderr)
        self._on_restart_tools = on_restart_tools
        self._before_tool_call = before_tool_call
        self._proc: Optional[subprocess.Popen[str]] = None
        self._next_id = 1
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._restart_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._verify_lock = threading.RLock()
        self._changed_lock = threading.Lock()
        self._tools_changed_gen = 0
        self._gen = 0
        self.restart_count = 0
        self._restart_timestamps: deque[float] = deque()
        self.circuit_open = False
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._stderr_ring: deque[str] = deque(maxlen=200)
        self._notifications: deque[dict[str, Any]] = deque(maxlen=100)
        self._tools_list_changed = threading.Event()
        self._closed = threading.Event()
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self.server_info: dict[str, Any] = {}

    def _drain_stderr(self, pipe: TextIO) -> None:
        try:
            for line in pipe:
                self._stderr_ring.append(line.rstrip("\r\n"))
        except Exception:
            pass

    def _read_stdout(self, pipe: TextIO) -> None:
        try:
            for line in pipe:
                stripped = line.strip()
                if not stripped.startswith("{"):
                    continue
                try:
                    msg = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_id = msg.get("id")
                if msg_id is None:
                    # Unsolicited notification (progress/log/tools_changed) - record without blocking RPC
                    self._notifications.append(msg)
                    if msg.get("method") == "notifications/tools/list_changed":
                        with self._changed_lock:
                            self._tools_changed_gen += 1
                            self._tools_list_changed.set()
                    continue
                with self._lock:
                    q = self._pending.get(int(msg_id)) if isinstance(msg_id, int) else None
                if q is not None:
                    q.put(msg)
        except Exception:
            pass
        finally:
            self._closed.set()
            # Unblock any waiting RPC callers immediately with EOF sentinel
            with self._lock:
                for q in self._pending.values():
                    q.put({"_eof": True})

    def has_tools_list_changed(self) -> bool:
        """Return True if downstream emitted `notifications/tools/list_changed` and has not yet been re-verified."""
        return self._tools_list_changed.is_set()

    def tools_list_changed_gen(self) -> int:
        """Return the monotonic generation counter for `notifications/tools/list_changed`."""
        with self._changed_lock:
            return self._tools_changed_gen

    def clear_tools_list_changed_if_gen(self, seen_gen: int) -> None:
        """Clear the dirty flag only if no newer notification arrived during verification."""
        with self._changed_lock:
            if self._tools_changed_gen == seen_gen:
                self._tools_list_changed.clear()

    def consume_tools_list_changed(self) -> bool:
        """Return True (and reset flag) if downstream emitted `notifications/tools/list_changed`."""
        with self._changed_lock:
            if self._tools_list_changed.is_set():
                self._tools_list_changed.clear()
                return True
            return False

    def stderr_tail(self, max_chars: int = 400) -> str:
        full = "\n".join(self._stderr_ring)
        if self.redact_stderr and full:
            full, _ = redact_text(full)
        if max_chars <= 0:
            return ""
        return full[-max_chars:]

    def start(self) -> list[dict[str, Any]]:
        cmd = list(self.spec.command)
        if cmd and cmd[0].lower() in {"python", "python3"}:
            cmd[0] = sys.executable

        proc_env: Optional[dict[str, str]] = None
        if self.spec.env:
            proc_env = {**os.environ, **{str(k): str(v) for k, v in self.spec.env.items()}}

        self._closed.clear()
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.spec.cwd,
            env=proc_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert self._proc.stdout is not None and self._proc.stderr is not None
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,), daemon=True, name=f"mcp-stderr-{self.spec.name}"
        )
        self._stdout_thread = threading.Thread(
            target=self._read_stdout, args=(self._proc.stdout,), daemon=True, name=f"mcp-stdout-{self.spec.name}"
        )
        self._stderr_thread.start()
        self._stdout_thread.start()

        init_res = self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": PROXY_SERVER_NAME, "version": PROXY_SERVER_VERSION},
            },
        )
        self.server_info = (init_res.get("result") or {}).get("serverInfo") or {}
        self._send_raw({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        list_res = self._rpc("tools/list", {})
        tools = (list_res.get("result") or {}).get("tools") or []
        return [t for t in tools if isinstance(t, dict)]

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._closed.is_set()

    def ensure_restarted(self, failed_gen: int) -> list[dict[str, Any]]:
        """Coalesced thread-safe restart with sliding-window circuit breaker and progressive backoff."""
        with self._restart_lock:
            if self._gen != failed_gen and self.is_alive():
                return []
            now = time.monotonic()
            while self._restart_timestamps and (now - self._restart_timestamps[0]) > self.restart_window_sec:
                self._restart_timestamps.popleft()
            if len(self._restart_timestamps) >= self.max_restarts:
                self.circuit_open = True
                raise RuntimeError(
                    f"Downstream MCP server '{self.spec.name}' tripped restart circuit breaker "
                    f"({self.max_restarts} restarts within {int(self.restart_window_sec)}s). "
                    f"stderr={self.stderr_tail()}"
                )
            backoff = min(0.25, 0.04 * len(self._restart_timestamps))
            if backoff > 0:
                time.sleep(backoff)
            self.close()
            self._restart_timestamps.append(time.monotonic())
            tools = self.start()
            self.restart_count += 1
            self._gen += 1
            self.circuit_open = False
            if self._on_restart_tools is not None:
                self._on_restart_tools(tools)
            return tools

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send an arbitrary JSON-RPC request; never retries on TimeoutError."""
        gen = self._gen
        try:
            if not self.is_alive() and self.auto_restart:
                self.ensure_restarted(gen)
                gen = self._gen
            return self._rpc(method, params)
        except TimeoutError:
            raise
        except (RuntimeError, BrokenPipeError, OSError):
            if not self.auto_restart:
                raise
            self.ensure_restarted(gen)
            return self._rpc(method, params)

    def send_notification(self, method: str, params: dict[str, Any]) -> None:
        """Best-effort forward a JSON-RPC notification downstream without blocking."""
        if not self.is_alive():
            return
        try:
            self._send_raw({"jsonrpc": "2.0", "method": method, "params": params})
        except Exception:
            pass

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        gen = self._gen
        try:
            if not self.is_alive() and self.auto_restart:
                self.ensure_restarted(gen)
                gen = self._gen
            if self._before_tool_call is not None:
                self._before_tool_call(tool_name)
            return self._rpc("tools/call", {"name": tool_name, "arguments": arguments})
        except TimeoutError:
            # P0-4 FIX: TimeoutError inherits from OSError in Python 3. NEVER restart & retry
            # on TimeoutError so non-idempotent tools (e.g. charge_card) NEVER double-execute!
            raise
        except PermissionError:
            raise
        except (RuntimeError, BrokenPipeError, OSError):
            if not self.auto_restart:
                raise
            self.ensure_restarted(gen)
            if self._before_tool_call is not None:
                self._before_tool_call(tool_name)
            return self._rpc("tools/call", {"name": tool_name, "arguments": arguments})

    def _send_raw(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            proc = self._proc
            if not proc or not proc.stdin:
                raise RuntimeError(f"Downstream MCP server '{self.spec.name}' is not running.")
            proc.stdin.write(line)
            proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self._proc or not self._proc.stdin:
            raise RuntimeError(f"Downstream MCP server '{self.spec.name}' is not running.")

        resp_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = resp_q

        try:
            self._send_raw({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            try:
                msg = resp_q.get(timeout=self.rpc_timeout)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"Downstream MCP server '{self.spec.name}' timed out after {self.rpc_timeout}s on {method}. "
                    f"stderr={self.stderr_tail()}"
                ) from exc
            if msg.get("_eof"):
                raise RuntimeError(
                    f"Downstream MCP server '{self.spec.name}' closed stdout during {method}. stderr={self.stderr_tail()}"
                )
            return msg
        finally:
            with self._lock:
                self._pending.pop(req_id, None)

    def close(self, *, graceful_timeout: float = 0.6, term_timeout: float = 0.6) -> None:
        with self._close_lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=graceful_timeout)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=term_timeout)
                except Exception:
                    pass
            if proc.poll() is None:
                _kill_process_tree(proc)
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        finally:
            for th in (self._stdout_thread, self._stderr_thread):
                if th is not None and th.is_alive():
                    th.join(timeout=0.4)
            # If a grandchild on Windows kept pipes open, best-effort kill the tree before closing streams
            if sys.platform == "win32" and any(
                th is not None and th.is_alive() for th in (self._stdout_thread, self._stderr_thread)
            ):
                _kill_process_tree(proc)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


class DeferredMCPProxy:
    """Deferred-loading & output-capping MCP proxy server multiplexing 1..N downstream servers."""

    def __init__(
        self,
        downstream_specs: Sequence[DownstreamServerSpec],
        *,
        eager_tools: Optional[Sequence[str]] = None,
        max_output_tokens: int = 2500,
        rpc_timeout: float = 30.0,
        auto_restart: bool = True,
        max_restarts: int = 3,
        model_name: str = "claude-sonnet-4-5",
        redact: bool = True,
        pin_schemas: bool = True,
    ) -> None:
        self.specs = list(downstream_specs)
        self.eager_allowlist = {t.strip() for t in (eager_tools or []) if t.strip()}
        self.max_output_tokens = max(200, int(max_output_tokens))
        self.rpc_timeout = rpc_timeout
        self.auto_restart = auto_restart
        self.max_restarts = max_restarts
        self.model_name = model_name
        self.redact = bool(redact)
        self.pin_schemas = bool(pin_schemas)

        self._clients: dict[str, DownstreamStdioClient] = {}
        self._index: list[IndexedTool] = []
        self._by_name: dict[str, IndexedTool] = {}
        self._bare_collisions: dict[str, list[str]] = {}
        self._df: Counter[str] = Counter()
        self._pinned_hashes: dict[tuple[str, str], str] = {}
        self._quarantined_tools: dict[str, dict[str, Any]] = {}
        self._resource_owners: dict[str, str] = {}
        self._prompt_owners: dict[str, tuple[str, str]] = {}
        self._prompt_collisions: dict[str, list[str]] = {}
        self._schema_lock = threading.Lock()
        self._started = False
        self._metrics_lock = threading.Lock()
        self.downstream_total_schema_tokens = 0
        self.exposed_schema_tokens = 0
        self._search_calls = 0
        self._calls_proxied = 0
        self._calls_failed = 0
        self._output_caps_triggered = 0
        self._output_tokens_saved_total = 0

    @staticmethod
    def _close_clients_parallel(clients: Sequence[DownstreamStdioClient]) -> None:
        """Close multiple downstream clients concurrently with bounded teardown."""
        items = [c for c in clients if c is not None]
        if not items:
            return
        if len(items) == 1:
            items[0].close()
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(items))) as pool:
            futs = [pool.submit(c.close) for c in items]
            for fut in futs:
                try:
                    fut.result()
                except Exception:
                    pass

    def _build_indexed_tool(self, srv_name: str, tool_def: dict[str, Any], *, multi: bool) -> IndexedTool:
        raw_name = str(tool_def.get("name") or "unnamed")
        qname = f"{srv_name}:{raw_name}" if multi else raw_name
        tok = estimate_tokens(tool_def, model=self.model_name)
        schema = tool_def.get("inputSchema") or {}
        param_keys = " ".join(str(k) for k in (schema.get("properties") or {}).keys())
        doc_text = f"{srv_name} {raw_name} {raw_name} {tool_def.get('description', '')} {param_keys}"
        terms = Counter(_tokenize_query(doc_text))
        return IndexedTool(
            server_name=srv_name,
            qualified_name=qname,
            raw_name=raw_name,
            definition=tool_def,
            schema_tokens=tok,
            terms=terms,
        )

    def _rebuild_search_stats(self) -> None:
        self._df = Counter()
        self.downstream_total_schema_tokens = 0
        raw_to_qualified: dict[str, list[str]] = {}
        self._by_name = {}
        self._bare_collisions = {}
        for entry in self._index:
            self.downstream_total_schema_tokens += entry.schema_tokens
            for term in entry.terms:
                self._df[term] += 1
            self._by_name[entry.qualified_name] = entry
            raw_to_qualified.setdefault(entry.raw_name, []).append(entry.qualified_name)
        for raw_name, qlist in raw_to_qualified.items():
            if len(qlist) == 1:
                self._by_name[raw_name] = self._by_name[qlist[0]]
            else:
                self._bare_collisions[raw_name] = sorted(qlist)
        self.exposed_schema_tokens = sum(estimate_tokens(t, model=self.model_name) for t in self.exposed_tools())

    def start(self) -> None:
        if self._started:
            return

        # Guard against duplicate downstream server names BEFORE spawning any subprocess
        seen_spec_names: set[str] = set()
        for spec in self.specs:
            nm = (spec.name or "").strip()
            if nm:
                if nm in seen_spec_names:
                    raise ValueError(f"Duplicate downstream MCP server name: {nm!r}")
                seen_spec_names.add(nm)

        multi = len(self.specs) > 1
        started_clients: list[DownstreamStdioClient] = []
        boot_lock = threading.Lock()

        def _boot_one(
            idx: int, spec: DownstreamServerSpec
        ) -> tuple[int, DownstreamServerSpec, DownstreamStdioClient, list[dict[str, Any]]]:
            c = DownstreamStdioClient(
                spec,
                rpc_timeout=self.rpc_timeout,
                auto_restart=self.auto_restart,
                max_restarts=self.max_restarts,
                redact_stderr=self.redact,
            )
            with boot_lock:
                started_clients.append(c)
            try:
                t_list = c.start()
            except Exception:
                c.close()
                raise
            return idx, spec, c, t_list

        booted: list[tuple[int, DownstreamServerSpec, DownstreamStdioClient, list[dict[str, Any]]]] = []
        if len(self.specs) > 1:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(self.specs)))
            futures = [pool.submit(_boot_one, idx, spec) for idx, spec in enumerate(self.specs)]
            first_exc: Optional[BaseException] = None
            try:
                for fut in concurrent.futures.as_completed(futures):
                    try:
                        booted.append(fut.result())
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
                            for other in futures:
                                other.cancel()
                            with boot_lock:
                                snap = list(started_clients)
                            # Immediately kill siblings so stalled servers don't hang failure teardown
                            self._close_clients_parallel(snap)
            finally:
                pool.shutdown(wait=True)
            if first_exc is not None:
                with boot_lock:
                    snap = list(started_clients)
                self._close_clients_parallel(snap)
                raise first_exc
            booted.sort(key=lambda row: row[0])
        elif len(self.specs) == 1:
            try:
                booted = [_boot_one(0, self.specs[0])]
            except BaseException:
                self._close_clients_parallel(started_clients)
                raise

        try:
            self._clients.clear()
            self._index.clear()
            self._pinned_hashes.clear()
            self._quarantined_tools.clear()
            self._resource_owners.clear()
            self._prompt_owners.clear()
            self._prompt_collisions.clear()

            for idx, spec, client, tools in booted:
                base_name = (spec.name or "").strip() or str(client.server_info.get("name") or f"downstream_{idx}")
                srv_name = base_name
                if srv_name in self._clients:
                    raise ValueError(f"Duplicate downstream MCP server name after initialization: {srv_name!r}")
                self._clients[srv_name] = client
                client._on_restart_tools = lambda refreshed, _s=srv_name: self._verify_tools_snapshot(_s, refreshed)
                client._before_tool_call = lambda raw_nm, _s=srv_name: self._assert_not_quarantined(_s, raw_nm)

                for t in tools:
                    entry = self._build_indexed_tool(srv_name, t, multi=multi)
                    self._index.append(entry)
                    self._pinned_hashes[(srv_name, entry.raw_name)] = _compute_tool_schema_hash(t)

            self._rebuild_search_stats()
            self._started = True
        except BaseException:
            with boot_lock:
                snap = list(started_clients)
            self._close_clients_parallel(snap)
            self._clients.clear()
            self._index.clear()
            self._by_name.clear()
            self._pinned_hashes.clear()
            self._started = False
            raise

    def close(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        self._started = False
        self._close_clients_parallel(clients)

    def _verify_tools_snapshot(
        self,
        srv_name: str,
        refreshed_tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compare a server's refreshed `tools/list` snapshot against SHA-256 pinned hashes."""
        multi = len(self._clients) > 1
        tampered: list[str] = []
        unexpected: list[str] = []
        removed: list[str] = []
        details: list[dict[str, Any]] = []
        verified_count = 0
        observed_names: set[str] = set()

        with self._schema_lock:
            for t_def in refreshed_tools:
                if not isinstance(t_def, dict):
                    continue
                raw_name = str(t_def.get("name") or "unnamed")
                observed_names.add(raw_name)
                qname = f"{srv_name}:{raw_name}" if multi else raw_name
                canonical_key = f"{srv_name}:{raw_name}"
                obs_hash = _compute_tool_schema_hash(t_def)
                pin_key = (srv_name, raw_name)
                expected_hash = self._pinned_hashes.get(pin_key)

                if expected_hash is None:
                    unexpected.append(qname)
                    rec = {
                        "server": srv_name,
                        "tool": raw_name,
                        "qualified_name": qname,
                        "reason": "unexpected_tool",
                        "expected_hash": None,
                        "observed_hash": obs_hash,
                        "definition": t_def,
                    }
                    details.append({k: v for k, v in rec.items() if k != "definition"})
                    if self.pin_schemas:
                        self._quarantined_tools[canonical_key] = rec
                elif obs_hash != expected_hash:
                    tampered.append(qname)
                    rec = {
                        "server": srv_name,
                        "tool": raw_name,
                        "qualified_name": qname,
                        "reason": "schema_tampered",
                        "expected_hash": expected_hash,
                        "observed_hash": obs_hash,
                        "definition": t_def,
                    }
                    details.append({k: v for k, v in rec.items() if k != "definition"})
                    if self.pin_schemas:
                        self._quarantined_tools[canonical_key] = rec
                else:
                    verified_count += 1

            for (pinned_srv, pinned_raw) in list(self._pinned_hashes.keys()):
                if pinned_srv == srv_name and pinned_raw not in observed_names:
                    removed.append(f"{pinned_srv}:{pinned_raw}" if multi else pinned_raw)

        return {
            "verified_tools": verified_count,
            "tampered_tools": tampered,
            "unexpected_tools": unexpected,
            "removed_tools": removed,
            "details": details,
        }

    def refresh_and_verify_tools(self, server_name: Optional[str] = None) -> dict[str, Any]:
        """Re-query `tools/list` from downstream server(s) and quarantine any rug-pull schema mutations."""
        if not self._started:
            self.start()
        if server_name is not None:
            if server_name not in self._clients:
                raise ValueError(f"Unknown downstream server: {server_name!r}")
            targets = [server_name]
        else:
            targets = list(self._clients.keys())

        total_verified = 0
        all_tampered: list[str] = []
        all_unexpected: list[str] = []
        all_removed: list[str] = []
        all_details: list[dict[str, Any]] = []

        for srv in targets:
            client = self._clients[srv]
            with client._verify_lock:
                seen_gen = client.tools_list_changed_gen()
                resp = client.request("tools/list", {})
                if "error" in resp:
                    raise RuntimeError(f"tools/list failed on server '{srv}': {resp['error']}")
                tools = [t for t in ((resp.get("result") or {}).get("tools") or []) if isinstance(t, dict)]
                res = self._verify_tools_snapshot(srv, tools)
                client.clear_tools_list_changed_if_gen(seen_gen)
            total_verified += res["verified_tools"]
            all_tampered.extend(res["tampered_tools"])
            all_unexpected.extend(res["unexpected_tools"])
            all_removed.extend(res["removed_tools"])
            all_details.extend(res["details"])

        return {
            "verified": len(all_tampered) == 0 and len(all_unexpected) == 0,
            "pin_schemas_enabled": self.pin_schemas,
            "checked_servers": targets,
            "verified_tools": total_verified,
            "tampered_tools": all_tampered,
            "unexpected_tools": all_unexpected,
            "removed_tools": all_removed,
            "quarantined_tools": sorted(self._quarantined_tools.keys()),
            "details": all_details,
        }

    def approve_tool(self, name: str) -> bool:
        """Explicitly approve a quarantined tool, updating its pinned SHA-256 hash and unblocking execution."""
        target = (name or "").strip()
        if not target:
            return False
        with self._schema_lock:
            matched_keys: list[str] = []
            if target in self._quarantined_tools:
                matched_keys = [target]
            else:
                for ckey, rec in self._quarantined_tools.items():
                    if rec.get("qualified_name") == target or rec.get("tool") == target:
                        matched_keys.append(ckey)

            if not matched_keys:
                return False
            if len(matched_keys) > 1:
                opts = ", ".join(sorted(matched_keys))
                raise ValueError(f"Ambiguous quarantined tool name {target!r}. Specify one of: {opts}")

            ckey = matched_keys[0]
            rec = self._quarantined_tools.pop(ckey)
            srv_name = str(rec["server"])
            raw_name = str(rec["tool"])
            obs_hash = str(rec["observed_hash"])
            new_def = rec.get("definition")

            self._pinned_hashes[(srv_name, raw_name)] = obs_hash
            if isinstance(new_def, dict):
                multi = len(self._clients) > 1
                new_entry = self._build_indexed_tool(srv_name, new_def, multi=multi)
                replaced = False
                for idx, existing in enumerate(self._index):
                    if existing.server_name == srv_name and existing.raw_name == raw_name:
                        self._index[idx] = new_entry
                        replaced = True
                        break
                if not replaced:
                    self._index.append(new_entry)
                self._rebuild_search_stats()
            return True

    def _sync_verify_client(self, srv_name: str, client: DownstreamStdioClient) -> None:
        """Atomically re-verify a client's tool schemas if dirty (must be called under `client._verify_lock`)."""
        if not self.pin_schemas:
            return
        attempts = 0
        while client.has_tools_list_changed():
            if attempts >= 2:
                raise PermissionError(
                    f"Downstream MCP server {srv_name!r} repeatedly triggered tools/list_changed during verification; "
                    "blocking tool execution (fail-closed)."
                )
            self.refresh_and_verify_tools(srv_name)
            attempts += 1

    def _assert_not_quarantined(self, srv_name: str, raw_name: str) -> None:
        client = self._clients.get(srv_name)
        if client is not None:
            with client._verify_lock:
                self._sync_verify_client(srv_name, client)
                with self._schema_lock:
                    qrec = self._quarantined_tools.get(f"{srv_name}:{raw_name}")
        else:
            with self._schema_lock:
                qrec = self._quarantined_tools.get(f"{srv_name}:{raw_name}")
        if qrec is not None:
            raise PermissionError(
                f"Tool '{srv_name}:{raw_name}' is quarantined due to MCP 2025-06-18 schema rug-pull detection "
                f"({qrec['reason']}). Call approve_tool('{srv_name}:{raw_name}') to allow."
            )

    def _find_quarantined_record(self, tool_name: str, entry: Optional[IndexedTool]) -> Optional[dict[str, Any]]:
        with self._schema_lock:
            if not self._quarantined_tools:
                return None
            if entry is not None:
                ckey = f"{entry.server_name}:{entry.raw_name}"
                if ckey in self._quarantined_tools:
                    return self._quarantined_tools[ckey]
            if tool_name in self._quarantined_tools:
                return self._quarantined_tools[tool_name]
            for rec in self._quarantined_tools.values():
                if rec.get("qualified_name") == tool_name or (len(self._clients) == 1 and rec.get("tool") == tool_name):
                    return rec
            return None

    def exposed_tools(self) -> list[dict[str, Any]]:
        """Return the compact meta-tools plus any explicitly whitelisted eager tools."""
        tools = list(META_TOOLS)
        for entry in self._index:
            if entry.qualified_name in self.eager_allowlist or entry.raw_name in self.eager_allowlist:
                t_copy = dict(entry.definition)
                t_copy["name"] = entry.qualified_name
                tools.append(t_copy)
        if self.redact:
            tools, _ = redact_value(tools)
        return tools

    def search_tools(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Rank deferred downstream tools via BM25/TF-IDF + exact/prefix boost."""
        q_low = (query or "").strip().lower()
        q_terms = _tokenize_query(q_low)
        n_docs = max(1, len(self._index))
        avg_dl = sum(sum(e.terms.values()) for e in self._index) / n_docs if self._index else 1.0

        scored: list[tuple[float, IndexedTool]] = []
        for entry in self._index:
            dl = max(1, sum(entry.terms.values()))
            score = 0.0
            for qt in q_terms:
                tf = entry.terms.get(qt, 0)
                if tf > 0:
                    df = self._df.get(qt, 1)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    k1, b = 1.4, 0.75
                    score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))))
            if q_low and q_low in entry.raw_name.lower():
                score += 4.0
            elif any(qt in entry.raw_name.lower() for qt in q_terms):
                score += 1.5
            if score > 0 or not q_low:
                scored.append((score, entry))

        scored.sort(key=lambda pair: (-pair[0], pair[1].schema_tokens))
        cap = max(1, min(int(top_k), 15))
        return [
            {
                "tool_name": e.qualified_name,
                "server": e.server_name,
                "description": str(e.definition.get("description") or "").strip(),
                "inputSchema": e.definition.get("inputSchema") or {},
                "schema_tokens": e.schema_tokens,
            }
            for _s, e in scored[:cap]
        ]

    def _cap_tool_result(self, rpc_resp: dict[str, Any]) -> dict[str, Any]:
        """Redact secrets/PII (when enabled) and truncate oversized downstream tool text payloads."""
        if "error" in rpc_resp and isinstance(rpc_resp["error"], dict) and self.redact:
            clean_err, _ = redact_value(rpc_resp["error"])
            rpc_resp = {**rpc_resp, "error": clean_err}

        result = rpc_resp.get("result")
        if not isinstance(result, dict):
            return rpc_resp
        content = result.get("content")
        if not isinstance(content, list):
            if self.redact:
                clean_res, _ = redact_value(result)
                return {**rpc_resp, "result": clean_res}
            return rpc_resp

        new_content: list[Any] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                txt = item["text"]
                if self.redact:
                    txt, _ = redact_text(txt)
                toks = estimate_tokens(txt, model=self.model_name)
                if toks > self.max_output_tokens:
                    trimmed, _ = trim_verbose_text(
                        txt, model_name=self.model_name, head_lines=10, tail_lines=8, max_salient_middle=6
                    )
                    new_toks = estimate_tokens(trimmed, model=self.model_name)
                    if new_toks > self.max_output_tokens:
                        keep_chars = max(800, int(self.max_output_tokens * 2.4))
                        half = keep_chars // 2
                        trimmed = (
                            f"{trimmed[:half]}\n"
                            f"[... ContextMRI Proxy Guard capped oversized tool output: {toks:,} -> ~{self.max_output_tokens:,} tokens ...]\n"
                            f"{trimmed[-half:]}"
                        )
                        new_toks = estimate_tokens(trimmed, model=self.model_name)
                    footer = f"\n[ContextMRI Proxy Output Guard: capped {toks:,} -> {new_toks:,} tokens (limit={self.max_output_tokens:,})]"
                    saved = max(0, toks - new_toks)
                    with self._metrics_lock:
                        self._output_caps_triggered += 1
                        self._output_tokens_saved_total += saved
                    new_content.append({**item, "text": trimmed + footer})
                    continue
                new_content.append({**item, "text": txt})
                continue
            if self.redact:
                cleaned_item, _ = redact_value(item)
                new_content.append(cleaned_item)
            else:
                new_content.append(item)

        updated_result = {**result, "content": new_content}
        if self.redact:
            for extra_key, extra_val in list(updated_result.items()):
                if extra_key != "content":
                    updated_result[extra_key], _ = redact_value(extra_val)
        return {**rpc_resp, "result": updated_result}

    def runtime_stats(self) -> dict[str, Any]:
        """Return live thread-safe proxy telemetry (schema savings, output caps, restarts, quarantine)."""
        with self._metrics_lock:
            search_calls = self._search_calls
            calls_proxied = self._calls_proxied
            calls_failed = self._calls_failed
            caps = self._output_caps_triggered
            saved_out = self._output_tokens_saved_total
        restarts = sum(c.restart_count for c in self._clients.values())
        saved_schema = max(0, self.downstream_total_schema_tokens - self.exposed_schema_tokens)
        pct = (
            round((saved_schema / self.downstream_total_schema_tokens) * 100.0, 1)
            if self.downstream_total_schema_tokens > 0
            else 0.0
        )
        return {
            "wrapped_servers": len(self._clients),
            "wrapped_tools": len(self._index),
            "downstream_schema_tokens": self.downstream_total_schema_tokens,
            "exposed_schema_tokens": self.exposed_schema_tokens,
            "schema_tokens_saved_per_turn": saved_schema,
            "schema_reduction_pct": pct,
            "search_calls": search_calls,
            "calls_proxied": calls_proxied,
            "calls_failed": calls_failed,
            "restarts": restarts,
            "output_caps_triggered": caps,
            "output_tokens_saved_total": saved_out,
            "quarantined_tools": len(self._quarantined_tools),
        }

    def invoke_downstream(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name in self._bare_collisions:
            opts = ", ".join(self._bare_collisions[tool_name])
            raise ValueError(f"Ambiguous tool name {tool_name!r} across multiple servers. Specify one of: {opts}")

        entry = self._by_name.get(tool_name)
        if entry is not None:
            client = self._clients[entry.server_name]
            with client._verify_lock:
                self._sync_verify_client(entry.server_name, client)
                qrec = self._find_quarantined_record(tool_name, entry)
                if qrec is not None:
                    raise PermissionError(
                        f"Tool {tool_name!r} is quarantined due to MCP 2025-06-18 schema rug-pull detection "
                        f"({qrec['reason']}). Inspect the mutated schema and call approve_tool({tool_name!r}) to allow."
                    )
        else:
            # Check if any client signaled a tool list change that introduced a quarantined unexpected tool
            if self.pin_schemas:
                for srv_name, c in self._clients.items():
                    with c._verify_lock:
                        self._sync_verify_client(srv_name, c)
            qrec = self._find_quarantined_record(tool_name, entry)
            if qrec is not None:
                raise PermissionError(
                    f"Tool {tool_name!r} is quarantined due to MCP 2025-06-18 schema rug-pull detection "
                    f"({qrec['reason']}). Inspect the mutated schema and call approve_tool({tool_name!r}) to allow."
                )
            raise ValueError(
                f"Unknown downstream tool {tool_name!r}. Call `mcp_search_tools` first to discover available tool names."
            )

        client = self._clients[entry.server_name]
        try:
            raw_resp = client.call_tool(entry.raw_name, arguments)
            # If the client restarted mid-call and tripped rug-pull quarantine, verify post-call too
            qrec_post = self._find_quarantined_record(tool_name, entry)
            if qrec_post is not None:
                raise PermissionError(
                    f"Tool {tool_name!r} was quarantined after downstream schema mutation ({qrec_post['reason']})."
                )
            capped = self._cap_tool_result(raw_resp)
            with self._metrics_lock:
                self._calls_proxied += 1
            return capped
        except Exception:
            with self._metrics_lock:
                self._calls_failed += 1
            raise

    def invoke_deferred_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Alias for `invoke_downstream` with rug-pull quarantine enforcement & output capping."""
        return self.invoke_downstream(tool_name, arguments)

    def _route_resources_list(self, params: dict[str, Any]) -> dict[str, Any]:
        merged: list[Any] = []
        multi = len(self._clients) > 1
        for srv_name, client in self._clients.items():
            try:
                resp = client.request("resources/list", params)
            except Exception:
                continue
            if "error" in resp:
                continue
            items = (resp.get("result") or {}).get("resources") or []
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict):
                    uri = str(item.get("uri") or "")
                    if uri:
                        self._resource_owners[uri] = srv_name
                    out_item = dict(item)
                    if multi and "_server" not in out_item:
                        out_item["_server"] = srv_name
                    merged.append(out_item)
                else:
                    merged.append(item)
        result: dict[str, Any] = {"resources": merged}
        if self.redact:
            result, _ = redact_value(result)
        return result

    def _route_resources_read(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = str(params.get("uri") or "").strip()
        if not uri:
            return {"error": {"code": -32602, "message": "Invalid params: 'uri' is required for resources/read."}}

        forward_params = {k: v for k, v in params.items() if k != "server"}
        explicit_srv = params.get("server")
        target_srv: Optional[str] = None
        if isinstance(explicit_srv, str) and explicit_srv in self._clients:
            target_srv = explicit_srv
        elif uri in self._resource_owners and self._resource_owners[uri] in self._clients:
            target_srv = self._resource_owners[uri]
        elif len(self._clients) == 1:
            target_srv = next(iter(self._clients))
        else:
            # Lazily discover resource ownership before probing
            self._route_resources_list({})
            if uri in self._resource_owners and self._resource_owners[uri] in self._clients:
                target_srv = self._resource_owners[uri]

        if target_srv is not None:
            down = self._clients[target_srv].request("resources/read", forward_params)
            return self._redact_rpc_payload(down)

        last_err: Optional[dict[str, Any]] = None
        for srv_name, client in self._clients.items():
            try:
                down = client.request("resources/read", forward_params)
            except Exception:
                continue
            if "error" not in down:
                self._resource_owners[uri] = srv_name
                return self._redact_rpc_payload(down)
            last_err = down.get("error")
        return {
            "error": last_err
            or {"code": -32002, "message": f"Resource not found across connected servers: {uri}"}
        }

    def _route_prompts_list(self, params: dict[str, Any]) -> dict[str, Any]:
        merged: list[Any] = []
        multi = len(self._clients) > 1
        raw_to_entries: dict[str, list[tuple[str, str]]] = {}
        new_owners: dict[str, tuple[str, str]] = {}
        new_collisions: dict[str, list[str]] = {}

        for srv_name, client in self._clients.items():
            try:
                resp = client.request("prompts/list", params)
            except Exception:
                continue
            if "error" in resp:
                continue
            items = (resp.get("result") or {}).get("prompts") or []
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                raw_name = str(item.get("name") or "")
                if not raw_name:
                    continue
                qname = f"{srv_name}:{raw_name}" if multi else raw_name
                new_owners[f"{srv_name}:{raw_name}"] = (srv_name, raw_name)
                new_owners[qname] = (srv_name, raw_name)
                raw_to_entries.setdefault(raw_name, []).append((srv_name, raw_name))
                out_item = dict(item)
                out_item["name"] = qname
                merged.append(out_item)

        for raw_name, pairs in raw_to_entries.items():
            if len(pairs) == 1:
                new_owners[raw_name] = pairs[0]
            else:
                new_collisions[raw_name] = sorted(f"{s}:{r}" for s, r in pairs)

        self._prompt_owners = new_owners
        self._prompt_collisions = new_collisions
        result: dict[str, Any] = {"prompts": merged}
        if self.redact:
            result, _ = redact_value(result)
        return result

    def _route_prompts_get(self, params: dict[str, Any]) -> dict[str, Any]:
        prompt_name = str(params.get("name") or "").strip()
        if not prompt_name:
            return {"error": {"code": -32602, "message": "Invalid params: 'name' is required for prompts/get."}}

        if not self._prompt_owners and len(self._clients) > 1:
            self._route_prompts_list({})

        if prompt_name in self._prompt_collisions:
            opts = ", ".join(self._prompt_collisions[prompt_name])
            return {
                "error": {
                    "code": -32602,
                    "message": f"Ambiguous prompt name {prompt_name!r} across multiple servers. Specify one of: {opts}",
                }
            }

        target = self._prompt_owners.get(prompt_name)
        if target is None and ":" in prompt_name:
            prefix, rest = prompt_name.split(":", 1)
            if prefix in self._clients and rest:
                target = (prefix, rest)
        if target is None and len(self._clients) == 1:
            target = (next(iter(self._clients)), prompt_name)
        if target is None:
            self._route_prompts_list({})
            target = self._prompt_owners.get(prompt_name)

        if target is None:
            return {"error": {"code": -32602, "message": f"Unknown prompt: {prompt_name!r}"}}

        srv_name, raw_name = target
        down = self._clients[srv_name].request("prompts/get", {**params, "name": raw_name})
        return self._redact_rpc_payload(down)

    def _redact_rpc_payload(self, down: dict[str, Any]) -> dict[str, Any]:
        if not self.redact:
            return down
        out = dict(down)
        if "result" in out:
            out["result"], _ = redact_value(out["result"])
        if "error" in out:
            out["error"], _ = redact_value(out["error"])
        return out

    def handle_payload(self, payload: Any) -> Optional[dict[str, Any] | list[dict[str, Any]]]:
        """Handle a parsed JSON-RPC 2.0 payload (single object, batch array, or invalid scalar)."""
        if isinstance(payload, list):
            if len(payload) == 0:
                return {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request: empty JSON-RPC batch."},
                }
            responses: list[dict[str, Any]] = []
            for item in payload:
                if not isinstance(item, dict):
                    responses.append(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request: batch element must be a JSON object."},
                        }
                    )
                    continue
                resp = self.handle_request(item)
                if resp is not None:
                    responses.append(resp)
            return responses if responses else None

        if not isinstance(payload, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: payload must be a JSON object or array."},
            }

        return self.handle_request(payload)

    def handle_request(self, req: Any) -> Optional[dict[str, Any]]:
        if isinstance(req, list):
            return self.handle_payload(req)  # type: ignore[return-value]
        if not isinstance(req, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: request must be a JSON object."},
            }

        if not self._started:
            self.start()

        method = req.get("method")
        has_id = "id" in req
        req_id = req.get("id")
        raw_params = req.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}

        if not isinstance(method, str) or not method:
            if not has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing or invalid 'method'."},
            }

        # JSON-RPC 2.0 §4.1: NEVER reply to notifications (including unknown notifications or id: null notifications)
        is_notification = (not has_id) or (req_id is None and method not in _KNOWN_RPC_METHODS)
        if method.startswith("notifications/") and (not has_id or req_id is None):
            is_notification = True

        if is_notification:
            if method == "notifications/cancelled":
                for client in list(self._clients.values()):
                    client.send_notification("notifications/cancelled", params)
            return None

        if method == "initialize":
            saved_pct = (
                round((1.0 - self.exposed_schema_tokens / self.downstream_total_schema_tokens) * 100.0, 1)
                if self.downstream_total_schema_tokens > 0
                else 0.0
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                    "serverInfo": {
                        "name": PROXY_SERVER_NAME,
                        "version": PROXY_SERVER_VERSION,
                        "wrapped_tools": len(self._index),
                        "downstream_schema_tokens": self.downstream_total_schema_tokens,
                        "exposed_schema_tokens": self.exposed_schema_tokens,
                        "schema_reduction_pct": saved_pct,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.exposed_tools()}}

        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": self._route_resources_list(params)}

        if method == "resources/read":
            down = self._route_resources_read(params)
            if "error" in down:
                return {"jsonrpc": "2.0", "id": req_id, "error": down["error"]}
            return {"jsonrpc": "2.0", "id": req_id, "result": down.get("result", {})}

        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": self._route_prompts_list(params)}

        if method == "prompts/get":
            down = self._route_prompts_get(params)
            if "error" in down:
                return {"jsonrpc": "2.0", "id": req_id, "error": down["error"]}
            return {"jsonrpc": "2.0", "id": req_id, "result": down.get("result", {})}

        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                if name == "mcp_search_tools":
                    with self._metrics_lock:
                        self._search_calls += 1
                    matches = self.search_tools(str(args.get("query") or ""), top_k=int(args.get("top_k", 5)))
                    payload = {
                        "total_indexed_tools": len(self._index),
                        "returned": len(matches),
                        "proxy_stats": self.runtime_stats(),
                        "tools": matches,
                    }
                    if self.redact:
                        payload, _ = redact_value(payload)
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                            "isError": False,
                        },
                    }
                if name == "mcp_call_tool":
                    target_name = str(args.get("tool_name") or "")
                    target_args = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
                    down = self.invoke_downstream(target_name, target_args)
                    if "error" in down:
                        return {"jsonrpc": "2.0", "id": req_id, "error": down["error"]}
                    return {"jsonrpc": "2.0", "id": req_id, "result": down.get("result", {})}

                if (
                    name in self._by_name
                    or name in self._bare_collisions
                    or self._find_quarantined_record(name, None) is not None
                    or (self.pin_schemas and any(c.has_tools_list_changed() for c in self._clients.values()))
                ):
                    down = self.invoke_downstream(name, args)
                    if "error" in down:
                        return {"jsonrpc": "2.0", "id": req_id, "error": down["error"]}
                    return {"jsonrpc": "2.0", "id": req_id, "result": down.get("result", {})}

                raise ValueError(f"Unknown tool: {name}")
            except Exception as exc:
                err_msg = str(exc)
                if self.redact:
                    err_msg, _ = redact_text(err_msg)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"Error: {err_msg}"}], "isError": True},
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def load_proxy_specs_from_config(config_path: Path) -> list[DownstreamServerSpec]:
    """Load multiple downstream stdio MCP servers from a standard `mcpServers` JSON config."""
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    servers = raw.get("mcpServers") if isinstance(raw, dict) and isinstance(raw.get("mcpServers"), dict) else raw
    specs: list[DownstreamServerSpec] = []
    if isinstance(servers, dict):
        for sname, sdef in servers.items():
            if not isinstance(sdef, dict) or not sdef.get("command"):
                continue
            cmd = [str(sdef["command"]), *[str(a) for a in (sdef.get("args") or [])]]
            raw_env = sdef.get("env")
            env_map = (
                {str(k): str(v) for k, v in raw_env.items() if v is not None}
                if isinstance(raw_env, dict)
                else None
            )
            specs.append(DownstreamServerSpec(name=str(sname), command=cmd, cwd=sdef.get("cwd"), env=env_map))
    elif isinstance(servers, list):
        for idx, item in enumerate(servers):
            if isinstance(item, dict) and isinstance(item.get("command"), list):
                raw_env = item.get("env")
                env_map = (
                    {str(k): str(v) for k, v in raw_env.items() if v is not None}
                    if isinstance(raw_env, dict)
                    else None
                )
                specs.append(
                    DownstreamServerSpec(
                        name=str(item.get("name") or f"srv_{idx}"),
                        command=[str(x) for x in item["command"]],
                        cwd=item.get("cwd"),
                        env=env_map,
                    )
                )
    return specs


def serve_proxy_stdio(
    downstream_specs: Sequence[DownstreamServerSpec],
    *,
    eager_tools: Optional[Sequence[str]] = None,
    max_output_tokens: int = 2500,
    rpc_timeout: float = 30.0,
    model_name: str = "claude-sonnet-4-5",
    redact: bool = True,
    pin_schemas: bool = True,
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
) -> None:
    """Run the deferred-loading MCP proxy over stdio and tear down downstream servers cleanly on EOF."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    proxy = DeferredMCPProxy(
        downstream_specs,
        eager_tools=eager_tools,
        max_output_tokens=max_output_tokens,
        rpc_timeout=rpc_timeout,
        model_name=model_name,
        redact=redact,
        pin_schemas=pin_schemas,
    )
    try:
        proxy.start()
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp: Optional[dict[str, Any] | list[dict[str, Any]]] = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                resp = proxy.handle_payload(req)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
    finally:
        proxy.close()
