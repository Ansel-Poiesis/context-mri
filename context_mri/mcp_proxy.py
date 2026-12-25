"""Zero-dependency Deferred-Loading & Output-Capping stdio MCP Proxy (`context-mri mcp-proxy`).

Hardened for real production stdio MCP servers:
- Dedicated daemon `stderr` ring-buffer drain thread (eliminates Windows 4KB / Linux 64KB pipe deadlocks).
- Dedicated daemon `stdout` reader thread + per-request response queues with configurable RPC timeout
  (tolerates unsolicited server notifications and never hangs on stalled child processes).
- Multi-server ambiguous bare tool name guard (forces explicit `server:tool` disambiguation).
- Automatic head+salient+tail output capping (`max_output_tokens`) on oversized downstream tool replies.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import queue
import re
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, TextIO

from .surgeon import trim_verbose_text
from .tokenizer import estimate_tokens

PROXY_SERVER_NAME = "context-mri-proxy"
PROXY_SERVER_VERSION = "3.1.0"
PROTOCOL_VERSION = "2024-11-05"

_TERM_RE = re.compile(r"[a-zA-Z0-9_]{2,}|[\u4e00-\u9fff]{1,2}")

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


@dataclass
class DownstreamServerSpec:
    """Configuration for one downstream stdio MCP server."""

    name: str
    command: list[str]
    cwd: Optional[str] = None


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
    ) -> None:
        self.spec = spec
        self.rpc_timeout = max(1.0, float(rpc_timeout))
        self.auto_restart = auto_restart
        self.max_restarts = max(0, int(max_restarts))
        self.restart_window_sec = max(1.0, float(restart_window_sec))
        self._proc: Optional[subprocess.Popen[str]] = None
        self._next_id = 1
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._restart_lock = threading.Lock()
        self._gen = 0
        self.restart_count = 0
        self._restart_timestamps: deque[float] = deque()
        self.circuit_open = False
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._stderr_ring: deque[str] = deque(maxlen=200)
        self._notifications: deque[dict[str, Any]] = deque(maxlen=100)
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
                    # Unsolicited notification (progress/log) - record without blocking RPC
                    self._notifications.append(msg)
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

    def stderr_tail(self, max_chars: int = 400) -> str:
        return "\n".join(self._stderr_ring)[-max_chars:]

    def start(self) -> list[dict[str, Any]]:
        cmd = list(self.spec.command)
        if cmd and cmd[0].lower() in {"python", "python3"}:
            cmd[0] = sys.executable

        self._closed.clear()
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.spec.cwd,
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
            return tools

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        gen = self._gen
        try:
            if not self.is_alive() and self.auto_restart:
                self.ensure_restarted(gen)
                gen = self._gen
            return self._rpc("tools/call", {"name": tool_name, "arguments": arguments})
        except (RuntimeError, BrokenPipeError, OSError):
            if not self.auto_restart:
                raise
            self.ensure_restarted(gen)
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

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        finally:
            for th in (self._stdout_thread, self._stderr_thread):
                if th is not None and th.is_alive():
                    th.join(timeout=1.0)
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
    ) -> None:
        self.specs = list(downstream_specs)
        self.eager_allowlist = {t.strip() for t in (eager_tools or []) if t.strip()}
        self.max_output_tokens = max(200, int(max_output_tokens))
        self.rpc_timeout = rpc_timeout
        self.auto_restart = auto_restart
        self.max_restarts = max_restarts
        self.model_name = model_name

        self._clients: dict[str, DownstreamStdioClient] = {}
        self._index: list[IndexedTool] = []
        self._by_name: dict[str, IndexedTool] = {}
        self._bare_collisions: dict[str, list[str]] = {}
        self._df: Counter[str] = Counter()
        self._started = False
        self._metrics_lock = threading.Lock()
        self.downstream_total_schema_tokens = 0
        self.exposed_schema_tokens = 0
        self._search_calls = 0
        self._calls_proxied = 0
        self._calls_failed = 0
        self._output_caps_triggered = 0
        self._output_tokens_saved_total = 0

    def start(self) -> None:
        if self._started:
            return
        multi = len(self.specs) > 1
        raw_to_qualified: dict[str, list[str]] = {}

        def _boot_one(spec: DownstreamServerSpec) -> tuple[DownstreamServerSpec, DownstreamStdioClient, list[dict[str, Any]]]:
            c = DownstreamStdioClient(
                spec,
                rpc_timeout=self.rpc_timeout,
                auto_restart=self.auto_restart,
                max_restarts=self.max_restarts,
            )
            try:
                t_list = c.start()
            except Exception:
                c.close()
                raise
            return spec, c, t_list

        booted: list[tuple[DownstreamServerSpec, DownstreamStdioClient, list[dict[str, Any]]]] = []
        try:
            if len(self.specs) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(self.specs))) as pool:
                    booted = list(pool.map(_boot_one, self.specs))
            else:
                booted = [_boot_one(spec) for spec in self.specs]
        except Exception:
            for _sp, c, _tl in booted:
                c.close()
            raise

        for spec, client, tools in booted:
            srv_name = spec.name or str(client.server_info.get("name") or "downstream")
            self._clients[srv_name] = client

            for t in tools:
                raw_name = str(t.get("name") or "unnamed")
                qname = f"{srv_name}:{raw_name}" if multi else raw_name

                tok = estimate_tokens(t, model=self.model_name)
                self.downstream_total_schema_tokens += tok

                schema = t.get("inputSchema") or {}
                param_keys = " ".join(str(k) for k in (schema.get("properties") or {}).keys())
                doc_text = f"{srv_name} {raw_name} {raw_name} {t.get('description', '')} {param_keys}"
                terms = Counter(_tokenize_query(doc_text))
                for term in terms:
                    self._df[term] += 1

                entry = IndexedTool(
                    server_name=srv_name,
                    qualified_name=qname,
                    raw_name=raw_name,
                    definition=t,
                    schema_tokens=tok,
                    terms=terms,
                )
                self._index.append(entry)
                self._by_name[qname] = entry
                raw_to_qualified.setdefault(raw_name, []).append(qname)

        # Register unambiguous bare aliases; flag colliding bare names explicitly
        for raw_name, qlist in raw_to_qualified.items():
            if len(qlist) == 1:
                self._by_name[raw_name] = self._by_name[qlist[0]]
            else:
                self._bare_collisions[raw_name] = sorted(qlist)

        self.exposed_schema_tokens = sum(estimate_tokens(t, model=self.model_name) for t in self.exposed_tools())
        self._started = True

    def close(self) -> None:
        for c in self._clients.values():
            c.close()
        self._clients.clear()
        self._started = False

    def exposed_tools(self) -> list[dict[str, Any]]:
        """Return the compact meta-tools plus any explicitly whitelisted eager tools."""
        tools = list(META_TOOLS)
        for entry in self._index:
            if entry.qualified_name in self.eager_allowlist or entry.raw_name in self.eager_allowlist:
                t_copy = dict(entry.definition)
                t_copy["name"] = entry.qualified_name
                tools.append(t_copy)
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
        """Truncate oversized downstream tool text payloads while preserving head, salient lines, and tail."""
        result = rpc_resp.get("result")
        if not isinstance(result, dict):
            return rpc_resp
        content = result.get("content")
        if not isinstance(content, list):
            return rpc_resp

        new_content: list[Any] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                txt = item["text"]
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
            new_content.append(item)

        return {**rpc_resp, "result": {**result, "content": new_content}}

    def runtime_stats(self) -> dict[str, Any]:
        """Return live thread-safe proxy telemetry (schema savings, output caps, restarts)."""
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
        }

    def invoke_downstream(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name in self._bare_collisions:
            opts = ", ".join(self._bare_collisions[tool_name])
            raise ValueError(f"Ambiguous tool name {tool_name!r} across multiple servers. Specify one of: {opts}")
        entry = self._by_name.get(tool_name)
        if entry is None:
            raise ValueError(
                f"Unknown downstream tool {tool_name!r}. Call `mcp_search_tools` first to discover available tool names."
            )
        client = self._clients[entry.server_name]
        try:
            raw_resp = client.call_tool(entry.raw_name, arguments)
            capped = self._cap_tool_result(raw_resp)
            with self._metrics_lock:
                self._calls_proxied += 1
            return capped
        except Exception:
            with self._metrics_lock:
                self._calls_failed += 1
            raise

    def handle_request(self, req: dict[str, Any]) -> Optional[dict[str, Any]]:
        if not self._started:
            self.start()

        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if req_id is None and method in {"notifications/initialized", "notifications/cancelled"}:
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
                    "capabilities": {"tools": {}},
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

        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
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

                if name in self._by_name or name in self._bare_collisions:
                    down = self.invoke_downstream(name, args if isinstance(args, dict) else {})
                    if "error" in down:
                        return {"jsonrpc": "2.0", "id": req_id, "error": down["error"]}
                    return {"jsonrpc": "2.0", "id": req_id, "result": down.get("result", {})}

                raise ValueError(f"Unknown tool: {name}")
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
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
            specs.append(DownstreamServerSpec(name=str(sname), command=cmd, cwd=sdef.get("cwd")))
    elif isinstance(servers, list):
        for idx, item in enumerate(servers):
            if isinstance(item, dict) and isinstance(item.get("command"), list):
                specs.append(
                    DownstreamServerSpec(
                        name=str(item.get("name") or f"srv_{idx}"),
                        command=[str(x) for x in item["command"]],
                        cwd=item.get("cwd"),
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
                resp: Optional[dict[str, Any]] = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                resp = proxy.handle_request(req)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
    finally:
        proxy.close()
