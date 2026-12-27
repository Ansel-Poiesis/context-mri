"""MCP Server Schema Token Tax, Cross-Server Collision, Deferred Loading Planner, and CI Gate Auditor."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from .io_utils import atomic_write_text
from .redactor import redact_text, redact_url, redact_value
from .tokenizer import estimate_cost_usd, estimate_tokens, get_model_spec

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

_TOKEN_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}|[\u4e00-\u9fff]{1,2}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "return", "returns",
        "optional", "path", "file", "json", "string", "object", "type", "tool", "run",
        "use", "used", "using", "when", "can", "will", "default", "defaults", "value",
        "data", "get", "set", "based", "only", "all", "any", "one", "more", "are",
        "an", "as", "at", "be", "by", "do", "if", "in", "is", "it", "no", "of", "on", "or", "so", "to", "up",
    }
)
_LIST_TOOL_HINTS = ("list", "search", "scan", "query", "get_all", "fetch", "find", "browse", "explore")
_LIMIT_EXACT_TOKENS = frozenset(
    {"limit", "max", "top", "topk", "count", "size", "window", "pagesize", "perpage", "first", "last", "take"}
)
_CORE_EAGER_HINTS = ("search", "status", "whoami", "help", "read", "get", "list")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z]|$)")


def _is_pagination_param(param_name: str) -> bool:
    """Match genuine pagination/limit parameter names without false positives like `account_id` or `country`."""
    raw = str(param_name or "").strip()
    if not raw:
        return False
    low = raw.lower()
    if low in {
        "page_size", "pagesize", "per_page", "perpage", "top_k", "topk",
        "max_results", "maxresults", "max_items", "maxitems",
        "max_rows", "maxrows", "max_tokens", "maxtokens", "max_findings",
    }:
        return True
    parts = [p.lower() for seg in raw.split("_") for p in _CAMEL_SPLIT_RE.findall(seg) if p]
    return any(tok in _LIMIT_EXACT_TOKENS for tok in parts)

# Fixed schema overhead for a lightweight JIT `tool_search` meta-tool
META_SEARCH_TOOL_TOKENS = 180


class MCPToolMetrics(BaseModel):
    name: str
    server_name: str = "mcp-server"
    tokens: int
    description_tokens: int = 0
    schema_tokens: int = 0
    param_count: int
    required_count: int
    max_nesting_depth: int = 1
    has_pagination_cap: bool
    is_listy: bool = False
    tier_recommendation: str = "eager"  # eager | deferred
    compressed_tokens: int = 0
    compressible_savings: int = 0
    description_excerpt: str = ""
    warnings: list[str] = Field(default_factory=list)


class MCPToolCollision(BaseModel):
    tool_a: str
    tool_b: str
    server_a: str = "mcp-server"
    server_b: str = "mcp-server"
    similarity: float
    name_similarity: float = 0.0
    desc_similarity: float = 0.0
    param_similarity: float = 0.0
    shared_terms: list[str] = Field(default_factory=list)
    desc_a_excerpt: str = ""
    desc_b_excerpt: str = ""
    recommendation: str


class MCPDeferredPlan(BaseModel):
    eager_tools: list[str] = Field(default_factory=list)
    deferred_tools: list[str] = Field(default_factory=list)
    eager_tokens: int = 0
    deferred_tokens: int = 0
    meta_search_tool_tokens: int = META_SEARCH_TOOL_TOKENS
    post_deferral_tokens_per_turn: int = 0
    savings_tokens_per_turn: int = 0
    savings_pct: float = 0.0
    compounded_20turn_savings_tokens: int = 0
    compounded_20turn_savings_usd: float = 0.0


class MCPAuditReport(BaseModel):
    server_name: str
    server_version: str = "unknown"
    source_kind: str = "live_stdio"  # live_stdio | live_http | static_json | cached_dir
    tool_count: int
    total_schema_tokens: int
    compounded_20turn_tokens: int
    compounded_20turn_cost_usd: float
    compounded_20turn_cached_cost_usd: float = 0.0
    window_share_pct: float = 0.0
    model_name: str = "claude-sonnet-4-5"
    health_score: int
    tools: list[MCPToolMetrics] = Field(default_factory=list)
    collisions: list[MCPToolCollision] = Field(default_factory=list)
    deferred_plan: Optional[MCPDeferredPlan] = None
    recommendations: list[str] = Field(default_factory=list)


class DiscoveredMCPConfig(BaseModel):
    client: str  # antigravity | claude | codex | cursor | project
    server_name: str
    transport: str  # cached_schema_dir | stdio | http
    config_path: str
    tool_count: Optional[int] = None
    has_cached_schemas: bool = False
    command_preview: str = ""


class MCPFleetAuditReport(BaseModel):
    model_name: str = "claude-sonnet-4-5"
    server_count: int
    total_tool_count: int
    total_schema_tokens: int
    compounded_20turn_tokens: int
    compounded_20turn_cost_usd: float
    compounded_20turn_cached_cost_usd: float
    window_share_pct: float
    overall_health_score: int
    servers: list[MCPAuditReport] = Field(default_factory=list)
    cross_server_collisions: list[MCPToolCollision] = Field(default_factory=list)
    fleet_deferred_plan: Optional[MCPDeferredPlan] = None
    unprobed_configs: list[DiscoveredMCPConfig] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class MCPCIGateResult(BaseModel):
    passed: bool
    exit_code: int
    failures: list[str] = Field(default_factory=list)
    summary: str


def _json_depth(obj: Any, current: int = 0) -> int:
    if isinstance(obj, dict):
        if not obj:
            return current
        return max(_json_depth(v, current + 1) for v in obj.values())
    if isinstance(obj, list):
        if not obj:
            return current
        return max(_json_depth(v, current + 1) for v in obj)
    return current


def _tokenize_terms(text: str) -> list[str]:
    raw = _TOKEN_WORD_RE.findall((text or "").lower())
    out: list[str] = []
    for tok in raw:
        for part in tok.split("_"):
            if len(part) >= 2 and part not in _STOPWORDS:
                # Light English plural stemming
                if len(part) > 4 and part.endswith("s") and not part.endswith("ss"):
                    part = part[:-1]
                out.append(part)
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    dot = sum(w * vec_b.get(k, 0.0) for k, w in vec_a.items())
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(w * w for w in vec_a.values()))
    nb = math.sqrt(sum(w * w for w in vec_b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _compress_tool_definition(tool: dict[str, Any]) -> dict[str, Any]:
    """Produce a safe, lossless-schema tightened version of an MCP tool definition."""
    desc = str(tool.get("description") or "").strip()
    # Keep first crisp sentence or up to 140 chars
    first_line = desc.splitlines()[0].strip() if desc else ""
    compact_desc = first_line[:140]
    if len(desc) > 140 and len(compact_desc) == 140:
        compact_desc = compact_desc.rstrip(" ,;:-") + "..."

    raw_schema = tool.get("inputSchema") or tool.get("parameters") or {}
    props = raw_schema.get("properties") or {}
    compact_props: dict[str, Any] = {}
    for pname, pdef in props.items():
        if not isinstance(pdef, dict):
            compact_props[pname] = pdef
            continue
        slim = {k: v for k, v in pdef.items() if k not in {"examples", "title", "$comment"}}
        if isinstance(slim.get("description"), str) and len(slim["description"]) > 90:
            slim["description"] = slim["description"].splitlines()[0][:90].rstrip() + "..."
        compact_props[pname] = slim

    compact_schema: dict[str, Any] = {"type": raw_schema.get("type", "object"), "properties": compact_props}
    if raw_schema.get("required"):
        compact_schema["required"] = raw_schema["required"]

    return {
        "name": str(tool.get("name", "unnamed")),
        "description": compact_desc,
        "inputSchema": compact_schema,
    }


def _detect_collisions(
    tagged_tools: list[tuple[str, dict[str, Any]]],
    *,
    threshold: float = 0.42,
    cross_server_only: bool = False,
) -> list[MCPToolCollision]:
    """Hybrid name + TF-IDF description + parameter overlap collision detector."""
    n = len(tagged_tools)
    if n < 2:
        return []

    name_sets: list[set[str]] = []
    desc_counters: list[Counter[str]] = []
    param_sets: list[set[str]] = []
    df: Counter[str] = Counter()

    for _srv, tool in tagged_tools:
        nm_terms = set(_tokenize_terms(str(tool.get("name", ""))))
        desc_terms = _tokenize_terms(str(tool.get("description", "")))
        schema = tool.get("inputSchema") or tool.get("parameters") or {}
        p_names = set(_tokenize_terms(" ".join(str(k) for k in (schema.get("properties") or {}).keys())))

        name_sets.append(nm_terms)
        c = Counter(desc_terms)
        desc_counters.append(c)
        param_sets.append(p_names)
        for term in set(desc_terms) | nm_terms:
            df[term] += 1

    # Build TF-IDF vectors for descriptions
    tfidf_vecs: list[dict[str, float]] = []
    for c in desc_counters:
        vec: dict[str, float] = {}
        for term, cnt in c.items():
            idf = math.log((n + 1.0) / (df[term] + 1.0)) + 1.0
            vec[term] = cnt * idf
        tfidf_vecs.append(vec)

    collisions: list[MCPToolCollision] = []
    for i in range(n):
        srv_a, tool_a = tagged_tools[i]
        for j in range(i + 1, n):
            srv_b, tool_b = tagged_tools[j]
            if cross_server_only and srv_a == srv_b:
                continue
            name_sim = _jaccard(name_sets[i], name_sets[j])
            desc_jacc = _jaccard(set(desc_counters[i].keys()), set(desc_counters[j].keys()))
            desc_cos = _cosine(tfidf_vecs[i], tfidf_vecs[j])
            desc_sim = 0.55 * desc_cos + 0.45 * desc_jacc
            param_sim = _jaccard(param_sets[i], param_sets[j])

            combined = 0.35 * name_sim + 0.50 * desc_sim + 0.15 * param_sim
            # Also catch high pure union overlap (v1 compatibility)
            all_a = name_sets[i] | set(desc_counters[i].keys())
            all_b = name_sets[j] | set(desc_counters[j].keys())
            raw_jacc = _jaccard(all_a, all_b)
            final_sim = max(combined, raw_jacc)

            if final_sim >= threshold:
                na = str(tool_a.get("name", f"tool_{i}"))
                nb = str(tool_b.get("name", f"tool_{j}"))
                shared = sorted(all_a & all_b)[:8]
                scope_note = f"{srv_a}:{na} 与 {srv_b}:{nb}" if srv_a != srv_b else f"`{na}` 与 `{nb}`"
                collisions.append(
                    MCPToolCollision(
                        tool_a=na,
                        tool_b=nb,
                        server_a=srv_a,
                        server_b=srv_b,
                        similarity=round(final_sim, 3),
                        name_similarity=round(name_sim, 3),
                        desc_similarity=round(desc_sim, 3),
                        param_similarity=round(param_sim, 3),
                        shared_terms=shared,
                        desc_a_excerpt=str(tool_a.get("description") or "").strip()[:140],
                        desc_b_excerpt=str(tool_b.get("description") or "").strip()[:140],
                        recommendation=(
                            f"{scope_note} 语义重合度 {final_sim:.0%}，建议在 description 首句显式写明互斥边界或合并参数。"
                        ),
                    )
                )

    collisions.sort(key=lambda c: c.similarity, reverse=True)
    return collisions


def _build_deferred_plan(
    metrics: list[MCPToolMetrics],
    *,
    model_name: str,
    max_eager_tools: int = 4,
    eager_token_budget: int = 1200,
) -> MCPDeferredPlan:
    """Compute an optimal Eager vs Deferred (`defer_loading: true`) tool split."""
    total_tokens = sum(m.tokens for m in metrics)
    if len(metrics) <= max_eager_tools and total_tokens <= eager_token_budget:
        return MCPDeferredPlan(
            eager_tools=[f"{m.server_name}:{m.name}" for m in metrics],
            deferred_tools=[],
            eager_tokens=total_tokens,
            deferred_tokens=0,
            meta_search_tool_tokens=0,
            post_deferral_tokens_per_turn=total_tokens,
            savings_tokens_per_turn=0,
            savings_pct=0.0,
            compounded_20turn_savings_tokens=0,
            compounded_20turn_savings_usd=0.0,
        )

    # Prefer lightweight core/read/search tools as eager; defer heavy/specialized tools
    def _eager_priority(m: MCPToolMetrics) -> tuple[int, int]:
        is_core = 0 if any(h in m.name.lower() for h in _CORE_EAGER_HINTS) else 1
        return (is_core, m.tokens)

    ranked = sorted(metrics, key=_eager_priority)
    eager: list[MCPToolMetrics] = []
    deferred: list[MCPToolMetrics] = []
    used = 0
    for m in ranked:
        if len(eager) < max_eager_tools and (used + m.tokens <= eager_token_budget or not eager):
            eager.append(m)
            used += m.tokens
        else:
            deferred.append(m)

    eager_tok = sum(m.tokens for m in eager)
    deferred_tok = sum(m.tokens for m in deferred)
    meta_tok = META_SEARCH_TOOL_TOKENS if deferred else 0
    post_tok = eager_tok + meta_tok
    saved_per_turn = max(0, total_tokens - post_tok)
    saved_pct = round((saved_per_turn / total_tokens) * 100.0, 2) if total_tokens > 0 else 0.0
    comp_20_saved = saved_per_turn * 20
    comp_20_usd = estimate_cost_usd(comp_20_saved, model_name)

    return MCPDeferredPlan(
        eager_tools=[f"{m.server_name}:{m.name}" for m in eager],
        deferred_tools=[f"{m.server_name}:{m.name}" for m in deferred],
        eager_tokens=eager_tok,
        deferred_tokens=deferred_tok,
        meta_search_tool_tokens=meta_tok,
        post_deferral_tokens_per_turn=post_tok,
        savings_tokens_per_turn=saved_per_turn,
        savings_pct=saved_pct,
        compounded_20turn_savings_tokens=comp_20_saved,
        compounded_20turn_savings_usd=comp_20_usd,
    )


def audit_mcp_tool_definitions(
    tools: list[dict[str, Any]],
    *,
    server_name: str = "mcp-server",
    server_version: str = "unknown",
    source_kind: str = "static_json",
    model_name: str = "claude-sonnet-4-5",
) -> MCPAuditReport:
    """Audit MCP tool schemas for per-turn token tax, missing caps, collisions, and deferred-loading ROI."""
    spec = get_model_spec(model_name)
    metrics: list[MCPToolMetrics] = []
    total_tokens = 0
    recs: list[str] = []

    for tool in tools:
        name = str(tool.get("name", "unnamed"))
        desc_str = str(tool.get("description") or "")
        input_schema = tool.get("inputSchema") or tool.get("parameters") or {}
        norm_tool = {"name": name, "description": desc_str, "inputSchema": input_schema}

        schema_json = json.dumps(norm_tool, ensure_ascii=False)
        toks = estimate_tokens(schema_json, model=model_name)
        desc_toks = estimate_tokens(desc_str, model=model_name)
        param_toks = max(0, toks - desc_toks)
        total_tokens += toks

        compact_tool = _compress_tool_definition(norm_tool)
        comp_toks = estimate_tokens(json.dumps(compact_tool, ensure_ascii=False), model=model_name)
        comp_saved = max(0, toks - comp_toks)

        props = input_schema.get("properties") or {}
        req = input_schema.get("required") or []
        prop_names = [str(k) for k in props.keys()]
        depth = _json_depth(input_schema)

        has_cap = any(_is_pagination_param(pn) for pn in prop_names)
        is_listy = any(h in name.lower() for h in _LIST_TOOL_HINTS)

        warnings: list[str] = []
        if toks >= 350:
            warnings.append(f"Schema 偏重（{toks} tokens），建议精简 description 与冗余字段注释。")
        if is_listy and not has_cap:
            warnings.append("列表/扫描类工具缺少 limit/max_* 截断参数，易引发超大工具回执撑爆上下文。")
        if depth >= 5:
            warnings.append(f"参数嵌套深度达 {depth} 层，模型填参出错率偏高。")

        metrics.append(
            MCPToolMetrics(
                name=name,
                server_name=server_name,
                tokens=toks,
                description_tokens=desc_toks,
                schema_tokens=param_toks,
                param_count=len(props),
                required_count=len(req),
                max_nesting_depth=depth,
                has_pagination_cap=has_cap,
                is_listy=is_listy,
                compressed_tokens=comp_toks,
                compressible_savings=comp_saved,
                description_excerpt=desc_str.strip().replace("\n", " ")[:140],
                warnings=warnings,
            )
        )

    plan = _build_deferred_plan(metrics, model_name=model_name)
    eager_set = set(plan.eager_tools)
    for idx, m in enumerate(metrics):
        tier = "eager" if f"{m.server_name}:{m.name}" in eager_set else "deferred"
        metrics[idx] = m.model_copy(update={"tier_recommendation": tier})

    collisions = _detect_collisions([(server_name, t) for t in tools])

    compounded_20 = total_tokens * 20
    cost_20 = estimate_cost_usd(compounded_20, model_name)
    # 1st turn cache write + 19 turns cache read realistic cost
    cached_cost_20 = round(
        estimate_cost_usd(total_tokens, model_name, token_kind="cache_write")
        + estimate_cost_usd(total_tokens * 19, model_name, token_kind="cache_read"),
        6,
    )
    window_share = round((total_tokens / spec.context_limit) * 100.0, 2) if spec.context_limit > 0 else 0.0

    penalty = 0
    if total_tokens > 3000:
        penalty += min(45, int((total_tokens - 3000) / 150))
    elif total_tokens > 1500:
        penalty += int((total_tokens - 1500) / 200)
    penalty += sum(7 for m in metrics if m.warnings)
    penalty += len(collisions) * 10
    score = max(0, min(100, 100 - penalty))

    if total_tokens > 2500:
        recs.append(
            f"单轮工具 Schema 固定占用 {total_tokens:,} tokens（占窗口 {window_share:.1f}%，20 轮复利 {compounded_20:,} tokens），"
            f"转 Deferred Loading 可压降至 {plan.post_deferral_tokens_per_turn:,} tokens/轮（-{plan.savings_pct:.1f}%）。"
        )
    for m in metrics:
        for w in m.warnings:
            recs.append(f"[{m.name}] {w}")
    for c in collisions[:8]:
        recs.append(c.recommendation)
    if not recs:
        recs.append("工具 Schema 紧凑、无显著描述撞车风险，上下文税处于优秀区间。")

    metrics.sort(key=lambda m: m.tokens, reverse=True)

    return MCPAuditReport(
        server_name=server_name,
        server_version=server_version,
        source_kind=source_kind,
        tool_count=len(tools),
        total_schema_tokens=total_tokens,
        compounded_20turn_tokens=compounded_20,
        compounded_20turn_cost_usd=cost_20,
        compounded_20turn_cached_cost_usd=cached_cost_20,
        window_share_pct=window_share,
        model_name=model_name,
        health_score=score,
        tools=metrics,
        collisions=collisions,
        deferred_plan=plan,
        recommendations=recs,
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects to block SSRF redirect chains (e.g. 302 -> 169.254.169.254)."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Any:
        raise ValueError("HTTP redirects are disabled for SSRF protection")


def audit_live_stdio_mcp_server(
    command: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    model_name: str = "claude-sonnet-4-5",
    timeout_seconds: float = 10.0,
) -> MCPAuditReport:
    """Spawn a real stdio MCP server, send initialize + notifications/initialized + tools/list, and audit its schema."""
    reqs = "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "context-mri", "version": "4.0.0"},
                    },
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]
    ) + "\n"

    cmd = list(command)
    if cmd and cmd[0].lower() in {"python", "python3"}:
        cmd[0] = sys.executable

    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        input=reqs,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )

    init_frame: Optional[dict[str, Any]] = None
    tools_frame: Optional[dict[str, Any]] = None
    for raw_line in proc.stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            frame = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(frame, dict):
            continue
        fid = frame.get("id")
        if fid == 1 and init_frame is None:
            init_frame = frame
        elif fid == 2 and tools_frame is None:
            tools_frame = frame

    if tools_frame is None:
        clean_stderr, _ = redact_text(proc.stderr.strip())
        raise RuntimeError(
            f"MCP server did not return tools/list response (id=2). stderr={clean_stderr}"
        )

    init_info = ((init_frame or {}).get("result") or {}).get("serverInfo") or {}
    tools = (tools_frame.get("result") or {}).get("tools") or []
    return audit_mcp_tool_definitions(
        tools,
        server_name=str(init_info.get("name") or Path(command[-1]).name),
        server_version=str(init_info.get("version") or "unknown"),
        source_kind="live_stdio",
        model_name=model_name,
    )


def audit_live_http_mcp_server(
    url: str,
    *,
    headers: Optional[dict[str, str]] = None,
    model_name: str = "claude-sonnet-4-5",
    timeout_seconds: float = 10.0,
    max_bytes: int = 5 * 1024 * 1024,
) -> MCPAuditReport:
    """Audit a Streamable HTTP / JSON-RPC HTTP MCP server (supports JSON & SSE responses; SSRF-hardened)."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only http:// and https:// MCP URLs are supported")

    byte_cap = max(1024, int(max_bytes))
    opener = urllib.request.build_opener(_NoRedirectHandler())

    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if headers:
        base_headers.update(headers)

    def _rpc(payload: dict[str, Any], session_id: Optional[str] = None) -> tuple[dict[str, Any], Optional[str]]:
        req_headers = dict(base_headers)
        if session_id:
            req_headers["Mcp-Session-Id"] = session_id
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        with opener.open(req, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read(byte_cap + 1)
            if len(raw_bytes) > byte_cap:
                raise ValueError(f"HTTP MCP response exceeded maximum allowed size ({byte_cap} bytes)")
            raw = raw_bytes.decode("utf-8", errors="replace")
            sid = resp.headers.get("Mcp-Session-Id") or session_id
            # Handle SSE `data: {...}` framing or plain JSON (match JSON-RPC `id` to skip unsolicited notifications)
            if "data:" in raw and not raw.lstrip().startswith("{"):
                expected_id = payload.get("id")
                fallback_obj: Optional[dict[str, Any]] = None
                buf_lines: list[str] = []

                def _match_sse_json(chunk: str) -> Optional[dict[str, Any]]:
                    nonlocal fallback_obj
                    s = chunk.strip()
                    if not s.startswith("{"):
                        return None
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        return None
                    if not isinstance(obj, dict):
                        return None
                    if expected_id is not None and obj.get("id") == expected_id:
                        return obj
                    if fallback_obj is None and ("result" in obj or "error" in obj):
                        fallback_obj = obj
                    return None

                for line in raw.splitlines():
                    if line.startswith("data:"):
                        candidate = line[5:].strip()
                        matched = _match_sse_json(candidate)
                        if matched is not None:
                            return matched, sid
                        buf_lines.append(candidate)
                    elif not line.strip() and buf_lines:
                        matched = _match_sse_json("\n".join(buf_lines))
                        buf_lines.clear()
                        if matched is not None:
                            return matched, sid
                if buf_lines:
                    matched = _match_sse_json("\n".join(buf_lines))
                    if matched is not None:
                        return matched, sid
                if fallback_obj is not None:
                    return fallback_obj, sid
                raise ValueError(f"HTTP MCP SSE stream did not contain a JSON-RPC response for id={expected_id!r}")
            return json.loads(raw), sid

    init_resp, sid = _rpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "context-mri", "version": "4.0.0"},
            },
        }
    )
    list_resp, _ = _rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, session_id=sid)
    init_info = (init_resp.get("result") or {}).get("serverInfo") or {}
    tools = (list_resp.get("result") or {}).get("tools") or []
    return audit_mcp_tool_definitions(
        tools,
        server_name=str(init_info.get("name") or redact_url(url)),
        server_version=str(init_info.get("version") or "unknown"),
        source_kind="live_http",
        model_name=model_name,
    )


def audit_cached_schema_dir(
    schema_dir: Path,
    *,
    server_name: Optional[str] = None,
    model_name: str = "claude-sonnet-4-5",
) -> Optional[MCPAuditReport]:
    """Audit a directory containing per-tool JSON schema files (e.g. Antigravity ~/.gemini/antigravity/mcp/<srv>)."""
    if not schema_dir.is_dir():
        return None
    dir_real = Path(os.path.realpath(str(schema_dir)))
    tools: list[dict[str, Any]] = []
    for jf in sorted(schema_dir.glob("*.json")):
        try:
            jf_real = Path(os.path.realpath(str(jf)))
            jf_real.relative_to(dir_real)
        except (OSError, ValueError):
            continue
        try:
            obj = json.loads(jf_real.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(obj, dict) and "name" in obj:
            tools.append(
                {
                    "name": obj["name"],
                    "description": obj.get("description", ""),
                    "inputSchema": obj.get("inputSchema") or obj.get("parameters") or {},
                }
            )
    if not tools:
        return None
    return audit_mcp_tool_definitions(
        tools,
        server_name=server_name or schema_dir.name,
        server_version="cached",
        source_kind="cached_dir",
        model_name=model_name,
    )


def _sanitize_config_entry(
    *,
    client: str,
    server_name: str,
    url: str,
    cmd: str,
    config_path: Path,
    has_cached_schemas: bool,
    redact: bool,
) -> DiscoveredMCPConfig:
    """Build a DiscoveredMCPConfig with URL credentials always scrubbed and host paths redacted when enabled."""
    transport = "http" if url else "stdio"
    clean_url = redact_url(url) if url else ""
    if redact:
        clean_sname, _ = redact_text(server_name)
        clean_cfg_path, _ = redact_text(str(config_path))
        if clean_url:
            clean_preview = clean_url[:120]
        else:
            clean_preview, _ = redact_text(cmd)
            clean_preview = clean_preview[:80]
    else:
        clean_sname = server_name
        clean_cfg_path = str(config_path)
        clean_preview = (clean_url or cmd)[:120 if clean_url else 80]

    return DiscoveredMCPConfig(
        client=client,
        server_name=clean_sname,
        transport=transport,
        config_path=clean_cfg_path,
        has_cached_schemas=has_cached_schemas,
        command_preview=clean_preview,
    )


def discover_local_mcp_fleet(
    *,
    extra_schema_roots: Optional[Sequence[Path]] = None,
    project_dir: Optional[Path] = None,
    model_name: str = "claude-sonnet-4-5",
    redact: bool = True,
) -> MCPFleetAuditReport:
    """Safely discover & audit all local cached MCP schemas + inventory configured MCP servers.

    Never reads or prints env variables, tokens, or secrets; scrubs URL credentials & local user paths by default.
    """
    home = Path.home()
    servers: list[MCPAuditReport] = []
    all_tagged_tools: list[tuple[str, dict[str, Any]]] = []
    unprobed: list[DiscoveredMCPConfig] = []
    seen_server_names: set[str] = set()

    # 1. Antigravity cached schema directories (~/.gemini/antigravity/mcp/<server>/*.json)
    schema_roots: list[Path] = [home / ".gemini" / "antigravity" / "mcp"]
    if extra_schema_roots:
        schema_roots.extend(Path(r) for r in extra_schema_roots)

    for root in schema_roots:
        if not root.is_dir():
            continue
        root_real = Path(os.path.realpath(str(root)))
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or sub.name in seen_server_names:
                continue
            try:
                sub_real = Path(os.path.realpath(str(sub)))
                sub_real.relative_to(root_real)
            except (OSError, ValueError):
                continue
            tools_raw: list[dict[str, Any]] = []
            for jf in sorted(sub_real.glob("*.json")):
                try:
                    jf_real = Path(os.path.realpath(str(jf)))
                    jf_real.relative_to(sub_real)
                except (OSError, ValueError):
                    continue
                try:
                    obj = json.loads(jf_real.read_text(encoding="utf-8-sig"))
                except Exception:
                    continue
                if isinstance(obj, dict) and "name" in obj:
                    tool_entry = {
                        "name": obj["name"],
                        "description": obj.get("description", ""),
                        "inputSchema": obj.get("inputSchema") or obj.get("parameters") or {},
                    }
                    if redact:
                        tool_entry, _ = redact_value(tool_entry)
                    tools_raw.append(tool_entry)
            if not tools_raw:
                continue
            srv_display = redact_text(sub.name)[0] if redact else sub.name
            seen_server_names.add(sub.name)
            rep = audit_mcp_tool_definitions(
                tools_raw,
                server_name=srv_display,
                server_version="cached",
                source_kind="cached_dir",
                model_name=model_name,
            )
            servers.append(rep)
            for t in tools_raw:
                all_tagged_tools.append((srv_display, t))

    # 2. Inventory JSON MCP configs (Claude / Cursor / project .mcp.json) — metadata ONLY, zero secrets
    json_configs: list[tuple[str, Path]] = [
        ("claude", home / ".claude.json"),
        ("claude", home / ".claude" / "settings.json"),
        ("claude", home / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json"),
        ("cursor", home / ".cursor" / "mcp.json"),
    ]
    if project_dir:
        json_configs.append(("project", Path(project_dir) / ".mcp.json"))

    for client, cfg_path in json_configs:
        if not cfg_path.is_file():
            continue
        try:
            obj = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        mcp_map = obj.get("mcpServers") if isinstance(obj, dict) else None
        if not isinstance(mcp_map, dict):
            continue
        for sname, sdef in mcp_map.items():
            if not isinstance(sdef, dict):
                continue
            cmd = str(sdef.get("command") or "")
            url = str(sdef.get("url") or "")
            unprobed.append(
                _sanitize_config_entry(
                    client=client,
                    server_name=str(sname),
                    url=url,
                    cmd=cmd,
                    config_path=cfg_path,
                    has_cached_schemas=str(sname) in seen_server_names,
                    redact=redact,
                )
            )

    # 3. Inventory Codex ~/.codex/config.toml [mcp_servers.*] — metadata ONLY, zero env secrets
    codex_toml = home / ".codex" / "config.toml"
    if tomllib is not None and codex_toml.is_file():
        try:
            parsed_toml = tomllib.loads(codex_toml.read_text(encoding="utf-8-sig"))
            mcp_tbl = parsed_toml.get("mcp_servers")
            if isinstance(mcp_tbl, dict):
                for sname, sdef in mcp_tbl.items():
                    if not isinstance(sdef, dict):
                        continue
                    url = str(sdef.get("url") or "")
                    cmd = str(sdef.get("command") or "")
                    unprobed.append(
                        _sanitize_config_entry(
                            client="codex",
                            server_name=str(sname),
                            url=url,
                            cmd=cmd,
                            config_path=codex_toml,
                            has_cached_schemas=str(sname) in seen_server_names,
                            redact=redact,
                        )
                    )
        except Exception:
            pass

    return build_fleet_report(
        servers,
        all_tagged_tools,
        unprobed_configs=unprobed,
        model_name=model_name,
    )


def build_fleet_report(
    servers: list[MCPAuditReport],
    all_tagged_tools: Optional[list[tuple[str, dict[str, Any]]]] = None,
    *,
    unprobed_configs: Optional[list[DiscoveredMCPConfig]] = None,
    model_name: str = "claude-sonnet-4-5",
) -> MCPFleetAuditReport:
    """Aggregate multiple single-server MCP audit reports into a fleet-wide tax & collision report."""
    spec = get_model_spec(model_name)
    servers_sorted = sorted(servers, key=lambda s: s.total_schema_tokens, reverse=True)
    total_tools = sum(s.tool_count for s in servers_sorted)
    total_tokens = sum(s.total_schema_tokens for s in servers_sorted)
    comp_20 = total_tokens * 20
    cost_20 = estimate_cost_usd(comp_20, model_name)
    cached_cost_20 = round(
        estimate_cost_usd(total_tokens, model_name, token_kind="cache_write")
        + estimate_cost_usd(total_tokens * 19, model_name, token_kind="cache_read"),
        6,
    )
    window_share = round((total_tokens / spec.context_limit) * 100.0, 2) if spec.context_limit > 0 else 0.0

    all_metrics = [m for s in servers_sorted for m in s.tools]
    fleet_plan = _build_deferred_plan(all_metrics, model_name=model_name, max_eager_tools=6, eager_token_budget=1800)

    cross_collisions: list[MCPToolCollision] = []
    if all_tagged_tools:
        cross_collisions = _detect_collisions(all_tagged_tools, threshold=0.45, cross_server_only=True)
    elif len(servers_sorted) >= 2:
        synthesized: list[tuple[str, dict[str, Any]]] = [
            (
                srv.server_name,
                {"name": m.name, "description": m.description_excerpt, "inputSchema": {"type": "object", "properties": {}}},
            )
            for srv in servers_sorted
            for m in srv.tools
        ]
        cross_collisions = _detect_collisions(synthesized, threshold=0.45, cross_server_only=True)

    # Overall fleet health
    if not servers_sorted:
        overall_health = 100
    else:
        penalty = 0
        if total_tokens > 4000:
            penalty += min(65, int((total_tokens - 4000) / 500))
        penalty += min(25, len(cross_collisions) * 6)
        unbounded = sum(1 for m in all_metrics if m.is_listy and not m.has_pagination_cap)
        penalty += min(20, unbounded * 3)
        overall_health = max(0, min(100, 100 - penalty))

    recs: list[str] = []
    if total_tokens > 4000:
        recs.append(
            f"全量挂载 {len(servers_sorted)} 个 MCP（共 {total_tools} 个工具）每轮预烧 {total_tokens:,} tokens"
            f"（占 {model_name} 窗口 {window_share:.1f}%，20 轮复利 {comp_20:,} tokens）；"
            f"启用 Deferred Tool Search 可压至 {fleet_plan.post_deferral_tokens_per_turn:,} tokens/轮（-{fleet_plan.savings_pct:.1f}%）。"
        )
    if servers_sorted and servers_sorted[0].total_schema_tokens > 5000:
        top = servers_sorted[0]
        recs.append(
            f"最大上下文黑洞为 `{top.server_name}`（{top.tool_count} 工具，单轮 {top.total_schema_tokens:,} tokens），"
            f"建议优先改为按需懒加载或拆分子服务。"
        )
    if cross_collisions:
        recs.append(f"检测到 {len(cross_collisions)} 对跨服务器工具语义撞车，易导致模型跨 MCP 错选工具。")

    return MCPFleetAuditReport(
        model_name=model_name,
        server_count=len(servers_sorted),
        total_tool_count=total_tools,
        total_schema_tokens=total_tokens,
        compounded_20turn_tokens=comp_20,
        compounded_20turn_cost_usd=cost_20,
        compounded_20turn_cached_cost_usd=cached_cost_20,
        window_share_pct=window_share,
        overall_health_score=overall_health,
        servers=servers_sorted,
        cross_server_collisions=cross_collisions,
        fleet_deferred_plan=fleet_plan,
        unprobed_configs=unprobed_configs or [],
        recommendations=recs,
    )


def evaluate_mcp_ci_gate(
    report: MCPAuditReport | MCPFleetAuditReport,
    *,
    max_schema_tokens: Optional[int] = None,
    max_collisions: Optional[int] = None,
    min_health: Optional[int] = None,
    max_unbounded_list_tools: Optional[int] = None,
) -> MCPCIGateResult:
    """Evaluate deterministic CI thresholds; returns exit_code=2 when any gate fails."""
    failures: list[str] = []
    if isinstance(report, MCPFleetAuditReport):
        tokens = report.total_schema_tokens
        collisions = len(report.cross_server_collisions) + sum(len(s.collisions) for s in report.servers)
        health = report.overall_health_score
        unbounded = sum(1 for s in report.servers for t in s.tools if t.is_listy and not t.has_pagination_cap)
    else:
        tokens = report.total_schema_tokens
        collisions = len(report.collisions)
        health = report.health_score
        unbounded = sum(1 for t in report.tools if t.is_listy and not t.has_pagination_cap)

    if max_schema_tokens is not None and tokens > max_schema_tokens:
        failures.append(f"schema_tokens={tokens:,} exceeds --max-schema-tokens={max_schema_tokens:,}")
    if max_collisions is not None and collisions > max_collisions:
        failures.append(f"collisions={collisions} exceeds --max-collisions={max_collisions}")
    if min_health is not None and health < min_health:
        failures.append(f"health_score={health} below --min-health={min_health}")
    if max_unbounded_list_tools is not None and unbounded > max_unbounded_list_tools:
        failures.append(f"unbounded_list_tools={unbounded} exceeds --max-unbounded={max_unbounded_list_tools}")

    passed = len(failures) == 0
    return MCPCIGateResult(
        passed=passed,
        exit_code=0 if passed else 2,
        failures=failures,
        summary="MCP CI Gate PASSED" if passed else f"MCP CI Gate FAILED ({len(failures)} violation(s)): " + "; ".join(failures),
    )


def export_deferred_manifest(
    report: MCPAuditReport | MCPFleetAuditReport,
    output_path: str | Path,
) -> Path:
    """Write a ready-to-use `deferred_manifest.json` (`defer_loading` split + token budget)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(report, MCPFleetAuditReport):
        plan = report.fleet_deferred_plan
        payload = {
            "schema": "context-mri/mcp-deferred-manifest/v2",
            "scope": "fleet",
            "server_count": report.server_count,
            "total_tools": report.total_tool_count,
            "before_tokens_per_turn": report.total_schema_tokens,
            "after_tokens_per_turn": plan.post_deferral_tokens_per_turn if plan else report.total_schema_tokens,
            "savings_pct": plan.savings_pct if plan else 0.0,
            "eager_tools": plan.eager_tools if plan else [],
            "deferred_tools": plan.deferred_tools if plan else [],
        }
    else:
        plan = report.deferred_plan
        payload = {
            "schema": "context-mri/mcp-deferred-manifest/v2",
            "scope": "single_server",
            "server_name": report.server_name,
            "total_tools": report.tool_count,
            "before_tokens_per_turn": report.total_schema_tokens,
            "after_tokens_per_turn": plan.post_deferral_tokens_per_turn if plan else report.total_schema_tokens,
            "savings_pct": plan.savings_pct if plan else 0.0,
            "eager_tools": plan.eager_tools if plan else [],
            "deferred_tools": plan.deferred_tools if plan else [],
        }
    return atomic_write_text(output_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
