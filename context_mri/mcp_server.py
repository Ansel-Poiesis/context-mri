"""Zero-dependency read-only JSON-RPC 2.0 stdio MCP Server for ContextMRI v2.0."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional, TextIO

from .analyzer import analyze_trace
from .mcp_auditor import audit_mcp_tool_definitions
from .replay import run_ab_replay
from .surgeon import ALL_SURGERY_ACTIONS, apply_surgery

SERVER_NAME = "context-mri"
SERVER_VERSION = "3.0.0"
PROTOCOL_VERSION = "2024-11-05"

# Deliberately ultra-compact, collision-free schemas (self-audited to 100/100 by ContextMRI)
TOOLS: list[dict[str, Any]] = [
    {
        "name": "mri_scan_trace",
        "description": "Diagnose context pathologies, KV cache telemetry, and dangling calls in a trace file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_path": {"type": "string", "description": "JSON/JSONL trace file path."},
                "model": {"type": "string", "description": "Optional pricing model override."},
                "max_findings": {"type": "integer", "minimum": 1, "maximum": 50, "default": 12},
            },
            "required": ["trace_path"],
        },
    },
    {
        "name": "mri_simulate_surgery",
        "description": "Apply deterministic pruning/anchoring and compute KV cache break-even turns.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_path": {"type": "string", "description": "JSON/JSONL trace file path."},
                "actions": {"type": "array", "items": {"type": "string"}, "description": "Surgery action IDs."},
                "cache_mode": {"type": "string", "enum": ["standard", "cache_safe"], "default": "standard"},
            },
            "required": ["trace_path"],
        },
    },
    {
        "name": "mri_replay_ab",
        "description": "Verify OpenAI/Anthropic/Responses protocol invariants and A/B deltas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_path": {"type": "string", "description": "JSON/JSONL trace file path."},
                "cache_mode": {"type": "string", "enum": ["standard", "cache_safe"], "default": "standard"},
            },
            "required": ["trace_path"],
        },
    },
    {
        "name": "mri_audit_mcp_schemas",
        "description": "Measure MCP tool JSON schema token tax, deferred loading savings, and collisions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "server_name": {"type": "string", "default": "custom-mcp"},
                "tools": {"type": "array", "items": {"type": "object"}, "description": "MCP tools/list definitions."},
            },
            "required": ["tools"],
        },
    },
]


class ContextMRIMCPServer:
    """Stateless JSON-RPC 2.0 MCP handler for ContextMRI v2.0."""

    def handle_request(self, req: dict[str, Any]) -> Optional[dict[str, Any]]:
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if req_id is None and method in {"notifications/initialized", "notifications/cancelled"}:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                payload = self._dispatch_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "mri_scan_trace":
            p = Path(str(args["trace_path"])).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Trace file not found: {p}")
            report = analyze_trace(p, model_override=args.get("model"))
            cap = max(1, min(int(args.get("max_findings", 12)), 50))
            return {
                "session_id": report.session_id,
                "source_format": report.source_format,
                "model_name": report.model_name,
                "total_tokens": report.total_tokens,
                "wasted_tokens": report.wasted_tokens,
                "effective_signal_density": report.effective_signal_density,
                "constraint_attention_avg": report.constraint_attention_avg,
                "health_score": report.health_score,
                "health_grade": report.health_grade,
                "dangling_tool_calls": len(report.dangling_tool_call_ids),
                "cache_hit_rate_effective": report.cache_hit_rate_effective,
                "telemetry_ground_truth": report.telemetry.has_ground_truth,
                "findings": [
                    {
                        "id": f.finding_id,
                        "type": f.pathology_type,
                        "severity": f.severity,
                        "title": f.title,
                        "wasted_tokens": f.wasted_tokens,
                        "recommended_action": f.recommended_action,
                    }
                    for f in report.findings[:cap]
                ],
            }

        if name == "mri_simulate_surgery":
            p = Path(str(args["trace_path"])).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Trace file not found: {p}")
            report = analyze_trace(p)
            acts = args.get("actions") or list(ALL_SURGERY_ACTIONS)
            cmode = "cache_safe" if args.get("cache_mode") == "cache_safe" else "standard"
            res = apply_surgery(report, list(acts), cache_mode=cmode)  # type: ignore[arg-type]
            ce = res.cache_economics
            return {
                "applied_actions": res.applied_actions,
                "cache_mode": res.cache_mode,
                "original_tokens": res.original_tokens,
                "cleaned_tokens": res.cleaned_tokens,
                "tokens_saved": res.tokens_saved,
                "reduction_pct": res.reduction_pct,
                "signal_density_before": res.signal_density_before,
                "signal_density_after": res.signal_density_after,
                "constraint_attention_before": res.constraint_attention_before,
                "constraint_attention_after": res.constraint_attention_after,
                "health_score_before": res.health_score_before,
                "health_score_after": res.health_score_after,
                "dangling_calls_repaired": res.dangling_calls_repaired,
                "cache_economics": ce.model_dump(mode="json") if ce else None,
                "action_notes": res.action_notes,
            }

        if name == "mri_replay_ab":
            p = Path(str(args["trace_path"])).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Trace file not found: {p}")
            report = analyze_trace(p)
            cmode = "cache_safe" if args.get("cache_mode") == "cache_safe" else "standard"
            ab = run_ab_replay(report, cache_mode=cmode)  # type: ignore[arg-type]
            return ab.model_dump(mode="json")

        if name == "mri_audit_mcp_schemas":
            tools = args.get("tools") or []
            if not isinstance(tools, list):
                raise ValueError("tools must be a list of MCP tool schemas")
            audit = audit_mcp_tool_definitions(
                tools,
                server_name=str(args.get("server_name", "custom-mcp")),
            )
            return audit.model_dump(mode="json")

        raise ValueError(f"Unknown tool: {name}")


def serve_stdio(stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    server = ContextMRIMCPServer()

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
            resp = server.handle_request(req)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
