"""Zero-dependency zero-trust read-only JSON-RPC 2.0 stdio MCP Server for ContextMRI v4.0."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional, TextIO

from .analyzer import analyze_trace
from .mcp_auditor import audit_mcp_tool_definitions
from .redactor import (
    ensure_within_root,
    redact_report,
    redact_surgery_result,
    redact_text,
    redact_value,
    resolve_allowed_root,
)
from .replay import run_ab_replay
from .surgeon import ALL_SURGERY_ACTIONS, apply_surgery

SERVER_NAME = "context-mri"
SERVER_VERSION = "4.0.0"
PROTOCOL_VERSION = "2025-06-18"

_KNOWN_METHODS = frozenset({"initialize", "ping", "tools/list", "tools/call"})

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
    """Zero-trust sandboxed JSON-RPC 2.0 MCP handler for ContextMRI v4.0."""

    def __init__(
        self,
        *,
        allowed_root: Path | str | None = None,
        redact: bool = True,
    ) -> None:
        self.allowed_root: Path = (
            Path(allowed_root).resolve()
            if allowed_root is not None
            else resolve_allowed_root("CONTEXT_MRI_ALLOWED_ROOT")
        )
        self.redact: bool = bool(redact)

    def _resolve_sandboxed_trace(self, raw_path: Any) -> Path:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Missing required 'trace_path' argument.")
        resolved = ensure_within_root(raw_path, allowed_root=self.allowed_root)
        if not resolved.is_file():
            raise FileNotFoundError("Trace file not found.")
        return resolved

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

        # JSON-RPC 2.0 §4.1: NEVER emit error/response frames for notifications (known or unknown)
        is_notification = (not has_id) or (req_id is None and method not in _KNOWN_METHODS)
        if method.startswith("notifications/") and (not has_id or req_id is None):
            is_notification = True
        if is_notification:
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
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                payload = self._dispatch_tool(name, args)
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
            except PermissionError:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": "Error: Access denied — path is outside the allowed workspace root.",
                            }
                        ],
                        "isError": True,
                    },
                }
            except FileNotFoundError:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": "Error: Trace file not found."}],
                        "isError": True,
                    },
                }
            except Exception as exc:
                msg = str(exc)
                if self.redact:
                    msg, _ = redact_text(msg)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {msg}"}],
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
            p = self._resolve_sandboxed_trace(args.get("trace_path"))
            report = analyze_trace(p, model_override=args.get("model"))
            if self.redact:
                report, _ = redact_report(report)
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
            p = self._resolve_sandboxed_trace(args.get("trace_path"))
            report = analyze_trace(p)
            if self.redact:
                report, _ = redact_report(report)
            acts = args.get("actions") or list(ALL_SURGERY_ACTIONS)
            cmode = "cache_safe" if args.get("cache_mode") == "cache_safe" else "standard"
            res = apply_surgery(report, list(acts), cache_mode=cmode)  # type: ignore[arg-type]
            if self.redact:
                res, _ = redact_surgery_result(res)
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
            p = self._resolve_sandboxed_trace(args.get("trace_path"))
            report = analyze_trace(p)
            if self.redact:
                report, _ = redact_report(report)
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


def serve_stdio(
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
    *,
    allowed_root: Path | str | None = None,
    redact: bool = True,
) -> None:
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    server = ContextMRIMCPServer(allowed_root=allowed_root, redact=redact)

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
            resp = server.handle_payload(req)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
