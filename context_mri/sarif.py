"""Standards-compliant SARIF 2.1.0 Exporter for GitHub Code Scanning & CI Security/Quality Tabs.

Emits valid Static Analysis Results Interchange Format (SARIF) v2.1.0 JSON for both:
- Agent trace pathology scans (`MRIScanReport`, rules `CTX001`–`CTX008`)
- MCP server / fleet schema tax & collision audits (`MCPAuditReport` / `MCPFleetAuditReport`, rules `MCP001`–`MCP005`)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional, Union

from .mcp_auditor import MCPAuditReport, MCPFleetAuditReport
from .models import MRIScanReport

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "ContextMRI"
TOOL_VERSION = "3.0.0"
TOOL_INFO_URI = "https://github.com/Ansel-Poiesis/context-mri"

TRACE_RULE_MAP: dict[str, dict[str, str]] = {
    "stale_tool_bloat": {
        "id": "CTX001",
        "name": "StaleToolReadBloat",
        "short": "Superseded or duplicate read-only tool payload bloats context window.",
        "help": "Prune superseded read snapshots or enable ContextGuard to keep only the latest authoritative file/query state.",
        "level": "warning",
    },
    "retry_spiral": {
        "id": "CTX002",
        "name": "RetrySpiralBloat",
        "short": "Repeated failed tool-call retries pollute the active context window.",
        "help": "Collapse failed retry sequences into a compact summary once the final call succeeds.",
        "level": "error",
    },
    "buried_constraint": {
        "id": "CTX003",
        "name": "BuriedConstraintRisk",
        "short": "Critical rule or constraint sits in the Lost-in-the-Middle attention trough.",
        "help": "Pin critical constraints to primacy/recency edges (or append a cache-safe recency anchor).",
        "level": "error",
    },
    "verbose_tool_output": {
        "id": "CTX004",
        "name": "VerboseToolOutputBloat",
        "short": "Unbounded or overly verbose tool output consumes disproportionate tokens.",
        "help": "Cap tool outputs via pagination limits or wrap the MCP server with `context-mri mcp-proxy --max-output-tokens`.",
        "level": "warning",
    },
    "redundant_instruction": {
        "id": "CTX005",
        "name": "RedundantInstructionBloat",
        "short": "Duplicated system or instruction boilerplate inflates every turn.",
        "help": "Consolidate repeated instructions into a single stable cacheable system prefix.",
        "level": "note",
    },
    "low_snr_bloat": {
        "id": "CTX006",
        "name": "LowSignalToNoiseRatio",
        "short": "Overall context signal-to-noise density is critically degraded.",
        "help": "Run `context-mri surgery` or enable `ContextGuard` to reclaim wasted tokens.",
        "level": "warning",
    },
    "dangling_tool_call": {
        "id": "CTX007",
        "name": "DanglingToolCallProtocolViolation",
        "short": "Unresolved assistant tool_call without matching tool result causes HTTP 400 errors.",
        "help": "Close dangling tool_call IDs via ContextMRI surgery or `ContextGuard(policy='repair_only')` before replay.",
        "level": "error",
    },
    "embedded_tool_bloat": {
        "id": "CTX008",
        "name": "EmbeddedToolSchemaTax",
        "short": "Heavy inline tool/MCP JSON schemas burn thousands of tokens per turn.",
        "help": "Switch eager tools to Deferred Loading via `context-mri mcp-proxy` to cut schema overhead by 85-99%.",
        "level": "warning",
    },
}

MCP_RULES: dict[str, dict[str, str]] = {
    "MCP001": {
        "id": "MCP001",
        "name": "MCPOversizedToolSchema",
        "short": "MCP tool definition exceeds recommended schema token budget (>450 tokens).",
        "help": "Trim redundant prose/examples in tool descriptions or defer the tool behind `context-mri mcp-proxy`.",
        "level": "warning",
    },
    "MCP002": {
        "id": "MCP002",
        "name": "MCPUnboundedListTool",
        "short": "List/search/query MCP tool lacks a pagination or output limit parameter.",
        "help": "Add an explicit `limit` / `max_results` / `page_size` parameter to prevent unbounded context blowups.",
        "level": "error",
    },
    "MCP003": {
        "id": "MCP003",
        "name": "MCPDeepSchemaNesting",
        "short": "MCP inputSchema has excessive JSON nesting depth (>= 4 levels).",
        "help": "Flatten nested input parameters to improve LLM tool-call reliability and cut token overhead.",
        "level": "note",
    },
    "MCP004": {
        "id": "MCP004",
        "name": "MCPToolSemanticCollision",
        "short": "Two MCP tools have highly overlapping names, descriptions, or parameters.",
        "help": "Merge overlapping tools, sharpen action verbs, or isolate them behind separate deferred namespaces.",
        "level": "error",
    },
    "MCP005": {
        "id": "MCP005",
        "name": "MCPHighEagerSchemaTax",
        "short": "Eager MCP tool catalog consumes heavy per-turn input tokens (>4,000 tokens/turn).",
        "help": "Adopt Deferred Loading (`context-mri mcp-proxy`) so only compact search/call meta-tools stay eager.",
        "level": "warning",
    },
}


def _severity_to_sarif_level(severity: str) -> str:
    sev = (severity or "").lower()
    if sev in {"critical", "high"}:
        return "error"
    if sev == "medium":
        return "warning"
    return "note"


def _normalize_artifact_uri(raw_path: str, fallback: str = "trace.jsonl") -> str:
    """Convert any local/OS path into a safe relative POSIX URI acceptable by GitHub Code Scanning."""
    s = (raw_path or "").strip()
    if not s or s.startswith("<"):
        return fallback
    try:
        p = Path(s)
        if p.is_absolute():
            try:
                rel = p.relative_to(Path.cwd())
                return rel.as_posix()
            except ValueError:
                return f"{fallback.split('/')[0]}/{p.name}" if "/" in fallback else p.name
        clean = os.path.normpath(s).replace("\\", "/").lstrip("./")
        while clean.startswith("../"):
            clean = clean[3:]
        return clean or fallback
    except Exception:
        return fallback


def _build_rule_descriptors(rule_defs: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for meta in rule_defs.values():
        rules.append(
            {
                "id": meta["id"],
                "name": meta["name"],
                "shortDescription": {"text": meta["short"]},
                "help": {"text": meta["help"]},
                "defaultConfiguration": {"level": meta["level"]},
                "properties": {"tags": ["llm", "context-engineering", "context-mri"]},
            }
        )
    return rules


def report_to_sarif(
    report: MRIScanReport,
    *,
    artifact_uri: Optional[str] = None,
) -> dict[str, Any]:
    """Convert an `MRIScanReport` into a SARIF 2.1.0 document."""
    uri = _normalize_artifact_uri(artifact_uri or report.source_path, fallback="traces/session.jsonl")
    results: list[dict[str, Any]] = []

    for finding in report.findings:
        rule = TRACE_RULE_MAP.get(finding.pathology_type) or {
            "id": "CTX999",
            "name": "ContextPathology",
            "level": "warning",
        }
        start_line = (min(finding.block_indices) + 1) if finding.block_indices else 1
        end_line = (max(finding.block_indices) + 1) if finding.block_indices else start_line
        results.append(
            {
                "ruleId": rule["id"],
                "level": _severity_to_sarif_level(finding.severity),
                "message": {
                    "text": (
                        f"{finding.title}: {finding.diagnosis} "
                        f"(wasted_tokens={finding.wasted_tokens:,}, severity={finding.severity})"
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                            "region": {"startLine": max(1, start_line), "endLine": max(1, end_line)},
                        }
                    }
                ],
                "properties": {
                    "finding_id": finding.finding_id,
                    "pathology_type": finding.pathology_type,
                    "severity": finding.severity,
                    "wasted_tokens": finding.wasted_tokens,
                    "compounded_waste_tokens": finding.compounded_waste_tokens,
                    "block_indices": list(finding.block_indices),
                    "recommended_action": finding.recommended_action,
                    "session_id": report.session_id,
                    "health_score": report.health_score,
                },
            }
        )

    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "informationUri": TOOL_INFO_URI,
                        "rules": _build_rule_descriptors(TRACE_RULE_MAP),
                    }
                },
                "results": results,
                "properties": {
                    "session_id": report.session_id,
                    "model_name": report.model_name,
                    "total_tokens": report.total_tokens,
                    "wasted_tokens": report.wasted_tokens,
                    "health_score": report.health_score,
                },
            }
        ],
    }


def mcp_audit_to_sarif(
    audit: Union[MCPAuditReport, MCPFleetAuditReport],
    *,
    artifact_uri: Optional[str] = None,
) -> dict[str, Any]:
    """Convert an `MCPAuditReport` or `MCPFleetAuditReport` into a SARIF 2.1.0 document."""
    servers = audit.servers if isinstance(audit, MCPFleetAuditReport) else [audit]
    cross_collisions = audit.cross_server_collisions if isinstance(audit, MCPFleetAuditReport) else []
    default_uri = artifact_uri or (
        "mcp-audit/fleet.json" if isinstance(audit, MCPFleetAuditReport) else f"mcp-audit/{audit.server_name}.json"
    )
    uri = _normalize_artifact_uri(default_uri, fallback="mcp-audit/schema.json")
    results: list[dict[str, Any]] = []

    if audit.total_schema_tokens > 4000:
        results.append(
            {
                "ruleId": "MCP005",
                "level": "warning" if audit.total_schema_tokens <= 12000 else "error",
                "message": {
                    "text": (
                        f"Eager MCP schema tax is {audit.total_schema_tokens:,} tokens/turn "
                        f"({audit.window_share_pct:.1f}% of context window, ${audit.compounded_20turn_cost_usd:.3f}/20 turns). "
                        "Use `context-mri mcp-proxy` Deferred Loading."
                    )
                },
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": 1}}}],
                "properties": {
                    "total_schema_tokens": audit.total_schema_tokens,
                    "window_share_pct": audit.window_share_pct,
                },
            }
        )

    line_cursor = 1
    for srv in servers:
        for t in srv.tools:
            line_cursor += 1
            qname = f"{srv.server_name}:{t.name}"
            if t.tokens > 450:
                results.append(
                    {
                        "ruleId": "MCP001",
                        "level": "error" if t.tokens > 900 else "warning",
                        "message": {
                            "text": (
                                f"MCP tool `{qname}` consumes {t.tokens:,} schema tokens/turn "
                                f"(compressible by ~{t.compressible_savings:,} tok)."
                            )
                        },
                        "locations": [
                            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line_cursor}}}
                        ],
                        "properties": {"server": srv.server_name, "tool": t.name, "tokens": t.tokens},
                    }
                )
            if t.is_listy and not t.has_pagination_cap:
                results.append(
                    {
                        "ruleId": "MCP002",
                        "level": "error",
                        "message": {
                            "text": (
                                f"Unbounded list/search MCP tool `{qname}` lacks a pagination cap "
                                "(limit/max_results/page_size), risking massive context overflow."
                            )
                        },
                        "locations": [
                            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line_cursor}}}
                        ],
                        "properties": {"server": srv.server_name, "tool": t.name},
                    }
                )
            if t.max_nesting_depth >= 4:
                results.append(
                    {
                        "ruleId": "MCP003",
                        "level": "note",
                        "message": {
                            "text": f"MCP tool `{qname}` has deeply nested JSON inputSchema (depth={t.max_nesting_depth})."
                        },
                        "locations": [
                            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line_cursor}}}
                        ],
                        "properties": {"server": srv.server_name, "tool": t.name, "depth": t.max_nesting_depth},
                    }
                )
        for c in srv.collisions:
            results.append(
                {
                    "ruleId": "MCP004",
                    "level": "error" if c.similarity >= 0.7 else "warning",
                    "message": {
                        "text": (
                            f"Intra-server semantic tool collision: `{c.server_a}:{c.tool_a}` vs "
                            f"`{c.server_b}:{c.tool_b}` (similarity={c.similarity:.2f}). {c.recommendation}"
                        )
                    },
                    "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": 1}}}],
                    "properties": {
                        "tool_a": f"{c.server_a}:{c.tool_a}",
                        "tool_b": f"{c.server_b}:{c.tool_b}",
                        "similarity": c.similarity,
                    },
                }
            )

    for c in cross_collisions:
        results.append(
            {
                "ruleId": "MCP004",
                "level": "error" if c.similarity >= 0.7 else "warning",
                "message": {
                    "text": (
                        f"Cross-server semantic tool collision: `{c.server_a}:{c.tool_a}` vs "
                        f"`{c.server_b}:{c.tool_b}` (similarity={c.similarity:.2f}). {c.recommendation}"
                    )
                },
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": 1}}}],
                "properties": {
                    "tool_a": f"{c.server_a}:{c.tool_a}",
                    "tool_b": f"{c.server_b}:{c.tool_b}",
                    "similarity": c.similarity,
                    "cross_server": True,
                },
            }
        )

    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "informationUri": TOOL_INFO_URI,
                        "rules": _build_rule_descriptors(MCP_RULES),
                    }
                },
                "results": results,
                "properties": {
                    "total_schema_tokens": audit.total_schema_tokens,
                    "health_score": (
                        audit.overall_health_score if isinstance(audit, MCPFleetAuditReport) else audit.health_score
                    ),
                },
            }
        ],
    }


def write_sarif(payload: dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Write a SARIF 2.1.0 payload as UTF-8 JSON (no BOM)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out
