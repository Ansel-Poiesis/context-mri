"""Standards-compliant SARIF 2.1.0 Exporter for GitHub Code Scanning & CI Security/Quality Tabs (v4.0).

Emits valid Static Analysis Results Interchange Format (SARIF) v2.1.0 JSON for both:
- Agent trace pathology scans (`MRIScanReport`, rules `CTX001`–`CTX012`)
- MCP server / fleet schema tax, collision & rug-pull audits (`MCPAuditReport` / `MCPFleetAuditReport`, rules `MCP001`–`MCP006`)
- Default secret & host-path redaction (`redact=True`) across all SARIF outputs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional, Union

from .io_utils import atomic_write_text
from .mcp_auditor import MCPAuditReport, MCPFleetAuditReport
from .models import MRIScanReport
from .redactor import redact_report, redact_text, redact_url, redact_value

_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "ContextMRI"
TOOL_VERSION = "4.0.0"
TOOL_INFO_URI = "https://github.com/Ansel-Poiesis/context-mri"

TRACE_RULE_MAP: dict[str, dict[str, Any]] = {
    "stale_tool_bloat": {
        "id": "CTX001",
        "name": "StaleToolReadBloat",
        "short": "Superseded or duplicate read-only tool payload bloats context window.",
        "help": "Prune superseded read snapshots or enable ContextGuard to keep only the latest authoritative file/query state.",
        "level": "warning",
        "tags": ["llm", "context-engineering", "context-mri"],
    },
    "retry_spiral": {
        "id": "CTX002",
        "name": "RetrySpiralBloat",
        "short": "Repeated failed tool-call retries pollute the active context window.",
        "help": "Collapse failed retry sequences into a compact summary once the final call succeeds.",
        "level": "error",
        "tags": ["llm", "context-engineering", "context-mri"],
    },
    "buried_constraint": {
        "id": "CTX003",
        "name": "BuriedConstraintRisk",
        "short": "Critical rule or constraint sits in the Lost-in-the-Middle attention trough.",
        "help": "Pin critical constraints to primacy/recency edges (or append a cache-safe recency anchor).",
        "level": "error",
        "tags": ["llm", "context-engineering", "context-mri", "safety"],
    },
    "verbose_tool_output": {
        "id": "CTX004",
        "name": "VerboseToolOutputBloat",
        "short": "Unbounded or overly verbose tool output consumes disproportionate tokens.",
        "help": "Cap tool outputs via pagination limits or wrap the MCP server with `context-mri mcp-proxy --max-output-tokens`.",
        "level": "warning",
        "tags": ["llm", "context-engineering", "context-mri"],
    },
    "redundant_instruction": {
        "id": "CTX005",
        "name": "RedundantInstructionBloat",
        "short": "Duplicated system or instruction boilerplate inflates every turn.",
        "help": "Consolidate repeated instructions into a single stable cacheable system prefix.",
        "level": "note",
        "tags": ["llm", "context-engineering", "context-mri"],
    },
    "low_snr_bloat": {
        "id": "CTX006",
        "name": "LowSignalToNoiseRatio",
        "short": "Overall context signal-to-noise density is critically degraded across diffuse low-signal blocks.",
        "help": "Run `context-mri surgery` or enable `ContextGuard` to reclaim wasted tokens.",
        "level": "warning",
        "tags": ["llm", "context-engineering", "context-mri"],
    },
    "dangling_tool_call": {
        "id": "CTX007",
        "name": "DanglingToolCallProtocolViolation",
        "short": "Unresolved assistant tool_call without matching tool result causes HTTP 400 errors.",
        "help": "Close dangling tool_call IDs via ContextMRI surgery or `ContextGuard(policy='repair_only')` before replay.",
        "level": "error",
        "tags": ["llm", "context-engineering", "context-mri", "protocol"],
    },
    "embedded_tool_bloat": {
        "id": "CTX008",
        "name": "EmbeddedToolSchemaTax",
        "short": "Heavy inline tool/MCP JSON schemas burn thousands of tokens per turn.",
        "help": "Switch eager tools to Deferred Loading via `context-mri mcp-proxy` to cut schema overhead by 85-99%.",
        "level": "warning",
        "tags": ["llm", "context-engineering", "context-mri", "mcp"],
    },
    "cache_divergence": {
        "id": "CTX009",
        "name": "CacheDivergencePrefixBust",
        "short": "Dynamic system prefix tokens or mid-session mutations bust KV prompt caching.",
        "help": "Move volatile timestamps, UUIDs, and request IDs out of block #0 into trailing user messages or metadata.",
        "level": "error",
        "tags": ["llm", "context-engineering", "context-mri", "kv-cache", "cost"],
    },
    "reasoning_bloat": {
        "id": "CTX010",
        "name": "ReasoningTokenBloat",
        "short": "Excessive thinking/reasoning tokens dominate output or context budget.",
        "help": "Tune reasoning_effort / thinking budget and avoid re-sending stale unsigned reasoning traces across turns.",
        "level": "warning",
        "tags": ["llm", "context-engineering", "context-mri", "reasoning", "cost"],
    },
    "chaos_amplification": {
        "id": "CTX011",
        "name": "ChaosFaultAmplification",
        "short": "Injected chaos/adversarial faults amplified context bloat, retries, or dangling tool calls.",
        "help": "Harden tool input validation, circuit-break retry loops, and isolate untrusted tool outputs (OWASP ASI/MCP).",
        "level": "error",
        "tags": ["llm", "context-engineering", "context-mri", "security", "chaos", "owasp-asi", "owasp-mcp"],
    },
    "subagent_amplification": {
        "id": "CTX012",
        "name": "SubagentContextAmplification",
        "short": "Multi-agent or sidechain fan-out duplicates shared prompt prefixes across subagents (high CAF).",
        "help": "Share compact read-only prefix keys or pass concise state handles instead of broadcasting full parent history.",
        "level": "warning",
        "tags": ["llm", "context-engineering", "context-mri", "multi-agent", "cost"],
    },
}

MCP_RULES: dict[str, dict[str, Any]] = {
    "MCP001": {
        "id": "MCP001",
        "name": "MCPOversizedToolSchema",
        "short": "MCP tool definition exceeds recommended schema token budget (>450 tokens).",
        "help": "Trim redundant prose/examples in tool descriptions or defer the tool behind `context-mri mcp-proxy`.",
        "level": "warning",
        "tags": ["llm", "mcp", "context-mri"],
    },
    "MCP002": {
        "id": "MCP002",
        "name": "MCPUnboundedListTool",
        "short": "List/search/query MCP tool lacks a pagination or output limit parameter.",
        "help": "Add an explicit `limit` / `max_results` / `page_size` parameter to prevent unbounded context blowups.",
        "level": "error",
        "tags": ["llm", "mcp", "context-mri"],
    },
    "MCP003": {
        "id": "MCP003",
        "name": "MCPDeepSchemaNesting",
        "short": "MCP inputSchema has excessive JSON nesting depth (>= 4 levels).",
        "help": "Flatten nested input parameters to improve LLM tool-call reliability and cut token overhead.",
        "level": "note",
        "tags": ["llm", "mcp", "context-mri"],
    },
    "MCP004": {
        "id": "MCP004",
        "name": "MCPToolSemanticCollision",
        "short": "Two MCP tools have highly overlapping names, descriptions, or parameters.",
        "help": "Merge overlapping tools, sharpen action verbs, or isolate them behind separate deferred namespaces.",
        "level": "error",
        "tags": ["llm", "mcp", "context-mri"],
    },
    "MCP005": {
        "id": "MCP005",
        "name": "MCPHighEagerSchemaTax",
        "short": "Eager MCP tool catalog consumes heavy per-turn input tokens (>4,000 tokens/turn).",
        "help": "Adopt Deferred Loading (`context-mri mcp-proxy`) so only compact search/call meta-tools stay eager.",
        "level": "warning",
        "tags": ["llm", "mcp", "context-mri"],
    },
    "MCP006": {
        "id": "MCP006",
        "name": "MCPRugPullSchemaTampering",
        "short": "MCP tool schema or description mutated unexpectedly across snapshots (rug-pull / tool poisoning risk).",
        "help": "Pin tool schema hashes in CI / `context-mri mcp-proxy` and block unauthorized mid-session schema tampering.",
        "level": "error",
        "tags": ["llm", "mcp", "context-mri", "security", "owasp-mcp", "rug-pull"],
    },
}


def _severity_to_sarif_level(severity: str) -> str:
    sev = (severity or "").lower()
    if sev in {"critical", "high"}:
        return "error"
    if sev == "medium":
        return "warning"
    return "note"


def _normalize_artifact_uri(raw_path: str, fallback: str = "trace.jsonl", *, redact: bool = True) -> str:
    """Convert any local/OS path or URL into a safe POSIX/URL URI acceptable by GitHub Code Scanning."""
    s = (raw_path or "").strip()
    if not s or s.startswith("<"):
        return fallback
    if _URI_SCHEME_RE.match(s):
        return redact_url(s) if redact else s
    try:
        # Preserve relative_to(cwd) for clean local paths without embedded URLs,
        # while always scrubbing secrets/URL credentials BEFORE os.path.normpath()
        # so `https://` is never collapsed to `https:/` prior to redaction.
        if "://" not in s:
            raw_p = Path(s)
            if raw_p.is_absolute():
                try:
                    uri = raw_p.relative_to(Path.cwd()).as_posix()
                except ValueError:
                    uri = f"{fallback.split('/')[0]}/{raw_p.name}" if "/" in fallback else raw_p.name
                if redact:
                    uri, _ = redact_text(uri)
                return uri
        if redact:
            s, _ = redact_text(s)
        p = Path(s)
        if p.is_absolute():
            try:
                rel = p.relative_to(Path.cwd())
                uri = rel.as_posix()
            except ValueError:
                uri = f"{fallback.split('/')[0]}/{p.name}" if "/" in fallback else p.name
        else:
            clean = os.path.normpath(s).replace("\\", "/").lstrip("./")
            while clean.startswith("../"):
                clean = clean[3:]
            uri = clean or fallback
        if redact:
            uri, _ = redact_text(uri)
        return uri
    except Exception:
        return fallback


def _build_rule_descriptors(rule_defs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for meta in rule_defs.values():
        tags = list(meta.get("tags") or ["llm", "context-engineering", "context-mri"])
        rules.append(
            {
                "id": meta["id"],
                "name": meta["name"],
                "shortDescription": {"text": meta["short"]},
                "help": {"text": meta["help"]},
                "defaultConfiguration": {"level": meta["level"]},
                "properties": {"tags": tags},
            }
        )
    return rules


def report_to_sarif(
    report: MRIScanReport,
    *,
    artifact_uri: Optional[str] = None,
    redact: bool = True,
) -> dict[str, Any]:
    """Convert an `MRIScanReport` into a SARIF 2.1.0 document (redacting secrets/host paths by default)."""
    active_report = redact_report(report)[0] if redact else report
    uri = _normalize_artifact_uri(
        artifact_uri or active_report.source_path,
        fallback="traces/session.jsonl",
        redact=redact,
    )
    results: list[dict[str, Any]] = []

    for finding in active_report.findings:
        rule = TRACE_RULE_MAP.get(finding.pathology_type) or {
            "id": "CTX999",
            "name": "ContextPathology",
            "level": "warning",
            "tags": ["llm", "context-mri"],
        }
        start_line = (min(finding.block_indices) + 1) if finding.block_indices else 1
        end_line = (max(finding.block_indices) + 1) if finding.block_indices else start_line

        props: dict[str, Any] = {
            "finding_id": finding.finding_id,
            "pathology_type": finding.pathology_type,
            "severity": finding.severity,
            "wasted_tokens": finding.wasted_tokens,
            "compounded_waste_tokens": finding.compounded_waste_tokens,
            "block_indices": list(finding.block_indices),
            "recommended_action": finding.recommended_action,
            "session_id": active_report.session_id,
            "health_score": active_report.health_score,
        }

        if finding.pathology_type == "chaos_amplification":
            ev = finding.evidence if isinstance(finding.evidence, dict) else {}
            chaos = active_report.chaos_correlation
            owasp_asi = list(ev.get("owasp_asi") or chaos.owasp_asi)
            owasp_mcp = list(ev.get("owasp_mcp") or chaos.owasp_mcp)
            toxi_faults = list(ev.get("fault_types") or chaos.fault_types)
            toxi_rules = list(ev.get("rule_ids") or chaos.rule_ids)
            tags = list(dict.fromkeys([
                *(rule.get("tags") or []),
                *[f"OWASP-{tag}" if not str(tag).upper().startswith("OWASP") else str(tag) for tag in owasp_asi],
                *[f"OWASP-{tag}" if not str(tag).upper().startswith("OWASP") else str(tag) for tag in owasp_mcp],
                *[f"toxi:{ft}" for ft in toxi_faults],
            ]))
            props["owasp_asi"] = owasp_asi
            props["owasp_mcp"] = owasp_mcp
            props["toxi_faults"] = toxi_faults
            props["toxi_rules"] = toxi_rules
            props["attributed_retry_tokens"] = ev.get("attributed_retry_tokens", chaos.attributed_retry_tokens)
            props["attributed_dangling_calls"] = ev.get("attributed_dangling_calls", chaos.attributed_dangling_calls)
            props["tags"] = tags

        msg_text = (
            f"{finding.title}: {finding.diagnosis} "
            f"(wasted_tokens={finding.wasted_tokens:,}, severity={finding.severity})"
        )
        if redact:
            msg_text, _ = redact_text(msg_text)
            props, _ = redact_value(props)

        results.append(
            {
                "ruleId": rule["id"],
                "level": _severity_to_sarif_level(finding.severity),
                "message": {"text": msg_text},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                            "region": {"startLine": max(1, start_line), "endLine": max(1, end_line)},
                        }
                    }
                ],
                "properties": props,
            }
        )

    run_props: dict[str, Any] = {
        "session_id": active_report.session_id,
        "model_name": active_report.model_name,
        "total_tokens": active_report.total_tokens,
        "wasted_tokens": active_report.wasted_tokens,
        "health_score": active_report.health_score,
        "reasoning_tax_ratio": active_report.reasoning_tax_ratio,
    }
    if redact:
        run_props, _ = redact_value(run_props)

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
                "properties": run_props,
            }
        ],
    }


def mcp_audit_to_sarif(
    audit: Union[MCPAuditReport, MCPFleetAuditReport],
    *,
    artifact_uri: Optional[str] = None,
    redact: bool = True,
) -> dict[str, Any]:
    """Convert an `MCPAuditReport` or `MCPFleetAuditReport` into a SARIF 2.1.0 document."""
    servers = audit.servers if isinstance(audit, MCPFleetAuditReport) else [audit]
    cross_collisions = audit.cross_server_collisions if isinstance(audit, MCPFleetAuditReport) else []
    if artifact_uri:
        default_uri = artifact_uri
    elif isinstance(audit, MCPFleetAuditReport):
        default_uri = "mcp-audit/fleet.json"
    else:
        srv_uri_part = redact_url(audit.server_name) if (redact and "://" in audit.server_name) else audit.server_name
        default_uri = f"mcp-audit/{srv_uri_part}.json"
    uri = _normalize_artifact_uri(default_uri, fallback="mcp-audit/schema.json", redact=redact)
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
            if getattr(t, "rug_pull_detected", False) or getattr(t, "schema_tampered", False):
                results.append(
                    {
                        "ruleId": "MCP006",
                        "level": "error",
                        "message": {
                            "text": f"MCP tool `{qname}` exhibited rug-pull schema tampering across snapshots."
                        },
                        "locations": [
                            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line_cursor}}}
                        ],
                        "properties": {
                            "server": srv.server_name,
                            "tool": t.name,
                            "tags": ["security", "owasp-mcp", "OWASP-MCP06", "rug-pull"],
                        },
                    }
                )

        # Support server-level rug_pull_alerts (compatible with Track 2A-3 MCP auditor extensions)
        for alert in getattr(srv, "rug_pull_alerts", None) or []:
            alert_dict = alert.model_dump(mode="json") if hasattr(alert, "model_dump") else (
                alert if isinstance(alert, dict) else {"detail": str(alert)}
            )
            tool_name = str(alert_dict.get("tool") or alert_dict.get("tool_name") or "unknown")
            detail = str(alert_dict.get("reason") or alert_dict.get("detail") or "Tool schema hash diverged.")
            results.append(
                {
                    "ruleId": "MCP006",
                    "level": "error",
                    "message": {
                        "text": f"MCP rug-pull schema tampering on `{srv.server_name}:{tool_name}`: {detail}"
                    },
                    "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": 1}}}],
                    "properties": {
                        "server": srv.server_name,
                        "tool": tool_name,
                        "owasp_mcp": ["MCP03", "MCP06"],
                        "tags": ["security", "owasp-mcp", "OWASP-MCP06", "rug-pull"],
                        **alert_dict,
                    },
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

    payload: dict[str, Any] = {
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
    if redact:
        payload, _ = redact_value(payload)
    return payload


def write_sarif(
    payload: dict[str, Any],
    output_path: Union[str, Path],
    *,
    redact: bool = True,
) -> Path:
    """Atomically write a SARIF 2.1.0 payload as UTF-8 JSON (no BOM), scrubbing secrets by default."""
    out_payload = redact_value(payload)[0] if redact else payload
    return atomic_write_text(output_path, json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n")
