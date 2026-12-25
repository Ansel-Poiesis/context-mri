"""ContextMRI v2.5: Agent Context MRI, KV Prompt Cache Economics, Runtime Guard, Deferred MCP Proxy & Live Watch."""

from .analyzer import analyze_blocks, analyze_trace
from .cache_economics import compute_cache_economics
from .discover import DiscoveredSession, discover_local_sessions
from .guard import (
    ContextGuard,
    GuardDecision,
    GuardedAnthropicClient,
    GuardedOpenAIClient,
    wrap_anthropic_client,
    wrap_openai_client,
)
from .mcp_auditor import (
    MCPAuditReport,
    MCPCIGateResult,
    MCPFleetAuditReport,
    audit_cached_schema_dir,
    audit_live_http_mcp_server,
    audit_live_stdio_mcp_server,
    audit_mcp_tool_definitions,
    discover_local_mcp_fleet,
    evaluate_mcp_ci_gate,
    export_deferred_manifest,
)
from .mcp_proxy import DeferredMCPProxy, DownstreamServerSpec, serve_proxy_stdio
from .mcp_reporter import render_mcp_html_report, write_mcp_html_report
from .watcher import WatchSnapshot, evaluate_watch_snapshot, run_watch_loop
from .models import (
    AttentionSlot,
    CacheEconomics,
    ContextBlock,
    MRIScanReport,
    PathologyFinding,
    RoleTokenBreakdown,
    SurgeryAction,
    SurgeryResult,
    UsageTelemetry,
)
from .surgeon import (
    ALL_SURGERY_ACTIONS,
    apply_surgery,
    blocks_to_anthropic_payload,
    blocks_to_openai_messages,
    blocks_to_responses_payload,
    build_export_payload,
    build_surgery_matrix,
    export_messages_json,
)
from .tokenizer import estimate_cost_usd, estimate_tokens, get_model_spec

__all__ = [
    "ALL_SURGERY_ACTIONS",
    "AttentionSlot",
    "CacheEconomics",
    "ContextBlock",
    "ContextGuard",
    "DeferredMCPProxy",
    "DiscoveredSession",
    "DownstreamServerSpec",
    "GuardDecision",
    "GuardedAnthropicClient",
    "GuardedOpenAIClient",
    "MCPAuditReport",
    "MCPCIGateResult",
    "MCPFleetAuditReport",
    "MRIScanReport",
    "PathologyFinding",
    "RoleTokenBreakdown",
    "SurgeryAction",
    "SurgeryResult",
    "UsageTelemetry",
    "WatchSnapshot",
    "analyze_blocks",
    "analyze_trace",
    "apply_surgery",
    "audit_cached_schema_dir",
    "audit_live_http_mcp_server",
    "audit_live_stdio_mcp_server",
    "audit_mcp_tool_definitions",
    "blocks_to_anthropic_payload",
    "blocks_to_openai_messages",
    "blocks_to_responses_payload",
    "build_export_payload",
    "build_surgery_matrix",
    "compute_cache_economics",
    "discover_local_mcp_fleet",
    "discover_local_sessions",
    "estimate_cost_usd",
    "estimate_tokens",
    "evaluate_mcp_ci_gate",
    "evaluate_watch_snapshot",
    "export_deferred_manifest",
    "export_messages_json",
    "get_model_spec",
    "render_mcp_html_report",
    "run_watch_loop",
    "serve_proxy_stdio",
    "wrap_anthropic_client",
    "wrap_openai_client",
    "write_mcp_html_report",
]

__version__ = "2.5.0"
