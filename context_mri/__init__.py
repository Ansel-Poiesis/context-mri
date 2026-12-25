"""ContextMRI v3.0: Agent Context MRI, KV Prompt Cache Economics, Runtime Guard, Deferred MCP Proxy, Regression Diff, SARIF & Local Cockpit."""

from .analyzer import analyze_blocks, analyze_trace
from .cache_economics import compute_cache_economics
from .diff import MCPDiffReport, TraceDiffReport, diff_mcp_audits, diff_traces, format_diff_markdown
from .discover import DiscoveredSession, discover_local_sessions
from .io_utils import atomic_write_text
from .guard import (
    ContextGuard,
    GuardDecision,
    GuardedAnthropicClient,
    GuardedAsyncAnthropicClient,
    GuardedAsyncOpenAIClient,
    GuardedOpenAIClient,
    make_langgraph_context_guard_node,
    wrap_anthropic_client,
    wrap_async_anthropic_client,
    wrap_async_openai_client,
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
from .sarif import mcp_audit_to_sarif, report_to_sarif, write_sarif
from .server import CockpitState, create_cockpit_server, run_cockpit_server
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
from .watcher import WatchSnapshot, evaluate_watch_snapshot, run_watch_loop

__all__ = [
    "ALL_SURGERY_ACTIONS",
    "AttentionSlot",
    "CacheEconomics",
    "CockpitState",
    "ContextBlock",
    "ContextGuard",
    "DeferredMCPProxy",
    "DiscoveredSession",
    "DownstreamServerSpec",
    "GuardDecision",
    "GuardedAnthropicClient",
    "GuardedAsyncAnthropicClient",
    "GuardedAsyncOpenAIClient",
    "GuardedOpenAIClient",
    "MCPAuditReport",
    "MCPCIGateResult",
    "MCPDiffReport",
    "MCPFleetAuditReport",
    "MRIScanReport",
    "PathologyFinding",
    "RoleTokenBreakdown",
    "SurgeryAction",
    "SurgeryResult",
    "TraceDiffReport",
    "UsageTelemetry",
    "WatchSnapshot",
    "analyze_blocks",
    "analyze_trace",
    "apply_surgery",
    "atomic_write_text",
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
    "create_cockpit_server",
    "diff_mcp_audits",
    "diff_traces",
    "discover_local_mcp_fleet",
    "discover_local_sessions",
    "estimate_cost_usd",
    "estimate_tokens",
    "evaluate_mcp_ci_gate",
    "evaluate_watch_snapshot",
    "export_deferred_manifest",
    "export_messages_json",
    "format_diff_markdown",
    "get_model_spec",
    "make_langgraph_context_guard_node",
    "mcp_audit_to_sarif",
    "render_mcp_html_report",
    "report_to_sarif",
    "run_cockpit_server",
    "run_watch_loop",
    "serve_proxy_stdio",
    "wrap_anthropic_client",
    "wrap_async_anthropic_client",
    "wrap_async_openai_client",
    "wrap_openai_client",
    "write_mcp_html_report",
    "write_sarif",
]

__version__ = "3.1.0"
