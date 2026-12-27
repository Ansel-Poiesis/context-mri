"""Core Pydantic v2 data models for ContextMRI v4.0."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


RoleLiteral = Literal["system", "developer", "user", "assistant", "tool"]
BlockTypeLiteral = Literal[
    "system",
    "user",
    "assistant",
    "thinking",
    "tool_call",
    "tool_result",
]
ToolIntentLiteral = Literal["read", "write", "query", "exec", "other"]
PathologyLiteral = Literal[
    "stale_tool_bloat",
    "retry_spiral",
    "buried_constraint",
    "verbose_tool_output",
    "redundant_instruction",
    "low_snr_bloat",
    "dangling_tool_call",
    "embedded_tool_bloat",
    "cache_divergence",
    "reasoning_bloat",
    "chaos_amplification",
    "subagent_amplification",
]
SeverityLiteral = Literal["critical", "high", "medium", "low"]
AttentionZoneLiteral = Literal["primacy", "middle_trough", "recency"]
SurgeryActionLiteral = Literal[
    "prune_stale_tools",
    "collapse_retry_spirals",
    "pin_constraints_to_edges",
    "trim_verbose_tool_outputs",
]
CacheModeLiteral = Literal["standard", "cache_safe"]
CacheVerdictLiteral = Literal[
    "CACHE_SAFE_IMMEDIATE",
    "NET_WIN_FAST",
    "AMORTIZES_IN_HORIZON",
    "CACHE_TRAP",
    "NO_OP",
]
CacheTTLTierLiteral = Literal["auto", "5m", "1h", "implicit", "explicit"]
CompactionTierLiteral = Literal["none", "lossless", "bounded_lossy"]


class RoleTokenBreakdown(BaseModel):
    """Token distribution summary for a single role or block type."""

    model_config = ConfigDict(extra="ignore")

    category: str
    block_count: int = 0
    tokens: int = 0
    pct: float = 0.0


class CallUsageSample(BaseModel):
    """Single API turn telemetry sample for actual-vs-simulated cache cliff detection."""

    model_config = ConfigDict(extra="ignore")

    call_index: int = 0
    turn_index: int = 0
    timestamp: Optional[str] = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    hit_rate: Optional[float] = None


class UsageTelemetry(BaseModel):
    """Ground-truth token & KV prompt cache telemetry extracted directly from trace logs."""

    model_config = ConfigDict(extra="ignore")

    has_ground_truth: bool = False
    api_calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    last_input_tokens: int = 0
    last_cached_input_tokens: int = 0
    observed_cache_hit_rate: Optional[float] = None
    model_context_window: Optional[int] = None
    actual_input_cost_usd: Optional[float] = None
    embedded_tool_schema_tokens: int = 0
    embedded_tool_count: int = 0
    call_series: list[CallUsageSample] = Field(default_factory=list)


class ChaosCorrelationSummary(BaseModel):
    """Causal attribution linking ToxiLLM v3.0 `_toxi`/`_chaos` fault events to context bloat."""

    model_config = ConfigDict(extra="ignore")

    has_chaos_events: bool = False
    total_fault_events: int = 0
    fault_types: list[str] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)
    owasp_asi: list[str] = Field(default_factory=list)
    owasp_mcp: list[str] = Field(default_factory=list)
    attributed_retry_tokens: int = 0
    attributed_dangling_calls: int = 0
    event_details: list[dict[str, Any]] = Field(default_factory=list)


class TraceTreeNode(BaseModel):
    """Subagent / sidechain / span node in a multi-agent execution tree."""

    model_config = ConfigDict(extra="ignore")

    node_id: str
    parent_id: Optional[str] = None
    label: str = ""
    is_sidechain: bool = False
    block_count: int = 0
    tokens: int = 0


class TraceTreeSummary(BaseModel):
    """Multi-agent & subagent context-amplification accounting."""

    model_config = ConfigDict(extra="ignore")

    has_tree: bool = False
    node_count: int = 0
    branch_count: int = 0
    context_amplification_factor: float = 1.0
    shared_prefix_duplicated_tokens: int = 0
    nodes: list[TraceTreeNode] = Field(default_factory=list)


class CacheEconomics(BaseModel):
    """KV Prompt Cache bust penalty, break-even horizon, and net savings analysis."""

    model_config = ConfigDict(extra="ignore")

    cache_mode: CacheModeLiteral = "standard"
    ttl_tier: CacheTTLTierLiteral = "auto"
    assumed_cache_hit_rate: float = 0.85
    telemetry_grounded: bool = False
    first_mutated_block_index: Optional[int] = None
    preserved_prefix_tokens: int = 0
    busted_prefix_tokens: int = 0
    prefix_preserved_pct: float = 100.0
    min_cacheable_tokens: int = 0
    prefix_stride_tokens: int = 1
    cache_rebuild_penalty_usd: float = 0.0
    storage_cost_usd: float = 0.0
    per_turn_uncached_savings_usd: float = 0.0
    per_turn_cached_savings_usd: float = 0.0
    break_even_turns: Optional[int] = None
    projected_turns: int = 10
    projected_uncached_savings_usd: float = 0.0
    projected_net_cached_savings_usd: float = 0.0
    verdict: CacheVerdictLiteral = "NO_OP"
    explanation: str = ""
    ttl_recommendation: str = ""
    cache_cliffs: list[dict[str, Any]] = Field(default_factory=list)
    provider_native_config: dict[str, Any] = Field(default_factory=dict)


class ContextBlock(BaseModel):
    """Atomic normalized slice inside an LLM agent context window."""

    model_config = ConfigDict(extra="ignore")

    block_id: str
    index: int
    turn_index: int = 0
    starts_assistant_message: bool = Field(default=False, exclude=True, repr=False)
    role: RoleLiteral
    block_type: BlockTypeLiteral
    content: str
    tokens: int = Field(default=0, ge=0)
    char_count: int = Field(default=0, ge=0)
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_target: Optional[str] = None
    tool_args_key: Optional[str] = None
    tool_intent: Optional[ToolIntentLiteral] = None
    is_error: bool = False
    has_constraint: bool = False
    constraint_snippets: list[str] = Field(default_factory=list)
    signal_score: float = Field(default=1.0, ge=0.0, le=1.0)
    timestamp: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AttentionSlot(BaseModel):
    """Positional Lost-in-the-Middle heuristic risk projection for one block."""

    model_config = ConfigDict(extra="ignore")

    block_index: int
    start_token: int
    end_token: int
    start_ratio: float = Field(ge=0.0, le=1.0)
    end_ratio: float = Field(ge=0.0, le=1.0)
    midpoint_ratio: float = Field(ge=0.0, le=1.0)
    attention_weight: float = Field(ge=0.0, le=1.0)
    zone: AttentionZoneLiteral
    contains_constraint: bool = False
    risk_level: Literal["safe", "watch", "buried"] = "safe"


class PathologyFinding(BaseModel):
    """Diagnostic lesion detected inside the context window."""

    model_config = ConfigDict(extra="ignore")

    finding_id: str
    pathology_type: PathologyLiteral
    severity: SeverityLiteral
    title: str
    diagnosis: str
    block_indices: list[int] = Field(default_factory=list)
    wasted_tokens: int = 0
    compounded_waste_tokens: int = 0
    recommended_action: Optional[SurgeryActionLiteral] = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class SurgeryAction(BaseModel):
    """Descriptor for an available deterministic surgical intervention."""

    model_config = ConfigDict(extra="ignore")

    action_id: SurgeryActionLiteral
    label: str
    description: str
    enabled: bool = True
    affected_block_indices: list[int] = Field(default_factory=list)
    estimated_tokens_saved: int = 0
    preserve_guarantee: str = ""
    compaction_tier: CompactionTierLiteral = "lossless"


class SurgeryResult(BaseModel):
    """Quantitative counterfactual outcome after applying selected surgeries."""

    model_config = ConfigDict(extra="ignore")

    applied_actions: list[SurgeryActionLiteral] = Field(default_factory=list)
    cache_mode: CacheModeLiteral = "standard"
    compaction_tier: CompactionTierLiteral = "none"
    model_name: str
    original_tokens: int
    cleaned_tokens: int
    tokens_saved: int
    reduction_pct: float
    single_turn_cost_before_usd: float
    single_turn_cost_after_usd: float
    single_turn_savings_usd: float
    projected_turns: int = 10
    projected_session_savings_usd: float
    signal_density_before: float
    signal_density_after: float
    signal_density_gain_pp: float
    constraint_attention_before: float
    constraint_attention_after: float
    health_score_before: int
    health_score_after: int
    dangling_calls_repaired: int = 0
    preserved_invariants_count: int = 0
    total_invariants_count: int = 0
    invariants_intact: bool = True
    cache_economics: Optional[CacheEconomics] = None
    block_dispositions: dict[int, str] = Field(default_factory=dict)
    action_notes: list[str] = Field(default_factory=list)
    cleaned_blocks: list[ContextBlock] = Field(default_factory=list)
    cleaned_attention_slots: list[AttentionSlot] = Field(default_factory=list)
    cleaned_messages: list[dict[str, Any]] = Field(default_factory=list)


class MRIScanReport(BaseModel):
    """Complete ContextMRI diagnostic report for one agent session trace."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    source_path: str
    source_format: str
    model_name: str
    tokenizer_backend: str
    total_blocks: int
    total_turns: int
    total_tokens: int
    context_limit: int
    utilization_pct: float
    role_breakdown: list[RoleTokenBreakdown] = Field(default_factory=list)
    block_type_breakdown: list[RoleTokenBreakdown] = Field(default_factory=list)
    single_turn_input_cost_usd: float
    compounded_session_tokens: int
    compounded_session_cost_usd: float
    wasted_tokens: int
    wasted_ratio_pct: float
    compounded_waste_tokens: int
    effective_signal_density: float
    constraint_attention_avg: float
    context_length_risk_factor: float = 1.0
    reasoning_tax_ratio: float = 0.0
    health_score: int
    health_grade: Literal["healthy", "degraded", "critical"]
    dangling_tool_call_ids: list[str] = Field(default_factory=list)
    cache_hit_rate_effective: float = 0.85
    telemetry: UsageTelemetry = Field(default_factory=UsageTelemetry)
    chaos_correlation: ChaosCorrelationSummary = Field(default_factory=ChaosCorrelationSummary)
    trace_tree: TraceTreeSummary = Field(default_factory=TraceTreeSummary)
    cache_cliffs: list[dict[str, Any]] = Field(default_factory=list)
    blocks: list[ContextBlock] = Field(default_factory=list)
    attention_slots: list[AttentionSlot] = Field(default_factory=list)
    findings: list[PathologyFinding] = Field(default_factory=list)
    recommended_actions: list[SurgeryAction] = Field(default_factory=list)
