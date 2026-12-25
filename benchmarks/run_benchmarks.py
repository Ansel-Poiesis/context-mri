"""Reproducible ContextMRI v3.1 Benchmark Suite.

Runs deterministic end-to-end benchmarks across bundled traces and synthetic MCP fleets:
1. 20-turn Billing Audit (Anthropic/Claude Code JSONL)
2. ChaosLLM Attack Trace (OpenAI Chat JSONL with tool poisoning & retries)
3. Interrupted Codex CLI Trace (96%+ KV cache hit telemetry, duplicate `exec` reads, dangling tool_call)
4. Multi-Server MCP Fleet Bloat & Deferred Loading Benchmark

Writes measured results to `docs/BENCHMARKS.md` (zero fabricated live-LLM numbers).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from context_mri.analyzer import analyze_trace
from context_mri.guard import ContextGuard
from context_mri.mcp_auditor import audit_mcp_tool_definitions, build_fleet_report
from context_mri.mcp_proxy import META_TOOLS
from context_mri.replay import run_ab_replay
from context_mri.surgeon import apply_surgery
from context_mri.tokenizer import estimate_tokens


def _build_synthetic_mcp_fleet() -> tuple[list, list]:
    """Deterministic 4-server, 28-tool MCP fleet mirroring real multi-MCP bloat & collisions."""
    specs = {
        "github-mcp": [
            ("list_issues", "List and search GitHub repository issues with labels, assignees, and status.", {"repo": {"type": "string"}, "state": {"type": "string"}}),
            ("search_issues", "Search and list GitHub repository issues by query, labels, and state.", {"repo": {"type": "string"}, "query": {"type": "string"}}),
            ("list_pull_requests", "List pull requests in a repository with diff metadata.", {"repo": {"type": "string"}}),
            ("get_file_contents", "Read file contents at a given ref.", {"repo": {"type": "string"}, "path": {"type": "string"}}),
            ("create_pull_request", "Open a new pull request.", {"repo": {"type": "string"}, "title": {"type": "string"}, "head": {"type": "string"}, "base": {"type": "string"}}),
            ("merge_pull_request", "Merge an approved pull request.", {"repo": {"type": "string"}, "pr_number": {"type": "integer"}}),
        ],
        "jira-mcp": [
            ("search_issues", "Search and list Jira project issues by JQL query, status, and assignee.", {"project": {"type": "string"}, "jql": {"type": "string"}}),
            ("list_sprints", "List active and archived Jira sprints.", {"board_id": {"type": "integer"}}),
            ("update_issue", "Update fields on a Jira issue.", {"issue_key": {"type": "string"}, "fields": {"type": "object"}}),
            ("add_comment", "Add a markdown comment to an issue.", {"issue_key": {"type": "string"}, "body": {"type": "string"}}),
        ],
        "postgres-mcp": [
            ("query_sql", "Execute read-only SQL query against PostgreSQL.", {"sql": {"type": "string"}, "limit": {"type": "integer"}}),
            ("list_tables", "List all tables in a PostgreSQL schema.", {"schema": {"type": "string"}}),
            ("describe_table", "Inspect column types and indexes for a table.", {"table": {"type": "string"}}),
            ("explain_query", "Run EXPLAIN ANALYZE on a SQL statement.", {"sql": {"type": "string"}}),
        ],
        "observability-mcp": [
            ("inspect_cpu_throttling", "Read Kubernetes container CFS CPU throttling ratios for one pod.", {"pod_name": {"type": "string"}, "namespace": {"type": "string"}, "limit": {"type": "integer"}}),
            ("profile_heap_allocations", "Capture Go/Python live heap allocation flamegraph top frames.", {"process_pid": {"type": "integer"}, "sample_seconds": {"type": "integer"}}),
            ("measure_p99_latency", "Compute HTTP endpoint p99 tail latency histogram over a time slice.", {"route_path": {"type": "string"}, "window": {"type": "string"}}),
            ("count_http_5xx", "Aggregate gateway 502/503/504 upstream error bursts by edge region.", {"edge_pop": {"type": "string"}, "since_iso": {"type": "string"}}),
            ("check_kafka_consumer_lag", "Inspect consumer group partition offset lag on Kafka broker clusters.", {"consumer_group": {"type": "string"}, "topic": {"type": "string"}}),
            ("audit_db_conn_pool", "Report active, idle, and waiting PostgreSQL PgBouncer pool connections.", {"pool_id": {"type": "string"}}),
            ("track_redis_evictions", "Inspect Redis LRU key eviction rate and memory fragmentation ratio.", {"redis_shard": {"type": "string"}}),
            ("sample_disk_iops", "Fetch NVMe block device read/write IOPS and await queue milliseconds.", {"node_host": {"type": "string"}, "device": {"type": "string"}}),
            ("trace_grpc_retries", "List gRPC unary RPC deadline exceeded and retry amplification counts.", {"grpc_service": {"type": "string"}}),
            ("analyze_gc_pauses", "Summarize JVM/CLR stop-the-world garbage collection pause durations.", {"jvm_instance": {"type": "string"}}),
            ("detect_thread_deadlocks", "Inspect blocked mutex owners and thread starvation stacks.", {"worker_id": {"type": "string"}}),
            ("probe_dns_resolution", "Measure CoreDNS recursive lookup failure rate and NXDOMAIN spikes.", {"zone_name": {"type": "string"}}),
            ("verify_tls_expiry", "Check X.509 certificate remaining validity days on ingress listeners.", {"hostname": {"type": "string"}}),
            ("monitor_celery_queue", "Check pending task backlog depth and worker heartbeats per queue.", {"queue_name": {"type": "string"}}),
        ],
    }
    reports = []
    tagged = []
    for srv, defs in specs.items():
        tools = [
            {
                "name": name,
                "description": desc,
                "inputSchema": {"type": "object", "properties": props, "required": list(props.keys())[:1]},
            }
            for name, desc, props in defs
        ]
        reports.append(audit_mcp_tool_definitions(tools, server_name=srv, source_kind="static_json"))
        for t in tools:
            tagged.append((srv, t))
    return reports, tagged


def run_all_benchmarks(*, write_markdown: bool = True) -> dict:
    traces = [
        ("20-Turn Billing Audit (Claude Code)", ROOT / "examples" / "bloated_agent_session.jsonl"),
        ("ChaosLLM Attack Trace (OpenAI)", ROOT / "examples" / "chaos_attack_trace.v1.jsonl"),
        ("Interrupted Codex CLI (96.5% Cache Hit)", ROOT / "examples" / "dangling_codex_session.jsonl"),
    ]

    trace_rows = []
    for label, path in traces:
        if not path.is_file():
            continue
        t0 = time.perf_counter()
        rep = analyze_trace(path)
        std = apply_surgery(rep, cache_mode="standard")
        safe = apply_surgery(rep, ["pin_constraints_to_edges"], cache_mode="cache_safe")
        ab = run_ab_replay(rep, surgery=std)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ce = std.cache_economics
        trace_rows.append(
            {
                "label": label,
                "format": rep.source_format,
                "model": rep.model_name,
                "blocks": rep.total_blocks,
                "tokens_before": rep.total_tokens,
                "tokens_after": std.cleaned_tokens,
                "reduction_pct": std.reduction_pct,
                "health_before": rep.health_score,
                "health_after": std.health_score_after,
                "pairing_before": ab.before.tool_pairing_valid,
                "pairing_after": ab.after.tool_pairing_valid,
                "anthropic_valid": ab.after.anthropic_protocol_valid,
                "responses_valid": ab.after.responses_protocol_valid,
                "cache_hit_pct": round(rep.cache_hit_rate_effective * 100.0, 1),
                "cache_verdict": ce.verdict if ce else "NO_OP",
                "break_even_turns": ce.break_even_turns if ce else None,
                "safe_prefix_kept_pct": safe.cache_economics.prefix_preserved_pct if safe.cache_economics else 100.0,
                "elapsed_ms": elapsed_ms,
            }
        )

    t1 = time.perf_counter()
    srv_reports, tagged = _build_synthetic_mcp_fleet()
    fleet = build_fleet_report(srv_reports, tagged)
    mcp_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    proxy_meta_tokens = sum(estimate_tokens(t) for t in META_TOOLS)
    proxy_reduction_pct = (
        round((1.0 - proxy_meta_tokens / fleet.total_schema_tokens) * 100.0, 1)
        if fleet.total_schema_tokens > 0
        else 0.0
    )

    # ContextGuard runtime middleware overhead check
    demo_rep = analyze_trace(ROOT / "examples" / "bloated_agent_session.jsonl")
    raw_msgs = apply_surgery(demo_rep, []).cleaned_messages
    guard = ContextGuard(model="claude-sonnet-4-5", policy="auto", projected_turns=2, assumed_cache_hit_rate=0.98)
    _opt, guard_dec = guard.optimize_openai(raw_msgs)

    results = {
        "traces": trace_rows,
        "mcp_fleet": {
            "servers": fleet.server_count,
            "tools": fleet.total_tool_count,
            "eager_tokens_per_turn": fleet.total_schema_tokens,
            "deferred_tokens_per_turn": fleet.fleet_deferred_plan.post_deferral_tokens_per_turn if fleet.fleet_deferred_plan else fleet.total_schema_tokens,
            "deferred_savings_pct": fleet.fleet_deferred_plan.savings_pct if fleet.fleet_deferred_plan else 0.0,
            "mcp_proxy_tokens_per_turn": proxy_meta_tokens,
            "mcp_proxy_reduction_pct": proxy_reduction_pct,
            "intra_collisions": sum(len(s.collisions) for s in fleet.servers),
            "cross_server_collisions": len(fleet.cross_server_collisions),
            "elapsed_ms": mcp_ms,
        },
        "runtime_guard": {
            "scenario": "20-turn billing trace @ 98% cache hit, 2 remaining turns",
            "decision": guard_dec.decision,
            "prefix_preserved_pct": guard_dec.prefix_preserved_pct,
            "latency_ms": guard_dec.latency_ms,
        },
    }

    if write_markdown:
        md_lines = [
            "# ContextMRI v3.1 Reproducible Benchmark Results",
            "",
            "> Generated deterministically by `python -B -X utf8 benchmarks/run_benchmarks.py` (zero external API keys, zero synthetic live-LLM claims).",
            "",
            "## 1. Agent Session Trace Diagnostics, Surgery & KV Cache Economics",
            "",
            "| Workload | Format | Tokens (Before -> After) | Health | Protocol Pairing (OAI / Anth / Resp) | KV Cache Hit | Cache Verdict (Break-Even) | Latency |",
            "| --- | --- | --- | --- | --- | ---: | --- | ---: |",
        ]
        for r in trace_rows:
            be = f"{r['break_even_turns']}t" if r["break_even_turns"] is not None else "N/A"
            proto = f"{r['pairing_before']}->{r['pairing_after']} / {r['anthropic_valid']} / {r['responses_valid']}"
            md_lines.append(
                f"| {r['label']} | `{r['format']}` | {r['tokens_before']:,} -> {r['tokens_after']:,} (-{r['reduction_pct']:.1f}%) | "
                f"{r['health_before']} -> {r['health_after']} | {proto} | {r['cache_hit_pct']:.1f}% | `{r['cache_verdict']}` ({be}) | {r['elapsed_ms']} ms |"
            )

        mf = results["mcp_fleet"]
        rg = results["runtime_guard"]
        md_lines.extend(
            [
                "",
                "## 2. Multi-Server MCP Fleet Schema Tax, Deferred Loading & Live `mcp-proxy` Benchmark",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Audited Fleet | {mf['servers']} MCP servers / {mf['tools']} tools |",
                f"| Eager Schema Tax | {mf['eager_tokens_per_turn']:,} tokens/turn ({mf['eager_tokens_per_turn'] * 20:,} tokens / 20 turns) |",
                f"| Post-Deferral Tax (`defer_loading`) | {mf['deferred_tokens_per_turn']:,} tokens/turn (**-{mf['deferred_savings_pct']:.1f}%**) |",
                f"| Wrapped via `context-mri mcp-proxy` (2 Meta-Tools) | **{mf['mcp_proxy_tokens_per_turn']:,} tokens/turn (-{mf['mcp_proxy_reduction_pct']:.1f}%)** |",
                f"| Collisions Detected | {mf['intra_collisions']} intra-server + {mf['cross_server_collisions']} cross-server |",
                f"| Audit Latency | {mf['elapsed_ms']} ms |",
                "",
                "## 3. Runtime `ContextGuard` Middleware Auto-Routing Benchmark",
                "",
                "| Scenario | Decision | KV Prefix Preserved | Overhead |",
                "| --- | --- | ---: | ---: |",
                f"| {rg['scenario']} | `{rg['decision']}` | {rg['prefix_preserved_pct']:.1f}% | {rg['latency_ms']} ms |",
                "",
            ]
        )
        out_path = ROOT / "docs" / "BENCHMARKS.md"
        out_path.write_text("\n".join(md_lines), encoding="utf-8")

    return results


if __name__ == "__main__":
    res = run_all_benchmarks(write_markdown=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))
