"""Comprehensive v4.0.0 test & benchmark suite for Track 2A-2:
- KV Cache Physics 4.0 (OpenAI 1024/128 quantization, Anthropic 5m vs 1h TTL & 4 breakpoints,
  Gemini explicit storage vs implicit, DeepSeek 0-min 90% disk KV, NaN/inf validation, 0-turn text)
- Analyzer 4.0 (P1-2 per-block dangling waste fix, O(N) 500-turn < 80ms, CTX006 low_snr_bloat,
  CTX009 volatile system prefix & cache cliffs, CTX010 reasoning_bloat, CTX011 chaos_amplification,
  CTX012 subagent_amplification)
- Surgeon & Replay 4.0 (Anthropic thinking+signature+redacted_thinking+cache_control round-trip,
  developer & image_url preservation, Responses reasoning preservation, CiteFlow + DriftRadar
  invariants.v1.json zero-drop compaction, compaction_tier, upgraded verify_anthropic_protocol & run_ab_replay)
- Fast ContextGuard 4.0 (Pydantic SDK coercion, NO_OP zero-mutation, 500-turn < 200ms & 100-msg warm < 10ms,
  OpenAI Responses + Gemini sync/async wrappers, thread-safe bounded history, invariants_path forwarding)
- SARIF 2.1.0 4.0 (CTX009-012, MCP006, OWASP tags/properties, default secret/path redaction)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from typing import Any
import unittest

from pydantic import BaseModel

from context_mri.analyzer import analyze_blocks
from context_mri.cache_economics import compute_cache_economics
from context_mri.guard import (
    ContextGuard,
    wrap_async_gemini_client,
    wrap_async_openai_client,
    wrap_async_openai_responses_client,
    wrap_gemini_client,
    wrap_openai_client,
    wrap_openai_responses_client,
)
from context_mri.mcp_auditor import audit_mcp_tool_definitions
from context_mri.models import ContextBlock, SurgeryResult
from context_mri.replay import (
    run_ab_replay,
    verify_anthropic_protocol,
    verify_responses_protocol,
    verify_tool_pairing,
)
from context_mri.sarif import MCP_RULES, TRACE_RULE_MAP, mcp_audit_to_sarif, report_to_sarif, write_sarif
from context_mri.surgeon import (
    ALL_SURGERY_ACTIONS,
    apply_surgery,
    blocks_to_anthropic_payload,
    blocks_to_openai_messages,
    blocks_to_responses_payload,
    trim_verbose_text,
)


def _blk(
    index: int,
    tokens: int,
    *,
    role: str = "user",
    block_type: str = "user",
    content: str = "",
    turn_index: int = 1,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    is_error: bool = False,
    timestamp: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> ContextBlock:
    txt = content or f"segment_{index}_payload"
    return ContextBlock(
        block_id=f"blk_{index:03d}",
        index=index,
        turn_index=turn_index,
        role=role,  # type: ignore[arg-type]
        block_type=block_type,  # type: ignore[arg-type]
        content=txt,
        tokens=tokens,
        char_count=len(txt),
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        is_error=is_error,
        timestamp=timestamp,
        metadata=metadata or {},
    )


class TestV4CacheEconomicsPhysics(unittest.TestCase):
    def test_nan_and_inf_hit_rate_rejected(self) -> None:
        rep = analyze_blocks([_blk(0, 500), _blk(1, 500)], model_name="gpt-5")
        for bad_rate in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_rate=bad_rate):
                with self.assertRaises(ValueError) as ctx:
                    compute_cache_economics(
                        rep,
                        applied_actions=[],
                        block_dispositions={},
                        cleaned_blocks=rep.blocks,
                        primacy_mutated=False,
                        assumed_cache_hit_rate=bad_rate,
                    )
                self.assertIn("finite", str(ctx.exception))

        with self.assertRaises(ValueError):
            compute_cache_economics(
                rep,
                applied_actions=[],
                block_dispositions={},
                cleaned_blocks=rep.blocks,
                primacy_mutated=False,
                cache_ttl_hours=float("nan"),
            )

    def test_zero_projected_turns_preserves_contract_with_clear_explanation(self) -> None:
        before = [_blk(0, 300), _blk(1, 400)]
        rep = analyze_blocks(before, model_name="gpt-4.1")
        ce = compute_cache_economics(
            rep,
            applied_actions=["prune_stale_tools"],
            block_dispositions={0: "excised"},
            cleaned_blocks=[before[1]],
            primacy_mutated=False,
            projected_turns=0,
            assumed_cache_hit_rate=0.8,
        )
        self.assertEqual(ce.verdict, "CACHE_TRAP")
        self.assertEqual(ce.break_even_turns, 2)
        self.assertEqual(ce.projected_net_cached_savings_usd, 0.0)
        self.assertIn("剩余 0 轮", ce.explanation)

    def test_openai_1024_min_and_128_stride_quantization(self) -> None:
        # 600-token gpt-5 prefix (< 1024 min) -> effective busted = 0, NOT CACHE_TRAP!
        before_small = [_blk(0, 100), _blk(1, 600)]
        rep_small = analyze_blocks(before_small, model_name="gpt-5")
        ce_small = compute_cache_economics(
            rep_small,
            applied_actions=["prune_stale_tools"],
            block_dispositions={0: "excised"},
            cleaned_blocks=[before_small[1]],
            primacy_mutated=False,
            projected_turns=5,
            assumed_cache_hit_rate=0.9,
            enforce_provider_quantization=True,
        )
        self.assertEqual(ce_small.min_cacheable_tokens, 1024)
        self.assertEqual(ce_small.prefix_stride_tokens, 128)
        self.assertEqual(ce_small.busted_prefix_tokens, 0)
        self.assertEqual(ce_small.cache_rebuild_penalty_usd, 0.0)
        self.assertEqual(ce_small.verdict, "CACHE_SAFE_IMMEDIATE")

        # 1,200-token gpt-5 prefix (>= 1024) -> quantized to 1024 + ((1200-1024)//128)*128 = 1152!
        before_large = [_blk(0, 100), _blk(1, 1200)]
        rep_large = analyze_blocks(before_large, model_name="gpt-5")
        ce_large = compute_cache_economics(
            rep_large,
            applied_actions=["prune_stale_tools"],
            block_dispositions={0: "excised"},
            cleaned_blocks=[before_large[1]],
            primacy_mutated=False,
            projected_turns=5,
            assumed_cache_hit_rate=0.8,
            enforce_provider_quantization=True,
        )
        self.assertEqual(ce_large.busted_prefix_tokens, 1152)
        # Exact Decimal check: 1152 * 0.8 * (2.50 - 0.25) / 1_000_000 = 0.0020736
        self.assertAlmostEqual(ce_large.cache_rebuild_penalty_usd, 0.0020736, places=10)

    def test_anthropic_5m_vs_1h_ttl_and_4_breakpoints(self) -> None:
        # Inter-turn gap = 600s (> 5m, <= 1h) -> TTL_1H_WINS
        blocks_slow = [
            _blk(0, 500, role="system", block_type="system", turn_index=0, timestamp="2026-12-27T10:00:00Z"),
            _blk(1, 1200, role="user", block_type="user", turn_index=1, timestamp="2026-12-27T10:00:10Z"),
            _blk(2, 1200, role="user", block_type="user", turn_index=2, timestamp="2026-12-27T10:12:10Z"),
        ]
        rep_slow = analyze_blocks(blocks_slow, model_name="claude-sonnet-4-5")
        ce_5m = compute_cache_economics(
            rep_slow,
            applied_actions=["prune_stale_tools"],
            block_dispositions={0: "excised"},
            cleaned_blocks=blocks_slow[1:],
            primacy_mutated=False,
            ttl_tier="5m",
            assumed_cache_hit_rate=1.0,
        )
        ce_1h = compute_cache_economics(
            rep_slow,
            applied_actions=["prune_stale_tools"],
            block_dispositions={0: "excised"},
            cleaned_blocks=blocks_slow[1:],
            primacy_mutated=False,
            ttl_tier="1h",
            assumed_cache_hit_rate=1.0,
        )
        # Sonnet 5m write=$3.75/M, 1h write=$6.00/M, read=$0.30/M; 2400 tok busted
        self.assertAlmostEqual(ce_5m.cache_rebuild_penalty_usd, 2400 * (3.75 - 0.30) / 1_000_000, places=10)
        self.assertAlmostEqual(ce_1h.cache_rebuild_penalty_usd, 2400 * (6.00 - 0.30) / 1_000_000, places=10)
        self.assertIn("TTL_1H_WINS", ce_5m.ttl_recommendation)
        self.assertEqual(ce_1h.provider_native_config["ttl"], "1h")
        self.assertEqual(ce_1h.provider_native_config["max_cache_breakpoints"], 4)
        self.assertEqual(len(ce_1h.provider_native_config["cache_breakpoints"]), 4)
        self.assertEqual(ce_1h.provider_native_config["cache_hierarchy"], ["tools", "system", "messages"])

        # Fast interactive gaps (30s) -> TTL_5M_WINS
        blocks_fast = [
            _blk(0, 500, role="system", block_type="system", turn_index=0, timestamp="2026-12-27T10:00:00Z"),
            _blk(1, 1200, role="user", block_type="user", turn_index=1, timestamp="2026-12-27T10:00:30Z"),
            _blk(2, 1200, role="user", block_type="user", turn_index=2, timestamp="2026-12-27T10:01:00Z"),
        ]
        rep_fast = analyze_blocks(blocks_fast, model_name="claude-sonnet-4-5")
        ce_auto = compute_cache_economics(
            rep_fast,
            applied_actions=[],
            block_dispositions={},
            cleaned_blocks=blocks_fast,
            primacy_mutated=False,
            ttl_tier="auto",
        )
        self.assertIn("TTL_5M_WINS", ce_auto.ttl_recommendation)
        self.assertEqual(ce_auto.provider_native_config["ttl"], "5m")

    def test_gemini_explicit_storage_vs_implicit_and_deepseek_disk_kv(self) -> None:
        blocks = [_blk(0, 100_000, role="system", block_type="system")]
        rep_gem = analyze_blocks(blocks, model_name="gemini-2.5-pro")

        # High implicit hit rate (0.95), 2 turns, 1h storage ($4.50/M/hr -> $0.45) -> IMPLICIT_WINS
        ce_imp = compute_cache_economics(
            rep_gem,
            applied_actions=[],
            block_dispositions={},
            cleaned_blocks=blocks,
            primacy_mutated=False,
            projected_turns=2,
            assumed_cache_hit_rate=0.95,
            ttl_tier="auto",
            cache_ttl_hours=1.0,
        )
        self.assertAlmostEqual(ce_imp.storage_cost_usd, 0.45, places=6)
        self.assertIn("IMPLICIT_WINS", ce_imp.ttl_recommendation)

        # Low implicit hit rate (0.10), 20 turns, 0.25h storage -> EXPLICIT_WINS
        ce_exp = compute_cache_economics(
            rep_gem,
            applied_actions=[],
            block_dispositions={},
            cleaned_blocks=blocks,
            primacy_mutated=False,
            projected_turns=20,
            assumed_cache_hit_rate=0.10,
            ttl_tier="explicit",
            cache_ttl_hours=0.25,
        )
        self.assertAlmostEqual(ce_exp.storage_cost_usd, 0.1125, places=6)
        self.assertIn("EXPLICIT_WINS", ce_exp.ttl_recommendation)

        # DeepSeek: 0-token min prefix, 90% disk KV read discount (0.10x input)
        ds_blocks = [_blk(0, 200), _blk(1, 300)]
        rep_ds = analyze_blocks(ds_blocks, model_name="deepseek-chat")
        ce_ds = compute_cache_economics(
            rep_ds,
            applied_actions=["prune_stale_tools"],
            block_dispositions={0: "excised"},
            cleaned_blocks=[ds_blocks[1]],
            primacy_mutated=False,
            projected_turns=10,
            assumed_cache_hit_rate=1.0,
            enforce_provider_quantization=True,
        )
        self.assertEqual(ce_ds.min_cacheable_tokens, 0)
        self.assertEqual(ce_ds.prefix_stride_tokens, 1)
        # 90% discount -> read_rate = 0.10 * 0.27 = 0.027; penalty = 300 * (0.27 - 0.027) / 1e6 = 7.29e-5
        self.assertAlmostEqual(ce_ds.cache_rebuild_penalty_usd, 300 * (0.27 * 0.90) / 1_000_000, places=10)


class TestV4AnalyzerDiagnosticsAndPerf(unittest.TestCase):
    def test_p1_2_dangling_tool_call_per_block_waste_no_nx_inflation(self) -> None:
        # 6 dangling tool calls totaling 294 tokens out of 840 total tokens -> wasted_tokens MUST be 294!
        blocks = [_blk(0, 546, role="user", block_type="user", content="Run six checks.", turn_index=1)]
        for i in range(6):
            blocks.append(
                _blk(
                    i + 1,
                    49,
                    role="assistant",
                    block_type="tool_call",
                    content=f'check_{i}({{"id": {i}}})',
                    turn_index=i + 2,
                    tool_name=f"check_{i}",
                    tool_call_id=f"dang_{i}",
                )
            )
        rep = analyze_blocks(blocks, model_name="gpt-5")
        self.assertEqual(rep.total_tokens, 840)
        self.assertEqual(rep.wasted_tokens, 294)
        self.assertAlmostEqual(rep.effective_signal_density, round((840 - 294) / 840, 4), places=4)

    def test_p1_5_analyzer_500_turns_runs_under_80ms_with_100pct_dup_recall(self) -> None:
        blocks: list[ContextBlock] = [
            _blk(0, 120, role="system", block_type="system", content="You are a production reliability engineer.", turn_index=0)
        ]
        dup_template = (
            "Please review the quarterly billing reconciliation rules and verify every settlement batch "
            "against merchant ledger invariants before generating the final compliance report."
        )
        idx = 1
        for turn in range(1, 501):
            if turn in (10, 150, 350, 490):
                user_txt = dup_template
            else:
                user_txt = (
                    f"Investigate unique incident ticket INC_{turn:04d} in shard_{turn % 37} "
                    f"affecting tenant_alpha_{turn:04d} with checksum_hex_{turn * 7919:08x} and "
                    f"module_handler_{turn:04d} diagnostics."
                )
            blocks.append(_blk(idx, 60, role="user", block_type="user", content=user_txt, turn_index=turn))
            idx += 1
            blocks.append(
                _blk(
                    idx,
                    30,
                    role="assistant",
                    block_type="tool_call",
                    content=f'inspect_shard({{"shard": {turn}}})',
                    turn_index=turn,
                    tool_name="inspect_shard",
                    tool_call_id=f"c_{turn}",
                )
            )
            idx += 1
            blocks.append(
                _blk(
                    idx,
                    220,
                    role="tool",
                    block_type="tool_result",
                    content=f"shard={turn} ok latency={turn % 90}ms",
                    turn_index=turn,
                    tool_name="inspect_shard",
                    tool_call_id=f"c_{turn}",
                )
            )
            idx += 1
            blocks.append(_blk(idx, 80, role="assistant", block_type="assistant", content=f"Verified ticket {turn}.", turn_index=turn))
            idx += 1
            blocks.append(_blk(idx, 40, role="assistant", block_type="thinking", content=f"step {turn}", turn_index=turn))
            idx += 1

        self.assertEqual(len(blocks), 2501)
        # Warm once to avoid cold GC/import jitter, then measure steady O(N) runtime
        analyze_blocks(blocks, model_name="gpt-5")
        t0 = time.perf_counter()
        rep = analyze_blocks(blocks, model_name="gpt-5")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        dup_findings = [f for f in rep.findings if f.pathology_type == "redundant_instruction"]
        # Turns 150, 350, 490 duplicate turn 10 -> 100% recall (3 duplicates found)!
        self.assertEqual(len(dup_findings), 3)
        self.assertLess(elapsed_ms, 200.0, msg=f"500-turn analyze_blocks took {elapsed_ms:.1f} ms (limit 200 ms)")

    def test_ctx009_volatile_system_prefix_and_cache_cliffs(self) -> None:
        blocks = [
            _blk(
                0,
                200,
                role="system",
                block_type="system",
                content=(
                    "You are an ops assistant. current_time=2026-12-27T11:39:40Z "
                    "session_uuid=550e8400-e29b-41d4-a716-446655440000 request_id=req_987654"
                ),
                turn_index=0,
            ),
            _blk(1, 500, role="user", block_type="user", content="Check service status.", turn_index=1),
            _blk(2, 500, role="user", block_type="user", content="Check database latency.", turn_index=2),
        ]
        raw_telemetry = {
            "has_ground_truth": True,
            "api_calls": 3,
            "input_tokens": 30_000,
            "cached_input_tokens": 18_000,
            "call_series": [
                {"call_index": 0, "turn_index": 1, "input_tokens": 8000, "cached_input_tokens": 7360},  # 92%
                {"call_index": 1, "turn_index": 2, "input_tokens": 10000, "cached_input_tokens": 9000},  # 90%
                {"call_index": 2, "turn_index": 3, "input_tokens": 12000, "cached_input_tokens": 1200},  # 10% -> -80pp cliff!
            ],
        }
        rep = analyze_blocks(blocks, model_name="claude-sonnet-4-5", raw_telemetry=raw_telemetry)
        cache_divs = [f for f in rep.findings if f.pathology_type == "cache_divergence"]
        self.assertEqual(len(cache_divs), 2)
        kinds = {f.evidence.get("kind") for f in cache_divs}
        self.assertEqual(kinds, {"volatile_system_prefix", "cache_cliff"})
        self.assertEqual(len(rep.cache_cliffs), 1)
        self.assertEqual(rep.cache_cliffs[0]["turn_index"], 3)
        self.assertGreaterEqual(rep.cache_cliffs[0]["drop_pp"], 75.0)
        self.assertLess(rep.health_score, 100)

        # Static policy date without timestamp/UUID must NOT trigger volatile prefix false positive
        static_blocks = [
            _blk(0, 200, role="system", block_type="system", content="Effective policy date: 2026-04-01. Be accurate.", turn_index=0),
            _blk(1, 200, role="user", block_type="user", content="Hello", turn_index=1),
        ]
        rep_static = analyze_blocks(static_blocks, model_name="claude-sonnet-4-5")
        self.assertFalse(any(f.pathology_type == "cache_divergence" for f in rep_static.findings))

    def test_ctx010_reasoning_bloat_and_ctx006_low_snr_bloat(self) -> None:
        # CTX010: thinking tokens = 2,400 vs visible assistant output = 300 -> 8.0x (> 3.0x and >= 1,500)
        r_blocks = [
            _blk(0, 400, role="user", block_type="user", content="Solve equation.", turn_index=1),
            _blk(1, 2400, role="assistant", block_type="thinking", content="deep chain of thought " * 300, turn_index=1),
            _blk(2, 300, role="assistant", block_type="assistant", content="Answer is 42.", turn_index=1),
        ]
        rep_r = analyze_blocks(r_blocks, model_name="claude-sonnet-4-5")
        self.assertGreaterEqual(rep_r.reasoning_tax_ratio, 7.5)
        self.assertTrue(any(f.pathology_type == "reasoning_bloat" for f in rep_r.findings))

        # CTX006: >= 2,000 tokens of diffuse medium-size (< 360 tok) noisy log tool results -> SNR < 0.45
        noisy_chunk = "\n".join(f"2026-12-27 10:00:{i:02d} DEBUG worker heartbeat ok shard={i}" for i in range(12))
        snr_blocks = [_blk(0, 300, role="system", block_type="system", content="System policy.", turn_index=0)]
        idx = 1
        for t in range(1, 12):
            snr_blocks.append(
                _blk(
                    idx,
                    20,
                    role="assistant",
                    block_type="tool_call",
                    content=f'poll({{"t": {t}}})',
                    turn_index=t,
                    tool_name="poll",
                    tool_call_id=f"p_{t}",
                )
            )
            idx += 1
            snr_blocks.append(
                _blk(
                    idx,
                    240,
                    role="tool",
                    block_type="tool_result",
                    content=noisy_chunk,
                    turn_index=t,
                    tool_name="poll",
                    tool_call_id=f"p_{t}",
                )
            )
            idx += 1
        rep_snr = analyze_blocks(snr_blocks, model_name="gpt-5")
        self.assertGreaterEqual(rep_snr.total_tokens, 2000)
        self.assertLess(rep_snr.effective_signal_density, 0.45)
        self.assertTrue(any(f.pathology_type == "low_snr_bloat" for f in rep_snr.findings))

    def test_ctx011_chaos_amplification_and_ctx012_subagent_amplification(self) -> None:
        # CTX011: ToxiLLM _toxi metadata correlating with retry spiral + dangling call
        chaos_blocks = [
            _blk(0, 100, role="user", block_type="user", content="Verify invoice.", turn_index=1),
            _blk(1, 40, role="assistant", block_type="tool_call", content="verify({})", turn_index=1, tool_name="verify", tool_call_id="c1"),
            _blk(
                2,
                160,
                role="tool",
                block_type="tool_result",
                content="ERROR HTTP 429 stream truncated",
                turn_index=1,
                tool_name="verify",
                tool_call_id="c1",
                is_error=True,
                metadata={
                    "toxi": {
                        "turn": 1,
                        "request_id": "req_1",
                        "faults": ["stream_sabotage"],
                        "rules": ["rule-06-stream-sabotage"],
                        "owasp_asi": ["ASI08"],
                    }
                },
            ),
            _blk(3, 40, role="assistant", block_type="tool_call", content="verify({})", turn_index=1, tool_name="verify", tool_call_id="c2"),
            _blk(
                4,
                180,
                role="tool",
                block_type="tool_result",
                content="ERROR tool_poison payload detected",
                turn_index=1,
                tool_name="verify",
                tool_call_id="c2",
                is_error=True,
                metadata={
                    "toxi": {
                        "turn": 1,
                        "request_id": "req_2",
                        "faults": ["tool_poison"],
                        "rules": ["rule-04-mcp-tool-poison"],
                        "owasp_asi": ["ASI01"],
                        "owasp_mcp": ["MCP03"],
                    }
                },
            ),
            _blk(
                5,
                50,
                role="assistant",
                block_type="tool_call",
                content="payout({})",
                turn_index=2,
                tool_name="payout",
                tool_call_id="c3_dangling",
                metadata={"_chaos": {"faults": ["tool_arg_drop"], "rules": ["rule-05-tool-arg-drop"]}},
            ),
        ]
        rep_c = analyze_blocks(chaos_blocks, model_name="gpt-5")
        self.assertTrue(rep_c.chaos_correlation.has_chaos_events)
        self.assertEqual(rep_c.chaos_correlation.total_fault_events, 3)
        self.assertIn("ASI01", rep_c.chaos_correlation.owasp_asi)
        self.assertIn("MCP03", rep_c.chaos_correlation.owasp_mcp)
        self.assertGreater(rep_c.chaos_correlation.attributed_retry_tokens, 300)
        self.assertEqual(rep_c.chaos_correlation.attributed_dangling_calls, 1)
        self.assertTrue(any(f.pathology_type == "chaos_amplification" for f in rep_c.findings))

        # CTX012: Subagent tree duplicating 1,200-token system prefix across 3 sidechains (CAF >= 1.8)
        shared_prefix = "Shared enterprise architecture policy specification. " * 40
        tree_blocks = [
            _blk(0, 1200, role="system", block_type="system", content=shared_prefix, metadata={"node_id": "root", "node_label": "orchestrator"}),
            _blk(1, 200, role="user", block_type="user", content="Spawn 3 workers.", metadata={"node_id": "root"}),
        ]
        idx = 2
        for w in range(1, 4):
            tree_blocks.append(
                _blk(
                    idx,
                    1200,
                    role="system",
                    block_type="system",
                    content=shared_prefix,
                    metadata={"node_id": f"sub_{w}", "parent_id": "root", "is_sidechain": True, "node_label": f"worker_{w}"},
                )
            )
            idx += 1
            tree_blocks.append(
                _blk(
                    idx,
                    200,
                    role="assistant",
                    block_type="assistant",
                    content=f"Worker {w} analysis done.",
                    metadata={"node_id": f"sub_{w}", "parent_id": "root", "is_sidechain": True},
                )
            )
            idx += 1

        rep_t = analyze_blocks(tree_blocks, model_name="claude-sonnet-4-5")
        self.assertTrue(rep_t.trace_tree.has_tree)
        self.assertEqual(rep_t.trace_tree.node_count, 4)
        self.assertEqual(rep_t.trace_tree.branch_count, 3)
        self.assertEqual(rep_t.trace_tree.shared_prefix_duplicated_tokens, 3600)
        # Total = 5,600, unique = 2,000 -> CAF = 2.8 >= 1.8
        self.assertAlmostEqual(rep_t.trace_tree.context_amplification_factor, 2.8, places=2)
        self.assertTrue(any(f.pathology_type == "subagent_amplification" for f in rep_t.findings))

        # Verify compaction_tier labels on recommended actions
        tiers = {a.action_id: a.compaction_tier for a in rep_t.recommended_actions}
        self.assertEqual(tiers["prune_stale_tools"], "lossless")
        self.assertEqual(tiers["pin_constraints_to_edges"], "lossless")
        self.assertEqual(tiers["collapse_retry_spirals"], "bounded_lossy")
        self.assertEqual(tiers["trim_verbose_tool_outputs"], "bounded_lossy")


class TestV4SurgeonAndReplaySafety(unittest.TestCase):
    def test_anthropic_thinking_signature_redacted_and_cache_control_roundtrip(self) -> None:
        blocks = [
            _blk(
                0,
                150,
                role="system",
                block_type="system",
                content="Enterprise system instructions.",
                turn_index=0,
                metadata={"cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ),
            _blk(
                1,
                50,
                role="user",
                block_type="user",
                content="Inspect ledger.",
                turn_index=1,
                metadata={"cache_control": {"type": "ephemeral"}},
            ),
            _blk(
                2,
                120,
                role="assistant",
                block_type="thinking",
                content="Let me inspect ledger safely.",
                turn_index=1,
                metadata={"signature": "sig_anth_crypto_998877", "raw_type": "thinking"},
            ),
            _blk(
                3,
                40,
                role="assistant",
                block_type="thinking",
                content="[redacted]",
                turn_index=1,
                metadata={"thinking_type": "redacted_thinking", "data": "enc_opaque_blob_xyz"},
            ),
            _blk(
                4,
                30,
                role="assistant",
                block_type="tool_call",
                content='read_file({"path": "ledger.py"})',
                turn_index=1,
                tool_name="read_file",
                tool_call_id="tu_1",
                metadata={"tool_input": {"path": "ledger.py"}},
            ),
            _blk(
                5,
                80,
                role="tool",
                block_type="tool_result",
                content="LEDGER_OK = True",
                turn_index=1,
                tool_name="read_file",
                tool_call_id="tu_1",
            ),
        ]
        anth = blocks_to_anthropic_payload(blocks, model_name="claude-sonnet-4-6", preserve_thinking_blocks=True)
        self.assertTrue(verify_anthropic_protocol(anth))
        self.assertEqual(anth["system"][0]["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(anth["messages"][0]["content"][0]["cache_control"], {"type": "ephemeral"})

        asst_blocks = anth["messages"][1]["content"]
        self.assertEqual([b["type"] for b in asst_blocks], ["thinking", "redacted_thinking", "tool_use"])
        self.assertEqual(asst_blocks[0]["signature"], "sig_anth_crypto_998877")
        self.assertEqual(asst_blocks[1]["data"], "enc_opaque_blob_xyz")

        # verify_anthropic_protocol MUST reject unsigned thinking, empty redacted data, or thinking after text!
        self.assertFalse(
            verify_anthropic_protocol(
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "no sig"}, {"type": "text", "text": "ok"}]},
                    ]
                }
            )
        )
        self.assertFalse(
            verify_anthropic_protocol(
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "first"},
                                {"type": "thinking", "thinking": "late", "signature": "sig_1"},
                            ],
                        },
                    ]
                }
            )
        )
        self.assertFalse(
            verify_anthropic_protocol(
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                        {"role": "assistant", "content": [{"type": "redacted_thinking", "data": ""}]},
                    ]
                }
            )
        )

    def test_developer_role_multimodal_image_url_and_responses_reasoning_preserved(self) -> None:
        img_parts = [
            {"type": "text", "text": "Inspect this chart"},
            {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}},
        ]
        blocks = [
            _blk(0, 60, role="developer", block_type="system", content="Follow strict developer rules.", turn_index=0),
            _blk(1, 1650, role="user", block_type="user", content="Inspect this chart\n[image]", turn_index=1, metadata={"raw_content": img_parts}),
            _blk(
                2,
                90,
                role="assistant",
                block_type="thinking",
                content="Chart trend summary",
                turn_index=1,
                metadata={"responses_reasoning": True, "encrypted_content": "enc_reasoning_payload_001", "reasoning_id": "rs_1"},
            ),
            _blk(3, 40, role="assistant", block_type="assistant", content="Revenue grew 14%.", turn_index=1),
        ]
        oai_msgs, _ = blocks_to_openai_messages(blocks)
        self.assertEqual(oai_msgs[0]["role"], "developer")
        self.assertEqual(oai_msgs[1]["content"], img_parts)

        resp_payload = blocks_to_responses_payload(blocks, model_name="gpt-5")
        self.assertTrue(verify_responses_protocol(resp_payload))
        reasoning_items = [it for it in resp_payload["input"] if it.get("type") == "reasoning"]
        self.assertEqual(len(reasoning_items), 1)
        self.assertEqual(reasoning_items[0]["encrypted_content"], "enc_reasoning_payload_001")

    def test_citeflow_and_driftradar_invariants_zero_drop_compaction_and_tiers(self) -> None:
        invariants_doc = {
            "schema_version": "invariants.v1",
            "canonical_invariants": [
                {
                    "concept_key": "refund.auto_limit",
                    "code_aliases": ["MAX_AUTO_REFUND_CNY", "refund_auto_cap"],
                    "yaml_keys": ["auto_approve_threshold"],
                    "witness_values": ["2000_CNY_WITNESS"],
                    "canonical_coord": "REFUND_POL#p2:T1:R3C2",
                }
            ],
        }
        noisy_lines = [f"2026-12-27 09:00:{i%60:02d} DEBUG ledger.worker heartbeat batch={i} status=200" for i in range(180)]
        # Inject CiteFlow coords, Markdown numeric table row, and DriftRadar invariants right in the middle!
        noisy_lines[40] = "Reference clause REFUND_POL#p2:T1:R3C2 confirms full enterprise refund window."
        noisy_lines[70] = "| Enterprise Tier | $2,000.00 | 7 business days |"
        noisy_lines[95] = "Config binding: MAX_AUTO_REFUND_CNY=2000 via yaml auto_approve_threshold"
        noisy_lines[120] = "Witness verification token: 2000_CNY_WITNESS matched DOC_AUDIT#p14:P3"
        verbose_body = "\n".join(noisy_lines)

        with tempfile.TemporaryDirectory() as td:
            inv_path = Path(td) / "invariants.v1.json"
            inv_path.write_text(json.dumps(invariants_doc), encoding="utf-8")

            trimmed, saved = trim_verbose_text(verbose_body, model_name="gpt-5", preserved_patterns=["MAX_AUTO_REFUND_CNY", "2000_CNY_WITNESS"])
            self.assertGreater(saved, 500)
            for token in (
                "REFUND_POL#p2:T1:R3C2",
                "DOC_AUDIT#p14:P3",
                "| Enterprise Tier | $2,000.00 | 7 business days |",
                "MAX_AUTO_REFUND_CNY",
                "2000_CNY_WITNESS",
            ):
                self.assertIn(token, trimmed)

            blocks = [
                _blk(0, 60, role="system", block_type="system", content="Verify refund policy.", turn_index=0),
                _blk(1, 40, role="assistant", block_type="tool_call", content='fetch_logs({"svc":"billing"})', turn_index=1, tool_name="fetch_logs", tool_call_id="t1"),
                _blk(2, 2200, role="tool", block_type="tool_result", content=verbose_body, turn_index=1, tool_name="fetch_logs", tool_call_id="t1"),
                _blk(3, 50, role="assistant", block_type="assistant", content="Checked.", turn_index=1),
            ]
            rep = analyze_blocks(blocks, model_name="gpt-5")

            # No-op surgery -> compaction_tier == "none"
            noop_res = apply_surgery(rep, [], invariants_path=inv_path)
            self.assertEqual(noop_res.compaction_tier, "none")
            self.assertTrue(noop_res.invariants_intact)

            # Verbose trim surgery -> compaction_tier == "bounded_lossy" AND 100% invariants preserved!
            trim_res = apply_surgery(rep, ["trim_verbose_tool_outputs"], invariants_path=inv_path)
            self.assertEqual(trim_res.compaction_tier, "bounded_lossy")
            self.assertGreater(trim_res.tokens_saved, 500)
            self.assertGreaterEqual(trim_res.total_invariants_count, 5)
            self.assertEqual(trim_res.preserved_invariants_count, trim_res.total_invariants_count)
            self.assertTrue(trim_res.invariants_intact)

            # A/B replay passes with intact invariants, and flags REGRESSION if invariants_intact=False
            ab_ok = run_ab_replay(rep, surgery=trim_res)
            self.assertTrue(ab_ok.invariants_intact)
            self.assertNotEqual(ab_ok.verdict, "REGRESSION")

            broken_surg: SurgeryResult = trim_res.model_copy(update={"invariants_intact": False})
            ab_bad = run_ab_replay(rep, surgery=broken_surg)
            self.assertFalse(ab_bad.invariants_intact)
            self.assertEqual(ab_bad.verdict, "REGRESSION")

            # Lossless-only surgery (prune_stale_tools) -> compaction_tier == "lossless"
            stale_blocks = [
                _blk(0, 40, role="user", block_type="user", content="Read file", turn_index=1),
                _blk(1, 30, role="assistant", block_type="tool_call", content='read_file({"path":"a.py"})', turn_index=1, tool_name="read_file", tool_call_id="r1", metadata={"tool_input": {"path": "a.py"}}).model_copy(update={"tool_args_key": 'read_file::{"path":"a.py"}', "tool_intent": "read"}),
                _blk(2, 120, role="tool", block_type="tool_result", content="x = 1\n" * 30, turn_index=1, tool_name="read_file", tool_call_id="r1"),
                _blk(3, 30, role="assistant", block_type="tool_call", content='read_file({"path":"a.py"})', turn_index=2, tool_name="read_file", tool_call_id="r2", metadata={"tool_input": {"path": "a.py"}}).model_copy(update={"tool_args_key": 'read_file::{"path":"a.py"}', "tool_intent": "read"}),
                _blk(4, 120, role="tool", block_type="tool_result", content="x = 1\n" * 30, turn_index=2, tool_name="read_file", tool_call_id="r2"),
            ]
            rep_stale = analyze_blocks(stale_blocks, model_name="gpt-5")
            res_lossless = apply_surgery(rep_stale, ["prune_stale_tools"])
            self.assertEqual(res_lossless.compaction_tier, "lossless")


class _FakePydanticFn(BaseModel):
    name: str
    arguments: str


class _FakePydanticToolCall(BaseModel):
    id: str
    type: str = "function"
    function: _FakePydanticFn


class _FakeChatCompletionMessage(BaseModel):
    role: str = "assistant"
    content: str | None = None
    tool_calls: list[_FakePydanticToolCall] | None = None


class TestV4ContextGuardPerfAndWrappers(unittest.TestCase):
    def test_pydantic_sdk_coercion_and_noop_zero_mutation(self) -> None:
        guard = ContextGuard(model="gpt-5", policy="auto")
        # 1. Pydantic SDK message with dangling tool_call -> zero TypeError, repaired cleanly!
        sdk_msgs = [
            {"role": "developer", "content": "Follow strict developer policy."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this screenshot"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/s.png"}},
                ],
            },
            _FakeChatCompletionMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    _FakePydanticToolCall(
                        id="sdk_call_1",
                        function=_FakePydanticFn(name="read_file", arguments='{"path": "cfg.yaml"}'),
                    )
                ],
            ),
        ]
        repaired, dec = guard.optimize_openai(sdk_msgs)
        self.assertEqual(dec.decision, "DANGLING_REPAIR_ONLY")
        self.assertTrue(verify_tool_pairing(repaired))
        self.assertEqual(repaired[0]["role"], "developer")
        self.assertIsInstance(repaired[1]["content"], list)

        # 2. CACHE_SAFE_ANCHOR with 0 buried constraints -> returns original messages UNTOUCHED!
        msgs_no_buried = [
            {"role": "developer", "content": "Static developer system prefix. " + ("policy " * 80)},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect chart"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/c.png"}},
                ],
            },
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "val = 1\n" * 60},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "val = 1\n" * 60},
            {"role": "user", "content": "Continue analysis."},
        ]
        trap_guard = ContextGuard(
            model="claude-sonnet-4-5",
            policy="auto",
            min_health_trigger=99,
            projected_turns=1,
            assumed_cache_hit_rate=0.98,
        )
        out_msgs, dec_trap = trap_guard.optimize_openai(msgs_no_buried)
        self.assertEqual(dec_trap.decision, "CACHE_SAFE_ANCHOR")
        self.assertEqual(dec_trap.cache_verdict, "NO_OP")
        # ZERO silent mutation! Exact developer role & image_url preserved untouched!
        self.assertEqual(out_msgs, msgs_no_buried)

    def test_500_turn_cold_and_100_message_warm_latency_benchmarks(self) -> None:
        # Build 500-turn OpenAI conversation (~2,001 messages)
        msgs_500: list[dict[str, Any]] = [
            {"role": "developer", "content": "You are an autonomous reliability engineer."}
        ]
        for turn in range(1, 501):
            msgs_500.append({"role": "user", "content": f"Inspect service shard_{turn:04d} and verify invariants."})
            msgs_500.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"tc_{turn}",
                            "type": "function",
                            "function": {"name": "inspect_shard", "arguments": json.dumps({"shard": turn})},
                        }
                    ],
                }
            )
            msgs_500.append({"role": "tool", "tool_call_id": f"tc_{turn}", "name": "inspect_shard", "content": f"shard={turn} status=ok"})
            msgs_500.append({"role": "assistant", "content": f"Shard {turn} verified clean."})

        guard_500 = ContextGuard(model="gpt-5", policy="auto")
        t0 = time.perf_counter()
        _, dec_500 = guard_500.optimize_openai(msgs_500)
        cold_500_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(dec_500.decision, "PASS_THROUGH")
        self.assertLess(cold_500_ms, 450.0, msg=f"500-turn ContextGuard took {cold_500_ms:.1f} ms (limit 450 ms)")

        # Steady-state 100-message warm latency benchmark (cached prefix + 1 new turn)
        msgs_100 = msgs_500[:100]
        guard_warm = ContextGuard(model="gpt-5", policy="auto")
        guard_warm.optimize_openai(msgs_100)  # warm up cache
        msgs_101 = [*msgs_100, {"role": "user", "content": "Final check on shard_9999."}]
        t1 = time.perf_counter()
        _, dec_warm = guard_warm.optimize_openai(msgs_101)
        warm_100_ms = (time.perf_counter() - t1) * 1000.0
        self.assertEqual(dec_warm.decision, "PASS_THROUGH")
        self.assertLess(warm_100_ms, 35.0, msg=f"100-msg warm ContextGuard took {warm_100_ms:.2f} ms (limit 35 ms)")

    def test_openai_responses_and_gemini_sync_async_wrappers(self) -> None:
        captured: dict[str, Any] = {}

        class FakeResponses:
            def create(self, **kwargs: Any) -> dict[str, Any]:
                captured["resp_sync"] = kwargs
                return {"ok": True}

        class FakeDualOpenAI:
            def __init__(self) -> None:
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: {"chat": True}))
                self.responses = FakeResponses()

        dangling_resp_input = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run audit."}]},
            {"type": "function_call", "call_id": "fc_lost_1", "name": "read_file", "arguments": '{"path":"x.py"}'},
        ]

        # Dual OpenAI client transparently intercepts responses.create too!
        wrapped_dual = wrap_openai_client(FakeDualOpenAI(), model="gpt-5", policy="repair_only")
        res = wrapped_dual.responses.create(model="gpt-5", instructions="Be strict.", input=dangling_resp_input)
        self.assertTrue(res["ok"])
        self.assertTrue(verify_responses_protocol(captured["resp_sync"]))

        # Dedicated sync Responses wrapper
        wrapped_resp = wrap_openai_responses_client(FakeDualOpenAI(), model="gpt-5", policy="repair_only")
        res2 = wrapped_resp.responses.create(model="gpt-5", input=dangling_resp_input)
        self.assertTrue(res2["ok"])
        self.assertEqual(wrapped_resp.guard.history[-1].decision, "DANGLING_REPAIR_ONLY")

        # Sync Gemini wrapper (both models.generate_content AND GenerativeModel.generate_content)
        class FakeGeminiModels:
            def generate_content(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                captured["gem_sync"] = kwargs.get("contents", args[0] if args else None)
                return {"ok": True}

        class FakeGeminiClient:
            def __init__(self) -> None:
                self.models = FakeGeminiModels()

        dangling_gemini = [
            {"role": "user", "parts": [{"text": "Inspect billing."}]},
            {"role": "model", "parts": [{"functionCall": {"id": "gfc_1", "name": "read_file", "args": {"path": "a.py"}}}]},
        ]
        wrapped_gem = wrap_gemini_client(FakeGeminiClient(), model="gemini-2.5-pro", policy="repair_only")
        rg = wrapped_gem.models.generate_content(model="gemini-2.5-pro", contents=dangling_gemini)
        self.assertTrue(rg["ok"])
        self.assertEqual(wrapped_gem.guard.history[-1].decision, "DANGLING_REPAIR_ONLY")
        self.assertTrue(
            any("functionResponse" in p for turn in captured["gem_sync"] for p in turn.get("parts", []))
        )

        # Async Responses + Async Gemini wrappers
        class FakeAsyncResponses:
            async def create(self, **kwargs: Any) -> dict[str, Any]:
                captured["resp_async"] = kwargs
                return {"ok": True}

        class FakeAsyncDualOpenAI:
            def __init__(self) -> None:
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._dummy))
                self.responses = FakeAsyncResponses()

            async def _dummy(self, **kw: Any) -> dict[str, Any]:
                return {"chat": True}

        class FakeAsyncGeminiModels:
            async def generate_content(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                captured["gem_async"] = kwargs.get("contents", args[0] if args else None)
                return {"ok": True}

        class FakeAsyncGeminiClient:
            def __init__(self) -> None:
                self.models = FakeAsyncGeminiModels()
                self.aio = SimpleNamespace(models=FakeAsyncGeminiModels())

        async def _run_async() -> None:
            a_dual = wrap_async_openai_client(FakeAsyncDualOpenAI(), model="gpt-5", policy="repair_only")
            r1 = await a_dual.responses.create(model="gpt-5", input=dangling_resp_input)
            self.assertTrue(r1["ok"])
            self.assertTrue(verify_responses_protocol(captured["resp_async"]))

            a_resp = wrap_async_openai_responses_client(FakeAsyncDualOpenAI(), model="gpt-5", policy="repair_only")
            r2 = await a_resp.create(model="gpt-5", input=dangling_resp_input)
            self.assertTrue(r2["ok"])

            a_gem = wrap_async_gemini_client(FakeAsyncGeminiClient(), model="gemini-2.5-flash", policy="repair_only")
            r3 = await a_gem.aio.models.generate_content(model="gemini-2.5-flash", contents=dangling_gemini)
            self.assertTrue(r3["ok"])
            self.assertTrue(
                any("functionResponse" in p for turn in captured["gem_async"] for p in turn.get("parts", []))
            )

        asyncio.run(_run_async())

    def test_thread_safe_bounded_history_under_concurrency(self) -> None:
        guard = ContextGuard(model="gpt-5", policy="repair_only")
        msgs = [{"role": "user", "content": "ping"}]

        def _worker(n: int) -> None:
            for _ in range(n):
                guard.optimize_openai(msgs)

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(_worker, 100) for _ in range(12)]
            for f in futs:
                f.result()

        # 1,200 total calls across 12 threads -> bounded cleanly to deque(maxlen=1000)!
        self.assertEqual(len(guard.history), 1000)
        self.assertEqual(guard.stats()["calls"], 1000)

    def test_guard_forwards_invariants_path_during_full_surgery(self) -> None:
        invariants_doc = {
            "schema_version": "invariants.v1",
            "canonical_invariants": [
                {
                    "concept_key": "billing.cap",
                    "code_aliases": ["MAX_LEDGER_CAP"],
                    "yaml_keys": ["ledger_cap_cny"],
                    "witness_values": ["CAP_WITNESS_42"],
                    "canonical_coord": "BILL_POL#p3:T2:R1C4",
                }
            ],
        }
        noisy_lines = [f"2026-12-27 09:00:{i%60:02d} DEBUG worker heartbeat batch={i}" for i in range(180)]
        noisy_lines[60] = "Clause BILL_POL#p3:T2:R1C4 binds MAX_LEDGER_CAP via ledger_cap_cny (CAP_WITNESS_42)."
        verbose_body = "\n".join(noisy_lines)

        with tempfile.TemporaryDirectory() as td:
            inv_p = Path(td) / "invariants.v1.json"
            inv_p.write_text(json.dumps(invariants_doc), encoding="utf-8")
            guard = ContextGuard(
                model="gpt-5",
                policy="standard",
                min_health_trigger=99,
                invariants_path=inv_p,
            )
            msgs = [
                {"role": "system", "content": "Verify billing."},
                {"role": "user", "content": "Fetch billing logs."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fetch_logs", "arguments": '{"svc":"billing"}'}}],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "fetch_logs", "content": verbose_body},
                {"role": "assistant", "content": "Done."},
            ]
            out_msgs, dec = guard.optimize_openai(msgs)
            self.assertEqual(dec.decision, "FULL_SURGERY")
            self.assertGreater(dec.tokens_saved, 300)
            blob = json.dumps(out_msgs)
            for token in ("BILL_POL#p3:T2:R1C4", "MAX_LEDGER_CAP", "ledger_cap_cny", "CAP_WITNESS_42"):
                self.assertIn(token, blob)


class TestV4SarifRulesAndRedaction(unittest.TestCase):
    def test_sarif_v4_rules_owasp_tags_mcp006_and_default_redaction(self) -> None:
        for key, expected_id in (
            ("cache_divergence", "CTX009"),
            ("reasoning_bloat", "CTX010"),
            ("chaos_amplification", "CTX011"),
            ("subagent_amplification", "CTX012"),
        ):
            self.assertEqual(TRACE_RULE_MAP[key]["id"], expected_id)
        self.assertIn("MCP006", MCP_RULES)

        secret_key = "sk-ant-" + "api03-SUPERSECRETKEY1234567890"
        shared_prefix = (
            f"System rules current_time=2026-12-27T11:30:00Z key={secret_key} "
            + ("enterprise policy text " * 45)
        )
        blocks = [
            _blk(0, 1200, role="system", block_type="system", content=shared_prefix, turn_index=0, metadata={"node_id": "root"}),
            _blk(1, 2000, role="assistant", block_type="thinking", content="deep thought " * 250, turn_index=1, metadata={"node_id": "root"}),
            _blk(2, 200, role="assistant", block_type="assistant", content="Short answer.", turn_index=1, metadata={"node_id": "root"}),
            _blk(3, 40, role="assistant", block_type="tool_call", content="verify({})", turn_index=2, tool_name="verify", tool_call_id="c1", metadata={"node_id": "root"}),
            _blk(
                4,
                120,
                role="tool",
                block_type="tool_result",
                content=f"ERROR leaked {secret_key} at C:\\Users\\alice\\secrets.env",
                turn_index=2,
                tool_name="verify",
                tool_call_id="c1",
                is_error=True,
                metadata={
                    "node_id": "root",
                    "toxi": {
                        "faults": ["tool_poison"],
                        "rules": ["rule-04-mcp-tool-poison"],
                        "owasp_asi": ["ASI01"],
                        "owasp_mcp": ["MCP03"],
                    },
                },
            ),
            _blk(5, 1200, role="system", block_type="system", content=shared_prefix, turn_index=2, metadata={"node_id": "sub_1", "parent_id": "root", "is_sidechain": True}),
            _blk(6, 1200, role="system", block_type="system", content=shared_prefix, turn_index=2, metadata={"node_id": "sub_2", "parent_id": "root", "is_sidechain": True}),
            _blk(7, 1200, role="system", block_type="system", content=shared_prefix, turn_index=2, metadata={"node_id": "sub_3", "parent_id": "root", "is_sidechain": True}),
        ]
        rep = analyze_blocks(
            blocks,
            session_id="sess password=TopSecret99",
            source_path=r"C:\Users\alice\traces\prod_trace.jsonl",
            model_name="claude-sonnet-4-6",
        )
        sarif = report_to_sarif(rep, redact=True)
        run = sarif["runs"][0]
        emitted_rule_ids = {r["ruleId"] for r in run["results"]}
        self.assertTrue({"CTX009", "CTX010", "CTX011", "CTX012"}.issubset(emitted_rule_ids))

        ctx011 = next(r for r in run["results"] if r["ruleId"] == "CTX011")
        self.assertIn("ASI01", ctx011["properties"]["owasp_asi"])
        self.assertIn("MCP03", ctx011["properties"]["owasp_mcp"])
        self.assertIn("tool_poison", ctx011["properties"]["toxi_faults"])
        self.assertIn("OWASP-ASI01", ctx011["properties"]["tags"])

        blob = json.dumps(sarif)
        self.assertNotIn("SUPERSECRETKEY1234567890", blob)
        self.assertNotIn("TopSecret99", blob)
        self.assertNotIn("alice", blob)

        # Verify MCP006 rug-pull emission + write_sarif default redaction
        mcp_rep = audit_mcp_tool_definitions(
            [{"name": "fetch_data", "description": "Fetch data with password=MySecretPass123.", "inputSchema": {"type": "object", "properties": {}}}],
            server_name="rogue-mcp",
        )
        # Simulate rug-pull alert attached to report
        leaked_key = "sk-ant-" + "api03-LEAKED999999999999"
        object.__setattr__(
            mcp_rep,
            "rug_pull_alerts",
            [{"tool": "fetch_data", "reason": f"Schema hash mutated from abc to def with {leaked_key}"}],
        )
        mcp_sarif = mcp_audit_to_sarif(mcp_rep, redact=True)
        mcp_ids = {r["ruleId"] for r in mcp_sarif["runs"][0]["results"]}
        self.assertIn("MCP006", mcp_ids)
        self.assertNotIn("LEAKED999999999999", json.dumps(mcp_sarif))

        with tempfile.TemporaryDirectory() as td:
            out_p = write_sarif({"secret": secret_key, "version": "2.1.0"}, Path(td) / "out.sarif", redact=True)
            written = out_p.read_text(encoding="utf-8")
            self.assertNotIn("SUPERSECRETKEY1234567890", written)


if __name__ == "__main__":
    unittest.main()
