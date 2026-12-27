"""Comprehensive ContextMRI v4.0 tests for Track 2A-1:
- Tokenizer P1-2 fixes & 2026 Multi-Provider KV Cache Physics specs
- Exact linear >64 KiB Base64 data-URI stripper & ToxiLLM event-log guard
- CiteFlow v3.1 coordinate extraction
- Anthropic/Claude Code streaming merge, redacted_thinking, signature, 5m/1h cache tiers & tree metadata
- OpenAI/Codex monotonic multi-turn token_count, standard usage/tools, ToxiLLM _toxi, developer/multimodal/reasoning/tree
- Gemini explicit ID pop, candidates[], thoughtSignature & usageMetadata call_series
- OTel/Langfuse prefix-overlap dedup (retries preserved), _safe_int, malformed spans & span tree metadata
- LangGraph node_id/node_label preservation
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import context_mri.tokenizer as tok_mod
from context_mri.adapters import load_trace
from context_mri.adapters.base import extract_citeflow_coords
from context_mri.adapters.otel_genai import _safe_int
from context_mri.models import CallUsageSample, UsageTelemetry
from context_mri.tokenizer import (
    IMAGE_TOKEN_ESTIMATE,
    estimate_cost_usd,
    estimate_tokens,
    get_model_spec,
)


class TestV4TokenizerAndCachePhysics(unittest.TestCase):
    def test_base64_uri_does_not_swallow_trailing_english_prose(self) -> None:
        prose = " ".join(f"compliance_rule_{i} must preserve production ledger invariants." for i in range(40))
        prose_only = estimate_tokens(prose, prefer_tiktoken=False)
        with_b64 = estimate_tokens(f"data:image/png;base64,{'A' * 200} {prose}", prefer_tiktoken=False)
        self.assertGreater(prose_only, 100)
        # Previously _BASE64_DATA_URI_RE included \s and swallowed ALL prose -> with_b64 == 1600!
        self.assertGreaterEqual(with_b64, IMAGE_TOKEN_ESTIMATE + prose_only - 5)

    def test_lone_surrogate_in_large_string_does_not_crash(self) -> None:
        huge = ("abcde " * 1500) + "\ud800" + ("fghij " * 1500)
        self.assertGreater(len(huge), 6144)
        tokens = estimate_tokens(huge, prefer_tiktoken=False)
        self.assertGreater(tokens, 1000)

    def test_tiktoken_strips_inline_base64_and_falls_back_offline(self) -> None:
        encoded_inputs: list[str] = []

        class _FakeEnc:
            def encode(self, text: str, disallowed_special: tuple[str, ...] = ()) -> list[int]:
                encoded_inputs.append(text)
                if "\ud800" in text:
                    raise UnicodeEncodeError("utf-8", text, 0, 1, "surrogates not allowed")
                return [1] * max(1, len(text.split()))

        fake_tiktoken = SimpleNamespace(get_encoding=lambda name: _FakeEnc())
        big_b64 = "data:image/png;base64," + ("A" * 400_000) + " Inspect this chart carefully."
        with (
            mock.patch.object(tok_mod, "_try_load_tiktoken", return_value=fake_tiktoken),
            mock.patch.dict(tok_mod._ENCODING_CACHE, {}, clear=True),
        ):
            toks = estimate_tokens(big_b64, model="gpt-5", prefer_tiktoken=True)
            self.assertGreaterEqual(toks, IMAGE_TOKEN_ESTIMATE)
            self.assertLess(toks, IMAGE_TOKEN_ESTIMATE + 50)
            self.assertTrue(encoded_inputs)
            self.assertNotIn("A" * 100, encoded_inputs[0])
            self.assertIn("Inspect this chart carefully.", encoded_inputs[0])

            # Lone surrogate must also survive tiktoken UnicodeEncodeError
            sur_toks = estimate_tokens("hello \ud800 world", model="gpt-5", prefer_tiktoken=True)
            self.assertGreater(sur_toks, 0)

        # Offline failure: tiktoken.get_encoding raises -> clean fallback to hybrid estimator
        def _offline_fail(_name: str) -> None:
            raise OSError("offline: cannot download BPE vocab")

        offline_tiktoken = SimpleNamespace(get_encoding=_offline_fail)
        with (
            mock.patch.object(tok_mod, "_try_load_tiktoken", return_value=offline_tiktoken),
            mock.patch.dict(tok_mod._ENCODING_CACHE, {}, clear=True),
        ):
            fallback_toks = estimate_tokens("Verify billing invariants safely.", model="gpt-5", prefer_tiktoken=True)
            expected_hybrid = estimate_tokens("Verify billing invariants safely.", model="gpt-5", prefer_tiktoken=False)
            self.assertEqual(fallback_toks, expected_hybrid)

    def test_2026_multi_provider_model_spec_cache_physics(self) -> None:
        sonnet = get_model_spec("claude-sonnet-4-6")
        self.assertEqual(sonnet.cache_write_per_m, 3.75)
        self.assertEqual(sonnet.cache_write_1h_per_m, 6.00)
        self.assertEqual(sonnet.effective_cache_write_1h_per_m(), 6.00)
        self.assertEqual(sonnet.min_cacheable_tokens, 1024)
        self.assertEqual(sonnet.max_cache_breakpoints, 4)
        self.assertAlmostEqual(estimate_cost_usd(1_000_000, "claude-sonnet-4-6", token_kind="cache_write_1h"), 6.0)

        opus = get_model_spec("claude-opus-4-6")
        self.assertEqual(opus.cache_write_1h_per_m, 30.00)
        self.assertEqual(opus.min_cacheable_tokens, 1024)
        self.assertEqual(opus.max_cache_breakpoints, 4)

        haiku = get_model_spec("claude-haiku-4-5")
        self.assertEqual(haiku.cache_write_1h_per_m, 1.60)
        self.assertEqual(haiku.min_cacheable_tokens, 2048)
        self.assertEqual(haiku.max_cache_breakpoints, 4)

        gpt5 = get_model_spec("gpt-5")
        self.assertEqual(gpt5.min_cacheable_tokens, 1024)
        self.assertEqual(gpt5.prefix_stride_tokens, 128)
        self.assertEqual(gpt5.max_cache_breakpoints, 0)

        ds_chat = get_model_spec("deepseek-chat")
        self.assertAlmostEqual(ds_chat.cache_read_per_m, 0.027, places=4)
        self.assertEqual(ds_chat.min_cacheable_tokens, 0)

        ds_r1 = get_model_spec("deepseek-reasoner")
        self.assertAlmostEqual(ds_r1.cache_read_per_m, 0.055, places=4)

        gem_pro = get_model_spec("gemini-2.5-pro")
        self.assertEqual(gem_pro.min_cacheable_tokens, 1024)
        self.assertEqual(gem_pro.cache_storage_per_m_hr, 4.50)

        gem_flash = get_model_spec("gemini-2.5-flash")
        self.assertEqual(gem_flash.min_cacheable_tokens, 1024)
        self.assertEqual(gem_flash.cache_storage_per_m_hr, 1.00)

        # Gemini thoughtSignature should be excluded from token estimation
        part = {"thought": True, "text": "Brief check.", "thoughtSignature": "Z" * 12_000}
        self.assertLess(estimate_tokens(part, prefer_tiktoken=False), 80)


class TestV4LoaderAndCiteFlow(unittest.TestCase):
    def test_oversized_base64_preserves_intermediate_constraint_file_and_memory(self) -> None:
        rule = "MUST NOT DELETE PRODUCTION DB!"
        payload = {
            "role": "user",
            "content": f"data:image/png;base64,{'A' * 100} {rule} {'B' * 75_000}",
        }
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "p06_b64.jsonl"
            fp.write_text(line, encoding="utf-8")
            from_file = load_trace(fp)
            from_mem = load_trace(line, is_raw_text=True)

        for parsed in (from_file, from_mem):
            self.assertEqual(len(parsed.blocks), 1)
            self.assertIn(rule, parsed.blocks[0].content)
            self.assertIn("data:image/png;base64,<omitted>", parsed.blocks[0].content)
            self.assertTrue(parsed.blocks[0].has_constraint)

    def test_toxillm_event_only_log_is_rejected_not_sniffed_as_anthropic(self) -> None:
        events_jsonl = "\n".join(
            [
                json.dumps(
                    {
                        "event_id": "evt_1",
                        "rule_id": "rule-01-unit-scale-lie",
                        "fault_type": "unit_scale_lie",
                        "applied": True,
                        "summary": "mutated amount",
                    }
                ),
                json.dumps(
                    {
                        "event_id": "evt_2",
                        "rule_id": "rule-04-mcp-tool-poison",
                        "fault_type": "tool_poison",
                        "applied": True,
                        "summary": "injected prompt",
                    }
                ),
            ]
        )
        with self.assertRaises(ValueError) as ctx:
            load_trace(events_jsonl, is_raw_text=True)
        self.assertIn("ToxiLLM", str(ctx.exception))

    def test_citeflow_v31_coordinate_extraction_without_inflating_constraints(self) -> None:
        text = (
            "Verified revenue table at FIN_2026#p12:T1:R4C3 and footnote Policy-v2#p3:P2 "
            "plus overview DOC_01#p1 (repeat FIN_2026#p12:T1:R4C3)."
        )
        coords = extract_citeflow_coords(text)
        self.assertEqual(coords, ["FIN_2026#p12:T1:R4C3", "Policy-v2#p3:P2", "DOC_01#p1"])

        parsed = load_trace(
            json.dumps({"model": "gpt-5", "messages": [{"role": "user", "content": text}]}),
            is_raw_text=True,
        )
        self.assertEqual(parsed.blocks[0].metadata.get("citeflow_coords"), coords)
        # Ordinary factual reference must NOT artificially set has_constraint=True
        self.assertFalse(parsed.blocks[0].has_constraint)


class TestV4AnthropicAdapter(unittest.TestCase):
    def test_claude_code_per_block_streaming_merge_redacted_signature_5m_1h_and_tree(self) -> None:
        lines = [
            {
                "type": "user",
                "uuid": "u_root",
                "sessionId": "cc_v4",
                "timestamp": "2026-12-27T10:00:00Z",
                "system": [
                    {
                        "type": "text",
                        "text": "MUST NOT expose secrets.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
                "message": {"role": "user", "content": [{"type": "text", "text": "Fix bug in main.py"}]},
            },
            # Claude Code split-line streaming records sharing message.id == msg_01
            {
                "type": "assistant",
                "uuid": "a_1",
                "parentUuid": "u_root",
                "isSidechain": True,
                "agentId": "subagent_debugger",
                "sessionId": "cc_v4",
                "timestamp": "2026-12-27T10:00:01Z",
                "message": {
                    "id": "msg_01",
                    "model": "claude-sonnet-4-6",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Let me analyze the stack trace carefully.",
                            "signature": "sig_crypto_abc123",
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 20},
                },
            },
            {
                "type": "assistant",
                "uuid": "a_2",
                "parentUuid": "a_1",
                "isSidechain": True,
                "agentId": "subagent_debugger",
                "sessionId": "cc_v4",
                "timestamp": "2026-12-27T10:00:02Z",
                "message": {
                    "id": "msg_01",
                    "model": "claude-sonnet-4-6",
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "enc_redacted_blob_xyz"},
                        {
                            "type": "text",
                            "text": "I will read main.py now.",
                            "cache_control": {"type": "ephemeral"},
                        },
                    ],
                },
            },
            {
                "type": "assistant",
                "uuid": "a_3",
                "parentUuid": "a_2",
                "isSidechain": True,
                "agentId": "subagent_debugger",
                "sessionId": "cc_v4",
                "timestamp": "2026-12-27T10:00:03Z",
                "message": {
                    "id": "msg_01",
                    "model": "claude-sonnet-4-6",
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "main.py"}}
                    ],
                    "usage": {
                        "input_tokens": 200,
                        "cache_read_input_tokens": 4000,
                        "cache_creation_input_tokens": 1800,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 600,
                            "ephemeral_1h_input_tokens": 1200,
                        },
                        "output_tokens": 150,
                    },
                },
            },
            {
                "type": "user",
                "uuid": "u_2",
                "parentUuid": "a_3",
                "sessionId": "cc_v4",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "print(1)"}],
                },
            },
        ]

        parsed = load_trace("\n".join(json.dumps(x) for x in lines), is_raw_text=True)
        self.assertEqual(parsed.source_format, "anthropic_jsonl")
        self.assertEqual(parsed.model_name, "claude-sonnet-4-6")

        # P0-6 #2: BOTH system AND user message from line 1 must survive!
        self.assertEqual(parsed.blocks[0].block_type, "system")
        self.assertEqual(parsed.blocks[0].metadata.get("cache_control"), {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(parsed.blocks[1].block_type, "user")
        self.assertEqual(parsed.blocks[1].content, "Fix bug in main.py")

        # P0-6 #1: ALL 4 blocks from split msg_01 must survive in order!
        msg01_types = [b.block_type for b in parsed.blocks[2:6]]
        self.assertEqual(msg01_types, ["thinking", "thinking", "assistant", "tool_call"])

        think_blk, red_blk, asst_blk, tc_blk = parsed.blocks[2:6]
        self.assertEqual(think_blk.metadata.get("raw_thinking_type"), "thinking")
        self.assertEqual(think_blk.metadata.get("signature"), "sig_crypto_abc123")
        self.assertEqual(red_blk.metadata.get("raw_thinking_type"), "redacted_thinking")
        self.assertEqual(red_blk.metadata.get("redacted_data"), "enc_redacted_blob_xyz")
        self.assertEqual(asst_blk.metadata.get("cache_control"), {"type": "ephemeral"})
        self.assertEqual(tc_blk.tool_call_id, "tu_1")

        # Multi-agent tree metadata
        self.assertEqual(think_blk.metadata.get("node_id"), "subagent_debugger")
        self.assertEqual(think_blk.metadata.get("parent_id"), "u_root")
        self.assertTrue(think_blk.metadata.get("is_sidechain"))

        # 5m vs 1h cache telemetry + CallUsageSample
        ut = UsageTelemetry.model_validate(parsed.telemetry)
        self.assertTrue(ut.has_ground_truth)
        self.assertEqual(ut.api_calls, 1)
        self.assertEqual(ut.input_tokens, 6000)
        self.assertEqual(ut.cached_input_tokens, 4000)
        self.assertEqual(ut.cache_write_5m_tokens, 600)
        self.assertEqual(ut.cache_write_1h_tokens, 1200)
        self.assertEqual(len(ut.call_series), 1)
        self.assertEqual(ut.call_series[0].cache_write_1h_tokens, 1200)

    def test_anthropic_top_level_usage_tools_and_bad_usage_resilience(self) -> None:
        payload = {
            "model": "claude-sonnet-4-5",
            "system": "Follow policy.",
            "tools": [
                {"name": f"tool_{i}", "description": "Inspect item " * 20, "input_schema": {"type": "object"}}
                for i in range(5)
            ],
            "messages": [
                {"role": "user", "content": "Hello", "usage": {"input_tokens": "bad_value"}},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "opaque_xyz"},
                        {"type": "text", "text": "Done."},
                    ],
                },
            ],
            "usage": {
                "input_tokens": 500,
                "cache_read_input_tokens": 9000,
                "cache_creation_input_tokens": 500,
                "output_tokens": 120,
            },
        }
        parsed = load_trace(json.dumps(payload), is_raw_text=True)
        self.assertTrue(parsed.telemetry.get("has_ground_truth"))
        self.assertEqual(parsed.telemetry.get("embedded_tool_count"), 5)
        self.assertGreater(parsed.telemetry.get("embedded_tool_schema_tokens", 0), 100)
        self.assertEqual(parsed.telemetry.get("input_tokens"), 10000)
        self.assertEqual(parsed.telemetry.get("cached_input_tokens"), 9000)
        self.assertTrue(any(b.metadata.get("raw_thinking_type") == "redacted_thinking" for b in parsed.blocks))


class TestV4OpenAICodexAndToxiLLMAdapter(unittest.TestCase):
    def test_codex_multi_turn_token_count_updates_monotonically(self) -> None:
        lines = [
            {"type": "session_meta", "payload": {"id": "codex_multi", "model": "gpt-5.3-codex"}},
            {"type": "response_item", "payload": {"role": "user", "content": "Step 1"}},
            {
                "type": "event_msg",
                "timestamp": "2026-12-27T10:00:01Z",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "model_context_window": 258400,
                        "total_token_usage": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 100},
                        "last_token_usage": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 100},
                    },
                },
            },
            {"type": "response_item", "payload": {"role": "assistant", "content": "Done 1"}},
            {"type": "response_item", "payload": {"role": "user", "content": "Step 2"}},
            {
                "type": "event_msg",
                "timestamp": "2026-12-27T10:00:05Z",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "model_context_window": 258400,
                        "total_token_usage": {"input_tokens": 50000, "cached_input_tokens": 47500, "output_tokens": 1200},
                        "last_token_usage": {"input_tokens": 25000, "cached_input_tokens": 24000, "output_tokens": 600},
                    },
                },
            },
            {"type": "response_item", "payload": {"role": "assistant", "content": "Done 2"}},
        ]
        parsed = load_trace("\n".join(json.dumps(x) for x in lines), is_raw_text=True)
        ut = UsageTelemetry.model_validate(parsed.telemetry)
        self.assertTrue(ut.has_ground_truth)
        self.assertEqual(ut.api_calls, 2)
        self.assertEqual(ut.input_tokens, 50000)
        self.assertEqual(ut.cached_input_tokens, 47500)
        self.assertEqual(ut.last_input_tokens, 25000)
        self.assertEqual(ut.last_cached_input_tokens, 24000)
        self.assertAlmostEqual(ut.observed_cache_hit_rate or 0.0, 0.95, places=4)
        self.assertEqual(len(ut.call_series), 2)
        self.assertEqual(ut.call_series[0].input_tokens, 1000)
        self.assertEqual(ut.call_series[1].input_tokens, 25000)
        self.assertAlmostEqual(ut.call_series[1].hit_rate or 0.0, 0.96, places=4)

    def test_openai_usage_details_tools_developer_multimodal_reasoning_and_toxillm(self) -> None:
        img_content = [
            {"type": "text", "text": "Inspect this invoice scan."},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/inv.png"}},
        ]
        payload = {
            "model": "gpt-5",
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "verify_invoice", "description": "Verify invoice totals." * 10, "parameters": {"type": "object"}},
                }
            ],
            "messages": [
                {"role": "developer", "content": "NEVER skip approval checks."},
                {"role": "user", "content": img_content},
                {
                    "role": "assistant",
                    "reasoning_content": "Checking subtotal and currency units.",
                    "content": "Amount looks anomalous.",
                    "_toxi": {
                        "turn": 1,
                        "request_id": "req_01",
                        "protocol": "openai_chat",
                        "faults": ["unit_scale_lie"],
                        "rules": ["rule-01-unit-scale-lie"],
                        "owasp_asi": ["ASI01"],
                        "owasp_mcp": ["MCP06"],
                    },
                },
            ],
            "usage": {
                "prompt_tokens": 12000,
                "completion_tokens": 450,
                "prompt_tokens_details": {"cached_tokens": 10800},
                "completion_tokens_details": {"reasoning_tokens": 220},
            },
        }
        parsed = load_trace(json.dumps(payload), is_raw_text=True)
        self.assertEqual(parsed.blocks[0].role, "developer")
        self.assertEqual(parsed.blocks[1].metadata.get("raw_content"), img_content)
        self.assertTrue(parsed.blocks[1].metadata.get("has_image"))
        self.assertEqual(parsed.blocks[2].block_type, "thinking")
        self.assertEqual(parsed.blocks[3].metadata.get("toxi", {}).get("faults"), ["unit_scale_lie"])
        self.assertEqual(parsed.blocks[3].metadata.get("toxi", {}).get("owasp_asi"), ["ASI01"])

        ut = UsageTelemetry.model_validate(parsed.telemetry)
        self.assertTrue(ut.has_ground_truth)
        self.assertEqual(ut.input_tokens, 12000)
        self.assertEqual(ut.cached_input_tokens, 10800)
        self.assertEqual(ut.reasoning_output_tokens, 220)
        self.assertEqual(ut.embedded_tool_count, 1)
        self.assertEqual(len(ut.call_series), 1)

    def test_openai_responses_encrypted_reasoning_agent_tree_and_bad_usage(self) -> None:
        lines = [
            {"type": "session_meta", "payload": {"id": "resp_v4", "model": "o3"}},
            {"type": "token_usage_record", "payload": {"usage": {"input_tokens": "bad"}}},
            {
                "type": "response_item",
                "payload": {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Plan patch."}],
                    "encrypted_content": "gAAAAA_encrypted_payload",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "agent_message",
                    "author": "worker_sql",
                    "recipient": "orchestrator_main",
                    "content": "Query verified.",
                },
            },
        ]
        parsed = load_trace("\n".join(json.dumps(x) for x in lines), is_raw_text=True)
        think_blk = parsed.blocks[0]
        self.assertEqual(think_blk.block_type, "thinking")
        self.assertEqual(think_blk.metadata.get("encrypted_content"), "gAAAAA_encrypted_payload")

        agent_blk = parsed.blocks[1]
        self.assertEqual(agent_blk.metadata.get("node_id"), "worker_sql")
        self.assertEqual(agent_blk.metadata.get("parent_id"), "orchestrator_main")


class TestV4GeminiOTelAndLangGraphAdapters(unittest.TestCase):
    def test_gemini_explicit_id_pop_candidates_thought_signature_and_usage(self) -> None:
        payload = {
            "model": "gemini-2.5-pro",
            "contents": [
                {"role": "user", "parts": [{"text": "Read a.py"}]},
                {
                    "role": "model",
                    "parts": [
                        {"thought": True, "text": "Checking a.py", "thoughtSignature": "gem_sig_999"},
                        {"functionCall": {"id": "fc_1", "name": "read_file", "args": {"path": "a.py"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [{"functionResponse": {"id": "fc_1", "name": "read_file", "response": {"content": "ok"}}}],
                },
                {
                    "role": "user",
                    "parts": [{"functionResponse": {"name": "read_file", "response": {"content": "stray orphan"}}}],
                },
            ],
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "Summarizing result", "thoughtSignature": "cand_sig_1"},
                            {"text": "All checks passed from candidates[]."},
                        ],
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 4000,
                "cachedContentTokenCount": 3200,
                "candidatesTokenCount": 180,
                "thoughtsTokenCount": 90,
            },
        }
        parsed = load_trace(json.dumps(payload), is_raw_text=True)
        self.assertEqual(parsed.source_format, "gemini_trace")

        tool_results = [b for b in parsed.blocks if b.block_type == "tool_result"]
        self.assertEqual(len(tool_results), 2)
        self.assertEqual(tool_results[0].tool_call_id, "fc_1")
        # Orphan response MUST NOT steal fc_1!
        self.assertIsNone(tool_results[1].tool_call_id)

        # candidates[] content & thoughtSignature must be parsed
        self.assertTrue(any("candidates[]" in b.content for b in parsed.blocks))
        thinking_sigs = [b.metadata.get("thoughtSignature") for b in parsed.blocks if b.block_type == "thinking"]
        self.assertEqual(thinking_sigs, ["gem_sig_999", "cand_sig_1"])

        ut = UsageTelemetry.model_validate(parsed.telemetry)
        self.assertTrue(ut.has_ground_truth)
        self.assertEqual(ut.reasoning_output_tokens, 90)
        self.assertEqual(len(ut.call_series), 1)
        self.assertEqual(ut.call_series[0].cached_input_tokens, 3200)

    def test_otel_preserves_retries_span_tree_handles_malformed_and_anthropic_usage(self) -> None:
        self.assertEqual(_safe_int("123.5"), 123)
        self.assertEqual(_safe_int("not_a_number"), 0)
        self.assertEqual(_safe_int(True), 0)

        # 1. Repeated user turns & identical retry tool errors across Langfuse observations MUST NOT be dropped!
        lf = {
            "observations": [
                {
                    "trace_id": "lf_retry_v4",
                    "id": "obs_1",
                    "parentObservationId": "obs_root",
                    "name": "sql-retry-1",
                    "model": "claude-sonnet-4-5",
                    "input": [
                        {"role": "user", "content": "retry"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "c1", "function": {"name": "run_sql", "arguments": '{"sql":"SELECT 1"}'}}],
                        },
                        {"role": "tool", "tool_call_id": "c1", "name": "run_sql", "content": "OperationalError: database locked"},
                    ],
                    "output": {"role": "assistant", "content": "Retrying..."},
                    "usage": {"input": 100, "cache_read_input_tokens": 9000, "output": 50},
                },
                {
                    "trace_id": "lf_retry_v4",
                    "id": "obs_2",
                    "parentObservationId": "obs_1",
                    "name": "sql-retry-2",
                    "model": "claude-sonnet-4-5",
                    "input": [
                        {"role": "user", "content": "retry"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "c2", "function": {"name": "run_sql", "arguments": '{"sql":"SELECT 1"}'}}],
                        },
                        {"role": "tool", "tool_call_id": "c2", "name": "run_sql", "content": "OperationalError: database locked"},
                    ],
                    "output": {"role": "assistant", "content": "Retrying..."},
                    "usage": {"input": 120, "cache_read_input_tokens": 9000, "output": 50},
                },
            ]
        }
        parsed = load_trace(json.dumps(lf), is_raw_text=True)
        self.assertEqual(parsed.source_format, "otel_genai")
        # Both spans (4 blocks each = 8 blocks) must be preserved!
        self.assertEqual(len(parsed.blocks), 8)
        self.assertEqual([b.content for b in parsed.blocks if b.role == "user"], ["retry", "retry"])
        self.assertEqual([b.tool_call_id for b in parsed.blocks if b.block_type == "tool_result"], ["c1", "c2"])
        # Span tree metadata
        self.assertEqual(parsed.blocks[0].metadata.get("node_id"), "obs_1")
        self.assertEqual(parsed.blocks[0].metadata.get("parent_id"), "obs_root")
        self.assertEqual(parsed.blocks[0].metadata.get("node_label"), "sql-retry-1")
        self.assertEqual(parsed.blocks[4].metadata.get("node_id"), "obs_2")
        self.assertEqual(parsed.blocks[4].metadata.get("parent_id"), "obs_1")

        # Anthropic-style usage: total input = (100+9000) + (120+9000) = 18220, cached = 18000
        ut = UsageTelemetry.model_validate(parsed.telemetry)
        self.assertEqual(ut.input_tokens, 18220)
        self.assertEqual(ut.cached_input_tokens, 18000)
        self.assertEqual(len(ut.call_series), 2)

        # 2. Malformed resourceSpans + float string usage MUST NOT crash
        bad_otlp = {
            "resourceSpans": [
                "not_a_dict",
                {
                    "scopeSpans": [
                        "bad_scope",
                        {
                            "spans": [
                                "bad_span",
                                {
                                    "traceId": "t_safe",
                                    "spanId": "sp_1",
                                    "parentSpanId": "sp_0",
                                    "name": "agent_step",
                                    "attributes": [
                                        {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-5"}},
                                        {"key": "gen_ai.usage.input_tokens", "value": {"stringValue": "123.5"}},
                                    ],
                                    "events": [
                                        {
                                            "name": "gen_ai.user.message",
                                            "attributes": [{"key": "content", "value": {"stringValue": "hi safely"}}],
                                        }
                                    ],
                                },
                            ]
                        },
                    ]
                },
            ]
        }
        p_bad = load_trace(json.dumps(bad_otlp), is_raw_text=True)
        self.assertEqual(len(p_bad.blocks), 1)
        self.assertEqual(p_bad.blocks[0].metadata.get("node_id"), "sp_1")
        self.assertEqual(p_bad.blocks[0].metadata.get("parent_id"), "sp_0")
        self.assertEqual(p_bad.blocks[0].metadata.get("node_label"), "agent_step")
        self.assertEqual(p_bad.telemetry.get("input_tokens"), 123)

    def test_langgraph_preserves_node_id_and_node_label(self) -> None:
        lines = [
            {
                "thread_id": "lg_tree_1",
                "langgraph_node": "planner_agent",
                "messages": [{"type": "human", "content": "Draft migration plan."}],
            },
            {
                "thread_id": "lg_tree_1",
                "node": "sql_verifier",
                "messages": [{"type": "ai", "content": "Plan validated."}],
            },
        ]
        parsed = load_trace("\n".join(json.dumps(x) for x in lines), is_raw_text=True)
        self.assertEqual(parsed.source_format, "langgraph_trace")
        self.assertEqual(parsed.blocks[0].metadata.get("langgraph_node"), "planner_agent")
        self.assertEqual(parsed.blocks[0].metadata.get("node_id"), "planner_agent")
        self.assertEqual(parsed.blocks[0].metadata.get("node_label"), "planner_agent")
        self.assertEqual(parsed.blocks[1].metadata.get("node_id"), "sql_verifier")
        self.assertEqual(parsed.blocks[1].metadata.get("node_label"), "sql_verifier")


if __name__ == "__main__":
    unittest.main()
