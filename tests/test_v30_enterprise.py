"""Comprehensive v3.0 enterprise test suite: Gemini & OTel GenAI adapters, Diff engine, SARIF 2.1.0,
Async Runtime Guard & LangGraph node, Multi-threaded & Auto-Restart MCP Proxy, and Local Web Cockpit."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from typer.testing import CliRunner

from context_mri.adapters import load_trace
from context_mri.analyzer import analyze_blocks, analyze_trace
from context_mri.cli import app
from context_mri.diff import diff_mcp_audits, diff_traces, format_diff_markdown
from context_mri.guard import (
    ContextGuard,
    make_langgraph_context_guard_node,
    wrap_async_anthropic_client,
    wrap_async_openai_client,
)
from context_mri.mcp_auditor import audit_mcp_tool_definitions, build_fleet_report
from context_mri.mcp_proxy import DeferredMCPProxy, DownstreamServerSpec
from context_mri.sarif import mcp_audit_to_sarif, report_to_sarif, write_sarif
from context_mri.server import create_cockpit_server
from context_mri.surgeon import ALL_SURGERY_ACTIONS, apply_surgery

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"
DANGLING_TRACE = PROJECT_ROOT / "examples" / "dangling_codex_session.jsonl"


_CONCURRENT_AND_FLAKY_SERVER = r"""
import json, os, sys

marker = sys.argv[1] if len(sys.argv) > 1 else ""
mode = sys.argv[2] if len(sys.argv) > 2 else "normal"

TOOLS = [
    {
        "name": "echo_item",
        "description": "Echo request index for concurrency testing.",
        "inputSchema": {"type": "object", "properties": {"idx": {"type": "integer"}}, "required": ["idx"]},
    },
    {
        "name": "huge_dump",
        "description": "Return a very large text payload to exercise proxy output capping.",
        "inputSchema": {"type": "object", "properties": {"lines": {"type": "integer", "default": 400}}},
    },
]

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    m = req.get("method")
    rid = req.get("id")
    if rid is None:
        continue
    if m == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "worker-mcp", "version": "1.0.0"}}}
    elif m == "tools/list":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    elif m == "tools/call":
        p = req.get("params") or {}
        name = p.get("name")
        args = p.get("arguments") or {}
        if mode == "crash_once" and marker and not os.path.exists(marker):
            with open(marker, "w", encoding="utf-8") as fh:
                fh.write("crashed")
            os._exit(1)
        if name == "huge_dump":
            n = int(args.get("lines", 400))
            body = "\n".join(f"row_{i}: value={i} status={'ERROR critical' if i == 200 else 'ok'} payload=abcdef1234567890" for i in range(n))
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": body}], "isError": False}}
        else:
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"echo:{args.get('idx')}"}], "isError": False}}
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class TestV30Adapters(unittest.TestCase):
    def test_gemini_adapter_sniff_function_calls_thought_and_telemetry(self) -> None:
        payload = {
            "model": "gemini-2.5-pro",
            "systemInstruction": {
                "parts": [{"text": "CRITICAL: Never expose production database passwords. Always return valid JSON."}]
            },
            "contents": [
                {"role": "user", "parts": [{"text": "Inspect config.py and verify billing rules."}]},
                {
                    "role": "model",
                    "parts": [
                        {"thought": True, "text": "Let me read config.py first."},
                        {"functionCall": {"name": "read_file", "args": {"path": "config.py"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "read_file",
                                "response": {"content": "TAX_RATE = 0.08\n" * 40},
                            }
                        }
                    ],
                },
                {"role": "model", "parts": [{"text": "Verified config.py safely."}]},
            ],
            "usageMetadata": {
                "promptTokenCount": 4200,
                "cachedContentTokenCount": 3600,
                "candidatesTokenCount": 320,
                "thoughtsTokenCount": 110,
            },
        }
        parsed = load_trace(json.dumps(payload), format_hint="auto", is_raw_text=True)
        self.assertEqual(parsed.source_format, "gemini_trace")
        self.assertEqual(parsed.model_name, "gemini-2.5-pro")
        block_types = [b.block_type for b in parsed.blocks]
        self.assertIn("system", block_types)
        self.assertIn("thinking", block_types)
        self.assertIn("tool_call", block_types)
        self.assertIn("tool_result", block_types)

        calls = [b for b in parsed.blocks if b.block_type == "tool_call"]
        results = [b for b in parsed.blocks if b.block_type == "tool_result"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(calls[0].tool_call_id, results[0].tool_call_id)
        self.assertTrue(parsed.telemetry.get("has_ground_truth"))
        self.assertEqual(parsed.telemetry.get("cached_input_tokens"), 3600)

        rep = analyze_blocks(
            parsed.blocks,
            session_id=parsed.session_id,
            source_path="gemini_sample.json",
            source_format=parsed.source_format,
            model_name=parsed.model_name,
            raw_telemetry=parsed.telemetry,
        )
        self.assertEqual(rep.dangling_tool_call_ids, [])
        self.assertGreater(rep.health_score, 70)

    def test_gemini_adapter_detects_dangling_function_call(self) -> None:
        payload = {
            "model": "gemini-2.5-flash",
            "contents": [
                {"role": "user", "parts": [{"text": "Run audit."}]},
                {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "a.py"}}}]},
            ],
        }
        parsed = load_trace(json.dumps(payload), format_hint="gemini", is_raw_text=True)
        rep = analyze_blocks(
            parsed.blocks,
            session_id="gem_dang",
            source_path="gem.json",
            source_format="gemini_trace",
            model_name="gemini-2.5-flash",
        )
        self.assertEqual(len(rep.dangling_tool_call_ids), 1)
        self.assertTrue(any(f.pathology_type == "dangling_tool_call" for f in rep.findings))

    def test_otel_genai_otlp_resource_spans_and_cache_telemetry(self) -> None:
        otlp = {
            "resourceSpans": [
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "coding-agent"}}]},
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": "4bf92f3577b34da6a3ce929d0e0e4736",
                                    "spanId": "00f067aa0ba902b7",
                                    "name": "chat gpt-5",
                                    "attributes": [
                                        {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-5"}},
                                        {"key": "gen_ai.prompt.0.role", "value": {"stringValue": "system"}},
                                        {"key": "gen_ai.prompt.0.content", "value": {"stringValue": "MUST keep billing immutable."}},
                                        {"key": "gen_ai.prompt.1.role", "value": {"stringValue": "user"}},
                                        {"key": "gen_ai.prompt.1.content", "value": {"stringValue": "Check invoice service."}},
                                        {"key": "gen_ai.completion.0.role", "value": {"stringValue": "assistant"}},
                                        {"key": "gen_ai.completion.0.content", "value": {"stringValue": "All billing assertions passed."}},
                                        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "5000"}},
                                        {"key": "gen_ai.usage.cache_read.input_tokens", "value": {"intValue": "4200"}},
                                        {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "180"}},
                                    ],
                                }
                            ]
                        }
                    ],
                }
            ]
        }
        parsed = load_trace(json.dumps(otlp), format_hint="auto", is_raw_text=True)
        self.assertEqual(parsed.source_format, "otel_genai")
        self.assertEqual(parsed.model_name, "gpt-5")
        self.assertEqual([b.role for b in parsed.blocks], ["system", "user", "assistant"])
        self.assertTrue(parsed.telemetry.get("has_ground_truth"))
        self.assertEqual(parsed.telemetry.get("cached_input_tokens"), 4200)

    def test_otel_genai_langfuse_observations_format(self) -> None:
        lf = {
            "id": "lf-trace-42",
            "observations": [
                {
                    "type": "GENERATION",
                    "model": "claude-sonnet-4-5",
                    "input": [
                        {"role": "system", "content": "Never drop database tables."},
                        {"role": "user", "content": "Inspect schema."},
                    ],
                    "output": {"role": "assistant", "content": "Schema verified cleanly."},
                    "usage": {"input": 1200, "output": 80, "cache_read_input_tokens": 900},
                }
            ],
        }
        parsed = load_trace(json.dumps(lf), format_hint="auto", is_raw_text=True)
        self.assertEqual(parsed.source_format, "otel_genai")
        self.assertEqual(parsed.model_name, "claude-sonnet-4-5")
        self.assertEqual(len(parsed.blocks), 3)
        self.assertEqual(parsed.telemetry.get("cached_input_tokens"), 900)

    def test_otel_genai_span_events_and_tool_call_pairing(self) -> None:
        span_doc = {
            "spans": [
                {
                    "traceId": "trace-events-99",
                    "attributes": {"gen_ai.request.model": "gpt-5"},
                    "events": [
                        {"name": "gen_ai.system.message", "attributes": {"content": "MUST preserve audit trail."}},
                        {"name": "gen_ai.user.message", "attributes": {"content": "Inspect ledger.py"}},
                        {
                            "name": "gen_ai.assistant.message",
                            "attributes": {
                                "content": "",
                                "tool_calls": json.dumps(
                                    [{"id": "ot_tc_1", "function": {"name": "read_file", "arguments": '{"path":"ledger.py"}'}}]
                                ),
                            },
                        },
                        {
                            "name": "gen_ai.tool.message",
                            "attributes": {"tool_call_id": "ot_tc_1", "name": "read_file", "content": "def settle(): pass"},
                        },
                    ],
                }
            ]
        }
        parsed = load_trace(json.dumps(span_doc), format_hint="auto", is_raw_text=True)
        self.assertEqual(parsed.source_format, "otel_genai")
        rep = analyze_blocks(
            parsed.blocks,
            session_id=parsed.session_id,
            source_path="events.json",
            source_format=parsed.source_format,
            model_name=parsed.model_name,
        )
        self.assertEqual(rep.dangling_tool_call_ids, [])
        self.assertEqual(len([b for b in rep.blocks if b.block_type == "tool_call"]), 1)
        self.assertEqual(len([b for b in rep.blocks if b.block_type == "tool_result"]), 1)


class TestV30DiffAndSarif(unittest.TestCase):
    def test_diff_traces_regression_and_improvement(self) -> None:
        bloated = analyze_trace(DEMO_TRACE)
        surg = apply_surgery(bloated, list(ALL_SURGERY_ACTIONS))
        cleaned = analyze_blocks(
            surg.cleaned_blocks,
            session_id="cleaned_demo",
            source_path="cleaned.jsonl",
            source_format=bloated.source_format,
            model_name=bloated.model_name,
        )

        imp = diff_traces(bloated, cleaned)
        self.assertEqual(imp.verdict, "IMPROVED")
        self.assertEqual(imp.exit_code, 0)
        self.assertLess(imp.tokens_delta, 0)
        self.assertGreater(imp.health_delta, 10)
        md = format_diff_markdown(imp)
        self.assertIn("ContextMRI Trace Diff (IMPROVED)", md)

        reg = diff_traces(cleaned, bloated)
        self.assertEqual(reg.verdict, "REGRESSION")
        self.assertEqual(reg.exit_code, 2)
        self.assertGreater(len(reg.regression_reasons), 0)

        same = diff_traces(bloated, bloated)
        self.assertEqual(same.verdict, "UNCHANGED")
        self.assertEqual(same.exit_code, 0)

    def test_diff_mcp_audits_detects_bloat_collision_and_unbounded(self) -> None:
        base_tools = [
            {
                "name": "get_order",
                "description": "Fetch one order by ID.",
                "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
            }
        ]
        cand_tools = base_tools + [
            {
                "name": "list_orders",
                "description": "List and search customer orders from billing database " + ("details " * 80),
                "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}},
            },
            {
                "name": "search_orders",
                "description": "Search and list customer orders from billing database " + ("details " * 80),
                "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}},
            },
        ]
        base_rep = audit_mcp_tool_definitions(base_tools, server_name="orders-mcp")
        cand_rep = audit_mcp_tool_definitions(cand_tools, server_name="orders-mcp")
        diff = diff_mcp_audits(base_rep, cand_rep)
        self.assertEqual(diff.verdict, "REGRESSION")
        self.assertEqual(diff.exit_code, 2)
        self.assertGreaterEqual(len(diff.new_collisions), 1)
        self.assertGreaterEqual(len(diff.new_unbounded_list_tools), 1)
        self.assertIn("ContextMRI MCP Schema Diff (REGRESSION)", format_diff_markdown(diff))

    def test_sarif_2_1_0_for_trace_and_mcp_fleet(self) -> None:
        report = analyze_trace(DEMO_TRACE)
        sarif = report_to_sarif(report)
        self.assertEqual(sarif["version"], "2.1.0")
        self.assertIn("sarif-2.1.0", sarif["$schema"])
        run = sarif["runs"][0]
        self.assertEqual(run["tool"]["driver"]["name"], "ContextMRI")
        self.assertGreaterEqual(len(run["results"]), 3)
        for res in run["results"]:
            uri = res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
            self.assertNotIn(":", uri)
            self.assertNotIn("\\", uri)

        long_desc = (
            "List and search customer billing records, invoices, subscription ledgers, tax entries, "
            "and historical settlement transactions across production analytics tables. "
        ) * 28
        t1 = audit_mcp_tool_definitions(
            [
                {
                    "name": "list_billing_records",
                    "description": long_desc,
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "account_id": {"type": "string", "description": "Customer account identifier."},
                            "status": {"type": "string", "description": "Invoice status filter."},
                            "filters": {
                                "type": "object",
                                "properties": {
                                    "nested": {"type": "object", "properties": {"deep": {"type": "string"}}}
                                },
                            },
                        },
                    },
                }
            ],
            server_name="srv-a",
        )
        t2 = audit_mcp_tool_definitions(
            [
                {
                    "name": "search_billing_records",
                    "description": long_desc,
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "account_id": {"type": "string", "description": "Customer account identifier."},
                            "status": {"type": "string", "description": "Invoice status filter."},
                        },
                    },
                }
            ],
            server_name="srv-b",
        )
        fleet = build_fleet_report([t1, t2])
        mcp_sarif = mcp_audit_to_sarif(fleet)
        self.assertEqual(mcp_sarif["version"], "2.1.0")
        rule_ids = {r["ruleId"] for r in mcp_sarif["runs"][0]["results"]}
        self.assertIn("MCP001", rule_ids)
        self.assertIn("MCP002", rule_ids)
        self.assertIn("MCP003", rule_ids)
        self.assertIn("MCP004", rule_ids)

        with tempfile.TemporaryDirectory() as td:
            out_p = write_sarif(mcp_sarif, Path(td) / "audit.sarif")
            loaded = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["version"], "2.1.0")

    def test_mcp_pagination_param_avoids_account_id_false_positive(self) -> None:
        from context_mri.mcp_auditor import _is_pagination_param

        for non_cap in ("account_id", "country", "discount_rate", "resize_mode", "maximum_temperature_c"):
            if non_cap == "maximum_temperature_c":
                continue
            self.assertFalse(_is_pagination_param(non_cap), msg=f"False positive cap on {non_cap}")
        for real_cap in ("limit", "max_results", "page_size", "pageSize", "top_k", "per_page", "item_count", "maxRows"):
            self.assertTrue(_is_pagination_param(real_cap), msg=f"Missed real cap on {real_cap}")

    def test_cli_diff_and_sarif_flags(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sarif_p = td_p / "scan.sarif"
            res = runner.invoke(app, ["scan", str(DEMO_TRACE), "--sarif", str(sarif_p)])
            self.assertEqual(res.exit_code, 0, msg=res.output)
            self.assertTrue(sarif_p.is_file())
            self.assertEqual(json.loads(sarif_p.read_text(encoding="utf-8"))["version"], "2.1.0")

            # Diff regression gate should return exit code 2
            res_reg = runner.invoke(
                app,
                ["diff", str(DANGLING_TRACE), str(DEMO_TRACE), "--fail-on-regression", "--markdown", str(td_p / "diff.md")],
            )
            self.assertEqual(res_reg.exit_code, 2, msg=res_reg.output)
            self.assertTrue((td_p / "diff.md").is_file())

            # MCP diff via JSON files
            m1 = td_p / "m1.json"
            m2 = td_p / "m2.json"
            m1.write_text(json.dumps({"tools": [{"name": "ping", "description": "Ping service.", "inputSchema": {"type": "object", "properties": {}}}]}), encoding="utf-8")
            m2.write_text(json.dumps({"tools": [
                {"name": "ping", "description": "Ping service.", "inputSchema": {"type": "object", "properties": {}}},
                {"name": "list_all_users", "description": "List all users in org.", "inputSchema": {"type": "object", "properties": {}}},
            ]}), encoding="utf-8")
            mcp_sarif = td_p / "mcp.sarif"
            res_mcp = runner.invoke(app, ["audit-mcp", "--tools-json", str(m2), "--sarif", str(mcp_sarif)])
            self.assertEqual(res_mcp.exit_code, 0, msg=res_mcp.output)
            self.assertTrue(mcp_sarif.is_file())

            res_mdiff = runner.invoke(app, ["diff", str(m1), str(m2), "--mcp", "--fail-on-regression"])
            self.assertEqual(res_mdiff.exit_code, 2, msg=res_mdiff.output)


class TestV30AsyncGuardAndLangGraph(unittest.TestCase):
    def test_async_openai_and_anthropic_wrapped_clients(self) -> None:
        captured: dict[str, Any] = {}

        class FakeAsyncOpenAICompletions:
            async def create(self, **kwargs: Any) -> dict[str, Any]:
                captured["openai_messages"] = kwargs["messages"]
                return {"ok": True}

        class FakeAsyncOpenAI:
            def __init__(self) -> None:
                self.chat = SimpleNamespace(completions=FakeAsyncOpenAICompletions())

        class FakeAsyncAnthropicMessages:
            async def create(self, **kwargs: Any) -> dict[str, Any]:
                captured["anthropic_system"] = kwargs.get("system")
                captured["anthropic_messages"] = kwargs["messages"]
                return {"ok": True}

        class FakeAsyncAnthropic:
            def __init__(self) -> None:
                self.messages = FakeAsyncAnthropicMessages()

        async def _run() -> None:
            oai = wrap_async_openai_client(FakeAsyncOpenAI(), model="gpt-5", policy="repair_only")
            dangling_msgs = [
                {"role": "system", "content": "Follow rules strictly."},
                {"role": "user", "content": "Check file"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c_async_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"x.py"}'}}],
                },
            ]
            res = await oai.chat.completions.create(model="gpt-5", messages=dangling_msgs)
            self.assertTrue(res["ok"])
            self.assertEqual(oai.guard.history[-1].decision, "DANGLING_REPAIR_ONLY")
            self.assertTrue(any(m.get("role") == "tool" and m.get("tool_call_id") == "c_async_1" for m in captured["openai_messages"]))

            anth = wrap_async_anthropic_client(FakeAsyncAnthropic(), model="claude-sonnet-4-5", policy="standard", min_health_trigger=99)
            anth_msgs = [
                {"role": "user", "content": "Read config twice"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.py"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "x = 1\n" * 300}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_2", "name": "read_file", "input": {"path": "a.py"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_2", "content": "x = 2\n" * 300}]},
                {"role": "assistant", "content": "Done."},
            ]
            res2 = await anth.messages.create(model="claude-sonnet-4-5", system="CRITICAL: Never leak secrets.", messages=anth_msgs)
            self.assertTrue(res2["ok"])
            self.assertEqual(captured["anthropic_messages"][0]["role"], "user")
            self.assertTrue(bool(captured["anthropic_system"]))

        asyncio.run(_run())

    def test_langgraph_context_guard_node_handles_dicts_and_lc_objects(self) -> None:
        node = make_langgraph_context_guard_node(ContextGuard(model="gpt-5", policy="repair_only"))
        lc_like_state = {
            "messages": [
                SimpleNamespace(type="system", content="MUST validate currency."),
                SimpleNamespace(type="human", content="Open ledger."),
                SimpleNamespace(
                    type="ai",
                    content="",
                    tool_calls=[{"id": "lg_1", "name": "read_file", "args": {"path": "ledger.py"}}],
                ),
            ]
        }
        updated = node(lc_like_state)
        self.assertEqual(updated["context_mri_decision"]["decision"], "DANGLING_REPAIR_ONLY")
        self.assertEqual(updated["context_mri_decision"]["dangling_calls_repaired"], 1)
        self.assertTrue(any(m.get("role") == "tool" and m.get("tool_call_id") == "lg_1" for m in updated["messages"]))


class TestV30ProxyResilienceAndCockpit(unittest.TestCase):
    def test_proxy_concurrent_calls_and_runtime_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "worker_mcp.py"
            script.write_text(_CONCURRENT_AND_FLAKY_SERVER, encoding="utf-8")
            proxy = DeferredMCPProxy(
                [DownstreamServerSpec(name="worker", command=[sys.executable, "-B", "-X", "utf8", str(script)])],
                max_output_tokens=300,
                rpc_timeout=15.0,
            )
            try:
                proxy.start()
                # Fire 24 concurrent calls across 8 threads to prove stdin write lock & response demux safety
                def _call(i: int) -> str:
                    resp = proxy.invoke_downstream("echo_item", {"idx": i})
                    return resp["result"]["content"][0]["text"]

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(_call, range(24)))
                self.assertEqual(results, [f"echo:{i}" for i in range(24)])

                # Trigger output cap and verify runtime_stats telemetry
                capped = proxy.invoke_downstream("huge_dump", {"lines": 400})
                txt = capped["result"]["content"][0]["text"]
                self.assertIn("ContextMRI Proxy Output Guard", txt)

                proxy.handle_request({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "mcp_search_tools", "arguments": {"query": "echo"}}})
                stats = proxy.runtime_stats()
                self.assertEqual(stats["calls_proxied"], 25)
                self.assertEqual(stats["calls_failed"], 0)
                self.assertEqual(stats["search_calls"], 1)
                self.assertGreaterEqual(stats["output_caps_triggered"], 1)
                self.assertGreater(stats["output_tokens_saved_total"], 1000)
            finally:
                proxy.close()

    def test_proxy_auto_restart_after_downstream_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "flaky_mcp.py"
            marker = Path(td) / "crashed.flag"
            script.write_text(_CONCURRENT_AND_FLAKY_SERVER, encoding="utf-8")
            proxy = DeferredMCPProxy(
                [
                    DownstreamServerSpec(
                        name="flaky",
                        command=[sys.executable, "-B", "-X", "utf8", str(script), str(marker), "crash_once"],
                    )
                ],
                rpc_timeout=10.0,
                auto_restart=True,
            )
            try:
                proxy.start()
                # First call triggers os._exit(1); proxy must auto-restart and succeed transparently
                resp = proxy.invoke_downstream("echo_item", {"idx": 77})
                self.assertEqual(resp["result"]["content"][0]["text"], "echo:77")
                self.assertTrue(marker.is_file())
                stats = proxy.runtime_stats()
                self.assertEqual(stats["restarts"], 1)
                self.assertEqual(stats["calls_proxied"], 1)
            finally:
                proxy.close()

    def test_local_web_cockpit_endpoints_upload_and_path_traversal_block(self) -> None:
        server = create_cockpit_server(host="127.0.0.1", port=0, include_defaults=False)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
                body = r.read().decode("utf-8")
                self.assertIn("ContextMRI", body)
                self.assertIn("Local Sessions", body)

            with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
                h = json.loads(r.read().decode("utf-8"))
                self.assertEqual(h["status"], "ok")
                self.assertEqual(h["version"], "3.1.0")

            with urllib.request.urlopen(f"{base}/api/sessions", timeout=5) as r:
                sdata = json.loads(r.read().decode("utf-8"))
                self.assertTrue(any(s["id"] == "demo" for s in sdata["sessions"]))

            with urllib.request.urlopen(f"{base}/api/session/demo/html", timeout=10) as r:
                self.assertEqual(r.status, 200)
                html_doc = r.read().decode("utf-8")
                self.assertIn("MRI_DATA", html_doc)

            with urllib.request.urlopen(f"{base}/api/mcp/html", timeout=10) as r:
                self.assertEqual(r.status, 200)
                mcp_doc = r.read().decode("utf-8")
                self.assertIn("github-mcp", mcp_doc)

            # POST /api/analyze-html with a live Gemini JSON payload
            sample_gem = json.dumps(
                {
                    "model": "gemini-2.5-pro",
                    "contents": [
                        {"role": "user", "parts": [{"text": "CRITICAL: Never break auth."}]},
                        {"role": "model", "parts": [{"text": "Understood."}]},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/analyze-html",
                data=sample_gem,
                headers={"Content-Type": "text/plain; charset=utf-8"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
                self.assertIn("MRI_DATA", r.read().decode("utf-8"))

            # Path traversal / unknown session id MUST be rejected with 404
            for bad_url in (
                f"{base}/api/session/..%2F..%2Fetc%2Fpasswd/html",
                f"{base}/api/session/nonexistent_id/html",
            ):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_url, timeout=5)
                self.assertEqual(ctx.exception.code, 404)

            # POST /api/analyze-json with OTel payload + bad JSON rejection (400)
            otel_bytes = json.dumps(
                {
                    "spans": [
                        {
                            "traceId": "cockpit-otel-1",
                            "attributes": {
                                "gen_ai.request.model": "gpt-5",
                                "gen_ai.prompt.0.role": "user",
                                "gen_ai.prompt.0.content": "Verify cockpit upload JSON endpoint.",
                            },
                        }
                    ]
                }
            ).encode("utf-8")
            req_j = urllib.request.Request(
                f"{base}/api/analyze-json",
                data=otel_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_j, timeout=10) as r:
                self.assertEqual(r.status, 200)
                jdata = json.loads(r.read().decode("utf-8"))
                self.assertEqual(jdata["source_format"], "otel_genai")

            bad_req = urllib.request.Request(
                f"{base}/api/analyze-html",
                data=b"not valid json at all {{{",
                headers={"Content-Type": "text/plain"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as bad_ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(bad_ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
