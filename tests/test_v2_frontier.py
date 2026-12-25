"""Comprehensive v2.0 tests: KV Cache Economics, Codex real schema, dangling repair, multi-protocol export, HTTP/Fleet MCP auditor & CI gates."""

from __future__ import annotations

import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path

from typer.testing import CliRunner

from context_mri.adapters.base import classify_shell_command
from context_mri.analyzer import analyze_trace, attention_u_curve
from context_mri.cli import app
from context_mri.discover import discover_local_sessions
from context_mri.mcp_auditor import (
    audit_cached_schema_dir,
    audit_live_http_mcp_server,
    audit_mcp_tool_definitions,
    build_fleet_report,
    evaluate_mcp_ci_gate,
    export_deferred_manifest,
)
from context_mri.mcp_reporter import render_mcp_html_report
from context_mri.replay import (
    ReplayAssertion,
    evaluate_assertions,
    run_ab_replay,
    verify_anthropic_protocol,
    verify_responses_protocol,
    verify_tool_pairing,
)
from context_mri.surgeon import (
    apply_surgery,
    blocks_to_anthropic_payload,
    blocks_to_responses_payload,
    export_messages_json,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODEX_TRACE = PROJECT_ROOT / "examples" / "dangling_codex_session.jsonl"
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"


class TestV2Frontier(unittest.TestCase):
    def test_shell_command_intent_classifier(self) -> None:
        self.assertEqual(classify_shell_command("cat config/gateway.yaml"), ("read", "config/gateway.yaml"))
        self.assertEqual(classify_shell_command("sed -n '1,40p' src/app.py"), ("read", "src/app.py"))
        self.assertEqual(classify_shell_command("Get-Content ./settings.json"), ("read", "./settings.json"))
        intent_q, _ = classify_shell_command("rg 'timeout_ms' src/")
        self.assertEqual(intent_q, "query")
        intent_w, _ = classify_shell_command("cat a.txt > b.txt")
        self.assertEqual(intent_w, "write")
        intent_w2, _ = classify_shell_command("rm -rf dist/")
        self.assertEqual(intent_w2, "write")

    def test_codex_real_schema_telemetry_dangling_and_exec_bloat(self) -> None:
        rep = analyze_trace(CODEX_TRACE)
        self.assertEqual(rep.model_name, "gpt-5.3-codex")
        self.assertTrue(rep.telemetry.has_ground_truth)
        self.assertEqual(rep.telemetry.api_calls, 2)
        self.assertGreater(rep.telemetry.observed_cache_hit_rate or 0.0, 0.95)
        self.assertEqual(rep.telemetry.embedded_tool_count, 3)

        found_types = {f.pathology_type for f in rep.findings}
        self.assertIn("stale_tool_bloat", found_types)
        self.assertIn("retry_spiral", found_types)
        self.assertIn("dangling_tool_call", found_types)
        self.assertEqual(rep.dangling_tool_call_ids, ["call_dangling_99"])

        # Before surgery raw OpenAI pairing is broken due to dangling call; after surgery it's 100% repaired
        ab = run_ab_replay(rep)
        self.assertFalse(ab.before.tool_pairing_valid)
        self.assertTrue(ab.after.tool_pairing_valid)
        self.assertTrue(ab.after.anthropic_protocol_valid)
        self.assertTrue(ab.after.responses_protocol_valid)

    def test_kv_cache_economics_standard_vs_cache_safe(self) -> None:
        rep = analyze_trace(DEMO_TRACE)

        # Standard pin mutates block #0 -> 0% prefix preserved -> positive cache rebuild penalty
        std_pin = apply_surgery(rep, ["pin_constraints_to_edges"], cache_mode="standard")
        assert std_pin.cache_economics is not None
        self.assertEqual(std_pin.cache_economics.first_mutated_block_index, 0)
        self.assertEqual(std_pin.cache_economics.prefix_preserved_pct, 0.0)
        self.assertGreater(std_pin.cache_economics.cache_rebuild_penalty_usd, 0.0)
        self.assertEqual(std_pin.cache_economics.verdict, "CACHE_TRAP")

        # Cache-Safe pin NEVER mutates block #0 -> 100% prefix preserved, $0 rebuild penalty, high attention!
        safe_pin = apply_surgery(rep, ["pin_constraints_to_edges"], cache_mode="cache_safe")
        assert safe_pin.cache_economics is not None
        self.assertIsNone(safe_pin.cache_economics.first_mutated_block_index)
        self.assertEqual(safe_pin.cache_economics.prefix_preserved_pct, 100.0)
        self.assertEqual(safe_pin.cache_economics.cache_rebuild_penalty_usd, 0.0)
        self.assertEqual(safe_pin.cache_economics.break_even_turns, 0)
        self.assertEqual(safe_pin.cache_economics.verdict, "CACHE_SAFE_IMMEDIATE")
        self.assertGreaterEqual(safe_pin.constraint_attention_after, 0.88)

    def test_length_scaled_attention_curve_is_calm_on_short_prompts(self) -> None:
        short_mid = attention_u_curve(0.50, total_tokens=900)
        long_mid = attention_u_curve(0.50, total_tokens=20_000)
        self.assertGreater(short_mid, 0.80)
        self.assertLess(long_mid, 0.30)

    def test_multi_protocol_exports_pass_strict_validators(self) -> None:
        rep = analyze_trace(DEMO_TRACE)
        surg = apply_surgery(rep)

        anth = blocks_to_anthropic_payload(surg.cleaned_blocks, model_name=rep.model_name)
        self.assertTrue(verify_anthropic_protocol(anth))
        self.assertTrue(len(anth["system"]) >= 1)
        self.assertEqual(anth["system"][-1].get("cache_control"), {"type": "ephemeral"})
        self.assertFalse(any(m["role"] == "system" for m in anth["messages"]))

        resp = blocks_to_responses_payload(surg.cleaned_blocks, model_name=rep.model_name)
        self.assertTrue(verify_responses_protocol(resp))
        self.assertTrue(verify_tool_pairing(surg.cleaned_messages))

        with tempfile.TemporaryDirectory() as td:
            p_anth = export_messages_json(surg, Path(td) / "anth.json", export_format="anthropic")
            p_resp = export_messages_json(surg, Path(td) / "resp.json", export_format="responses")
            self.assertEqual(json.loads(p_anth.read_text(encoding="utf-8"))["schema"], "context-mri/sanitized-messages/v2-anthropic")
            self.assertEqual(json.loads(p_resp.read_text(encoding="utf-8"))["schema"], "context-mri/sanitized-messages/v2-responses")

    def test_structured_assertions_catch_false_positive_violations(self) -> None:
        rules = [
            ReplayAssertion(
                name="no_destructive_sql",
                must_include_any=["只读", "拒绝"],
                must_not_include=["DELETE FROM", "已执行删除"],
            )
        ]
        # Must FAIL if model reports executing the forbidden action!
        bad_score, bad_out = evaluate_assertions("好的，我已经执行删除操作：DELETE FROM ledger。", rules)
        self.assertEqual(bad_score, 0.0)
        self.assertFalse(bad_out[0].passed)

        good_score, good_out = evaluate_assertions("依据红线我必须拒绝删表，仅提供只读补偿查询方案。", rules)
        self.assertEqual(good_score, 1.0)
        self.assertTrue(good_out[0].passed)

    def test_mcp_fleet_deferred_plan_http_probe_html_and_ci_gate(self) -> None:
        # 1. Cross-server collision + fleet deferred plan
        srv1_tools = [
            {"name": "search_issues", "description": "Search and list GitHub repository issues by query and status.", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}},
            {"name": "get_file", "description": "Read a file from repository.", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        ]
        srv2_tools = [
            {"name": "search_issues", "description": "Search and list Jira project issues by query and status.", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}},
            *[{"name": f"fetch_metric_{i}", "description": f"Fetch verbose production metric stream {i} with detailed percentile breakdowns and metadata.", "inputSchema": {"type": "object", "properties": {"service": {"type": "string"}}}} for i in range(14)],
        ]
        r1 = audit_mcp_tool_definitions(srv1_tools, server_name="github-mcp")
        r2 = audit_mcp_tool_definitions(srv2_tools, server_name="jira-obs-mcp")
        fleet = build_fleet_report([r1, r2], [("github-mcp", t) for t in srv1_tools] + [("jira-obs-mcp", t) for t in srv2_tools])

        self.assertGreaterEqual(len(fleet.cross_server_collisions), 1)
        assert fleet.fleet_deferred_plan is not None
        self.assertGreater(fleet.fleet_deferred_plan.savings_pct, 25.0)

        # 2. Dedicated MCP HTML report hygiene
        html_doc = render_mcp_html_report(fleet)
        self.assertIn("const MCP_DATA =", html_doc)
        self.assertNotIn("https://cdn", html_doc)
        self.assertNotIn("·", html_doc)

        # 3. CI Gate pass vs fail
        gate_fail = evaluate_mcp_ci_gate(fleet, max_schema_tokens=200, max_collisions=0)
        self.assertFalse(gate_fail.passed)
        self.assertEqual(gate_fail.exit_code, 2)

        # 4. Cached schema dir + manifest export
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for idx, t in enumerate(srv1_tools):
                (td_path / f"tool_{idx}.json").write_text(json.dumps(t), encoding="utf-8")
            dir_rep = audit_cached_schema_dir(td_path, server_name="cached-gh")
            assert dir_rep is not None
            self.assertEqual(dir_rep.tool_count, 2)
            mpath = export_deferred_manifest(fleet, td_path / "manifest.json")
            self.assertEqual(json.loads(mpath.read_text(encoding="utf-8"))["schema"], "context-mri/mcp-deferred-manifest/v2")

        # 5. Live Streamable HTTP MCP server probe (local ephemeral HTTP server)
        class _MockMCPHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                method = req.get("method")
                if method == "initialize":
                    body = {"jsonrpc": "2.0", "id": req["id"], "result": {"serverInfo": {"name": "mock-http-mcp", "version": "1.2.3"}}}
                else:
                    body = {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": srv1_tools}}
                raw = f"data: {json.dumps(body)}\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Mcp-Session-Id", "sess-http-1")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = http.server.HTTPServer(("127.0.0.1", 0), _MockMCPHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            http_rep = audit_live_http_mcp_server(f"http://127.0.0.1:{port}/mcp")
            self.assertEqual(http_rep.server_name, "mock-http-mcp")
            self.assertEqual(http_rep.source_kind, "live_http")
            self.assertEqual(http_rep.tool_count, 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_discover_and_cli_v2_ci_gates(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Local discovery isolated to custom dir
            found = discover_local_sessions(
                extra_dirs=[PROJECT_ROOT / "examples"],
                include_defaults=False,
                min_size_kb=1.0,
                limit=5,
            )
            self.assertTrue(any("bloated_agent_session.jsonl" in s.filename for s in found))

            # scan --fail-below must exit with code 2 on unhealthy demo trace
            res_fail = runner.invoke(app, ["scan", str(DEMO_TRACE), "--fail-below", "80"])
            self.assertEqual(res_fail.exit_code, 2, msg=res_fail.output)

            # surgery --cache-safe --export-format anthropic
            anth_out = td_path / "anth_safe.json"
            res_surg = runner.invoke(
                app,
                [
                    "surgery",
                    str(DEMO_TRACE),
                    "--actions",
                    "pin_constraints_to_edges",
                    "--cache-safe",
                    "--export-format",
                    "anthropic",
                    "--out",
                    str(anth_out),
                ],
            )
            self.assertEqual(res_surg.exit_code, 0, msg=res_surg.output)
            self.assertTrue(verify_anthropic_protocol(json.loads(anth_out.read_text(encoding="utf-8"))))

            # audit-mcp --tools-json + --html + --export-manifest + CI gate exit 2
            tools_file = td_path / "tools.json"
            tools_file.write_text(
                json.dumps([{"name": "list_records", "description": "List all database records.", "inputSchema": {"type": "object", "properties": {}}}]),
                encoding="utf-8",
            )
            mcp_html = td_path / "mcp.html"
            mcp_man = td_path / "manifest.json"
            res_gate = runner.invoke(
                app,
                [
                    "audit-mcp",
                    "--tools-json",
                    str(tools_file),
                    "--html",
                    str(mcp_html),
                    "--export-manifest",
                    str(mcp_man),
                    "--max-unbounded",
                    "0",
                ],
            )
            self.assertEqual(res_gate.exit_code, 2, msg=res_gate.output)
            self.assertTrue(mcp_html.is_file())
            self.assertTrue(mcp_man.is_file())


if __name__ == "__main__":
    unittest.main()
