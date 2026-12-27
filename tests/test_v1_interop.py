"""Tests for ContextMRI v1.0+ interop, MCP self-audit, PII redaction, and stdio MCP server."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

from context_mri.analyzer import analyze_trace
from context_mri.mcp_auditor import audit_live_stdio_mcp_server, audit_mcp_tool_definitions
from context_mri.mcp_server import ContextMRIMCPServer, serve_stdio
from context_mri.redactor import redact_messages, redact_report, redact_text
from context_mri.replay import run_ab_replay

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_CHAOS_TRACE = PROJECT_ROOT / "examples" / "chaos_attack_trace.v1.jsonl"
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"


class TestV1SuiteInterop(unittest.TestCase):
    def test_chaosllm_attack_trace_diagnosis_and_ab_replay_rescue(self) -> None:
        self.assertTrue(BUNDLED_CHAOS_TRACE.is_file(), f"Missing bundled ChaosLLM trace: {BUNDLED_CHAOS_TRACE}")
        report = analyze_trace(BUNDLED_CHAOS_TRACE)
        found_types = {f.pathology_type for f in report.findings}
        self.assertIn("retry_spiral", found_types)
        self.assertIn("stale_tool_bloat", found_types)
        self.assertIn("buried_constraint", found_types)

        ab = run_ab_replay(report)
        self.assertEqual(ab.verdict, "IMPROVED")
        self.assertTrue(ab.after.tool_pairing_valid)
        self.assertTrue(ab.after.anthropic_protocol_valid)
        self.assertTrue(ab.after.responses_protocol_valid)
        self.assertEqual(ab.after.preserved_constraints, ab.after.total_constraints)
        self.assertGreater(ab.token_reduction_pct, 25.0)
        self.assertGreater(ab.health_gain, 10)

    def test_live_audit_mcp_self_and_optional_siblings(self) -> None:
        # Always live-audit ContextMRI's own stdio MCP server (must score >= 95/100!)
        own_audit = audit_live_stdio_mcp_server(
            [sys.executable, "-B", "-X", "utf8", "-m", "context_mri", "mcp"],
            cwd=PROJECT_ROOT,
        )
        self.assertEqual(own_audit.server_name, "context-mri")
        self.assertEqual(own_audit.server_version, "4.0.0")
        self.assertGreaterEqual(own_audit.tool_count, 4)
        self.assertLess(own_audit.total_schema_tokens, 900)
        self.assertEqual(len(own_audit.collisions), 0)
        self.assertGreaterEqual(own_audit.health_score, 95, msg=str(own_audit.recommendations))

        # Optionally verify sibling suite servers when running inside local monorepo workspace
        sibling_candidates = [
            ("drift-radar", PROJECT_ROOT.parent / "DriftRadar", "drift_radar"),
            ("pr-autopsy", PROJECT_ROOT.parent / "PR-Autopsy", "pr_autopsy"),
        ]
        for expected_name, cwd, module in sibling_candidates:
            if not (cwd / module).is_dir():
                continue
            audit = audit_live_stdio_mcp_server(
                [sys.executable, "-B", "-X", "utf8", "-m", module, "mcp"],
                cwd=cwd,
            )
            self.assertEqual(audit.server_name, expected_name)
            self.assertGreaterEqual(audit.tool_count, 3)

    def test_mcp_auditor_detects_collision_and_unbounded_list_tool(self) -> None:
        bad_tools = [
            {
                "name": "list_orders",
                "description": "List and search customer orders from the billing database.",
                "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}},
            },
            {
                "name": "search_orders",
                "description": "Search and list customer orders from the billing database.",
                "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}},
            },
        ]
        audit = audit_mcp_tool_definitions(bad_tools, server_name="bloated-mcp")
        self.assertGreaterEqual(len(audit.collisions), 1)
        self.assertTrue(any(not t.has_pagination_cap and t.warnings for t in audit.tools))

    def test_pii_and_secret_redaction(self) -> None:
        fake_sk = "sk-" + "live1234567890abcdef1234"
        fake_gh = "gho_" + "1234567890abcdefghij"
        dirty = (
            f"Key {fake_sk} and {fake_gh} "
            "sent by alice@acme.cn phone 13812345678 at C:\\Users\\alice\\secret.txt"
        )
        cleaned, hits = redact_text(dirty)
        self.assertGreaterEqual(hits, 5)
        self.assertNotIn(fake_sk[:17], cleaned)
        self.assertNotIn(fake_gh[:14], cleaned)
        self.assertNotIn("alice@acme.cn", cleaned)
        self.assertNotIn("13812345678", cleaned)
        self.assertNotIn("alice", cleaned)

        report = analyze_trace(DEMO_TRACE)
        red_rep, _ = redact_report(report)
        self.assertEqual(len(red_rep.blocks), len(report.blocks))
        msgs, m_hits = redact_messages([{"role": "user", "content": dirty}])
        self.assertGreaterEqual(m_hits, 5)
        self.assertIn("[REDACTED_API_KEY]", msgs[0]["content"])

    def test_context_mri_mcp_stdio_server(self) -> None:
        server = ContextMRIMCPServer()
        listed = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed is not None
        names = [t["name"] for t in listed["result"]["tools"]]
        self.assertEqual(
            names,
            ["mri_scan_trace", "mri_simulate_surgery", "mri_replay_ab", "mri_audit_mcp_schemas"],
        )

        req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "mri_replay_ab", "arguments": {"trace_path": str(DEMO_TRACE)}},
            }
        )
        out = io.StringIO()
        serve_stdio(stdin=io.StringIO(req + "\n"), stdout=out)
        resp = json.loads(out.getvalue().strip())
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["verdict"], "IMPROVED")
        self.assertTrue(payload["after"]["anthropic_protocol_valid"])
        self.assertGreater(payload["token_reduction_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()
