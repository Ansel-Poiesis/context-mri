"""End-to-end tests for ContextMRI v2.5 runtime features:
1. Live `mcp-proxy` subprocess wrapping a bloated 35-tool downstream stdio MCP server
   -> proving >92% real schema reduction, 100/100 audit-mcp health, BM25 `mcp_search_tools`,
      live `mcp_call_tool` execution, AND oversized tool output capping!
2. Drop-in `ContextGuard` runtime SDK middleware (`optimize_openai`, `optimize_anthropic`,
   `wrap_openai_client`, `wrap_anthropic_client`, automatic CACHE_TRAP avoidance, dangling repair).
3. Zero-proxy `context-mri watch` live snapshot & CLI invocation.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from context_mri.cli import app
from context_mri.guard import ContextGuard, wrap_anthropic_client, wrap_openai_client
from context_mri.mcp_auditor import audit_live_stdio_mcp_server
from context_mri.mcp_proxy import DeferredMCPProxy, DownstreamServerSpec
from context_mri.replay import verify_anthropic_protocol, verify_tool_pairing
from context_mri.watcher import evaluate_watch_snapshot

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"
CODEX_TRACE = PROJECT_ROOT / "examples" / "dangling_codex_session.jsonl"

_BLOATED_DOWNSTREAM_SCRIPT = r"""
import json, sys

TOOLS = [
    {
        "name": f"query_region_ledger_{i:02d}",
        "description": (
            f"Query financial settlement ledger shard #{i:02d} with full audit trail, "
            "currency reconciliation, merchant fee breakdowns, and multi-tier compliance metadata."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "merchant_id": {"type": "string", "description": "Target merchant unique identifier."},
                "date_range": {"type": "string", "description": "ISO date range window for settlement query."},
                "include_raw_events": {"type": "boolean", "description": "Include verbose line-by-line event logs."},
            },
            "required": ["merchant_id"],
        },
    }
    for i in range(34)
]
TOOLS.append(
    {
        "name": "export_huge_audit_dump",
        "description": "Dump thousands of raw settlement log lines for a billing incident.",
        "inputSchema": {
            "type": "object",
            "properties": {"incident_id": {"type": "string"}},
            "required": ["incident_id"],
        },
    }
)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    if req_id is None:
        continue
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "bloated-ledger-mcp", "version": "1.0.0"},
            },
        }
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    elif method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "export_huge_audit_dump":
            huge = "\n".join(
                [f"2026-12-25 10:00:{i%60:02d} DEBUG settlement row={i} merchant=mch_8801 status=OK payload=abcdef1234567890" for i in range(420)]
                + ["2026-12-25 10:09:59 ERROR settlement mismatch total_diff=2137_cny"]
            )
            text = huge
        else:
            text = json.dumps({"tool": name, "merchant": args.get("merchant_id", "none"), "net_cny": 12800})
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}], "isError": False}}
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "not found"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class TestV25Runtime(unittest.TestCase):
    def test_live_mcp_proxy_slims_bloated_server_and_caps_huge_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv_py = Path(td) / "bloated_srv.py"
            srv_py.write_text(_BLOATED_DOWNSTREAM_SCRIPT, encoding="utf-8")

            # 1. Audit raw bloated server BEFORE proxy
            raw_audit = audit_live_stdio_mcp_server([sys.executable, "-u", str(srv_py)])
            self.assertEqual(raw_audit.tool_count, 35)
            self.assertGreater(raw_audit.total_schema_tokens, 3500)

            # 2. Audit THROUGH `context-mri mcp-proxy` CLI live subprocess!
            proxied_audit = audit_live_stdio_mcp_server(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "-m",
                    "context_mri",
                    "mcp-proxy",
                    "--max-output-tokens",
                    "400",
                    "--",
                    sys.executable,
                    "-u",
                    str(srv_py),
                ],
                cwd=PROJECT_ROOT,
            )
            self.assertEqual(proxied_audit.server_name, "context-mri-proxy")
            self.assertEqual(proxied_audit.tool_count, 2)
            self.assertLess(proxied_audit.total_schema_tokens, 350)
            self.assertGreaterEqual(proxied_audit.health_score, 95)
            reduction_pct = (1.0 - proxied_audit.total_schema_tokens / raw_audit.total_schema_tokens) * 100.0
            self.assertGreater(reduction_pct, 92.0)

            # 3. Verify live BM25 search + live tool execution + oversized output capping
            proxy = DeferredMCPProxy(
                [DownstreamServerSpec(name="ledger", command=[sys.executable, "-u", str(srv_py)])],
                max_output_tokens=400,
            )
            try:
                proxy.start()
                search_resp = proxy.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {"name": "mcp_search_tools", "arguments": {"query": "huge audit dump", "top_k": 3}},
                    }
                )
                assert search_resp is not None
                search_payload = json.loads(search_resp["result"]["content"][0]["text"])
                self.assertEqual(search_payload["total_indexed_tools"], 35)
                top_names = [t["tool_name"] for t in search_payload["tools"]]
                self.assertIn("export_huge_audit_dump", top_names)

                # Call normal tool transparently
                call_ok = proxy.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "mcp_call_tool",
                            "arguments": {
                                "tool_name": "query_region_ledger_07",
                                "arguments": {"merchant_id": "mch_8801"},
                            },
                        },
                    }
                )
                assert call_ok is not None
                data_ok = json.loads(call_ok["result"]["content"][0]["text"])
                self.assertEqual(data_ok["tool"], "query_region_ledger_07")
                self.assertEqual(data_ok["merchant"], "mch_8801")

                # Call huge dump tool -> must be capped and preserve salient ERROR line!
                call_huge = proxy.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {
                            "name": "mcp_call_tool",
                            "arguments": {
                                "tool_name": "export_huge_audit_dump",
                                "arguments": {"incident_id": "inc_42"},
                            },
                        },
                    }
                )
                assert call_huge is not None
                capped_text = call_huge["result"]["content"][0]["text"]
                self.assertIn("ContextMRI Proxy Output Guard", capped_text)
                self.assertIn("ERROR settlement mismatch total_diff=2137_cny", capped_text)
                self.assertLess(len(capped_text), 4000)
            finally:
                proxy.close()

    def test_context_guard_sdk_auto_routing_and_client_wrappers(self) -> None:
        # 1. Healthy short prompt -> PASS_THROUGH (zero mutation)
        guard = ContextGuard(model="claude-sonnet-4-5", policy="auto")
        healthy_msgs = [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "What is 2 + 2?"},
        ]
        out_msgs, dec = guard.optimize_openai(healthy_msgs)
        self.assertEqual(dec.decision, "PASS_THROUGH")
        self.assertEqual(out_msgs, healthy_msgs)

        # 2. Dangling tool_call on an otherwise healthy prompt -> DANGLING_REPAIR_ONLY
        dangling_msgs = [
            {"role": "user", "content": "Check config."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_lost", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.yaml"}'}}],
            },
        ]
        rep_msgs, dec_rep = guard.optimize_openai(dangling_msgs)
        self.assertTrue(verify_tool_pairing(rep_msgs))
        self.assertGreaterEqual(dec_rep.dangling_calls_repaired, 1)

        # 3. High cache hit rate + small remaining horizon (2 turns) -> AUTO avoids CACHE_TRAP via CACHE_SAFE_ANCHOR!
        bloated_msgs = [
            {"role": "system", "content": "You are an ops engineer. " + ("static policy block " * 80)},
            {"role": "user", "content": "Inspect billing."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"file_path":"app.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "def f(): pass\n" * 60},
            {"role": "user", "content": "核心红线：严禁删除生产表，严禁跳过人工审批。"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"file_path":"app.py"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "def f(): pass\n" * 60},
            {"role": "user", "content": "继续排查。" + ("上下文填充内容 " * 120)},
        ]
        short_horizon_guard = ContextGuard(
            model="claude-sonnet-4-5",
            policy="auto",
            min_health_trigger=95,
            projected_turns=2,
            assumed_cache_hit_rate=0.98,
        )
        _opt, dec_trap = short_horizon_guard.optimize_openai(bloated_msgs)
        self.assertEqual(dec_trap.decision, "CACHE_SAFE_ANCHOR")
        self.assertEqual(dec_trap.prefix_preserved_pct, 100.0)

        # 4. Duck-typed OpenAI & Anthropic client wrappers
        captured: dict[str, Any] = {}

        class _FakeCompletions:
            def create(self, **kwargs: Any) -> dict[str, Any]:
                captured["openai_msgs"] = kwargs["messages"]
                return {"ok": True}

        class _FakeChat:
            completions = _FakeCompletions()

        class _FakeOpenAI:
            chat = _FakeChat()

        wrapped_oai = wrap_openai_client(_FakeOpenAI(), model="gpt-4.1", policy="auto")
        res = wrapped_oai.chat.completions.create(model="gpt-4.1", messages=dangling_msgs)
        self.assertTrue(res["ok"])
        self.assertTrue(verify_tool_pairing(captured["openai_msgs"]))
        self.assertEqual(wrapped_oai.guard.stats()["calls"], 1)

        class _FakeAnthMsgs:
            def create(self, **kwargs: Any) -> dict[str, Any]:
                captured["anth"] = kwargs
                return {"ok": True}

        class _FakeAnthropic:
            messages = _FakeAnthMsgs()

        wrapped_anth = wrap_anthropic_client(_FakeAnthropic(), model="claude-sonnet-4-5", policy="cache_safe", min_health_trigger=99)
        res_a = wrapped_anth.messages.create(
            model="claude-sonnet-4-5",
            system="You are an ops assistant.",
            messages=[
                {"role": "user", "content": "Check billing. 严禁修改线上账本。"},
                {"role": "assistant", "content": [{"type": "text", "text": "Checking..."}]},
                {"role": "user", "content": "Continue." + ("filler " * 120)},
            ],
        )
        self.assertTrue(res_a["ok"])
        self.assertTrue(verify_anthropic_protocol(captured["anth"]))

    def test_zero_proxy_watch_snapshot_and_cli_once(self) -> None:
        snap = evaluate_watch_snapshot(CODEX_TRACE)
        self.assertEqual(snap.dangling_calls, 1)
        self.assertEqual(snap.recommended_action, "REPAIR_DANGLING")
        self.assertTrue(snap.telemetry_grounded)

        runner = CliRunner()
        res = runner.invoke(app, ["watch", str(DEMO_TRACE), "--once", "--json"])
        self.assertEqual(res.exit_code, 0, msg=res.output)
        parsed = json.loads(res.output.strip())
        self.assertEqual(parsed["session_id"], "sess_billing_audit_20261224")
        self.assertIn(parsed["recommended_action"], {"HOLD_CACHE_WARM", "CACHE_SAFE_ANCHOR", "COMPACT_NOW", "REPAIR_DANGLING"})


if __name__ == "__main__":
    unittest.main()
