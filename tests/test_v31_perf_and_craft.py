"""Tests for ContextMRI v3.1: atomic IO, streaming JSONL, fast tokenizer, gzip HTML slimming,
parallel MCP proxy boot & circuit breaker, cockpit LRU cache / Diff / SARIF, and FE-4.0 hygiene."""

from __future__ import annotations

import base64
import gzip
import json
import re
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from context_mri.adapters import load_trace
from context_mri.analyzer import analyze_blocks, analyze_trace
from context_mri.io_utils import atomic_write_text
from context_mri.mcp_proxy import DeferredMCPProxy, DownstreamServerSpec
from context_mri.mcp_reporter import render_mcp_html_report
from context_mri.reporter import render_html_report
from context_mri.server import _sample_showcase_fleet, create_cockpit_server, render_cockpit_shell_html
from context_mri.surgeon import ALL_SURGERY_ACTIONS, apply_surgery, build_surgery_matrix
from context_mri.tokenizer import estimate_tokens

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"

_ALWAYS_CRASH_SERVER = r"""
import json, os, sys
TOOLS = [{"name": "boom", "description": "Always crashes.", "inputSchema": {"type": "object", "properties": {}}}]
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
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "boom-srv", "version": "1.0"}}}
    elif m == "tools/list":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    elif m == "tools/call":
        os._exit(1)
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""

_SIMPLE_NAMED_SERVER = r"""
import json, sys
tag = sys.argv[1] if len(sys.argv) > 1 else "srv"
TOOLS = [{"name": f"ping_{tag}", "description": f"Ping {tag}.", "inputSchema": {"type": "object", "properties": {}}}]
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
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": tag, "version": "1.0"}}}
    elif m == "tools/list":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    elif m == "tools/call":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"pong:{tag}"}], "isError": False}}
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class TestV31PerfAndCraft(unittest.TestCase):
    def test_atomic_write_text_utf8_no_bom_and_no_tmp_leftover(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "nested" / "report.json"
            atomic_write_text(target, '{"ok": true, "cn": "中文测试"}\n')
            raw = target.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertEqual(json.loads(raw.decode("utf-8"))["cn"], "中文测试")
            leftovers = list(target.parent.glob("*.tmp"))
            self.assertEqual(leftovers, [])

    def test_streaming_jsonl_strips_huge_base64_data_uri(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "huge_img.jsonl"
            huge_b64 = "A" * 20_000
            lines = [
                json.dumps({"role": "system", "content": "CRITICAL: Never drop tables."}),
                json.dumps({"role": "user", "content": f"Screenshot: data:image/png;base64,{huge_b64} please check."}),
                json.dumps({"role": "assistant", "content": "Checked screenshot safely."}),
            ]
            fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            parsed = load_trace(fp)
            self.assertEqual(len(parsed.blocks), 3)
            self.assertNotIn("A" * 1000, parsed.blocks[1].content)

    def test_fast_long_string_tokenizer_is_fast_and_accurate(self) -> None:
        big_code = ("def settle_invoice(account_id: str, amount_cents: int) -> dict:\n    return {'ok': True}\n") * 250
        t0 = time.perf_counter()
        toks = estimate_tokens(big_code, prefer_tiktoken=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(toks, 4000)
        self.assertLess(toks, 12000)
        self.assertLess(elapsed_ms, 50.0)

    def test_shared_trim_cache_matches_standalone_surgery(self) -> None:
        rep = analyze_trace(DEMO_TRACE)
        matrix = build_surgery_matrix(rep, cache_mode="standard")
        direct = apply_surgery(rep, list(ALL_SURGERY_ACTIONS), cache_mode="standard")
        self.assertEqual(matrix["1111"].cleaned_tokens, direct.cleaned_tokens)
        self.assertEqual(matrix["1111"].health_score_after, direct.health_score_after)

    def test_large_html_report_uses_gzip_payload_and_roundtrips(self) -> None:
        # Construct a trace whose embedded HTML JSON exceeds 250 KB
        msgs = [{"role": "system", "content": "CRITICAL: Preserve all billing invariants."}]
        for i in range(95):
            msgs.append({"role": "user", "content": f"Inspect module_{i}.py and verify outputs."})
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"tc_{i}",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": f"mod_{i}.py"})},
                        }
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": f"tc_{i}",
                    "name": "read_file",
                    "content": f"# mod_{i}.py\n" + (f"VALUE_{i}_LINE = 'payload_{i}_abcdef1234567890_extra'\n" * 60),
                }
            )
            msgs.append({"role": "assistant", "content": f"Reviewed mod_{i}.py cleanly."})
        parsed = load_trace(json.dumps({"model": "gpt-5", "messages": msgs}), format_hint="openai", is_raw_text=True)
        rep = analyze_blocks(
            parsed.blocks,
            session_id="large_gzip_test",
            source_path="large.json",
            source_format="openai_trace",
            model_name="gpt-5",
        )
        doc = render_html_report(rep, embed=True)
        self.assertIn('class="embed-mode"', doc)
        m = re.search(r'const __MRI_GZIP_B64 = "([A-Za-z0-9+/=]+)";', doc)
        self.assertIsNotNone(m, "Expected gzip-compressed payload for large trace HTML")
        assert m is not None
        decoded = json.loads(gzip.decompress(base64.b64decode(m.group(1))).decode("utf-8"))
        self.assertEqual(decoded["meta"]["session_id"], "large_gzip_test")
        self.assertEqual(len(decoded["blocks"]), rep.total_blocks)

    def test_mcp_proxy_parallel_multi_server_boot_and_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ok_script = td_p / "ok_srv.py"
            ok_script.write_text(_SIMPLE_NAMED_SERVER, encoding="utf-8")
            specs = [
                DownstreamServerSpec(name=f"s{i}", command=[sys.executable, "-B", "-X", "utf8", str(ok_script), f"s{i}"])
                for i in range(3)
            ]
            proxy = DeferredMCPProxy(specs, rpc_timeout=10.0)
            try:
                proxy.start()
                self.assertEqual(len(proxy._index), 3)
                r0 = proxy.invoke_downstream("s0:ping_s0", {})
                r2 = proxy.invoke_downstream("s2:ping_s2", {})
                self.assertEqual(r0["result"]["content"][0]["text"], "pong:s0")
                self.assertEqual(r2["result"]["content"][0]["text"], "pong:s2")
            finally:
                proxy.close()

            crash_script = td_p / "crash_srv.py"
            crash_script.write_text(_ALWAYS_CRASH_SERVER, encoding="utf-8")
            proxy_bad = DeferredMCPProxy(
                [DownstreamServerSpec(name="boom", command=[sys.executable, "-B", "-X", "utf8", str(crash_script)])],
                rpc_timeout=8.0,
                auto_restart=True,
                max_restarts=1,
            )
            try:
                proxy_bad.start()
                # First call crashes -> auto-restarts once -> crashes again -> raises
                with self.assertRaises(RuntimeError):
                    proxy_bad.invoke_downstream("boom", {})
                # Second call must trip the circuit breaker cleanly instead of respawning forever
                with self.assertRaises(RuntimeError) as ctx:
                    proxy_bad.invoke_downstream("boom", {})
                self.assertIn("circuit breaker", str(ctx.exception).lower())
            finally:
                proxy_bad.close()

    def test_cockpit_lru_cache_diff_and_sarif_endpoints(self) -> None:
        server = create_cockpit_server(
            host="127.0.0.1",
            port=0,
            extra_dirs=[PROJECT_ROOT / "examples"],
            include_defaults=False,
        )
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/api/session/demo/html?embed=1", timeout=10) as r1:
                self.assertEqual(r1.headers.get("X-ContextMRI-Cache"), "MISS")
                self.assertIn('class="embed-mode"', r1.read().decode("utf-8"))

            with urllib.request.urlopen(f"{base}/api/session/demo/html?embed=1", timeout=5) as r2:
                self.assertEqual(r2.headers.get("X-ContextMRI-Cache"), "HIT")

            with urllib.request.urlopen(f"{base}/api/session/demo/sarif", timeout=5) as rs:
                sarif = json.loads(rs.read().decode("utf-8"))
                self.assertEqual(sarif["version"], "2.1.0")
                self.assertGreater(len(sarif["runs"][0]["results"]), 0)

            with urllib.request.urlopen(f"{base}/api/sessions", timeout=5) as rlist:
                sessions = json.loads(rlist.read().decode("utf-8"))["sessions"]
            self.assertGreaterEqual(len(sessions), 2)

            diff_req = urllib.request.Request(
                f"{base}/api/diff",
                data=json.dumps({"baseline_id": sessions[1]["id"], "candidate_id": sessions[0]["id"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(diff_req, timeout=10) as rd:
                dp = json.loads(rd.read().decode("utf-8"))
                self.assertIn(dp["diff"]["verdict"], {"IMPROVED", "UNCHANGED", "REGRESSION"})
                self.assertIn("ContextMRI Trace Diff", dp["markdown"])
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_fe40_handbook_hygiene_across_all_html_surfaces(self) -> None:
        rep = analyze_trace(DEMO_TRACE)
        mri_html = render_html_report(rep)
        mcp_html = render_mcp_html_report(_sample_showcase_fleet())
        cockpit_html = render_cockpit_shell_html()

        for label, doc in (("reporter", mri_html), ("mcp_reporter", mcp_html), ("cockpit", cockpit_html)):
            self.assertIn("color-scheme: light dark", doc, msg=label)
            self.assertIn("prefers-color-scheme: dark", doc, msg=label)
            self.assertIn(":focus-visible", doc, msg=label)
            self.assertIn("::selection", doc, msg=label)
            self.assertIn("@media (hover: hover)", doc, msg=label)
            self.assertIn("@media (max-width:", doc, msg=label)
            self.assertNotIn("transition: all", doc, msg=label)
            self.assertNotIn("\u00b7", doc, msg=label)
            self.assertIsNone(re.search(r"font-size:\s*(10|11)px", doc), msg=f"Small text found in {label}")
        self.assertIn("undoSurgery", mri_html)


if __name__ == "__main__":
    unittest.main()
