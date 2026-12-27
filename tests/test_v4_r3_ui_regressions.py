"""ContextMRI v4.0 Round 3 Regressions: Multimodal HTML, CLI->HTML Invariants,
Scoped MCP Diff Redaction, Cockpit Filename/SSE Redaction & Host/Auth Lock, and Real-Browser Visual Gates."""

from __future__ import annotations

import base64
import gzip
import http.client
import json
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from context_mri.analyzer import analyze_trace
from context_mri.cli import app
from context_mri.diff import diff_mcp_audits, format_diff_markdown, render_diff_html_report
from context_mri.mcp_auditor import audit_mcp_tool_definitions, build_fleet_report
from context_mri.mcp_reporter import write_mcp_html_report
from context_mri.models import (
    ChaosCorrelationSummary,
    MRIScanReport,
    TraceTreeNode,
    TraceTreeSummary,
)
from context_mri.reporter import render_html_report, write_html_report
from context_mri.server import _ALLOWED_API_HOSTS, CockpitState, create_cockpit_server

try:
    from playwright.sync_api import sync_playwright

    _HAS_PLAYWRIGHT = True
except Exception:  # pragma: no cover
    sync_playwright = None
    _HAS_PLAYWRIGHT = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"


def _launch_chromium(pw: Any) -> Any:
    for kwargs in (
        {"channel": "chrome", "headless": True},
        {"channel": "msedge", "headless": True},
        {"headless": True},
    ):
        try:
            return pw.chromium.launch(**kwargs)
        except Exception:
            continue
    raise unittest.SkipTest("No Chromium/Chrome/Edge executable available for Playwright")


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        if body is not None and "Content-Length" not in req_headers:
            req_headers["Content-Length"] = str(len(body))
        conn.putrequest(method, path, skip_host=("Host" in req_headers))
        for k, v in req_headers.items():
            conn.putheader(k, v)
        conn.endheaders(body)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def _extract_mri_data(html_text: str) -> dict[str, Any]:
    m_inline = re.search(r"const MRI_DATA = (\{.*?\});\nconst __MRI_GZIP_B64 = null;", html_text, flags=re.S)
    if m_inline:
        return json.loads(m_inline.group(1))
    m_gz = re.search(r'const __MRI_GZIP_B64 = "([A-Za-z0-9+/=]+)";', html_text)
    if m_gz:
        raw = gzip.decompress(base64.b64decode(m_gz.group(1))).decode("utf-8")
        return json.loads(raw)
    raise AssertionError("Unable to locate MRI_DATA in rendered HTML report")


def _make_multimodal_trace_dict() -> dict[str, Any]:
    return {
        "session_id": "sess_multimodal_img_r3",
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "You are a visual billing analyst. NEVER alter invoice totals."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this settlement chart screenshot and confirm totals."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/assets/settlement-chart.png", "detail": "high"},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_img_1",
                        "type": "function",
                        "function": {"name": "read_ledger", "arguments": json.dumps({"invoice": "INV-2026"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_img_1",
                "name": "read_ledger",
                "content": json.dumps({"invoice": "INV-2026", "total_usd": 420.00, "status": "settled"}),
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Verified: INV-2026 matches the chart at $420.00."},
                ],
            },
        ],
    }


def _make_stress_gen4_pure_loss_report() -> MRIScanReport:
    """Build a Gen-4 stress report with a 60-char unbreakable Chaos fault_type AND pure-loss #costChart."""
    unbreakable_fault = "tool_arg_drop_" + ("UnbreakableStressToken" * 3)
    raw = {
        "session_id": "sess_gen4_r3_stress",
        "model": "claude-sonnet-4-5",
        "messages": [
            {
                "role": "system",
                "content": "CRITICAL: Always preserve billing invariants REFUND_POL#p2:T1:R3C2 and INV-2026#p1.",
            },
            {
                "role": "user",
                "content": "Audit billing ledger entries across Q1 through Q4 without skipping reconciliation.",
            },
            {
                "role": "assistant",
                "content": "\n".join(f"Reconciliation checkpoint {i}: ledger batch {i:04d} verified clean with checksum {i*17}." for i in range(180)),
            },
            {
                "role": "user",
                "content": (
                    "MUST NOT skip dual human approval for refunds over $500; "
                    "NEVER mutate historical settlement rows; verify INV-2026#p1 before writing output."
                ),
            },
            {
                "role": "assistant",
                "content": "\n".join(f"Post-check ledger verification segment {i}: archive shard {i:04d} recorded cleanly." for i in range(180)),
            },
            {
                "role": "assistant",
                "content": "Completed audit summary for REFUND_POL#p2:T1:R3C2.",
            },
        ],
    }
    rep = analyze_trace(json.dumps(raw), format_hint="openai", is_raw_text=True)
    return rep.model_copy(
        update={
            "reasoning_tax_ratio": 0.43,
            "cache_cliffs": [{"call_index": 2, "turn_index": 2, "drop_pp": 55.0}],
            "chaos_correlation": ChaosCorrelationSummary(
                has_chaos_events=True,
                total_fault_events=4,
                fault_types=[unbreakable_fault, "stream_sabotage"],
                rule_ids=["TOXI-R3"],
                owasp_asi=["ASI01"],
                owasp_mcp=["MCP02", "MCP04"],
                attributed_retry_tokens=512,
                attributed_dangling_calls=1,
            ),
            "trace_tree": TraceTreeSummary(
                has_tree=True,
                node_count=4,
                branch_count=2,
                context_amplification_factor=2.65,
                shared_prefix_duplicated_tokens=2048,
                nodes=[TraceTreeNode(node_id="root", label="main", block_count=len(rep.blocks), tokens=rep.total_tokens)],
            ),
        }
    )


class TestR3BackendAndReporterRegressions(unittest.TestCase):
    def test_multimodal_image_url_renders_via_reporter_cli_and_cockpit(self) -> None:
        mm_trace = _make_multimodal_trace_dict()
        raw_json = json.dumps(mm_trace, ensure_ascii=False)
        report = analyze_trace(raw_json, format_hint="openai", is_raw_text=True)

        # Direct render_html_report must NOT raise TypeError: unhashable type: 'list'
        html_doc = render_html_report(report)
        data = _extract_mri_data(html_doc)
        self.assertEqual(data["meta"]["session_id"], "sess_multimodal_img_r3")
        # Verify multimodal content was preserved as canonical JSON with cj=1 marker
        mm_entries = [m for m in data["message_pool"] if m.get("cj") == 1]
        self.assertGreaterEqual(len(mm_entries), 1)
        reconstructed = json.loads(data["text_pool"][mm_entries[0]["c"]])
        self.assertIsInstance(reconstructed, list)
        self.assertTrue(any(isinstance(p, dict) and p.get("type") == "image_url" for p in reconstructed))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            trace_file = td_p / "multimodal_trace.json"
            trace_file.write_text(raw_json, encoding="utf-8")

            # write_html_report
            direct_html = write_html_report(report, td_p / "direct.html")
            self.assertTrue(direct_html.is_file())

            # CLI scan --html & surgery --html
            runner = CliRunner()
            scan_html = td_p / "scan_mm.html"
            res_scan = runner.invoke(app, ["scan", str(trace_file), "--html", str(scan_html)])
            self.assertEqual(res_scan.exit_code, 0, msg=res_scan.output)
            self.assertTrue(scan_html.is_file())

            surg_html = td_p / "surgery_mm.html"
            res_surg = runner.invoke(app, ["surgery", str(trace_file), "--html", str(surg_html)])
            self.assertEqual(res_surg.exit_code, 0, msg=res_surg.output)
            self.assertTrue(surg_html.is_file())

            # Cockpit /api/session/<id>/html & /api/analyze-html
            server = create_cockpit_server(
                host="127.0.0.1",
                port=0,
                extra_dirs=[td_p],
                include_defaults=False,
            )
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                st_s, _, raw_s = _http_request(port, "GET", "/api/sessions", headers={"Host": f"127.0.0.1:{port}"})
                self.assertEqual(st_s, 200)
                sessions = json.loads(raw_s.decode("utf-8"))["sessions"]
                mm_sess = next(s for s in sessions if s["filename"] == "multimodal_trace.json")

                st_h, _, raw_h = _http_request(
                    port,
                    "GET",
                    f"/api/session/{mm_sess['id']}/html?embed=1",
                    headers={"Host": f"127.0.0.1:{port}"},
                )
                self.assertEqual(st_h, 200)
                self.assertIn("MRI_DATA", raw_h.decode("utf-8"))

                st_up, _, raw_up = _http_request(
                    port,
                    "POST",
                    "/api/analyze-html",
                    headers={"Host": f"127.0.0.1:{port}", "Content-Type": "text/plain; charset=utf-8"},
                    body=raw_json.encode("utf-8"),
                )
                self.assertEqual(st_up, 200)
                self.assertIn("MRI_DATA", raw_up.decode("utf-8"))
            finally:
                server.shutdown()
                server.server_close()
                th.join(timeout=2)

    def test_cli_scan_and_surgery_forward_invariants_ttl_and_strict_cache_to_html(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            inv_file = td_p / "invariants.v1.json"
            inv_file.write_text(
                json.dumps(
                    {
                        "canonical_invariants": [
                            {"canonical_coord": "settlement_rules.yaml", "witness_values": ["LEDGER_IMMUTABLE"]}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            scan_json = td_p / "scan.json"
            scan_html = td_p / "scan.html"
            res = runner.invoke(
                app,
                [
                    "scan",
                    str(DEMO_TRACE),
                    "--invariants",
                    str(inv_file),
                    "--ttl-tier",
                    "1h",
                    "--strict-cache-physics",
                    "--json",
                    str(scan_json),
                    "--html",
                    str(scan_html),
                ],
            )
            self.assertEqual(res.exit_code, 0, msg=res.output)
            json_data = json.loads(scan_json.read_text(encoding="utf-8"))
            html_data = _extract_mri_data(scan_html.read_text(encoding="utf-8"))

            json_surg = json_data["surgery_result"]
            html_surg = html_data["matrix"]["1111"]
            self.assertGreaterEqual(json_surg["total_invariants_count"], 1)
            self.assertEqual(html_surg["total_invariants_count"], json_surg["total_invariants_count"])
            self.assertEqual(html_surg["preserved_invariants_count"], json_surg["preserved_invariants_count"])
            self.assertEqual(html_surg["invariants_intact"], json_surg["invariants_intact"])
            self.assertEqual(html_surg["cache"]["ttl_tier"], "1h")
            self.assertEqual(
                html_surg["cache"]["busted_prefix_tokens"],
                json_surg["cache_economics"]["busted_prefix_tokens"],
            )
            # Claude 1h write pricing ($6.00/M for Sonnet 4.5) propagated into HTML models table
            self.assertEqual(html_data["models"]["claude-sonnet-4-5"]["cache_write_per_m"], 6.0)

            # Also verify surgery --html parity
            surg_json = td_p / "surg.json"
            surg_html = td_p / "surg.html"
            res2 = runner.invoke(
                app,
                [
                    "surgery",
                    str(DEMO_TRACE),
                    "--invariants",
                    str(inv_file),
                    "--ttl-tier",
                    "1h",
                    "--strict-cache-physics",
                    "--json",
                    str(surg_json),
                    "--html",
                    str(surg_html),
                ],
            )
            self.assertEqual(res2.exit_code, 0, msg=res2.output)
            html_data2 = _extract_mri_data(surg_html.read_text(encoding="utf-8"))
            self.assertEqual(html_data2["matrix"]["1111"]["total_invariants_count"], json_surg["total_invariants_count"])
            self.assertEqual(html_data2["matrix"]["1111"]["cache"]["ttl_tier"], "1h")

    def test_reporter_safe_json_escapes_all_html_and_line_separators(self) -> None:
        tricky = "a < b > c & d\u2028e\u2029f </script>"
        rep = analyze_trace(json.dumps({"model": "gpt-4.1", "messages": [{"role": "user", "content": tricky}]}), format_hint="openai", is_raw_text=True)
        html_doc = render_html_report(rep)
        m = re.search(r"const MRI_DATA = (\{.*?\});\nconst __MRI_GZIP_B64 = null;", html_doc, flags=re.S)
        self.assertIsNotNone(m)
        assert m is not None
        blob = m.group(1)
        self.assertNotIn("<", blob)
        self.assertNotIn(">", blob)
        self.assertNotIn("&", blob)
        self.assertNotIn("\u2028", blob)
        self.assertNotIn("\u2029", blob)
        self.assertIn("\\u003c", blob)
        self.assertIn("\\u003e", blob)
        self.assertIn("\\u0026", blob)
        self.assertIn("\\u2028", blob)
        self.assertIn("\\u2029", blob)

    def test_diff_mcp_audits_preserves_scoped_server_name_under_redact(self) -> None:
        tools_a = [
            {"name": "get_issue", "description": "Get one GitHub issue.", "inputSchema": {"type": "object", "properties": {"id": {"type": "integer"}}}}
        ]
        tools_b = [
            {"name": "get_issue", "description": "Get one GitHub issue.", "inputSchema": {"type": "object", "properties": {"id": {"type": "integer"}}}},
            {"name": "list_issues", "description": "List issues.", "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}}},
        ]
        scoped_name = "@modelcontextprotocol/server-github"
        b_rep = audit_mcp_tool_definitions(tools_a, server_name=scoped_name)
        c_rep = audit_mcp_tool_definitions(tools_b, server_name=scoped_name)

        diff = diff_mcp_audits(b_rep, c_rep, redact=True)
        self.assertEqual(diff.baseline_name, scoped_name)
        self.assertEqual(diff.candidate_name, scoped_name)
        md = format_diff_markdown(diff, redact=True)
        self.assertIn(scoped_name, md)
        html_doc = render_diff_html_report(diff, redact=True)
        self.assertIn(scoped_name, html_doc)

        # Real filesystem paths & URLs MUST still be scrubbed
        path_b = audit_mcp_tool_definitions(tools_a, server_name=r"C:\WorkDir\private\github_mcp.json")
        url_c = audit_mcp_tool_definitions(tools_b, server_name="https://admin:SecretPass99@mcp.example.com/sse?api_key=leak999")
        diff_paths = diff_mcp_audits(path_b, url_c, redact=True)
        self.assertEqual(diff_paths.baseline_name, "github_mcp.json")
        self.assertNotIn("WorkDir", diff_paths.baseline_name)
        self.assertNotIn("SecretPass99", diff_paths.candidate_name)
        self.assertNotIn("leak999", diff_paths.candidate_name)

    def test_cockpit_redacts_filenames_in_sessions_and_sse_and_enforces_root_host_check(self) -> None:
        self.assertNotIn("testserver", _ALLOWED_API_HOSTS)
        self.assertEqual(_ALLOWED_API_HOSTS, frozenset({"127.0.0.1", "localhost", "::1"}))

        dyn_oai = "sk-" + "proj-" + "FilenameLeakTest9876543210AB"
        dyn_ghp = "ghp_" + "9876543210AbCdEfGhIjKlMnOpQrStUvWxYz"

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            f1 = td_p / f"trace_{dyn_oai}.jsonl"
            f1.write_text(json.dumps({"role": "user", "content": "Hello " + ("x" * 240)}) + "\n", encoding="utf-8")

            server = create_cockpit_server(
                host="127.0.0.1",
                port=0,
                extra_dirs=[td_p],
                include_defaults=False,
                redact=True,
            )
            state: CockpitState = server._cockpit_state  # type: ignore[attr-defined]
            state.sse_poll_interval = 0.15
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                # 1. Host check enforced on GET / and GET /index.html; "testserver" rejected!
                for bad_host in ("evil.attacker.com:8787", "testserver:8787", "testserver"):
                    st_root, _, _ = _http_request(port, "GET", "/", headers={"Host": bad_host})
                    self.assertEqual(st_root, 403, msg=f"GET / allowed Host: {bad_host}")
                    st_idx, _, _ = _http_request(port, "GET", "/index.html", headers={"Host": bad_host})
                    self.assertEqual(st_idx, 403, msg=f"GET /index.html allowed Host: {bad_host}")
                    st_api, _, _ = _http_request(port, "GET", "/api/sessions", headers={"Host": bad_host})
                    self.assertEqual(st_api, 403, msg=f"GET /api/sessions allowed Host: {bad_host}")

                st_ok, _, _ = _http_request(port, "GET", "/", headers={"Host": f"127.0.0.1:{port}"})
                self.assertEqual(st_ok, 200)

                # 2. GET /api/sessions scrubs secrets from filenames when redact=True
                st_s, _, raw_s = _http_request(port, "GET", "/api/sessions", headers={"Host": f"127.0.0.1:{port}"})
                self.assertEqual(st_s, 200)
                raw_s_text = raw_s.decode("utf-8")
                self.assertNotIn(dyn_oai, raw_s_text)
                self.assertNotIn("FilenameLeakTest9876543210AB", raw_s_text)
                self.assertIn("[REDACTED_", raw_s_text)

                # 3. SSE /api/watch/stream scrubs secrets from filenames in sessions_updated payload
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    conn.request("GET", "/api/watch/stream", headers={"Host": f"127.0.0.1:{port}"})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)

                    def _read_sse() -> tuple[str, dict[str, Any]]:
                        ev = "message"
                        lines: list[str] = []
                        while True:
                            ln = resp.fp.readline().decode("utf-8", errors="replace")
                            if not ln:
                                break
                            s = ln.strip()
                            if not s:
                                if lines:
                                    return ev, json.loads("\n".join(lines))
                                continue
                            if s.startswith(":"):
                                continue
                            if s.startswith("event:"):
                                ev = s[6:].strip()
                            elif s.startswith("data:"):
                                lines.append(s[5:].strip())
                        return ev, {}

                    ev1, _ = _read_sse()
                    self.assertEqual(ev1, "ready")

                    f2 = td_p / f"watch_{dyn_ghp}.jsonl"
                    f2.write_text(json.dumps({"role": "user", "content": "New trace " + ("y" * 240)}) + "\n", encoding="utf-8")
                    ev2, d2 = _read_sse()
                    self.assertEqual(ev2, "sessions_updated")
                    sse_blob = json.dumps(d2, ensure_ascii=False)
                    self.assertNotIn(dyn_oai, sse_blob)
                    self.assertNotIn(dyn_ghp, sse_blob)
                    self.assertNotIn("9876543210AbCdEfGhIjKlMnOpQrStUvWxYz", sse_blob)
                    self.assertIn("[REDACTED_", sse_blob)
                finally:
                    conn.close()
            finally:
                server.shutdown()
                server.server_close()
                th.join(timeout=2)


@unittest.skipUnless(_HAS_PLAYWRIGHT, "Playwright not installed")
class TestR3PlaywrightVisualRegressions(unittest.TestCase):
    def test_gen4_badge_wrap_zero_overflow_and_pure_loss_costchart_zero_overlap(self) -> None:
        rep = _make_stress_gen4_pure_loss_report()
        capture_dir_raw = os.environ.get("CONTEXT_MRI_R3_SHOTS_DIR", "").strip()
        capture_dir = Path(capture_dir_raw) if capture_dir_raw else None
        if capture_dir is not None:
            capture_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as td:
            html_path = write_html_report(rep, Path(td) / "gen4_stress.html", default_actions=["pin_constraints_to_edges"])
            file_url = html_path.resolve().as_uri()

            with sync_playwright() as pw:
                browser = _launch_chromium(pw)
                try:
                    for vw, vh in ((1440, 900), (390, 844), (320, 640)):
                        ctx = browser.new_context(viewport={"width": vw, "height": vh}, color_scheme="light")
                        page = ctx.new_page()
                        errs: list[str] = []
                        page.on("pageerror", lambda e: errs.append(str(e)))
                        page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)

                        page.goto(file_url, wait_until="load")
                        page.wait_for_selector("#gen4Strip .badge", timeout=5000)

                        metrics = page.evaluate(
                            r"""() => {
                              const overflowPx = Math.max(0, Math.round(document.documentElement.scrollWidth - window.innerWidth));
                              let lt14 = 0;
                              const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
                              let node = walker.currentNode;
                              while (node) {
                                const cs = getComputedStyle(node);
                                const hidden = cs.display === "none" || cs.visibility === "hidden" || node.hasAttribute("hidden");
                                if (!hidden) {
                                  const rect = node.getBoundingClientRect();
                                  const hasText = Array.from(node.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 0);
                                  if (hasText && rect.width > 0 && rect.height > 0 && parseFloat(cs.fontSize) < 13.95) {
                                    lt14++;
                                  }
                                }
                                node = walker.nextNode();
                              }
                              const zeroEl = document.querySelector('#costChart text[data-role="zero-label"]');
                              const lossPath = document.querySelector('#costChart path[stroke="#ffbc80"]');
                              const zRect = zeroEl ? zeroEl.getBoundingClientRect() : null;
                              const lRect = lossPath ? lossPath.getBoundingClientRect() : null;
                              const netText = (document.getElementById("netCost")?.textContent || "").trim();
                              const paybackText = (document.getElementById("payback")?.textContent || "").trim();
                              return {
                                overflowPx,
                                lt14,
                                netText,
                                paybackText,
                                zeroBottom: zRect ? Number(zRect.bottom.toFixed(1)) : null,
                                lossTop: lRect ? Number(lRect.top.toFixed(1)) : null,
                                zeroOverlapsLoss: Boolean(
                                  zRect && lRect &&
                                  zRect.bottom > lRect.top + 0.5 &&
                                  zRect.top < lRect.bottom - 0.5 &&
                                  zRect.right > lRect.left + 0.5 &&
                                  zRect.left < lRect.right - 0.5
                                ),
                              };
                            }"""
                        )

                        self.assertEqual(errs, [], msg=f"Console errors at {vw}x{vh}: {errs}")
                        self.assertEqual(metrics["overflowPx"], 0, msg=f"Overflow at {vw}x{vh}: {metrics}")
                        self.assertEqual(metrics["lt14"], 0, msg=f"<14px nodes at {vw}x{vh}: {metrics}")
                        self.assertIn("预计多花", metrics["netText"])
                        self.assertEqual(metrics["paybackText"], "无法回本")
                        self.assertFalse(
                            metrics["zeroOverlapsLoss"],
                            msg=f"$0 label overlaps orange loss curve at {vw}x{vh}: {metrics}",
                        )

                        if capture_dir is not None and vw == 320:
                            page.screenshot(path=str(capture_dir / "s1_gen4_320_fixed.png"), full_page=True)
                        if capture_dir is not None and vw == 1440:
                            page.locator("#costChart").locator("..").screenshot(
                                path=str(capture_dir / "s1_costchart_loss_fixed.png")
                            )
                        ctx.close()
                finally:
                    browser.close()

    def test_multimodal_report_js_exports_cleanly_in_browser(self) -> None:
        rep = analyze_trace(json.dumps(_make_multimodal_trace_dict()), format_hint="openai", is_raw_text=True)
        with tempfile.TemporaryDirectory() as td:
            html_path = write_html_report(rep, Path(td) / "mm.html")
            with sync_playwright() as pw:
                browser = _launch_chromium(pw)
                try:
                    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                    page = ctx.new_page()
                    errs: list[str] = []
                    page.on("pageerror", lambda e: errs.append(str(e)))
                    page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
                    page.goto(html_path.resolve().as_uri(), wait_until="load")

                    res = page.evaluate(
                        """() => {
                          const sim = currentSim();
                          const oai = reconstructMessagesForExport(sim);
                          const anth = toAnthropicExport(oai);
                          const resp = toResponsesExport(oai);
                          const userMsg = oai.find(m => m.role === "user");
                          return {
                            isUserArray: Array.isArray(userMsg && userMsg.content),
                            hasImgUrl: Array.isArray(userMsg && userMsg.content) && userMsg.content.some(p => p.type === "image_url"),
                            anthMessagesCount: anth.messages.length,
                            respInputCount: resp.input.length,
                            respHasInputImage: resp.input.some(item => Array.isArray(item.content) && item.content.some(p => p.type === "input_image")),
                          };
                        }"""
                    )
                    self.assertEqual(errs, [])
                    self.assertTrue(res["isUserArray"])
                    self.assertTrue(res["hasImgUrl"])
                    self.assertGreaterEqual(res["anthMessagesCount"], 1)
                    self.assertGreaterEqual(res["respInputCount"], 1)
                    self.assertTrue(res["respHasInputImage"])
                    ctx.close()
                finally:
                    browser.close()

    def test_mcp_multiline_legend_dot_aligns_to_first_line(self) -> None:
        long_srv = "mcpserverunbreakablelongidentifier" + ("x" * 70)
        r1 = audit_mcp_tool_definitions(
            [{"name": "fetch_rows", "description": "Fetch rows.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}}],
            server_name=long_srv,
        )
        r2 = audit_mcp_tool_definitions(
            [{"name": "list_jobs", "description": "List jobs.", "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}}}],
            server_name="short-srv",
        )
        fleet = build_fleet_report([r1, r2])
        with tempfile.TemporaryDirectory() as td:
            html_path = write_mcp_html_report(fleet, Path(td) / "mcp_legend.html")
            with sync_playwright() as pw:
                browser = _launch_chromium(pw)
                try:
                    ctx = browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="light")
                    page = ctx.new_page()
                    page.goto(html_path.resolve().as_uri(), wait_until="load")
                    info = page.evaluate(
                        """() => {
                          const item = document.querySelector(".legend-item");
                          const dot = item && item.querySelector(".dot");
                          if (!item || !dot) return null;
                          const ir = item.getBoundingClientRect();
                          const dr = dot.getBoundingClientRect();
                          return {
                            alignItems: getComputedStyle(item).alignItems,
                            dotMarginTop: getComputedStyle(dot).marginTop,
                            itemHeight: Number(ir.height.toFixed(1)),
                            dotOffsetFromTop: Number((dr.top - ir.top).toFixed(1)),
                          };
                        }"""
                    )
                    self.assertIsNotNone(info)
                    assert info is not None
                    self.assertEqual(info["alignItems"], "flex-start")
                    self.assertEqual(info["dotMarginTop"], "6px")
                    self.assertGreater(info["itemHeight"], 40.0)
                    self.assertLessEqual(info["dotOffsetFromTop"], 10.0)
                    ctx.close()
                finally:
                    browser.close()

    def test_auth_locked_cockpit_disables_refresh_and_nav_then_reenables_on_unlock(self) -> None:
        token = "r3-cockpit-lock-tok"
        capture_dir_raw = os.environ.get("CONTEXT_MRI_R3_SHOTS_DIR", "").strip()
        capture_dir = Path(capture_dir_raw) if capture_dir_raw else None
        if capture_dir is not None:
            capture_dir.mkdir(parents=True, exist_ok=True)

        server = create_cockpit_server(
            host="127.0.0.1",
            port=0,
            extra_dirs=[DEMO_TRACE.parent],
            include_defaults=False,
            control_token=token,
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with sync_playwright() as pw:
                browser = _launch_chromium(pw)
                try:
                    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light")
                    page = ctx.new_page()
                    errs: list[str] = []
                    page.on("pageerror", lambda e: errs.append(str(e)))
                    page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)

                    page.goto(base, wait_until="networkidle")
                    locked_state = page.evaluate(
                        """() => ({
                          refreshDisabled: document.getElementById("btnRefresh").disabled,
                          sarifDisabled: document.getElementById("btnSarif").disabled,
                          navDisabled: Array.from(document.querySelectorAll(".nav-btn")).map(b => b.disabled),
                        })"""
                    )
                    self.assertTrue(locked_state["refreshDisabled"])
                    self.assertTrue(locked_state["sarifDisabled"])
                    self.assertEqual(locked_state["navDisabled"], [True, True, True, True])

                    if capture_dir is not None:
                        page.screenshot(path=str(capture_dir / "s4_cockpit_locked_fixed.png"), full_page=False)

                    # Unlock
                    page.fill("#tokenInput", token)
                    page.click("#btnUnlock")
                    page.wait_for_selector(".session-item", timeout=8000)

                    unlocked_state = page.evaluate(
                        """() => ({
                          refreshDisabled: document.getElementById("btnRefresh").disabled,
                          navDisabled: Array.from(document.querySelectorAll(".nav-btn")).map(b => b.disabled),
                        })"""
                    )
                    self.assertFalse(unlocked_state["refreshDisabled"])
                    self.assertEqual(unlocked_state["navDisabled"], [False, False, False, False])

                    # Re-lock via #btnLock -> disabled again
                    page.click("#btnLock")
                    relocked_state = page.evaluate(
                        """() => ({
                          refreshDisabled: document.getElementById("btnRefresh").disabled,
                          sarifDisabled: document.getElementById("btnSarif").disabled,
                          navDisabled: Array.from(document.querySelectorAll(".nav-btn")).map(b => b.disabled),
                        })"""
                    )
                    self.assertTrue(relocked_state["refreshDisabled"])
                    self.assertTrue(relocked_state["sarifDisabled"])
                    self.assertEqual(relocked_state["navDisabled"], [True, True, True, True])
                    self.assertEqual(errs, [])
                    ctx.close()
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
