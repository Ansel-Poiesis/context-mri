"""Comprehensive v4.0 tests for Hardened MCP Fleet Report, Diff Engine + Visual Diff HTML,
Watcher SSE Delta, CLI v4 flags & non-loopback fail-closed security, and real-Chrome Playwright gates."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

import context_mri
from context_mri.analyzer import analyze_trace
from context_mri.cli import app
from context_mri.diff import (
    MCPDiffReport,
    TraceDiffReport,
    diff_mcp_audits,
    diff_traces,
    format_diff_markdown,
    render_diff_html_report,
    write_diff_html_report,
)
from context_mri.mcp_auditor import audit_mcp_tool_definitions, build_fleet_report
from context_mri.mcp_reporter import render_mcp_html_report, write_mcp_html_report
from context_mri.models import PathologyFinding
from context_mri.surgeon import ALL_SURGERY_ACTIONS, apply_surgery
from context_mri.watcher import evaluate_watch_snapshot, poll_directory_changes

try:
    from playwright.sync_api import sync_playwright

    _HAS_PLAYWRIGHT = True
except Exception:  # pragma: no cover
    _HAS_PLAYWRIGHT = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_TRACE = PROJECT_ROOT / "examples" / "bloated_agent_session.jsonl"
DANGLING_TRACE = PROJECT_ROOT / "examples" / "dangling_codex_session.jsonl"


def _launch_chromium(p):
    for kwargs in (
        {"channel": "chrome", "headless": True},
        {"channel": "msedge", "headless": True},
        {"headless": True},
    ):
        try:
            return p.chromium.launch(**kwargs)
        except Exception:
            continue
    raise unittest.SkipTest("No Chromium/Chrome/Edge executable available for Playwright")


def _build_stress_xss_mcp_fleet():
    long_unbreakable_tool = "super_long_unbreakable_schema_tool_identifier_" + ("x" * 70)
    long_unbreakable_srv = "srv_" + ("z" * 64) + '_<img src=x onerror="window.__xss_mcp=1">'
    dyn_anth_tok = "sk-" + "ant-" + "api03-" + "SECRETTOKEN1234567890abcd"
    tools_a = [
        {
            "name": '<img src=x onerror="window.__xss_mcp=1">_search_issues',
            "description": f'Search issues </script><script>window.__xss_mcp=2</script> with {dyn_anth_tok}.',
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Query string"}},
                "required": ["query"],
            },
        },
        {
            "name": long_unbreakable_tool,
            "description": "List all production records without pagination cap and verbose metadata " * 8,
            "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}},
        },
        *[
            {
                "name": f"fetch_metric_stream_{i:02d}",
                "description": f"Fetch verbose metric stream #{i:02d} with percentile breakdown and latency histogram.",
                "inputSchema": {"type": "object", "properties": {"service": {"type": "string"}, "limit": {"type": "integer"}}},
            }
            for i in range(6)
        ],
    ]
    tools_b = [
        {
            "name": 'search_issues_<img src=x onerror="window.__xss_mcp=3">',
            "description": "Search issues with filters and query string across org repos.",
            "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
        *[
            {
                "name": f"list_audit_events_{i:02d}",
                "description": f"List audit events stream #{i:02d} across workspace accounts.",
                "inputSchema": {"type": "object", "properties": {"org": {"type": "string"}}},
            }
            for i in range(4)
        ],
    ]
    r1 = audit_mcp_tool_definitions(tools_a, server_name=long_unbreakable_srv)
    r2 = audit_mcp_tool_definitions(tools_b, server_name="https://admin:TopSecret99@mcp.internal/sse?api_key=leak_me_123")
    return build_fleet_report(
        [r1, r2],
        [(r1.server_name, t) for t in tools_a] + [(r2.server_name, t) for t in tools_b],
    )


_DOM_AUDIT_JS = r"""
() => {
  const docEl = document.documentElement;
  const overflowPx = Math.max(0, Math.round(docEl.scrollWidth - window.innerWidth));
  let minFs = 999;
  let lt14 = 0;
  const lt14Samples = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    if (!node.nodeValue || !node.nodeValue.trim()) continue;
    const el = node.parentElement;
    if (!el) continue;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") continue;
    if (el.closest("[hidden]") || el.closest("details:not([open]) > :not(summary)")) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) continue;
    const fs = parseFloat(style.fontSize);
    if (!Number.isNaN(fs)) {
      if (fs < minFs) minFs = fs;
      if (fs < 13.95) {
        lt14++;
        if (lt14Samples.length < 6) {
          lt14Samples.push({ tag: el.tagName, cls: el.className, fs, txt: node.nodeValue.trim().slice(0, 30) });
        }
      }
    }
  }
  return {
    overflowPx,
    minFs,
    lt14,
    lt14Samples,
    middotCount: (document.body.innerText.match(/\u00b7/g) || []).length,
    xssMcp: Boolean(window.__xss_mcp),
    xssDiff: Boolean(window.__xss_diff),
  };
}
"""

_CONTRAST_JS = r"""
(selector) => {
  function parseRgb(str) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 1;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = str;
    ctx.fillRect(0, 0, 1, 1);
    const d = ctx.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  }
  function relLum([r, g, b]) {
    const ch = [r, g, b].map(v => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
  }
  const el = document.querySelector(selector);
  if (!el) return null;
  const cs = getComputedStyle(el);
  const fg = parseRgb(cs.color);
  const bg = parseRgb(cs.backgroundColor);
  const l1 = relLum(fg);
  const l2 = relLum(bg);
  const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  return { ratio: Number(ratio.toFixed(2)), fg: cs.color, bg: cs.backgroundColor, border: cs.borderColor };
}
"""


class TestV4PackageAndDiffLogic(unittest.TestCase):
    def test_v4_version_and_public_exports(self) -> None:
        self.assertEqual(context_mri.__version__, "4.0.0")
        required_exports = [
            "CallUsageSample",
            "ChaosCorrelationSummary",
            "TraceTreeNode",
            "TraceTreeSummary",
            "GuardedOpenAIResponsesClient",
            "GuardedAsyncOpenAIResponsesClient",
            "GuardedGeminiClient",
            "GuardedAsyncGeminiClient",
            "wrap_openai_responses_client",
            "wrap_async_openai_responses_client",
            "wrap_gemini_client",
            "wrap_async_gemini_client",
            "blocks_to_gemini_payload",
            "load_invariants_terms",
            "render_diff_html_report",
            "write_diff_html_report",
            "redact_text",
            "redact_value",
            "redact_report",
            "redact_surgery_result",
            "redact_url",
            "poll_directory_changes",
        ]
        for sym in required_exports:
            self.assertIn(sym, context_mri.__all__, msg=f"Missing from __all__: {sym}")
            self.assertTrue(hasattr(context_mri, sym), msg=f"Missing attribute: {sym}")

    def test_signal_density_100x_fix_in_diff_and_markdown(self) -> None:
        base = analyze_trace(DEMO_TRACE).model_copy(update={"effective_signal_density": 0.396})
        cand = base.model_copy(update={"effective_signal_density": 0.883, "health_score": min(100, base.health_score + 25)})
        diff = diff_traces(base, cand)
        self.assertAlmostEqual(diff.signal_density_delta_pp, 48.7, places=1)
        md = format_diff_markdown(diff)
        self.assertIn("39.6% → 88.3%", md)
        self.assertIn("+48.7 pp", md)
        self.assertNotIn("0.4%", md)
        self.assertNotIn("0.9%", md)

        html_doc = render_diff_html_report(diff)
        self.assertIn("39.6%", html_doc)
        self.assertIn("88.3%", html_doc)
        self.assertIn("+48.7 pp", html_doc)

    def test_multi_instance_buried_constraint_disambiguation(self) -> None:
        base = analyze_trace(DEMO_TRACE)
        f1 = PathologyFinding(
            finding_id="buried_01",
            pathology_type="buried_constraint",
            severity="high",
            title="关键禁令深埋注意力低谷：块 #12（位置 48.0%）",
            diagnosis="Rule 1 buried",
            block_indices=[12],
            evidence={"constraints": ["NEVER drop production ledger tables."]},
        )
        f2 = PathologyFinding(
            finding_id="buried_02",
            pathology_type="buried_constraint",
            severity="high",
            title="关键禁令深埋注意力低谷：块 #28（位置 62.5%）",
            diagnosis="Rule 2 buried",
            block_indices=[28],
            evidence={"constraints": ["MUST require dual human approval for refunds."]},
        )
        # Also test two findings with empty evidence and numeric-only title difference
        f3 = PathologyFinding(
            finding_id="buried_03",
            pathology_type="buried_constraint",
            severity="high",
            title="关键禁令深埋注意力低谷：块 #35（位置 66.0%）",
            diagnosis="Rule 3 buried",
            block_indices=[35],
            evidence={},
        )
        f4 = PathologyFinding(
            finding_id="buried_04",
            pathology_type="buried_constraint",
            severity="high",
            title="关键禁令深埋注意力低谷：块 #42（位置 70.0%）",
            diagnosis="Rule 4 buried",
            block_indices=[42],
            evidence={},
        )

        rep_base = base.model_copy(update={"findings": [f1, f3]})
        rep_cand = base.model_copy(update={"findings": [f1, f2, f3, f4]})

        diff = diff_traces(rep_base, rep_cand)
        self.assertEqual(len(diff.persisting_findings), 2)
        self.assertEqual(len(diff.new_findings), 2)
        new_ids = {f["finding_id"] for f in diff.new_findings}
        self.assertEqual(new_ids, {"buried_02", "buried_04"})

        same = diff_traces(rep_cand, rep_cand)
        self.assertEqual(same.verdict, "UNCHANGED")
        self.assertEqual(len(same.persisting_findings), 4)
        self.assertEqual(len(same.new_findings), 0)
        self.assertEqual(len(same.resolved_findings), 0)

    def test_pr_markdown_injection_resistance_and_redaction(self) -> None:
        dyn_diff_tok = "sk-" + "ant-" + "api03-" + "SECRETKEY1234567890abcd"
        evil_src = "C:\\Users\\alice\\evil```[click](https://evil.test)\n## Injected\n<img src=x onerror=alert(1)>.jsonl"
        evil_title = f"Finding ```[phish](https://evil.test)\n## H2\n<img src=x onerror=alert(2)> {dyn_diff_tok}"

        t_diff = TraceDiffReport(
            baseline_session_id="s1",
            candidate_session_id="s2",
            baseline_source=evil_src,
            candidate_source="clean.jsonl",
            model_name="claude-sonnet-4-5",
            tokens_before=1000,
            tokens_after=2000,
            tokens_delta=1000,
            tokens_delta_pct=100.0,
            wasted_tokens_before=100,
            wasted_tokens_after=900,
            wasted_tokens_delta=800,
            health_before=85,
            health_after=55,
            health_delta=-30,
            signal_density_before=0.80,
            signal_density_after=0.45,
            signal_density_delta=-0.35,
            signal_density_delta_pp=-35.0,
            constraint_attention_before=0.90,
            constraint_attention_after=0.50,
            constraint_attention_delta=-0.40,
            single_turn_cost_before_usd=0.003,
            single_turn_cost_after_usd=0.006,
            single_turn_cost_delta_usd=0.003,
            new_findings=[
                {
                    "finding_id": "f1",
                    "pathology_type": "buried_constraint",
                    "severity": "high",
                    "title": evil_title,
                    "wasted_tokens": 500,
                    "block_indices": [4],
                }
            ],
            regression_reasons=[
                "Bad tool ```[click](https://evil.test)\n## Injected\n<img src=x onerror=alert(3)>"
            ],
            verdict="REGRESSION",
            exit_code=2,
            summary="reg",
        )

        md = format_diff_markdown(t_diff, redact=True)
        # No injected heading on its own line
        self.assertFalse(any(line.strip().startswith("## Injected") or line.strip().startswith("## H2") for line in md.splitlines()))
        # Prose sections (Regression Triggers & Findings) MUST have zero raw HTML or live Markdown links
        prose_tail = md.split("### Regression Triggers", 1)[1]
        self.assertNotIn("<img", prose_tail)
        self.assertIn("&lt;img", prose_tail)
        self.assertNotIn("[click](https://evil.test)", prose_tail)
        self.assertNotIn("[phish](https://evil.test)", prose_tail)
        # Baseline line contains triple backticks -> MUST be wrapped in 4-backtick fence (zero breakout)
        baseline_line = [ln for ln in md.splitlines() if ln.startswith("- **Baseline**")][0]
        self.assertIn("````", baseline_line)
        # Secrets & username scrubbed when redact=True
        self.assertNotIn("alice", md)
        self.assertNotIn("SECRETKEY1234567890", md)

        # Also test MCP diff Markdown escaping
        m_diff = MCPDiffReport(
            baseline_name="srv```a\n## Hack",
            candidate_name="srv_b",
            model_name="claude-sonnet-4-5",
            tool_count_before=1,
            tool_count_after=2,
            tool_count_delta=1,
            tokens_before=200,
            tokens_after=600,
            tokens_delta=400,
            tokens_delta_pct=200.0,
            cost_20turn_before_usd=0.01,
            cost_20turn_after_usd=0.04,
            cost_20turn_delta_usd=0.03,
            health_before=95,
            health_after=70,
            health_delta=-25,
            added_tools=[{"name": "list_```[click](https://evil.test)<img onerror=1>", "tokens": 400}],
            regression_reasons=["Unbounded tool [click](https://evil.test) <img onerror=1>\n## Inject"],
            verdict="REGRESSION",
            exit_code=2,
            summary="mcp reg",
        )
        m_md = format_diff_markdown(m_diff)
        self.assertFalse(any(line.strip().startswith("## Hack") or line.strip().startswith("## Inject") for line in m_md.splitlines()))
        reg_section, added_section = m_md.split("### Regression Triggers", 1)[1].split("### Added Tools", 1)
        self.assertNotIn("<img", reg_section)
        self.assertIn("&lt;img", reg_section)
        self.assertNotIn("[click](https://evil.test)", reg_section)
        self.assertIn("````", added_section)

    def test_mcp_report_redaction_and_safe_json_escaping(self) -> None:
        fleet = _build_stress_xss_mcp_fleet()
        html_doc = render_mcp_html_report(fleet, redact=True)
        self.assertNotIn("SECRETTOKEN1234567890", html_doc)
        self.assertNotIn("TopSecret99", html_doc)
        self.assertNotIn("leak_me_123", html_doc)
        # Complete < / > JSON escaping inside inline MCP_DATA
        m = re.search(r"const MCP_DATA = (\{.*?\});", html_doc)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertNotIn("<", m.group(1))
        self.assertNotIn(">", m.group(1))
        self.assertIn("\\u003c", m.group(1))
        self.assertNotIn("\u00b7", html_doc)
        self.assertNotIn("transition: all", html_doc)


class TestV4WatcherAndCLI(unittest.TestCase):
    def test_watcher_redaction_and_poll_directory_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            secret_trace = td_p / "sess.jsonl"
            dyn_watch_tok = "sk-" + "ant-" + "api03-" + "SECRETWATCH9999999999"
            secret_trace.write_text(
                json.dumps(
                    {
                        "session_id": f"sess_{dyn_watch_tok}",
                        "messages": [
                            {"role": "user", "content": "Inspect C:\\Users\\alice\\prod.env"},
                            {"role": "assistant", "content": "Done."},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            snap = evaluate_watch_snapshot(secret_trace, redact=True)
            self.assertEqual(snap.trace_path, "sess.jsonl")
            self.assertNotIn("SECRETWATCH9999999999", snap.session_id)

            # Directory polling delta events: created -> modified -> deleted
            idx0, ev0 = poll_directory_changes([td_p], {})
            self.assertEqual(len(idx0), 1)
            self.assertEqual(len(ev0), 1)
            self.assertEqual(ev0[0]["event"], "created")

            # No changes -> 0 events
            idx1, ev1 = poll_directory_changes([td_p], idx0)
            self.assertEqual(ev1, [])

            # Modify file size/mtime -> modified event
            time.sleep(0.02)
            with secret_trace.open("ab") as fh:
                fh.write(b"\n")
            idx2, ev2 = poll_directory_changes([td_p], idx1)
            self.assertEqual(len(ev2), 1)
            self.assertEqual(ev2[0]["event"], "modified")
            self.assertEqual(ev2[0]["delta_bytes"], 1)

            # Delete file -> deleted event
            secret_trace.unlink()
            idx3, ev3 = poll_directory_changes([td_p], idx2)
            self.assertEqual(len(idx3), 0)
            self.assertEqual(len(ev3), 1)
            self.assertEqual(ev3[0]["event"], "deleted")

    def test_cli_serve_non_loopback_fail_closed_and_v4_flags(self) -> None:
        runner = CliRunner()

        # 1. serve --host 0.0.0.0 without token -> exit 2
        res_block = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--no-browser"], env={"CONTEXT_MRI_CONTROL_TOKEN": ""})
        self.assertEqual(res_block.exit_code, 2, msg=res_block.output)

        # 2. serve --host 0.0.0.0 with whitespace-only token -> exit 2
        res_ws = runner.invoke(
            app,
            ["serve", "--host", "0.0.0.0", "--control-token", "   \t  ", "--no-browser"],
            env={"CONTEXT_MRI_CONTROL_TOKEN": ""},
        )
        self.assertEqual(res_ws.exit_code, 2, msg=res_ws.output)

        # 3. serve --host 0.0.0.0 with valid token -> succeeds & forwards normalized token
        with mock.patch("context_mri.cli.run_cockpit_server") as mocked_srv:
            res_ok = runner.invoke(
                app,
                ["serve", "--host", "0.0.0.0", "--control-token", "  my-secret-token  ", "--no-browser"],
            )
            self.assertEqual(res_ok.exit_code, 0, msg=res_ok.output)
            mocked_srv.assert_called_once()
            _, kwargs = mocked_srv.call_args
            self.assertEqual(kwargs["host"], "0.0.0.0")
            self.assertEqual(kwargs["control_token"], "my-secret-token")
            self.assertFalse(kwargs["allow_insecure_remote"])

        # 4. serve --host 0.0.0.0 --allow-insecure-remote -> succeeds
        with mock.patch("context_mri.cli.run_cockpit_server") as mocked_srv:
            res_insec = runner.invoke(
                app,
                ["serve", "--host", "0.0.0.0", "--allow-insecure-remote", "--no-browser"],
                env={"CONTEXT_MRI_CONTROL_TOKEN": ""},
            )
            self.assertEqual(res_insec.exit_code, 0, msg=res_insec.output)
            mocked_srv.assert_called_once()

        # 5. diff --html + --redact
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            diff_html = td_p / "diff.html"
            res_diff = runner.invoke(
                app,
                ["diff", str(DEMO_TRACE), str(DANGLING_TRACE), "--html", str(diff_html), "--redact"],
            )
            self.assertEqual(res_diff.exit_code, 0, msg=res_diff.output)
            self.assertTrue(diff_html.is_file())
            diff_text = diff_html.read_text(encoding="utf-8")
            self.assertIn("DIFF_DATA", diff_text)
            self.assertNotIn(str(PROJECT_ROOT), diff_text)
            self.assertNotIn("C:\\WorkDir", diff_text)

            # 6. scan / surgery / replay with --invariants, --ttl-tier, --strict-cache-physics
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
            scan_json = td_p / "scan_inv.json"
            res_scan = runner.invoke(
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
                ],
            )
            self.assertEqual(res_scan.exit_code, 0, msg=res_scan.output)
            parsed_scan = json.loads(scan_json.read_text(encoding="utf-8"))
            self.assertIn("surgery_result", parsed_scan)
            self.assertEqual(parsed_scan["surgery_result"]["cache_economics"]["ttl_tier"], "1h")

            gem_out = td_p / "cleaned_gemini.json"
            res_surg = runner.invoke(
                app,
                [
                    "surgery",
                    str(DEMO_TRACE),
                    "--invariants",
                    str(inv_file),
                    "--ttl-tier",
                    "1h",
                    "--strict-cache-physics",
                    "--export-format",
                    "gemini",
                    "--out",
                    str(gem_out),
                ],
            )
            self.assertEqual(res_surg.exit_code, 0, msg=res_surg.output)
            self.assertTrue(gem_out.is_file())
            self.assertEqual(json.loads(gem_out.read_text(encoding="utf-8"))["schema"], "context-mri/sanitized-messages/v4-gemini")

            rep_json = td_p / "replay_inv.json"
            res_rep = runner.invoke(
                app,
                [
                    "replay",
                    str(DEMO_TRACE),
                    "--invariants",
                    str(inv_file),
                    "--ttl-tier",
                    "5m",
                    "--strict-cache-physics",
                    "--json",
                    str(rep_json),
                ],
            )
            self.assertEqual(res_rep.exit_code, 0, msg=res_rep.output)
            self.assertTrue(rep_json.is_file())

            # 7. watch --once --json --redact
            res_watch = runner.invoke(app, ["watch", str(DEMO_TRACE), "--once", "--json", "--redact"])
            self.assertEqual(res_watch.exit_code, 0, msg=res_watch.output)
            w_data = json.loads(res_watch.output.strip())
            self.assertEqual(w_data["trace_path"], "bloated_agent_session.jsonl")

        # 8. mcp-proxy defaults (redact=True, pin_schemas=True) & opt-out flags
        with mock.patch("context_mri.cli.serve_proxy_stdio") as mocked_proxy:
            r1 = runner.invoke(app, ["mcp-proxy", "--", "python", "-V"])
            self.assertEqual(r1.exit_code, 0, msg=r1.output)
            _, kw1 = mocked_proxy.call_args
            self.assertTrue(kw1["redact"])
            self.assertTrue(kw1["pin_schemas"])

        with mock.patch("context_mri.cli.serve_proxy_stdio") as mocked_proxy:
            r2 = runner.invoke(app, ["mcp-proxy", "--no-redact", "--no-pin-schemas", "--", "python", "-V"])
            self.assertEqual(r2.exit_code, 0, msg=r2.output)
            _, kw2 = mocked_proxy.call_args
            self.assertFalse(kw2["redact"])
            self.assertFalse(kw2["pin_schemas"])


@unittest.skipUnless(_HAS_PLAYWRIGHT, "Playwright not installed in current interpreter")
class TestV4RealBrowserPlaywrightGates(unittest.TestCase):
    def test_mcp_report_real_browser_xss_overflow_typography_contrast_and_zero_jump(self) -> None:
        fleet = _build_stress_xss_mcp_fleet()
        with tempfile.TemporaryDirectory() as td:
            html_path = write_mcp_html_report(fleet, Path(td) / "mcp_stress.html")
            file_url = html_path.resolve().as_uri()

            with sync_playwright() as p:
                browser = _launch_chromium(p)
                try:
                    for width, height, scheme in (
                        (1440, 900, "light"),
                        (1440, 900, "dark"),
                        (1024, 768, "light"),
                        (390, 844, "light"),
                        (320, 640, "light"),
                    ):
                        ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme)
                        page = ctx.new_page()
                        console_errs: list[str] = []
                        ext_reqs: list[str] = []
                        page.on("pageerror", lambda err: console_errs.append(str(err)))
                        page.on("console", lambda m: console_errs.append(m.text) if m.type == "error" else None)
                        page.on("request", lambda req: ext_reqs.append(req.url) if req.url.startswith(("http://", "https://")) else None)

                        page.goto(file_url, wait_until="load")
                        metrics = page.evaluate(_DOM_AUDIT_JS)
                        self.assertFalse(metrics["xssMcp"], msg=f"XSS fired at {width} {scheme}")
                        self.assertEqual(metrics["overflowPx"], 0, msg=f"Overflow {metrics['overflowPx']}px at {width} {scheme}")
                        self.assertEqual(metrics["lt14"], 0, msg=f"<14px nodes at {width} {scheme}: {metrics['lt14Samples']}")
                        self.assertEqual(metrics["middotCount"], 0)
                        self.assertEqual(console_errs, [], msg=f"Console errors at {width} {scheme}: {console_errs}")
                        self.assertEqual(ext_reqs, [], msg=f"External requests: {ext_reqs}")

                        # Primary CTA contrast >= 4.5:1 in BOTH Light and Dark
                        cta = page.evaluate(_CONTRAST_JS, "#exportBtn")
                        assert cta is not None
                        self.assertGreaterEqual(cta["ratio"], 4.5, msg=f"#exportBtn contrast {cta} at {width} {scheme}")

                        # Zero layout jump on #deferToggle click!
                        h_before = page.locator("#mcpHeader").bounding_box()["height"]
                        page.click("#deferToggle")
                        h_after = page.locator("#mcpHeader").bounding_box()["height"]
                        self.assertEqual(round(abs(h_after - h_before), 1), 0.0, msg=f"Header jumped {h_after - h_before}px at {width} {scheme}")

                        # Verify real hover feedback on desktop
                        if width == 1440:
                            for sel in (".srv-chip.active", "#modelSelect", "#filterSelect", "#exportBtn"):
                                before_style = page.evaluate(_CONTRAST_JS, sel)
                                page.locator(sel).first.hover()
                                after_style = page.evaluate(_CONTRAST_JS, sel)
                                assert before_style is not None and after_style is not None
                                self.assertNotEqual(
                                    (before_style["bg"], before_style["border"]),
                                    (after_style["bg"], after_style["border"]),
                                    msg=f"No hover feedback on {sel} in {scheme}",
                                )
                                self.assertGreaterEqual(after_style["ratio"], 4.5, msg=f"Hover contrast fail on {sel} in {scheme}: {after_style}")

                        ctx.close()

                    # Verify sandboxed iframe (no allow-same-origin) produces 0 console errors & honors postMessage theme sync!
                    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="light")
                    page = ctx.new_page()
                    sb_errs: list[str] = []
                    page.on("pageerror", lambda err: sb_errs.append(str(err)))
                    page.on("console", lambda m: sb_errs.append(m.text) if m.type == "error" else None)
                    host_html = (
                        '<!doctype html><html><body>'
                        '<iframe id="f" sandbox="allow-scripts allow-downloads" style="width:100%;height:700px"></iframe>'
                        '</body></html>'
                    )
                    page.set_content(host_html)
                    raw_mcp = html_path.read_text(encoding="utf-8")
                    page.evaluate("(doc) => { document.getElementById('f').srcdoc = doc; }", raw_mcp)
                    page.wait_for_timeout(300)
                    page.evaluate("() => document.getElementById('f').contentWindow.postMessage({type:'contextmri-theme', theme:'dark'}, '*')")
                    page.wait_for_timeout(150)
                    self.assertEqual(sb_errs, [], msg=f"Sandboxed iframe errors: {sb_errs}")
                    ctx.close()
                finally:
                    browser.close()

    def test_visual_diff_html_real_browser_trace_and_mcp(self) -> None:
        base = analyze_trace(DEMO_TRACE)
        surg = apply_surgery(base, list(ALL_SURGERY_ACTIONS))
        cand_clean = base.model_copy(
            update={
                "source_path": 'C:\\Users\\alice\\evil_<img src=x onerror="window.__xss_diff=1">_clean.jsonl',
                "total_tokens": surg.cleaned_tokens,
                "wasted_tokens": 0,
                "health_score": surg.health_score_after,
                "effective_signal_density": 0.883,
                "findings": [
                    PathologyFinding(
                        finding_id="xss_f",
                        pathology_type="buried_constraint",
                        severity="high",
                        title='</script><img src=x onerror="window.__xss_diff=2">_' + ("x" * 60),
                        diagnosis="test",
                        block_indices=[1],
                    )
                ],
            }
        )
        t_diff = diff_traces(base.model_copy(update={"effective_signal_density": 0.396}), cand_clean)
        mcp_b = audit_mcp_tool_definitions(
            [{"name": "get_order", "description": "Get order by ID.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}}],
            server_name="orders-mcp",
        )
        mcp_c = audit_mcp_tool_definitions(
            [
                {"name": "get_order", "description": "Get order by ID.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
                {
                    "name": 'list_orders_<img src=x onerror="window.__xss_diff=3">_' + ("q" * 55),
                    "description": "List all orders with no cap " * 20,
                    "inputSchema": {"type": "object", "properties": {"status": {"type": "string"}}},
                },
            ],
            server_name="orders-mcp",
        )
        m_diff = diff_mcp_audits(mcp_b, mcp_c)

        with tempfile.TemporaryDirectory() as td:
            html_path = write_diff_html_report(t_diff, Path(td) / "diff_trace.html", redact=True)
            mcp_html_path = write_diff_html_report(m_diff, Path(td) / "diff_mcp.html", redact=True)
            raw_html = html_path.read_text(encoding="utf-8")
            self.assertNotIn("alice", raw_html)
            self.assertIn("39.6%", raw_html)
            self.assertIn("88.3%", raw_html)

            with sync_playwright() as p:
                browser = _launch_chromium(p)
                try:
                    for target_path in (html_path, mcp_html_path):
                        file_url = target_path.resolve().as_uri()
                        for width, height, scheme in (
                            (1440, 900, "light"),
                            (1440, 900, "dark"),
                            (390, 844, "light"),
                            (320, 640, "light"),
                        ):
                            ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme)
                            page = ctx.new_page()
                            errs: list[str] = []
                            page.on("pageerror", lambda err: errs.append(str(err)))
                            page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)

                            page.goto(file_url, wait_until="load")
                            metrics = page.evaluate(_DOM_AUDIT_JS)
                            self.assertFalse(metrics["xssDiff"], msg=f"Diff XSS fired on {target_path.name} at {width} {scheme}")
                            self.assertEqual(metrics["overflowPx"], 0, msg=f"Diff overflow {metrics['overflowPx']}px on {target_path.name} at {width} {scheme}")
                            self.assertEqual(metrics["lt14"], 0, msg=f"Diff <14px on {target_path.name} at {width} {scheme}: {metrics['lt14Samples']}")
                            self.assertEqual(metrics["middotCount"], 0)
                            self.assertEqual(errs, [], msg=f"Diff console errors: {errs}")

                            cta = page.evaluate(_CONTRAST_JS, "#copyMdBtn")
                            assert cta is not None
                            self.assertGreaterEqual(cta["ratio"], 4.5, msg=f"#copyMdBtn contrast {cta} at {width} {scheme}")

                            # Click 1-click Copy PR Markdown -> toast appears
                            page.click("#copyMdBtn")
                            page.wait_for_timeout(100)
                            self.assertFalse(page.locator("#diffToast").is_hidden())
                            ctx.close()
                finally:
                    browser.close()


if __name__ == "__main__":
    unittest.main()
