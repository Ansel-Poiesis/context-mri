"""Report previews, interactive exports, and replay evidence must remain distinct."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from typer.testing import CliRunner

from context_mri.analyzer import analyze_trace
from context_mri.cli import app
from context_mri.reporter import _build_html_payload, render_html_report
from context_mri.surgeon import ALL_SURGERY_ACTIONS, apply_surgery, build_export_payload


def parse(messages):
    return analyze_trace(json.dumps({"model": "gpt-4.1", "messages": messages}),
                         format_hint="openai", is_raw_text=True)


def call(cid):
    return {"role": "assistant", "tool_calls": [
        {"type": "function", "id": cid,
         "function": {"name": "lookup", "arguments": json.dumps({"item": cid})}}
    ]}


class TestReportFidelity(unittest.TestCase):
    def test_large_session_exports_complete_messages_for_all_plans(self):
        rule = "A" * 1350 + "只返回差异清单，不要修改原件。"
        messages = [{"role": r, "content": str(i)} for i in range(81) for r in ("user", "assistant")]
        report = parse([*messages, {"role": "user", "content": rule}, call("interrupted")])
        data = _build_html_payload(report)
        self.assertTrue(data["meta"]["is_mega_trace"])
        self.assertNotIn(rule, data["text_pool"][data["blocks"][-2]["c_ref"]])
        self.assertEqual(data["text_pool"].count(rule), 1)
        for mode, key in [("standard", "matrix"), ("cache_safe", "matrix_cache_safe")]:
            for bits, sim in data[key].items():
                with self.subTest(mode=mode, bits=bits):
                    selected = [a for a, b in zip(ALL_SURGERY_ACTIONS, bits) if b == "1"]
                    result = apply_surgery(report, selected, cache_mode=mode)
                    expanded = []
                    for idx in sim["msg_refs"]:
                        msg = data["message_pool"][idx].copy()
                        ref = msg.pop("c")
                        msg["content"] = data["text_pool"][ref] if ref is not None else None
                        expanded.append(msg)
                    self.assertEqual(result.cleaned_messages, expanded)
                    self.assertEqual(result.dangling_calls_repaired, sim["dangling_calls_repaired"])
                    self.assertTrue(any(m["content"] == rule for m in expanded))

    def test_late_result_does_not_travel_back_across_a_user_instruction(self):
        stop = "Do not overwrite the original."
        report = parse([{"role": "user", "content": "Check A"}, call("A"),
                        {"role": "user", "content": stop},
                        {"role": "tool", "tool_call_id": "A", "content": "DATA_A"}])
        result = apply_surgery(report)
        self.assertEqual(result.dangling_calls_repaired, 1)
        for fmt in ("openai", "anthropic", "responses"):
            with self.subTest(fmt=fmt):
                payload = json.dumps(build_export_payload(result, export_format=fmt))
                markers = ["lookup", "execution interrupted", stop, "id=A", "DATA_A"]
                positions = [payload.index(k) for k in markers]
                self.assertEqual(positions, sorted(positions))
                self.assertEqual(payload.count("DATA_A"), 1)
                self.assertIn("item", payload)

    def test_inline_data_keeps_script_boundaries(self):
        text = "<!-- </ScRiPt><script>document.title = 123</script>"
        html = render_html_report(parse([{"role": "user", "content": text}]), projected_turns=0)
        self.assertNotIn(text, html)
        self.assertEqual(html.lower().count("</script>"), 1)
        self.assertIn('"projected_turns":0', html)
        self.assertIn("function drawCostChart", html)

    def test_cli_passes_projection_through_to_the_report(self):
        with TemporaryDirectory() as temp:
            src = Path(temp) / "session.json"
            page = Path(temp) / "page.html"
            src.write_text('{"messages":[{"role":"user","content":"Hello"}]}', encoding="utf-8")
            runner = CliRunner()
            args = ["surgery", str(src), "--html", str(page), "--turns"]
            self.assertNotEqual(runner.invoke(app, args + ["-1"]).exit_code, 0)
            self.assertFalse(page.exists())
            result = runner.invoke(app, args + ["1"])
            self.assertEqual(result.exit_code, 0, result.output)
            html = page.read_text(encoding="utf-8")
            self.assertIn('"projected_turns":1}', html)

    def test_scan_cli_passes_turns_to_html_report(self):
        with TemporaryDirectory() as temp:
            src = Path(temp) / "session.json"
            page = Path(temp) / "scan.html"
            src.write_text('{"messages":[{"role":"user","content":"Hello"}]}', encoding="utf-8")
            runner = CliRunner()
            self.assertNotEqual(runner.invoke(app, ["scan", str(src), "--html", str(page), "--turns", "-1"]).exit_code, 0)
            self.assertFalse(page.exists())
            result = runner.invoke(app, ["scan", str(src), "--html", str(page), "--turns", "3"])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('"projected_turns":3}', page.read_text(encoding="utf-8"))

    def test_dangling_plus_verbose_trimmed_preview_stays_aligned(self):
        verbose = "\n".join(f"INFO line {i}: repeated noisy log payload entry" for i in range(120))
        report = parse([
            {"role": "user", "content": "Start"},
            call("dangling_first"),
            {"role": "user", "content": "Continue"},
            call("verbose_second"),
            {"role": "tool", "tool_call_id": "verbose_second", "name": "lookup", "content": verbose},
        ])
        data = _build_html_payload(report)
        tool_block = data["blocks"][-1]
        self.assertIsNotNone(tool_block["tc_ref"])
        self.assertIn("ContextMRI trimmed", data["text_pool"][tool_block["tc_ref"]])

    def test_report_html_clamps_pagination_and_preserves_mono_detail(self):
        html = render_html_report(parse([{"role": "user", "content": "Hello"}]))
        self.assertIn("Math.ceil(items.length / PAGE_SIZE) - 1", html)
        self.assertIn('clipPath id="gain"', html)
        self.assertIn("max-height: 360px", html)
